//! NVIDIA Nemotron Labs Dory 2.0 on wgpu: the board under `dory2_dev`. Every matrix stands in VRAM, a call is one
//! compute pass; `dory2.wgsl` has the stages between the matvecs.

use super::dory::{Mat, STORE, buf, mm_one, mv_steps, upload};
use super::*;
use crate::dory2::Dory2;
use crate::dory2_dev::{Board, Dev, Fuse, JOINT, PASS, PLACE, Res, Seq, expand, split};
use crate::passes::Talks;
use std::collections::HashMap;

const SRC: &str = include_str!("dory2.wgsl");
/// The sum over a row's group: eight subgroups, or two of any width.
const WIDE: &str = "const NL: u32 = 256u;
var<workgroup> r_w: array<f32, 8>;
fn rsumw(lid: u32, v: f32) -> f32 {
    let s = subgroupAdd(v);
    if (lid % 32u == 0u) { r_w[lid / 32u] = s; }
    workgroupBarrier();
    return r_w[0] + r_w[1] + r_w[2] + r_w[3] + r_w[4] + r_w[5] + r_w[6] + r_w[7];
}
";
const NARROW: &str = "const NL: u32 = 64u;
fn rsumw(lid: u32, v: f32) -> f32 { return rsum1(lid, v); }
";
const FEW: &str = include_str!("dory2_few.wgsl");
const FLASH: &str = include_str!("dory2_flash.wgsl");
/// Rows of x a dispatch of [`FEW`] takes.
const FEW_ROWS: std::ops::RangeInclusive<usize> = 1..=8;
const KERNELS: [&str; 26] = [
    "d2_norm", "d2_norm0", "d2_mulg", "d2_add", "d2_enter0", "d2_enter", "d2_leave", "d2_relu2", "d2_ab", "d2_abact", "d2_taps", "d2_scan", "d2_gout", "d2_push", "d2_score", "d2_soft", "d2_sum", "d2_fin", "d2_last", "d2_half", "d2_qhalf", "d2_evict", "d2_far",
    "d2_softf", "d2_finf", "d2_qtr",
];

#[derive(Clone, Copy)]
pub(crate) struct Wgpu(&'static Ctx);

pub(crate) struct Pipe {
    p: wgpu::ComputePipeline,
    l: wgpu::BindGroupLayout,
}

/// A matrix; a q8_2f one with its row scales and its column field as f32, one of f16 numbers with what they stand under.
pub(crate) struct Weight {
    m: Mat,
    scales: Option<[wgpu::Buffer; 2]>,
    f16: Option<f32>,
}

impl Weight {
    fn codes(&self) -> Codes {
        match (&self.scales, self.f16) {
            (Some(_), _) => Codes::Q8,
            (_, Some(_)) => Codes::F16,
            _ => Codes::Q4,
        }
    }
}

pub(crate) struct Kernels {
    stages: HashMap<&'static str, Pipe>,
    /// The kernels of [`FEW`] asked for so far.
    few: std::sync::Mutex<HashMap<FewKey, Pipe>>,
    /// The stages for several conversations at once, and small buffers in the places of those that are not there.
    joint: std::sync::Mutex<HashMap<&'static str, Pipe>>,
    absent: Vec<[wgpu::Buffer; 2]>,
    /// `dory2.wgsl` with the model's sizes.
    text: String,
    half: Half,
    /// A prompt's attention on the matrix units, and its queries on f16.
    flash: Option<(Pipe, wgpu::Buffer)>,
}

/// x for the matrix units: the partial maxima of |x|, the scale made of them, x on f16 under it (and under the column
/// field of a q8_2f matrix; `ones` for the others).
struct Half {
    parts: wgpu::Buffer,
    scale: wgpu::Buffer,
    ones: wgpu::Buffer,
    panel: wgpu::Buffer,
}

/// Workgroups the maximum of |x| is taken in.
const PARTIAL: usize = 512;

/// The tiles of the products of a prompt's `k` rows: up to 128 rows of x by 128 of W, W's codes unpacked in the kernel.
fn tiles(w: Codes, k: usize) -> zimage::MmCfg {
    let (bm, wm, wn) = match k {
        0..=32 => (32, 1, 4),
        33..=64 => (64, 2, 2),
        _ => (128, 2, 2),
    };
    zimage::MmCfg { dscale: true, q4: w == Codes::Q4, q8: w == Codes::Q8, ..zimage::MmCfg::new(bm, 128, 32, wm, wn, zimage::Epi::F32) }
}
#[derive(Clone, Copy, PartialEq)]
enum Codes {
    Q4,
    Q8,
    F16,
}
const CODES: [Codes; 3] = [Codes::Q4, Codes::Q8, Codes::F16];

/// Whether prompts run on the matrix units.
fn coop(c: &Ctx) -> bool {
    c.act_amax_part.is_some() && c.act_amax_fold.is_some() && c.q4tp_mm_coop_s.is_some() && batch_coop_on(c) && CODES.into_iter().all(|w| zimage::mm_pipe(c, tiles(w, 128)).is_some())
}

/// `W x` for `k` rows of every matrix on the matrix units: x goes to f16 under a scale from the card (and under W's
/// column field), the sums are f32. The rows up to a whole tile are written too.
fn mul_coop(c: &Ctx, ks: &Kernels, k: usize, x: &wgpu::Buffer, mats: &[(&Weight, &wgpu::Buffer)]) -> Option<Vec<((wgpu::ComputePipeline, wgpu::BindGroup), u32, u32)>> {
    let cols = mats[0].0.m.cols;
    let (part, fold) = (c.act_amax_part.as_ref()?, c.act_amax_fold.as_ref()?);
    let Half { parts, scale, ones, panel } = &ks.half;
    let step = |p: &wgpu::ComputePipeline, pairs: &[(u32, &wgpu::Buffer)], a: usize, b: usize| ((p.clone(), bind_pairs(c, &p.get_bind_group_layout(0), pairs)), a as u32, b as u32);
    let mut out = vec![
        step(part, &[(0, x), (1, parts), (2, &uniform_u32x4(c, [(k * cols) as u32, 0, 0, 0]))], PARTIAL, 1),
        step(fold, &[(0, parts), (1, scale), (2, &uniform_u32x4(c, [PARTIAL as u32, 0, 0, 0]))], 1, 1),
    ];
    for (i, (w, y)) in mats.iter().enumerate() {
        let (m, g) = (&w.m, tiles(w.codes(), k));
        let (bm, bn) = (g.bm as usize, g.bn as usize);
        let rows = k.next_multiple_of(bm);
        if m.cols != cols || cols % g.bk as usize != 0 || m.rows % bn != 0 || y.size() < (rows * m.rows * 4) as u64 || panel.size() < (rows * cols * 2) as u64 {
            return None;
        }
        // the panel stands under the column field of the matrix before
        if i == 0 || w.scales.is_some() || mats[i - 1].0.scales.is_some() {
            let u = uniform_u32x4(c, [(cols / 8) as u32, k as u32, 0, 0]);
            let field = w.scales.as_ref().map_or(ones, |s| &s[1]);
            out.push(step(&ks.stages["d2_half"].p, &[(46, &u), (47, x), (48, field), (49, scale), (50, panel)], (cols / 8).div_ceil(64), rows));
        }
        let u = zimage::mm_uniform(c, &zimage::MmArgs { m: k as u32, n: m.rows as u32, k: cols as u32, ldo: m.rows as u32, ocol: 0, arow: 0, oscale: w.f16.unwrap_or(1.0), conv: [0; 3] });
        let mut pairs = vec![(0, &m.buf), (1, panel), (2, *y), (3, &u), (4, scale)];
        pairs.extend(w.scales.as_ref().map(|s| (5, &s[0])));
        let p = zimage::mm_pipe(c, g)?;
        out.push(step(&p, &pairs, m.rows / bn, rows / bm));
    }
    Some(out)
}

/// A shader's text: a line behind `//@` and the letters of its loops, one time a turn (`turns`: a letter's word and
/// how many).
fn unroll(src: &str, turns: impl Fn(char) -> (&'static str, usize)) -> String {
    let line = |l: &str| {
        let Some((loops, text)) = l.trim_start().strip_prefix("//@").and_then(|t| t.split_once(' ')) else { return format!("{l}\n") };
        loops.chars().fold(format!("{text}\n"), |text, c| {
            let (name, n) = turns(c);
            (0..n).map(|i| text.replace("{J16}", &(16 * i).to_string()).replace(name, &i.to_string())).collect()
        })
    };
    src.lines().map(line).collect()
}

/// A kernel of [`FEW`]: rows of x, matrices, their codec, what becomes of the products.
type FewKey = (usize, usize, bool, usize, usize, Fuse<()>);

/// The text of [`FEW`] for a kernel.
fn few_source((k, mats, _, un, rows, fuse): FewKey) -> String {
    let (gain, put) = match fuse {
        Fuse::No => ("", "= v"),
        Fuse::Onto(()) => (" * fga[$1]", "+= v"),
        Fuse::Relu2 => ("", "= max(v, 0.0) * max(v, 0.0)"),
    };
    // GAIN(i): the index goes into the gain's text
    let mut text = String::new();
    let mut rest = FEW;
    while let Some((before, after)) = rest.split_once("]GAIN(") {
        let (at, after) = after.split_once(");").or(after.split_once(')')).unwrap_or((after, ""));
        text += &format!("{before}]{};", gain.replace("$1", at));
        rest = after;
    }
    text += rest;
    let (head, body) = text.split_once("//@each\n").unwrap_or((&text, ""));
    let (each, tail) = body.split_once("//@end\n").unwrap_or((body, ""));
    let per: String = (0..mats).map(|m| each.replace("{M}", &m.to_string())).collect();
    unroll(&(head.to_string() + &per + tail).replace(" PUT;", &format!(" {put};")).replace("{UN}", &un.to_string()).replace("{RN}", &rows.to_string()).replace("{LN}", &(512 / rows).to_string()), |c| match c {
        'k' => ("{K}", k),
        'm' => ("{M}", mats),
        'u' => ("{U}", un),
        _ => ("{R}", rows),
    })
}

/// `W x` for up to [`PASS`] rows by the kernels of [`FEW`], four matrices of a codec a dispatch. None: they cannot.
#[allow(clippy::type_complexity)]
fn few(c: &Ctx, ks: &Kernels, k: usize, x: &wgpu::Buffer, mats: &[(&Weight, &wgpu::Buffer)], fuse: Fuse<&wgpu::Buffer>) -> Option<Vec<((wgpu::ComputePipeline, wgpu::BindGroup), u32, u32)>> {
    let q8 = mats[0].0.codes() == Codes::Q8;
    let cols = mats[0].0.m.cols;
    if !sg32(c) || mats.iter().any(|(w, _)| w.m.rows % 16 != 0 || w.m.cols != cols || w.f16.is_some() || (w.codes() == Codes::Q8) != q8) {
        return None;
    }
    let mut out = Vec::new();
    for group in mats.chunks(4) {
        let mut ends = [0u32; 4];
        let mut end = 0;
        for (e, (w, _)) in ends.iter_mut().zip(group) {
            end += (w.m.rows / 16) as u32;
            *e = end;
        }
        if end > MAX_WG {
            return None;
        }
        for (from, n) in split(k, *FEW_ROWS.end()) {
            let u = uniform_u32x8(c, [cols as u32, from as u32, 0, 0, ends[0], ends[1], ends[2], ends[3]]);
            let mut pairs = vec![(0, &u), (1, x)];
            if let Fuse::Onto(gain) = fuse {
                pairs.push((2, gain));
            }
            for (i, (w, y)) in group.iter().enumerate() {
                let at = 10 * i as u32;
                pairs.extend([(at + 4, &w.m.buf), (at + 5, *y)]);
                if let Some([rs, cs]) = &w.scales {
                    pairs.extend([(at + 6, cs), (at + 7, rs)]);
                }
            }
            // one row leaves the registers for four steps read at once
            let un = if n == 1 && cols % 1024 == 0 { 4 } else { 1 };
            // many rows of x are read again for every few rows of W
            let rows = match (q8, n > 3) {
                (true, true) => 8,
                (true, false) => 4,
                (false, true) if end > 16 => 4,
                _ => 2,
            };
            let key = (n, group.len(), q8, un, rows, fuse.kind());
            let mut made = ks.few.lock().unwrap();
            let p = match made.entry(key) {
                std::collections::hash_map::Entry::Occupied(p) => p.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let p = pipe(c, &module(c, few_source(key)), if q8 { "d2_few8" } else { "d2_few4" });
                    if let Some(e) = pollster::block_on(scope.pop()) {
                        tracing::warn!("dory2: the products of {key:?} are rejected: {e}");
                        return None;
                    }
                    v.insert(p)
                }
            };
            out.push(((p.p.clone(), bind_pairs(c, &p.l, &pairs)), end, 1));
        }
    }
    Some(out)
}

/// What a binding of a conversation's own is moved by, a conversation.
const OWN: u32 = 64;
/// Storage buffers of its own a conversation has in a stage at most.
const OWNED: usize = 3;

/// The stage `name` of `text` for `n` conversations with a row each: its body once for each with that one's buffers, the
/// conversation given by the group's z.
fn joint_source(text: &str, name: &str, n: usize) -> Option<String> {
    let at = text.find(&format!("fn {name}("))?;
    let head = text[..at].rfind("@compute")?;
    let len = text[at..].find("\n}\n")? + 3;
    let (sign, body) = text[at..at + len].split_once(") {\n")?;
    // `@builtin(x) name: type` of the entry point, `name: type` of the bodies, and their arguments: no z
    let args: Vec<&str> = sign.split_once('(')?.1.split(", ").collect();
    let plain: Vec<&str> = args.iter().map(|a| a.split_once(") ").map_or(*a, |x| x.1)).collect();
    let pass: Vec<String> = plain.iter().map(|a| a.split(':').next().unwrap_or("")).zip(&plain).map(|(v, a)| if a.contains("vec3") { format!("vec3<u32>({v}.xy, 0u)") } else { v.to_string() }).collect();
    let z = plain.iter().find(|a| a.contains("vec3"))?.split(':').next()?;
    let own = ["pt", "rec", "kk", "vv", "ak", "av", "fw", "fr", "qt"];
    let word = |s: &str, from: &str, to: &str| -> String {
        let part = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let mut out = String::new();
        let mut rest = s;
        while let Some(i) = rest.find(from) {
            let whole = !part(rest[..i].chars().last()) && !part(rest[i + from.len()..].chars().next());
            out += &rest[..i];
            out += if whole { to } else { from };
            rest = &rest[i + from.len()..];
        }
        out + rest
    };
    let mut out = text.to_string();
    let mut calls = String::new();
    for t in 0..n {
        let mut b = word(body, "ROW0", &format!("{t}u"));
        for o in own {
            if word(body, o, "") == body {
                continue;
            }
            let decl = text.lines().find(|l| l.starts_with("@group") && l.contains(&format!("> {o}: ")))?;
            let (num, rest) = decl.split_once("@binding(")?.1.split_once(')')?;
            out += &format!("@group(0) @binding({}) {}\n", num.parse::<u32>().ok()? + OWN * (t as u32 + 1), rest.replacen(&format!(" {o}:"), &format!(" {o}_{t}:"), 1).trim_start());
            b = word(&b, o, &format!("{o}_{t}"));
        }
        out += &format!("fn {name}_{t}({}) {{\n{b}", plain.join(", "));
        calls += &format!("    if ({z}.z == {t}u) {{ {name}_{t}({}); }}\n", pass.join(", "));
    }
    Some(out + &text[head..at] + &format!("fn joint({}) {{\n{calls}}}\n", args.join(", ")))
}

/// `dory2.wgsl` with a model's sizes.
fn stage_text(m: &Dory2, sg: bool) -> String {
    let sizes = expand(SRC, m, |k, v| format!("const {k}: u32 = {v}u;\n"), |k, v| format!("const {k}: f32 = {v:e};\n"));
    super::dory::reductions(sg) + if sg { WIDE } else { NARROW } + &sizes
}

fn module(c: &Ctx, source: String) -> wgpu::ShaderModule {
    let desc = wgpu::ShaderModuleDescriptor { label: Some("dory2"), source: wgpu::ShaderSource::Wgsl(source.into()) };
    c.device.create_shader_module(desc)
}

fn pipe(c: &Ctx, module: &wgpu::ShaderModule, k: &str) -> Pipe {
    let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(k),
        layout: None,
        module,
        entry_point: Some(k),
        compilation_options: pco(),
        cache: c.pipeline_cache.as_ref(),
    });
    let l = p.get_bind_group_layout(0);
    Pipe { p, l }
}

/// The text of [`FLASH`] for `nh` query heads and `nk` key heads.
fn flash_source(nh: usize, nk: usize, scale: f32) -> String {
    let head = format!("enable f16;\nenable wgpu_cooperative_matrix;\ndiagnostic(off, derivative_uniformity);\nconst NH: u32 = {nh}u;\nconst NK: u32 = {nk}u;\nconst SCALE: f32 = {scale:e};\n");
    let place = SRC.find("struct Pt").and_then(|at| SRC[at..].split_inclusive("};\n").next()).unwrap_or("");
    head + place
        + &unroll(FLASH, |c| match c {
            'j' => ("{J}", 8),
            'e' => ("{E}", 8),
            _ => ("{T}", 3),
        })
}

fn sg32(c: &Ctx) -> bool {
    c.device.features().contains(wgpu::Features::SUBGROUP) && c.adapter_info.subgroup_min_size == 32 && c.adapter_info.subgroup_max_size == 32
}

static TALKS: Talks<Dev<Wgpu>, Seq<Wgpu>> = Talks::new();
/// Bytes on their way to the card since the last wait.
static PENDING: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

/// This backend's board, when it is up and chosen.
pub(crate) fn board() -> Option<Wgpu> {
    if !selected() {
        return None;
    }
    ctx().map(Wgpu)
}

impl Board for Wgpu {
    type Buf = wgpu::Buffer;
    type Mat = Weight;
    type Disp = (wgpu::ComputePipeline, wgpu::BindGroup);
    type Kernels = Kernels;
    type Cmd = wgpu::CommandBuffer;
    const NAME: &'static str = "wgpu";

    fn talks() -> &'static Talks<Dev<Self>, Seq<Self>> {
        &TALKS
    }

    fn chunk(self, _: &Dory2) -> usize {
        if coop(self.0) { 512 } else { 64 }
    }

    fn kernels(self, m: &Dory2) -> Res<Self::Kernels> {
        let c = self.0;
        let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sg = sg32(c);
        let source = stage_text(m, sg);
        let main = module(c, source.clone());
        let widest = m.cfg.ffn.max(m.cfg.hidden);
        let half = Half {
            parts: self.buf(PARTIAL * 4),
            scale: self.buf(4),
            ones: self.buf(widest * 4),
            panel: self.buf(if coop(c) { self.chunk(m) * widest * 2 } else { 4 }),
        };
        self.write(&half.ones, bytemuck::cast_slice(&vec![1f32; widest]));
        let flash = (coop(c) && m.cfg.hd == 128 && c.device.limits().max_compute_workgroup_storage_size >= 20480)
            .then(|| (pipe(c, &module(c, flash_source(m.cfg.nh, m.cfg.nk, m.cfg.attn_scale)), "d2_flash"), self.buf(self.chunk(m) * m.cfg.nh * 128 * 2)));
        let out = Kernels { half, flash, stages: KERNELS.iter().map(|&k| (k, pipe(c, &main, k))).collect(), few: Default::default(), joint: Default::default(), absent: (0..OWNED * JOINT).map(|_| [self.buf(PLACE), self.buf(16)]).collect(), text: source };
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(format!("kernels rejected: {e}")),
            None => Ok(out),
        }
    }

    fn buf(self, bytes: usize) -> wgpu::Buffer {
        // a place record is a uniform, which has no other use
        let usage = if bytes == PLACE { wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST } else { STORE };
        buf(self.0, "dory2", bytes, usage)
    }

    fn staging(self, bytes: usize) -> wgpu::Buffer {
        buf(self.0, "dory2-staging", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)
    }

    fn size(b: &wgpu::Buffer) -> u64 {
        b.size()
    }

    fn write(self, b: &wgpu::Buffer, v: &[u8]) {
        self.0.queue.write_buffer(b, 0, v);
    }

    fn mat(self, t: &crate::qtensor::QTensor) -> Option<Weight> {
        let m = upload(self.0, t, &mut PENDING.lock().unwrap())?;
        let scales = t.q8_2f_codes().map(|(_, rs, cs)| {
            // a power of two moves over, so that no column makes x larger: f16 takes x times its field
            let up = cs.iter().fold(1f32, |m, c| m.max(c.abs())).log2().ceil().exp2();
            [(rs, up), (cs, 1.0 / up)].map(|(v, by)| {
                let b = self.buf(v.len() * 4);
                self.write(&b, bytemuck::cast_slice(&v.iter().map(|x| x * by).collect::<Vec<f32>>()));
                b
            })
        });
        Some(Weight { m, scales, f16: None })
    }

    fn dense(self, v: &[f32], cols: usize) -> Option<Weight> {
        let rows = v.len() / cols;
        if !coop(self.0) || rows % 128 != 0 || cols % 32 != 0 {
            return None;
        }
        // under a power of two that puts the largest at 1 .. 2
        let by = v.iter().fold(0f32, |m, x| m.max(x.abs())).log2().floor().exp2();
        let half: Vec<u16> = v.iter().map(|x| cortiq_core::quant::f32_to_f16(x / by)).collect();
        let b = self.buf(half.len() * 2);
        self.write(&b, bytemuck::cast_slice(&half));
        Some(Weight { m: Mat::plain(b, rows, cols), scales: None, f16: Some(by) })
    }

    fn few_rows(self) -> bool {
        sg32(self.0)
    }

    fn disp(self, ks: &Self::Kernels, name: &'static str, pairs: &[(u32, &wgpu::Buffer)]) -> Self::Disp {
        let p = &ks.stages[name];
        (p.p.clone(), bind_pairs(self.0, &p.l, pairs))
    }

    fn joint(self, ks: &Kernels, name: &'static str, shared: &[(u32, &wgpu::Buffer)], own: &[Vec<(u32, &wgpu::Buffer)>]) -> Option<Self::Disp> {
        let c = self.0;
        // the buffers of every one, and what they share
        if c.device.limits().max_storage_buffers_per_shader_stage < (OWNED * JOINT) as u32 + 5 || c.device.limits().max_uniform_buffers_per_shader_stage < JOINT as u32 {
            return None;
        }
        let mut made = ks.joint.lock().unwrap();
        if !made.contains_key(name) {
            let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let p = pipe(c, &module(c, joint_source(&ks.text, name, JOINT)?), "joint");
            if let Some(e) = pollster::block_on(scope.pop()) {
                tracing::warn!("dory2: {name} for {} conversations is rejected: {e}", JOINT);
                return None;
            }
            made.insert(name, p);
        }
        let p = &made[name];
        let mut pairs = shared.to_vec();
        for t in 0..JOINT {
            for (i, &(at, b)) in own.get(t).unwrap_or(&own[0]).iter().enumerate() {
                // the place record is a uniform, the others are storage
                let [place, some] = &ks.absent[OWNED * t + i.saturating_sub(1)];
                let b = if t < own.len() { b } else if at == 0 { place } else { some };
                pairs.push((at + OWN * (t as u32 + 1), b));
            }
        }
        Some((p.p.clone(), bind_pairs(c, &p.l, &pairs)))
    }

    fn mul(self, ks: &Kernels, k: usize, x: &wgpu::Buffer, mats: &[(&Weight, &wgpu::Buffer)]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        let c = self.0;
        let mut out = Vec::new();
        if k <= PASS
            && let Some(out) = few(c, ks, k, x, mats, Fuse::No)
        {
            return Some(out);
        }
        if k == 1 {
            for group in mats.chunks(3) {
                let group: Vec<_> = group.iter().map(|(w, y)| (&w.m, *y)).collect();
                out.extend(mv_steps(c, x, group[0].0.cols, &group)?.into_iter().map(|s| ((s.pipe, s.bg), s.x, s.y)));
            }
            return Some(out);
        }
        if k > PASS && coop(c)
            && let Some(out) = mul_coop(c, ks, k, x, mats)
        {
            return Some(out);
        }
        if mats.iter().any(|(w, _)| w.f16.is_some()) {
            return None;
        }
        for (w, y) in mats {
            let s = mm_one(c, &w.m, x, y, k)?;
            out.push(((s.pipe, s.bg), s.x, s.y));
        }
        Some(out)
    }

    fn fused(self, ks: &Kernels, k: usize, x: &wgpu::Buffer, w: &Weight, y: &wgpu::Buffer, fuse: Fuse<&wgpu::Buffer>) -> Option<Vec<(Self::Disp, u32, u32)>> {
        if k <= PASS { few(self.0, ks, k, x, &[(w, y)], fuse) } else { None }
    }

    fn attend(self, ks: &Kernels, m: &Dory2, k: usize, [u, q, kk, vv, z]: [&wgpu::Buffer; 5]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        let (p, half) = ks.flash.as_ref()?;
        let row = (m.cfg.nh * m.cfg.hd / 8) as u32;
        Some(vec![
            (self.disp(ks, "d2_qhalf", &[(25, q), (51, half)]), row.div_ceil(32), k as u32),
            ((p.p.clone(), bind_pairs(self.0, &p.l, &[(0, u), (1, half), (2, kk), (3, vv), (4, z)])), (k as u32).div_ceil(32), m.cfg.nk as u32),
        ])
    }

    fn key_word(row: usize, kh: usize, e: usize, nk: usize, hd8: usize) -> usize {
        ((row / 32) * nk + kh) * hd8 * 32 + row % 32 + e * 32
    }

    fn copy(self, list: &[(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)]) {
        let mut e = self.0.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-copy") });
        for (a, at, b, to, n) in list {
            e.copy_buffer_to_buffer(a, *at, b, *to, *n);
        }
        submit(self.0, e.finish());
    }

    fn zero(self, list: &[&wgpu::Buffer]) {
        let mut e = self.0.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-zero") });
        list.iter().for_each(|b| e.clear_buffer(b, 0, None));
        submit(self.0, e.finish());
    }

    fn cmd(self, steps: &mut dyn Iterator<Item = (&Self::Disp, [u32; 3])>, copy: Option<(&wgpu::Buffer, &wgpu::Buffer, u64)>) -> Res<wgpu::CommandBuffer> {
        let mut enc = self.0.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("dory2"), timestamp_writes: None });
            for ((pipe, bg), [x, y, z]) in steps {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(x, y, z);
            }
        }
        if let Some((from, staging, n)) = copy {
            enc.copy_buffer_to_buffer(from, 0, staging, 0, n);
        }
        Ok(enc.finish())
    }

    fn go(self, cmd: wgpu::CommandBuffer, read: Option<(&wgpu::Buffer, &mut [f32])>, meanwhile: &mut dyn FnMut()) -> Res<()> {
        let c = self.0;
        submit(c, cmd);
        let Some((staging, out)) = read else {
            let _ = c.device.poll(wgpu::PollType::Poll);
            return Ok(());
        };
        meanwhile();
        let slice = staging.slice(..(out.len() * 4) as u64);
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let told = done.clone();
        slice.map_async(wgpu::MapMode::Read, move |_| told.store(true, std::sync::atomic::Ordering::Release));
        // the host turns round while a pass runs, as CUDA's wait does: a core that slept wakes at its lowest clock, and
        // what lies between two passes (the lists, the sampling) then takes five times as long
        while spin_wait() && !done.load(std::sync::atomic::Ordering::Acquire) && c.device.poll(wgpu::PollType::Poll).is_ok() {
            std::hint::spin_loop();
        }
        let ok = c.device.poll(wgpu::PollType::wait_indefinitely()).is_ok() && slice.get_mapped_range().map(|data| par_copy(out, bytemuck::cast_slice(&data))).is_ok();
        staging.unmap();
        if ok { Ok(()) } else { Err("no answer from the card".into()) }
    }

    fn wait(self) {
        self.0.queue.submit(None);
        let _ = self.0.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validates(what: &str, src: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
    }

    /// The stages, one by one and for several conversations together.
    #[test]
    fn dory2_stages_text_validates() {
        let m = crate::dory2::tests::tiny(crate::dory::KvMode::LastLoop, 2);
        for sg in [false, true] {
            let text = stage_text(&m, sg);
            validates("stages", &text);
            for name in ["d2_taps", "d2_scan", "d2_push", "d2_score", "d2_soft", "d2_sum", "d2_fin", "d2_evict", "d2_far", "d2_softf", "d2_finf", "d2_qtr"] {
                validates(name, &joint_source(&text, name, JOINT).unwrap());
            }
        }
    }

    /// [`FEW`] for every row count and the prompt's products parse and validate without a device.
    #[test]
    fn dory2_products_text_validates() {
        for (k, src) in FEW_ROWS.flat_map(|k| [(k, 1, Fuse::Relu2), (k, 1, Fuse::Onto(())), (k, 4, Fuse::No)]).map(|(k, m, f)| (k, few_source((k, m, true, if k == 1 { 4 } else { 1 }, 4, f)))).chain(CODES.into_iter().flat_map(|w| [32, 64, 128].map(|k| (k, zimage::mm_src(tiles(w, k)))))).chain([(32, flash_source(24, 8, 0.1))]) {
            validates(&format!("{k} rows"), &src);
        }
    }
}

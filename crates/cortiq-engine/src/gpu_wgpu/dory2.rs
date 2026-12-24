//! NVIDIA Nemotron Labs Dory 2.0 on wgpu: the board under `dory2_dev`. Every matrix stands in VRAM, a call is one
//! compute pass; `dory2.wgsl` has the stages between the matvecs.

use super::dory::{Mat, STORE, buf, mm_one, mv_steps, upload};
use super::*;
use crate::dory2::Dory2;
use crate::dory2_dev::{Board, Dev, PASS, Res, Seq, expand, split};
use crate::passes::Talks;
use std::collections::HashMap;

const SRC: &str = include_str!("dory2.wgsl");
const FEW: &str = include_str!("dory2_few.wgsl");
const FLASH: &str = include_str!("dory2_flash.wgsl");
/// Rows of x a dispatch of [`FEW`] takes.
const FEW_ROWS: std::ops::RangeInclusive<usize> = 2..=8;
const KERNELS: [&str; 20] = [
    "d2_norm", "d2_norm0", "d2_mulg", "d2_add", "d2_enter0", "d2_enter", "d2_leave", "d2_relu2", "d2_ab", "d2_taps", "d2_scan", "d2_gout", "d2_push", "d2_score", "d2_soft", "d2_sum", "d2_fin", "d2_last", "d2_half", "d2_qhalf",
];

#[derive(Clone, Copy)]
pub(crate) struct Wgpu(&'static Ctx);

pub(crate) struct Pipe {
    p: wgpu::ComputePipeline,
    l: wgpu::BindGroupLayout,
}

/// A matrix; a q8_2f one with its row scales and its column field as f32.
pub(crate) struct Weight {
    m: Mat,
    scales: Option<[wgpu::Buffer; 2]>,
}

pub(crate) struct Kernels {
    stages: HashMap<&'static str, Pipe>,
    /// `d2_few8` and `d2_few4` for [`FEW_ROWS`]; none on a card without 32-lane subgroups.
    few: Vec<[Pipe; 2]>,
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

/// The tiles of a prompt's products: 128 rows of x by 128 of W, W's codes unpacked in the kernel.
fn tiles(q8: bool) -> zimage::MmCfg {
    zimage::MmCfg { dscale: true, q4: !q8, q8, ..zimage::MmCfg::new(128, 128, 32, 2, 2, zimage::Epi::F32) }
}

/// Whether prompts run on the matrix units.
fn coop(c: &Ctx) -> bool {
    c.act_amax_part.is_some() && c.act_amax_fold.is_some() && c.q4tp_mm_coop_s.is_some() && batch_coop_on(c) && [true, false].into_iter().all(|q8| zimage::mm_pipe(c, tiles(q8)).is_some())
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
        let (m, g) = (&w.m, tiles(w.scales.is_some()));
        let (bm, bn) = (g.bm as usize, g.bn as usize);
        let rows = k.next_multiple_of(bm);
        if m.cols != cols || cols % g.bk as usize != 0 || m.rows % bn != 0 || y.size() < (rows * m.rows * 4) as u64 || panel.size() < (rows * cols * 2) as u64 {
            return None;
        }
        if i == 0 || w.scales.is_some() {
            let u = uniform_u32x4(c, [(cols / 8) as u32, k as u32, 0, 0]);
            let field = w.scales.as_ref().map_or(ones, |s| &s[1]);
            out.push(step(&ks.stages["d2_half"].p, &[(46, &u), (47, x), (48, field), (49, scale), (50, panel)], (cols / 8).div_ceil(64), rows));
        }
        let u = zimage::mm_uniform(c, &zimage::MmArgs { m: k as u32, n: m.rows as u32, k: cols as u32, ldo: m.rows as u32, ocol: 0, arow: 0, oscale: 1.0, conv: [0; 3] });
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

/// The text of [`FEW`] for `k` rows.
fn few_source(k: usize) -> String {
    unroll(FEW, |c| match c {
        'k' => ("{K}", k),
        'r' => ("{R}", 4),
        _ => ("{R}", 2),
    })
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
        let source = super::dory::reductions(sg) + &expand(SRC, m, |k, v| format!("const {k}: u32 = {v}u;\n"), |k, v| format!("const {k}: f32 = {v:e};\n"));
        let pipe = |module: &wgpu::ShaderModule, k: &str| {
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
        };
        let module = |source: String| c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dory2"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let main = module(source);
        let few = FEW_ROWS.filter(|_| sg).map(|k| module(few_source(k))).map(|m| [pipe(&m, "d2_few8"), pipe(&m, "d2_few4")]).collect();
        let widest = m.cfg.ffn.max(m.cfg.hidden);
        let half = Half {
            parts: self.buf(PARTIAL * 4),
            scale: self.buf(4),
            ones: self.buf(widest * 4),
            panel: self.buf(if coop(c) { self.chunk(m) * widest * 2 } else { 4 }),
        };
        self.write(&half.ones, bytemuck::cast_slice(&vec![1f32; widest]));
        let flash = (coop(c) && m.cfg.hd == 128 && c.device.limits().max_compute_workgroup_storage_size >= 20480)
            .then(|| (pipe(&module(flash_source(m.cfg.nh, m.cfg.nk, m.cfg.attn_scale)), "d2_flash"), self.buf(self.chunk(m) * m.cfg.nh * 128 * 2)));
        let out = Kernels { half, flash, stages: KERNELS.iter().map(|&k| (k, pipe(&main, k))).collect(), few };
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(format!("kernels rejected: {e}")),
            None => Ok(out),
        }
    }

    fn buf(self, bytes: usize) -> wgpu::Buffer {
        // a place record is a uniform, which has no other use
        let usage = if bytes == 32 { wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST } else { STORE };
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
        Some(Weight { m, scales })
    }

    fn few_rows(self) -> bool {
        sg32(self.0)
    }

    fn disp(self, ks: &Self::Kernels, name: &'static str, pairs: &[(u32, &wgpu::Buffer)]) -> Self::Disp {
        let p = &ks.stages[name];
        (p.p.clone(), bind_pairs(self.0, &p.l, pairs))
    }

    fn mul(self, ks: &Kernels, k: usize, x: &wgpu::Buffer, mats: &[(&Weight, &wgpu::Buffer)]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        let c = self.0;
        let mut out = Vec::new();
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
        for (w, y) in mats {
            let (rows, groups) = (w.m.rows, (w.m.rows / 16) as u32);
            if ks.few.is_empty() || k > PASS || rows % 16 != 0 || groups > MAX_WG {
                let s = mm_one(c, &w.m, x, y, k)?;
                out.push(((s.pipe, s.bg), s.x, s.y));
                continue;
            }
            for (from, n) in split(k, *FEW_ROWS.end()) {
                let u = uniform_u32x4(c, [rows as u32, w.m.cols as u32, from as u32, 0]);
                let [q8, q4] = &ks.few[n - FEW_ROWS.start()];
                let mut pairs = vec![(0, &w.m.buf), (1, x), (2, *y), (3, &u)];
                let p = match &w.scales {
                    Some([rs, cs]) => {
                        pairs.extend([(4, cs), (5, rs)]);
                        q8
                    }
                    None => q4,
                };
                out.push(((p.p.clone(), bind_pairs(c, &p.l, &pairs)), groups, 1));
            }
        }
        Some(out)
    }

    fn attend(self, ks: &Kernels, m: &Dory2, k: usize, [u, q, kk, vv, z]: [&wgpu::Buffer; 5]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        let (p, half) = ks.flash.as_ref()?;
        let row = (m.cfg.nh * m.cfg.hd / 8) as u32;
        Some(vec![
            (self.disp(ks, "d2_qhalf", &[(25, q), (51, half)]), row.div_ceil(32), k as u32),
            ((p.p.clone(), bind_pairs(self.0, &p.l, &[(0, u), (1, half), (2, kk), (3, vv), (4, z)])), (k as u32).div_ceil(32), m.cfg.nk as u32),
        ])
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

    /// [`FEW`] for every row count and the prompt's products parse and validate without a device.
    #[test]
    fn dory2_products_text_validates() {
        for (k, src) in FEW_ROWS.map(|k| (k, few_source(k))).chain([false, true].map(|q8| (128, zimage::mm_src(tiles(q8))))).chain([(32, flash_source(24, 8, 0.1))]) {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{k}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{k}: {}", e.emit_to_string(&src)));
        }
    }
}

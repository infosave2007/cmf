//! FLiTo's stages resident on Metal: the program of `gpu_wgpu/flito.rs`
//! and `gpu_cuda/flito.rs` on Apple's simdgroup matrices.
//!
//! Every product is `fl_mm` (f16 operands, f32 accumulation) over f16
//! planes made once at load (the file's f16 tensors as they lie, shapes off
//! the tile padded with zeros). Its epilogue adds the bias, applies the
//! activation and stores f32 or f16 for the real columns only, so no
//! product needs a padded scratch; the gate and up of a SwiGLU (the
//! transformer's w1 | w3, the perceivers' w12) are one plane whose rows
//! alternate in 8-row panels, and the epilogue writes silu(gate)·up.
//! Attention is `fl_flash_64` / `fl_flash_128` (queries and keys of
//! different lengths for the perceivers' cross-attention); the rest are the
//! row kernels of `flito_msl.metal`.
//!
//! The activations stay on the GPU between images; the conditioning tokens
//! stay there for the transformer. `CMF_FLITO_METAL=0` keeps the
//! per-operation path; `CMF_FLITO_PROF=1` prints each stage's time and the
//! GPU time of each kernel class (one command buffer per class then).

use super::Ctx;
use crate::flito::{FlitoDevice, Gaussians, GsOut, Windows};
use cortiq_core::{CmfModel, TensorDtype};
use metal::{
    Buffer, CommandBuffer, ComputeCommandEncoder, ComputeCommandEncoderRef, ComputePipelineState,
    MTLResourceOptions, MTLSize,
};
use objc::{msg_send, sel, sel_impl};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

const QI_MSL: &str = include_str!("qi21_msl.metal");
const FL_MSL: &str = include_str!("flito_msl.metal");
const FT_MSL: &str = include_str!("flito_tensor_msl.metal");

type Res<T> = Result<T, String>;

/// "No such constant" in the kernels' parameters.
const NONE: u32 = u32::MAX;

/// Two-dimensional tensors that are tables, not products.
const TABLES: [&str; 3] = ["enc.learnable_paddings", "dit.pos_mtx", "dit.cond_pos_mtx"];

/// Products whose inputs a kernel pads to the tile's 32 columns.
const PADDED_IN: [&str; 4] = ["enc.learnable_model", "gs.point_linear", "dit.z_proj", "vox.input_linear"];

/// Rows of an activation buffer for `m` rows: whole 64-row tiles and one
/// more (the product and the attention read whole tiles).
fn pr(m: usize) -> usize {
    m.next_multiple_of(64) + 64
}

/// A product's weight on the GPU: an f16 plane `[np][kp]`, the real
/// `n × k` in its corner and zeros around; `swi`: gate and up rows
/// alternate in 8-row panels (the SwiGLU epilogue's order).
struct Plane {
    buf: Buffer,
    n: usize,
    k: usize,
    np: usize,
    kp: usize,
    swi: bool,
}

struct Pipes {
    mm: ComputePipelineState,
    flash64: ComputePipelineState,
    flash128: ComputePipelineState,
    norm: ComputePipelineState,
    rn: ComputePipelineState,
    pack: ComputePipelineState,
    resid: ComputePipelineState,
    glu: ComputePipelineState,
    rows: ComputePipelineState,
    half: ComputePipelineState,
    im2col: ComputePipelineState,
    shuffle: ComputePipelineState,
    window: ComputePipelineState,
    gauss: ComputePipelineState,
    lin: ComputePipelineState,
}

fn build_pipes(c: &Ctx) -> Res<Pipes> {
    let opts = metal::CompileOptions::new();
    opts.set_language_version(metal::MTLLanguageVersion::V3_0);
    let src = format!("{QI_MSL}\n{FL_MSL}");
    let lib = c
        ._device
        .new_library_with_source(&src, &opts)
        .map_err(|e| format!("the FLiTo kernels did not compile: {e}"))?;
    let pso = |name: &str| -> Res<ComputePipelineState> {
        let f = lib.get_function(name, None).map_err(|e| format!("kernel {name}: {e}"))?;
        c._device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline {name}: {e}"))
    };
    // the products and the attention store through `qi_fc`: check that the
    // simdgroup fragments sit where it says
    let probe = pso("qi_fragprobe")?;
    let out = c._device.new_buffer(128 * 4, MTLResourceOptions::StorageModeShared);
    let cmd = c.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&probe);
    enc.set_buffer(0, Some(&out), 0);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let v = unsafe { std::slice::from_raw_parts(out.contents() as *const f32, 128) };
    if !(0..32).all(|l| v[l * 4] == v[l * 4 + 2] && v[l * 4 + 1] == v[l * 4 + 3]) {
        return Err("the simdgroup fragment layout differs from the one the kernels assume".into());
    }
    Ok(Pipes {
        mm: pso("fl_mm")?,
        flash64: pso("fl_flash_64")?,
        flash128: pso("fl_flash_128")?,
        norm: pso("fl_norm")?,
        rn: pso("fl_rn")?,
        pack: pso("fl_pack")?,
        resid: pso("fl_resid")?,
        glu: pso("fl_glu")?,
        rows: pso("fl_rows")?,
        half: pso("fl_half")?,
        im2col: pso("fl_im2col")?,
        shuffle: pso("fl_shuffle")?,
        window: pso("fl_window")?,
        gauss: pso("fl_gauss")?,
        lin: pso("fl_lin")?,
    })
}

fn sbuf(c: &Ctx, bytes: usize) -> Buffer {
    c._device.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared)
}

fn sbuf_from<T: Copy>(c: &Ctx, v: &[T]) -> Buffer {
    if v.is_empty() {
        return sbuf(c, 16);
    }
    c._device.new_buffer_with_data(
        v.as_ptr() as *const c_void,
        std::mem::size_of_val(v) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// `v` into a shared buffer at element `off` (the GPU is idle: every
/// stage waits for its command buffers before it returns).
fn write<T: Copy>(b: &Buffer, off: usize, v: &[T]) {
    assert!((off + v.len()) * std::mem::size_of::<T>() <= b.length() as usize);
    // SAFETY: in range (asserted); the buffer is shared and not in use.
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents() as *mut T).add(off), v.len()) }
}

fn read(b: &Buffer, n: usize) -> Vec<f32> {
    assert!(n * 4 <= b.length() as usize);
    // SAFETY: in range (asserted); the command buffers have completed.
    unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
}

/// A host slice's identity for the copies the GPU keeps (as on CUDA).
fn key_of(x: &[f32]) -> (usize, usize, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x.iter().step_by(509) {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
    }
    (x.as_ptr() as usize, x.len(), h)
}

/// The f16 values of a tensor `[n][k]` (the file's own when they are f16).
fn f16_rows(model: &CmfModel, name: &str) -> Res<(Vec<u16>, usize, usize)> {
    let ix = model.tensor_index(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let e = &model.tensors[ix];
    let n = e.shape[0];
    let k: usize = e.shape[1..].iter().product();
    if e.dtype == TensorDtype::F16 {
        let b = model.entry_bytes(e);
        let v: Vec<u16> = b[..n * k * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return Ok((v, n, k));
    }
    let f = crate::dit::cmf_f32(model, name)?;
    Ok((f.iter().map(|&v| cortiq_core::quant::f32_to_f16(v)).collect(), n, k))
}

fn plane_of(c: &Ctx, v: &[u16], n: usize, k: usize, swi: bool) -> Plane {
    let (np, kp) = (n.next_multiple_of(64), k.next_multiple_of(32));
    let buf = if np == n && kp == k {
        sbuf_from(c, v)
    } else {
        let mut p = vec![0u16; np * kp];
        for r in 0..n {
            p[r * kp..r * kp + k].copy_from_slice(&v[r * k..(r + 1) * k]);
        }
        sbuf_from(c, &p)
    };
    Plane { buf, n, k, np, kp, swi }
}

/// Gate rows `g` and up rows `u` (`[f][k]` each) in alternating panels of
/// `w` rows: `[gate 0..w, up 0..w, gate w..2w, …]`.
fn interleave(g: &[u16], u: &[u16], f: usize, k: usize, w: usize) -> Vec<u16> {
    let mut v = vec![0u16; 2 * f * k];
    for pn in 0..f / w {
        for r in 0..w {
            let src = (pn * w + r) * k;
            v[(pn * 2 * w + r) * k..(pn * 2 * w + r + 1) * k].copy_from_slice(&g[src..src + k]);
            v[(pn * 2 * w + w + r) * k..(pn * 2 * w + w + r + 1) * k].copy_from_slice(&u[src..src + k]);
        }
    }
    v
}

#[allow(unexpected_cfgs)] // objc 0.2's msg_send! asks for a cfg this crate does not declare
fn supports(c: &Ctx, family: i64) -> bool {
    // SAFETY: `-[MTLDevice supportsFamily:]` takes any integer; metal-rs'
    // enum ends before these families.
    let yes: objc::runtime::BOOL = unsafe { msg_send![&*c._device, supportsFamily: family] };
    yes != objc::runtime::NO
}

/// The `matmul2d` product and its result tile (tokens, features, SIMD
/// groups), where Metal 4 is and it is wanted: `CMF_FLITO_TENSOR=1` on any
/// Metal 4 device, `0` on none.
#[allow(unexpected_cfgs)]
fn tensor_mm(c: &Ctx) -> Option<(ComputePipelineState, [usize; 3])> {
    const APPLE9: i64 = 1009;
    const METAL4: i64 = 5002;
    let want = match std::env::var("CMF_FLITO_TENSOR").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => supports(c, APPLE9),
    };
    if !want || !supports(c, METAL4) {
        return None;
    }
    let tile = std::env::var("CMF_FLITO_TENSOR_TILE")
        .ok()
        .and_then(|s| {
            let v: Vec<usize> = s.split('x').filter_map(|x| x.parse().ok()).collect();
            <[usize; 3]>::try_from(v).ok()
        })
        .unwrap_or([32, 32, 1]);
    let opts = metal::CompileOptions::new();
    // SAFETY: MTLLanguageVersion4_0, past the end of metal-rs' enum; the
    // Metal 4 family means an OS that knows it.
    unsafe {
        let () = msg_send![&*opts, setLanguageVersion: 0x4_0000u64];
    }
    let src = format!("#define FT_M {}\n#define FT_N {}\n#define FT_SG {}\n{FT_MSL}", tile[0], tile[1], tile[2]);
    let made = c
        ._device
        .new_library_with_source(&src, &opts)
        .and_then(|lib| lib.get_function("ft_mm", None))
        .and_then(|f| c._device.new_compute_pipeline_state_with_function(&f));
    match made {
        Ok(p) => Some((p, tile)),
        Err(e) => {
            tracing::warn!("flito metal: matmul2d unavailable ({e}); simdgroup matrices multiply");
            None
        }
    }
}

/// Command buffers of one stage: a new one at each cut; under profiling
/// one per kernel class, timed by the GPU.
struct Rec<'a> {
    c: &'a Ctx,
    prof: bool,
    done: Vec<(&'static str, CommandBuffer)>,
    cur: Option<(CommandBuffer, ComputeCommandEncoder, &'static str)>,
}

impl<'a> Rec<'a> {
    fn new(c: &'a Ctx, prof: bool) -> Rec<'a> {
        Rec { c, prof, done: Vec::new(), cur: None }
    }

    fn enc(&mut self, label: &'static str) -> &ComputeCommandEncoderRef {
        if self.prof && self.cur.as_ref().is_some_and(|(_, _, l)| *l != label) {
            self.close();
        }
        if self.cur.is_none() {
            let cmd = self.c.queue.new_command_buffer().to_owned();
            let enc = cmd.new_compute_command_encoder().to_owned();
            self.cur = Some((cmd, enc, label));
        }
        &self.cur.as_ref().unwrap().1
    }

    fn close(&mut self) {
        if let Some((cmd, enc, l)) = self.cur.take() {
            enc.end_encoding();
            cmd.commit();
            self.done.push((l, cmd));
        }
    }

    /// End the current command buffer (the GPU starts on it).
    fn cut(&mut self) {
        self.close();
    }

    fn finish(&mut self, what: &str) -> Res<()> {
        self.close();
        let mut ok = true;
        for (_, cmd) in &self.done {
            cmd.wait_until_completed();
            ok &= cmd.status() == metal::MTLCommandBufferStatus::Completed;
        }
        if self.prof {
            let mut by: Vec<(&'static str, f64)> = Vec::new();
            for (l, cmd) in &self.done {
                let ms = super::cmd_gpu_ms(cmd);
                match by.iter_mut().find(|(k, _)| k == l) {
                    Some(e) => e.1 += ms,
                    None => by.push((l, ms)),
                }
            }
            let tot: f64 = by.iter().map(|e| e.1).sum();
            let s: Vec<String> = by.iter().map(|(l, ms)| format!("{l} {ms:.1}")).collect();
            eprintln!("flito metal {what} gpu ms: total {tot:.1} · {}", s.join(" · "));
        }
        self.done.clear();
        if ok {
            Ok(())
        } else {
            Err(format!("a command buffer of the {what} failed"))
        }
    }
}

/// One dispatch: buffers at 0.., the parameters right after them.
fn go(r: &mut Rec, label: &'static str, pipe: &ComputePipelineState, bufs: &[&Buffer], params: &[u32], groups: (usize, usize), threads: usize) {
    let e = r.enc(label);
    e.set_compute_pipeline_state(pipe);
    for (i, b) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), 0);
    }
    e.set_bytes(bufs.len() as u64, std::mem::size_of_val(params) as u64, params.as_ptr() as *const c_void);
    e.dispatch_thread_groups(MTLSize::new(groups.0 as u64, groups.1 as u64, 1), MTLSize::new(threads as u64, 1, 1));
}

/// An elementwise dispatch over `total` items, 256 a group.
fn go1(r: &mut Rec, label: &'static str, pipe: &ComputePipelineState, bufs: &[&Buffer], params: &[u32], total: usize) {
    go(r, label, pipe, bufs, params, (total.div_ceil(256).max(1), 1), 256);
}

pub(crate) struct FlitoMetal {
    planes: HashMap<String, Plane>,
    cwb: Buffer,
    at: HashMap<String, u32>,
    pads: u32,
    pos: u32,
    p: Pipes,
    bufs: HashMap<&'static str, (Buffer, usize)>,
    d16: Buffer,
    d32: Buffer,
    cond_key: Option<(usize, usize, u64)>,
    prof: bool,
    /// the products through `matmul2d`, with its result tile
    tensor: Option<(ComputePipelineState, [usize; 3])>,
}

// SAFETY: Metal objects are thread-safe reference-counted handles; the
// program is used under the `Flito` mutex, one stage at a time.
unsafe impl Send for FlitoMetal {}

/// FLiTo's program on this GPU, or `None` (`CMF_FLITO_METAL=0`, or the
/// kernels were refused): the per-operation path runs.
pub(crate) fn flito_prepare(model: &Arc<CmfModel>) -> Option<Box<dyn FlitoDevice>> {
    if std::env::var("CMF_FLITO_METAL").as_deref() == Ok("0") {
        return None;
    }
    let c = super::ctx()?;
    let t = std::time::Instant::now();
    match FlitoMetal::new(c, model) {
        Ok(f) => {
            if f.prof {
                let how = match &f.tensor {
                    Some((_, [m, n, sg])) => format!("matmul2d {m}x{n}x{sg}"),
                    None => "simdgroup matrices".into(),
                };
                eprintln!("flito metal: program ready in {:.2} s (products: {how})", t.elapsed().as_secs_f64());
            }
            Some(Box::new(f))
        }
        Err(e) => {
            tracing::warn!("flito metal: {e}; the per-operation path runs");
            None
        }
    }
}

impl FlitoMetal {
    fn new(c: &Ctx, model: &Arc<CmfModel>) -> Res<FlitoMetal> {
        let p = build_pipes(c)?;
        let tensor = tensor_mm(c);
        // a SwiGLU plane's panels: the simdgroup product's fragment pairs,
        // or the tensor product's result tile
        let panel = tensor.as_ref().map_or(8, |t| t.1[1]);
        let pre = ["dino.", "enc.", "dit.", "vox.", "ss.", "gs."];
        let mut cw: Vec<f32> = Vec::new();
        let put = |cw: &mut Vec<f32>, v: &[f32]| -> u32 {
            while cw.len() % 4 != 0 {
                cw.push(0.0);
            }
            let o = cw.len() as u32;
            cw.extend_from_slice(v);
            o
        };
        let mut at = HashMap::new();
        let mut planes = HashMap::new();
        let cmf = |n: &str| crate::dit::cmf_f32(model, n);
        let w13 = |n: &str| n.starts_with("dit.shared_blocks.") && (n.ends_with(".mlp.w1.weight") || n.ends_with(".mlp.w3.weight"));
        for e in model.tensors.iter() {
            let name = e.name.as_str();
            if !pre.iter().any(|p| name.starts_with(p)) {
                continue;
            }
            let dims = e.shape.iter().filter(|&&d| d > 1).count();
            let stem = name.trim_end_matches(".weight").to_string();
            if e.shape.len() == 5 {
                // a 3x3x3 convolution: [co][ci][27] → [co][27][ci] (`fl_im2col`'s order)
                let w = cmf(name)?;
                let (co, k) = (e.shape[0], e.shape[1..].iter().product::<usize>());
                let ci = k / 27;
                if ci % 8 != 0 {
                    return Err(format!("{stem}: {ci} input channels, not a multiple of 8"));
                }
                let mut wt = vec![0u16; w.len()];
                for o in 0..co {
                    for cc in 0..ci {
                        for t in 0..27 {
                            wt[o * k + t * ci + cc] = cortiq_core::quant::f32_to_f16(w[o * k + cc * 27 + t]);
                        }
                    }
                }
                planes.insert(stem.clone(), plane_of(c, &wt, co, k, false));
            } else if dims <= 1 {
                at.insert(name.to_string(), put(&mut cw, &cmf(name)?));
            } else if name == "enc.learnable_model.weight" || (e.shape.len() == 2 && !w13(name) && !TABLES.contains(&name)) {
                // a product's inputs come from kernels that pad them to the
                // tile; past these, a width off the tile is a host product
                let k: usize = e.shape[1..].iter().product();
                if k % 32 == 0 || PADDED_IN.contains(&stem.as_str()) {
                    let (v, n, k) = f16_rows(model, name)?;
                    // a perceiver's or a head's gate | up without a bias:
                    // one SwiGLU product
                    let swi = stem.ends_with(".w12") && model.tensor(&format!("{stem}.bias")).is_none() && n % 64 == 0 && (n / 2) % panel == 0;
                    let pl = if swi {
                        let f = n / 2;
                        plane_of(c, &interleave(&v[..f * k], &v[f * k..], f, k, panel), n, k, true)
                    } else {
                        plane_of(c, &v, n, k, false)
                    };
                    planes.insert(stem.clone(), pl);
                }
            }
        }
        // the transformer's w1 | w3 as one SwiGLU plane
        let mut i = 0;
        while model.tensor(&format!("dit.shared_blocks.{i}.mlp.w1.weight")).is_some() {
            let p = format!("dit.shared_blocks.{i}.mlp");
            let (g, n, k) = f16_rows(model, &format!("{p}.w1.weight"))?;
            let (u, nu, ku) = f16_rows(model, &format!("{p}.w3.weight"))?;
            if nu != n || ku != k || n % 32 != 0 || k % 32 != 0 || n % panel != 0 {
                return Err(format!("{p}: gate and up of other shapes"));
            }
            planes.insert(format!("{p}.w13"), plane_of(c, &interleave(&g, &u, n, k, panel), 2 * n, k, true));
            i += 1;
        }
        let pads = put(&mut cw, &cmf("enc.learnable_paddings")?);
        let pos = cmf("dit.pos_mtx")?;
        let pos = if pos.iter().all(|&v| v == 0.0) { NONE } else { put(&mut cw, &pos) };
        let cwb = sbuf_from(c, &cw);
        Ok(FlitoMetal {
            planes,
            cwb,
            at,
            pads,
            pos,
            p,
            bufs: HashMap::new(),
            d16: sbuf(c, 16),
            d32: sbuf(c, 16),
            cond_key: None,
            prof: std::env::var("CMF_FLITO_PROF").as_deref() == Ok("1"),
            tensor,
        })
    }

    /// A constant's offset in the table, or `NONE`.
    fn vo(&self, name: &str) -> u32 {
        self.at.get(name).copied().unwrap_or(NONE)
    }

    fn v(&self, name: &str) -> Res<u32> {
        self.at.get(name).copied().ok_or_else(|| format!("missing tensor {name}"))
    }

    fn plane(&self, stem: &str) -> Res<&Plane> {
        self.planes.get(stem).ok_or_else(|| format!("missing tensor {stem}.weight"))
    }

    /// The scratch buffer `name` with room for `bytes`.
    fn need(&mut self, c: &Ctx, name: &'static str, bytes: usize) {
        if self.bufs.get(name).is_some_and(|(_, b)| *b >= bytes) {
            return;
        }
        self.bufs.insert(name, (sbuf(c, bytes), bytes.max(16)));
    }

    fn b(&self, name: &'static str) -> &Buffer {
        &self.bufs[name].0
    }

    // ── the dispatches ──

    /// Rows normed (mode 0 LayerNorm, 1 RMS norm, 2 none) times w plus b,
    /// the activation, into o16 and/or o32 at (`ooff`, rows `old` apart).
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, r: &mut Rec, x: &Buffer, (xoff, xld): (usize, usize), rows: usize, w: usize, wo: u32, bo: u32, eps: f32, mode: u32, act: u32, o16: Option<&Buffer>, o32: Option<(&Buffer, usize, usize)>) {
        let flags = o16.is_some() as u32 | (o32.is_some() as u32) << 1;
        let (ob, ooff, old) = match o32 {
            Some((b, off, ld)) => (b, off, ld),
            None => (&self.d32, 0, w),
        };
        let pr = [w as u32, rows as u32, wo, bo, eps.to_bits(), mode, act, flags, xoff as u32, xld as u32, ooff as u32, old as u32];
        go(r, "norm", &self.p.norm, &[x, o16.unwrap_or(&self.d16), ob, &self.cwb], &pr, (rows, 1), 256);
    }

    /// A row-wise norm into f16 rows of w (the next product's operand).
    #[allow(clippy::too_many_arguments)]
    fn norm16(&self, r: &mut Rec, x: &Buffer, rows: usize, w: usize, wo: u32, bo: u32, eps: f32, mode: u32, act: u32, o: &Buffer) {
        self.norm(r, x, (0, w), rows, w, wo, bo, eps, mode, act, Some(o), None);
    }

    /// x += g · (y + rb), then the next norm into o16.
    #[allow(clippy::too_many_arguments)]
    fn rn(&self, r: &mut Rec, x: &Buffer, y: &Buffer, rows: usize, w: usize, g: u32, rb: u32, wo: u32, bo: u32, eps: f32, mode: u32, o: &Buffer) {
        let pr = [w as u32, rows as u32, g, rb, wo, bo, eps.to_bits(), mode];
        go(r, "norm", &self.p.rn, &[x, y, o, &self.cwb], &pr, (rows, 1), 256);
    }

    #[allow(clippy::too_many_arguments)]
    fn resid(&self, r: &mut Rec, x: &Buffer, xoff: usize, y: &Buffer, yoff: usize, rows: usize, w: usize, g: u32, b: u32) {
        let total = rows * w;
        go1(r, "elem", &self.p.resid, &[x, y, &self.cwb], &[w as u32, total as u32, g, b, xoff as u32, yoff as u32, 0, 0], total);
    }

    fn glu(&self, r: &mut Rec, y: &Buffer, rows: usize, f: usize, b: u32, o: &Buffer) {
        let total = rows * f;
        go1(r, "elem", &self.p.glu, &[y, o, &self.cwb], &[f as u32, total as u32, b, 0], total);
    }

    /// `d` values of each of `rows` rows of y (from column `ycol`, rows
    /// `stride` apart) plus their bias, RMS-normed by w when given, into the
    /// panel at column `col` (rows `ld` wide).
    #[allow(clippy::too_many_arguments)]
    fn pack(&self, r: &mut Rec, y: &Buffer, (ycol, stride): (usize, usize), rows: usize, d: usize, bo: u32, wo: u32, pan: &Buffer, (col, ld): (usize, usize)) {
        let pr = [rows as u32, stride as u32, ycol as u32, d as u32, bo, wo, crate::flito::QK_RMS_EPS.to_bits(), ld as u32, col as u32, 0, 0, 0];
        go(r, "pack", &self.p.pack, &[y, pan, &self.cwb], &pr, (rows, 1), 256);
    }

    #[allow(clippy::too_many_arguments)]
    fn rows(&self, r: &mut Rec, x: &Buffer, (xoff, ldx): (usize, usize), y: &Buffer, (yoff, ldy): (usize, usize), rows: usize, w: usize) {
        let total = rows * w;
        go1(r, "elem", &self.p.rows, &[x, y], &[w as u32, total as u32, xoff as u32, ldx as u32, yoff as u32, ldy as u32, 0, 0], total);
    }

    fn half(&self, r: &mut Rec, x: &Buffer, rows: usize, k: usize, kp: usize, o: &Buffer) {
        let total = rows * kp;
        go1(r, "elem", &self.p.half, &[x, o], &[k as u32, kp as u32, total as u32, 0], total);
    }

    /// A narrow projection in f32 (`x` f32 `[m][k]`) into `y` rows `yld`
    /// apart, with the bias.
    fn narrow(&self, r: &mut Rec, stem: &str, x: &Buffer, m: usize, y: &Buffer, yld: usize) -> Res<()> {
        let w = self.plane(stem)?;
        let total = m * w.n;
        let pr = [w.k as u32, w.kp as u32, w.n as u32, total as u32, self.vo(&format!("{stem}.bias")), yld as u32, 0, 0];
        go1(r, "elem", &self.p.lin, &[x, &w.buf, &self.cwb, y], &pr, total);
        Ok(())
    }

    /// `out` (at `yoff`, rows `ldy` apart) = act(x · Wᵀ + bias) as f32
    /// (`half` false) or f16; x f16 rows `ldx` apart from `xoff` with the
    /// plane's kp columns. A SwiGLU plane writes silu(gate)·up, f16.
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, r: &mut Rec, pl: &Plane, x: &Buffer, (xoff, ldx): (usize, usize), m: usize, out: &Buffer, (yoff, ldy): (usize, usize), bo: u32, act: u32, half: bool) {
        let epi = if pl.swi { 2 } else { half as u32 };
        if let Some((pipe, [tm, tn, sg])) = &self.tensor {
            let nout = if pl.swi { pl.n / 2 } else { pl.n };
            let pr = [m as u32, nout as u32, pl.kp as u32, ldx as u32, xoff as u32, ldy as u32, yoff as u32, bo, act, epi, pl.np as u32, 0];
            let gx = if pl.swi { pl.n / (2 * tn) } else { pl.np.div_ceil(*tn) };
            go(r, "mm", pipe, &[&pl.buf, x, out, &self.cwb], &pr, (gx, m.div_ceil(*tm)), 32 * sg);
            return;
        }
        let pr = [m as u32, pl.n as u32, pl.kp as u32, ldx as u32, xoff as u32, ldy as u32, yoff as u32, bo, act, epi, 0, 0];
        go(r, "mm", &self.p.mm, &[&pl.buf, x, out, &self.cwb], &pr, (m.div_ceil(64), pl.np / 64), 128);
    }

    /// A linear layer on compact rows: `out[m][n]` (f32, or f16 when
    /// `half`; a SwiGLU plane gives `[m][n/2]` f16) from `x[m][kp]`;
    /// returns the output width.
    #[allow(clippy::too_many_arguments)]
    fn lin(&self, r: &mut Rec, stem: &str, x: &Buffer, m: usize, out: &Buffer, bias: bool, act: u32, half: bool) -> Res<usize> {
        let pl = self.plane(stem)?;
        let bo = if bias { self.vo(&format!("{stem}.bias")) } else { NONE };
        let w = if pl.swi { pl.n / 2 } else { pl.n };
        self.mm(r, pl, x, (0, pl.kp), m, out, (0, w), bo, act, half);
        Ok(w)
    }

    /// Flash attention: queries from panel `qp` (rows `ldq`, q at column
    /// 0), keys and values from `kp` (rows `ldk`, at `dd` and `2·dd`, or
    /// `kcol`/`vcol`), into `att` `[nq][dd]` f16.
    #[allow(clippy::too_many_arguments)]
    fn flash(&self, r: &mut Rec, qp: &Buffer, ldq: usize, kp: &Buffer, ldk: usize, (kcol, vcol): (usize, usize), nq: usize, nk: usize, heads: usize, hd: usize, att: &Buffer) -> Res<()> {
        let pipe = match hd {
            64 => &self.p.flash64,
            128 => &self.p.flash128,
            _ => return Err(format!("no flash attention for head width {hd}")),
        };
        if nq < 8 || nk == 0 {
            return Err(format!("attention of {nq} queries over {nk} keys"));
        }
        let scl = std::f32::consts::LOG2_E / (hd as f32).sqrt();
        let pr = [nq as u32, nk as u32, ldq as u32, ldk as u32, kcol as u32, vcol as u32, (heads * hd) as u32, scl.to_bits()];
        // 8 simdgroups of 16 queries a group
        go(r, "flash", pipe, &[qp, kp, att], &pr, (nq.div_ceil(128), heads), 256);
        Ok(())
    }

    fn lap(&self, t: &mut std::time::Instant, what: &str) {
        if self.prof {
            eprintln!("flito metal {what}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            *t = std::time::Instant::now();
        }
    }

    // ── the stages ──

    fn run_cond(&mut self, c: &Ctx, x0: &[f32], n: usize, layers: usize, take: &[usize], cols: &[f32]) -> Res<Vec<f32>> {
        let (d, heads, hd) = (1024usize, 16usize, 64usize);
        if x0.len() != n * d {
            return Err("DINO tokens of the wrong size".into());
        }
        let nt = take.len();
        let dd = nt * d;
        let (dl, kc, kcp) = {
            let e = self.plane("enc.learnable_model")?;
            (e.n, e.k, e.kp)
        };
        let dc = dd + dl;
        let np = cols.len() / kc;
        if np > n {
            return Err("more RGBA patches than tokens".into());
        }
        let nx = n - np;
        let p = pr(n);
        let mut t = std::time::Instant::now();
        self.need(c, "fd x", p * d * 4);
        self.need(c, "fd xn", p * d * 2);
        self.need(c, "fd xh", p * 4 * d * 2);
        self.need(c, "fd y", p * d * 4);
        self.need(c, "fd pan", p * 3 * d * 2);
        self.need(c, "fd att", p * d * 2);
        self.need(c, "fd cat", p * dd * 4);
        self.need(c, "fw cond", p * dc * 4);
        self.need(c, "fd up", np * kc * 4);
        self.need(c, "fd u16", pr(np) * kcp * 2);
        write(self.b("fd x"), 0, x0);
        write(self.b("fd up"), 0, cols);
        let (x, xn, xh, y, pan, att, cat, cond) =
            (self.b("fd x"), self.b("fd xn"), self.b("fd xh"), self.b("fd y"), self.b("fd pan"), self.b("fd att"), self.b("fd cat"), self.b("fw cond"));
        let mut r = Rec::new(c, self.prof);
        let mut slot = 0usize;
        for i in 0..layers {
            let b = format!("dino.blocks.{i}");
            self.norm16(&mut r, x, n, d, self.v(&format!("{b}.norm1.weight"))?, self.v(&format!("{b}.norm1.bias"))?, 1e-6, 0, 0, xn);
            // q, k, v with their bias straight into the f16 panel
            self.lin(&mut r, &format!("{b}.attn.qkv"), xn, n, pan, true, 0, true)?;
            self.flash(&mut r, pan, 3 * d, pan, 3 * d, (d, 2 * d), n, n, heads, hd, att)?;
            self.lin(&mut r, &format!("{b}.attn.proj"), att, n, y, true, 0, false)?;
            self.resid(&mut r, x, 0, y, 0, n, d, self.v(&format!("{b}.ls1.gamma"))?, NONE);
            self.norm16(&mut r, x, n, d, self.v(&format!("{b}.norm2.weight"))?, self.v(&format!("{b}.norm2.bias"))?, 1e-6, 0, 0, xn);
            self.lin(&mut r, &format!("{b}.mlp.fc1"), xn, n, xh, true, 1, true)?;
            self.lin(&mut r, &format!("{b}.mlp.fc2"), xh, n, y, true, 0, false)?;
            self.resid(&mut r, x, 0, y, 0, n, d, self.v(&format!("{b}.ls2.gamma"))?, NONE);
            if take.contains(&i) {
                self.rows(&mut r, x, (0, d), cat, (slot * d, dd), n, d);
                slot += 1;
            }
        }
        if slot != nt {
            return Err("a taken DINO block is past the last".into());
        }
        // the taken blocks normed together (no affine) into columns 0..dd
        self.norm(&mut r, cat, (0, dd), n, dd, NONE, NONE, 1e-5, 0, 0, None, Some((cond, 0, dc)));
        // the paddings, then the learned RGBA patches, into columns dd..dc
        self.rows(&mut r, &self.cwb, (self.pads as usize, dl), cond, (dd, dc), nx, dl);
        let (up, u16b) = (self.b("fd up"), self.b("fd u16"));
        self.half(&mut r, up, np, kc, kcp, u16b);
        let pl = self.plane("enc.learnable_model")?;
        self.mm(&mut r, pl, u16b, (0, kcp), np, cond, (nx * dc + dd, dc), self.vo("enc.learnable_model.bias"), 0, false);
        r.finish("encoder")?;
        self.lap(&mut t, "cond");
        let out = read(self.b("fw cond"), n * dc);
        self.cond_key = Some(key_of(&out));
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dit(&mut self, c: &Ctx, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize, cond_here: bool) -> Res<Vec<f32>> {
        let (d, heads, hd, ff) = (1536usize, 24usize, 64usize, 3072usize);
        let dz = self.plane("dit.z_proj")?.k;
        let nl = x0.len() / dz;
        let nt = time.len() / d;
        let n = nl + nc + nt;
        let dc = cond.len() / nc;
        let p = pr(n);
        let fin_n = self.plane("dit.modality_final_layers.0.linear")?.n;
        let mut t = std::time::Instant::now();
        self.need(c, "ft x", p * d * 4);
        self.need(c, "ft xn", p * d * 2);
        self.need(c, "ft xh", p * ff * 2);
        self.need(c, "ft y", p * 3 * d * 4);
        self.need(c, "ft pan", p * 3 * d * 2);
        self.need(c, "ft att", p * d * 2);
        let cond_bytes = pr(nc) * dc * 4;
        let cond_here = cond_here && self.bufs.get("fw cond").is_some_and(|(_, b)| *b >= cond_bytes);
        self.need(c, "fw cond", cond_bytes);
        self.need(c, "ft c16", pr(nc) * dc * 2);
        self.need(c, "ft up", nl * dz * 4);
        self.need(c, "ft out", nl * fin_n * 4);
        write(self.b("ft up"), 0, x0);
        if !cond_here {
            write(self.b("fw cond"), 0, cond);
        }
        write(self.b("ft x"), (nl + nc) * d, time);
        let (x, xn, xh, y, pan, att) = (self.b("ft x"), self.b("ft xn"), self.b("ft xh"), self.b("ft y"), self.b("ft pan"), self.b("ft att"));
        let (condb, c16, up, out) = (self.b("fw cond"), self.b("ft c16"), self.b("ft up"), self.b("ft out"));
        let mut r = Rec::new(c, self.prof);
        // the latents: z_proj of the noise in f32, its bias, the positions
        self.narrow(&mut r, "dit.z_proj", up, nl, x, d)?;
        if self.pos != NONE {
            self.resid(&mut r, x, 0, &self.cwb, self.pos as usize, nl, d, NONE, NONE);
        }
        // the image tokens through y_proj, into rows nl..nl + nc
        self.half(&mut r, condb, nc, dc, dc, c16);
        self.lin(&mut r, "dit.cond_embedder.y_proj.fc1", c16, nc, xn, true, 2, true)?;
        let pl = self.plane("dit.cond_embedder.y_proj.fc2")?;
        self.mm(&mut r, pl, xn, (0, pl.kp), nc, x, (nl * d, d), self.vo("dit.cond_embedder.y_proj.fc2.bias"), 0, false);
        let eps = crate::flito::DIT_RMS_EPS;
        self.norm16(&mut r, x, n, d, self.v("dit.shared_blocks.0.norm1.scale")?, NONE, eps, 1, 0, xn);
        for i in 0..blocks {
            let b = format!("dit.shared_blocks.{i}");
            self.lin(&mut r, &format!("{b}.attn.linear_qkv"), xn, n, y, false, 0, false)?;
            let bq = self.v(&format!("{b}.attn.linear_qkv.bias"))?;
            self.pack(&mut r, y, (0, 3 * d), n, d, bq, self.v(&format!("{b}.attn.rmsnorm_q.scale"))?, pan, (0, 3 * d));
            self.pack(&mut r, y, (d, 3 * d), n, d, bq + d as u32, self.v(&format!("{b}.attn.rmsnorm_k.scale"))?, pan, (d, 3 * d));
            self.pack(&mut r, y, (2 * d, 3 * d), n, d, bq + 2 * d as u32, NONE, pan, (2 * d, 3 * d));
            self.flash(&mut r, pan, 3 * d, pan, 3 * d, (d, 2 * d), n, n, heads, hd, att)?;
            self.lin(&mut r, &format!("{b}.attn.linear_out"), att, n, y, true, 0, false)?;
            self.rn(&mut r, x, y, n, d, self.v(&format!("{b}.attn_scale"))?, NONE, self.v(&format!("{b}.norm2.scale"))?, NONE, eps, 1, xn);
            self.lin(&mut r, &format!("{b}.mlp.w13"), xn, n, xh, false, 0, true)?;
            self.lin(&mut r, &format!("{b}.mlp.w2"), xh, n, y, true, 0, false)?;
            let g = self.v(&format!("{b}.mlp_scale"))?;
            if i + 1 < blocks {
                let next = self.v(&format!("dit.shared_blocks.{}.norm1.scale", i + 1))?;
                self.rn(&mut r, x, y, n, d, g, NONE, next, NONE, eps, 1, xn);
            } else {
                self.resid(&mut r, x, 0, y, 0, n, d, g, NONE);
            }
            // a command buffer a block: the GPU starts while the rest is encoded
            r.cut();
        }
        self.norm16(&mut r, x, nl, d, self.v("dit.modality_final_layers.0.norm.scale")?, NONE, eps, 1, 0, xn);
        self.lin(&mut r, "dit.modality_final_layers.0.linear", xn, nl, out, true, 0, false)?;
        r.finish("transformer")?;
        self.lap(&mut t, "dit");
        Ok(read(self.b("ft out"), nl * fin_n))
    }

    /// A perceiver block: cross-attention of the queries `q` `[nq][dq]` to
    /// the tokens `kv` `[nk][dk]`, its MLP, then the self-attention layers
    /// (inside the windows of `wins` where given) with theirs. Scratch
    /// "fp …" sized by `need_perceiver`.
    #[allow(clippy::too_many_arguments)]
    fn perceiver(&self, r: &mut Rec, p: &str, q: &Buffer, nq: usize, dq: usize, kv: &Buffer, nk: usize, dk: usize, heads: usize, wins: &[(u32, u32, u32)]) -> Res<()> {
        let (xn, y, y2, kn, kvp, pq, pk, att) =
            (self.b("fp xn"), self.b("fp y"), self.b("fp y2"), self.b("fp kn"), self.b("fp kvp"), self.b("fp pq"), self.b("fp pk"), self.b("fp att"));
        let has = |s: &str| self.planes.contains_key(s);
        let (src, dk) = if has(&format!("{p}.kv_linear")) {
            self.norm16(r, kv, nk, dk, NONE, NONE, 0.0, 2, 0, kn);
            let w = self.lin(r, &format!("{p}.kv_linear"), kn, nk, kvp, true, 0, false)?;
            (kvp, w)
        } else {
            (kv, dk)
        };
        // cross-attention
        let a = format!("{p}.ca_layer");
        self.norm16(r, src, nk, dk, self.v(&format!("{a}.layernorm_kv.weight"))?, self.vo(&format!("{a}.layernorm_kv.bias")), 1e-5, 0, 0, kn);
        let dkv = self.lin(r, &format!("{a}.linear_kv"), kn, nk, y2, false, 0, false)? / 2;
        self.norm16(r, q, nq, dq, self.v(&format!("{a}.layernorm_q.weight"))?, self.vo(&format!("{a}.layernorm_q.bias")), 1e-5, 0, 0, xn);
        self.lin(r, &format!("{a}.linear_q"), xn, nq, y, false, 0, false)?;
        let hd = dkv / heads;
        let ld = 3 * dkv;
        let bkv = self.vo(&format!("{a}.linear_kv.bias"));
        let bkv_v = if bkv == NONE { NONE } else { bkv + dkv as u32 };
        self.pack(r, y, (0, dkv), nq, dkv, self.vo(&format!("{a}.linear_q.bias")), self.v(&format!("{a}.rmsnorm_q.scale"))?, pq, (0, ld));
        self.pack(r, y2, (0, 2 * dkv), nk, dkv, bkv, self.v(&format!("{a}.rmsnorm_k.scale"))?, pk, (dkv, ld));
        self.pack(r, y2, (dkv, 2 * dkv), nk, dkv, bkv_v, NONE, pk, (2 * dkv, ld));
        self.flash(r, pq, ld, pk, ld, (dkv, 2 * dkv), nq, nk, heads, hd, att)?;
        self.lin(r, &format!("{a}.linear_out"), att, nq, y, true, 0, false)?;
        self.resid(r, q, 0, y, 0, nq, dq, NONE, NONE);
        self.mlp(r, &format!("{p}.ca_mlp"), &format!("{p}.ca_ln"), q, nq, dq)?;
        // self-attention layers
        let mut i = 0;
        while has(&format!("{p}.sa_layers.{i}.linear_qkv")) {
            let s = format!("{p}.sa_layers.{i}");
            self.norm16(r, q, nq, dq, self.v(&format!("{p}.ln1_layers.{i}.weight"))?, self.vo(&format!("{p}.ln1_layers.{i}.bias")), 1e-6, 0, 0, xn);
            let d3 = self.lin(r, &format!("{s}.linear_qkv"), xn, nq, y, false, 0, false)?;
            let d = d3 / 3;
            let hd = d / heads;
            let b = self.vo(&format!("{s}.linear_qkv.bias"));
            let bo = |o: usize| if b == NONE { NONE } else { b + o as u32 };
            self.pack(r, y, (0, d3), nq, d, bo(0), self.v(&format!("{s}.rmsnorm_q.scale"))?, pq, (0, d3));
            self.pack(r, y, (d, d3), nq, d, bo(d), self.v(&format!("{s}.rmsnorm_k.scale"))?, pq, (d, d3));
            self.pack(r, y, (2 * d, d3), nq, d, bo(2 * d), NONE, pq, (2 * d, d3));
            match wins.get(i) {
                Some(&(oo, wo, so)) => {
                    if hd != 64 {
                        return Err("windowed attention takes head width 64".into());
                    }
                    let scale = 1.0 / (hd as f32).sqrt();
                    let pr = [nq as u32, d as u32, d3 as u32, oo, wo, so, scale.to_bits(), 0];
                    go(r, "window", &self.p.window, &[pq, att, self.b("fg tab")], &pr, (nq.div_ceil(64), heads), 64);
                }
                None => self.flash(r, pq, d3, pq, d3, (d, 2 * d), nq, nq, heads, hd, att)?,
            }
            self.lin(r, &format!("{s}.linear_out"), att, nq, y, true, 0, false)?;
            self.resid(r, q, 0, y, 0, nq, dq, NONE, NONE);
            self.mlp(r, &format!("{p}.mlp_layers.{i}"), &format!("{p}.ln2_layers.{i}"), q, nq, dq)?;
            i += 1;
        }
        Ok(())
    }

    /// `x += mlp(LN(x))`: timm's (fc1, tanh GELU, fc2) or the SwiGLU.
    fn mlp(&self, r: &mut Rec, p: &str, ln: &str, x: &Buffer, n: usize, d: usize) -> Res<()> {
        let (xn, xh, y) = (self.b("fp xn"), self.b("fp xh"), self.b("fp y"));
        self.norm16(r, x, n, d, self.v(&format!("{ln}.weight"))?, self.vo(&format!("{ln}.bias")), 1e-6, 0, 0, xn);
        if self.planes.contains_key(&format!("{p}.w12")) {
            self.swiglu(r, &format!("{p}.w12"), xn, n, xh)?;
            self.lin(r, &format!("{p}.w3"), xh, n, y, true, 0, false)?;
        } else {
            self.lin(r, &format!("{p}.fc1"), xn, n, xh, true, 2, true)?;
            self.lin(r, &format!("{p}.fc2"), xh, n, y, true, 0, false)?;
        }
        self.resid(r, x, 0, y, 0, n, d, NONE, NONE);
        Ok(())
    }

    /// silu(gate)·up of a w12 product into f16 rows of `xh`: in the
    /// epilogue, or through f32 and `fl_glu` when the plane has a bias.
    fn swiglu(&self, r: &mut Rec, stem: &str, xn: &Buffer, n: usize, xh: &Buffer) -> Res<usize> {
        if self.plane(stem)?.swi {
            return self.lin(r, stem, xn, n, xh, false, 0, true);
        }
        let y2 = self.b("fp y2");
        let w = self.lin(r, stem, xn, n, y2, false, 0, false)?;
        self.glu(r, y2, n, w / 2, self.vo(&format!("{stem}.bias")), xh);
        Ok(w / 2)
    }

    /// An output head: LN, SwiGLU, LN, linear with bias, into `out` f32.
    fn head(&self, r: &mut Rec, p: &str, x: &Buffer, n: usize, d: usize, out: &Buffer) -> Res<usize> {
        let (xn, xh, y2) = (self.b("fp xn"), self.b("fp xh"), self.b("fp y2"));
        self.norm16(r, x, n, d, self.v(&format!("{p}.0.weight"))?, self.vo(&format!("{p}.0.bias")), 1e-6, 0, 0, xn);
        self.swiglu(r, &format!("{p}.1.w12"), xn, n, xh)?;
        let w = self.lin(r, &format!("{p}.1.w3"), xh, n, y2, true, 0, false)?;
        self.norm16(r, y2, n, w, self.v(&format!("{p}.2.norm_final.weight"))?, self.vo(&format!("{p}.2.norm_final.bias")), 1e-6, 0, 0, xn);
        self.lin(r, &format!("{p}.2.linear"), xn, n, out, true, 0, false)
    }

    /// The perceivers' scratch for `nq` queries and `nk` tokens.
    fn need_perceiver(&mut self, c: &Ctx, nq: usize, nk: usize) {
        let (pq, pk) = (pr(nq), pr(nk));
        let pm = pq.max(pk);
        self.need(c, "fp xn", pm * 4096 * 2);
        self.need(c, "fp xh", pq * 4096 * 2);
        self.need(c, "fp y", pm * 4096 * 4);
        self.need(c, "fp y2", pm * 4096 * 4);
        self.need(c, "fp kn", pk * 1024 * 2);
        self.need(c, "fp kvp", pk * 1024 * 4);
        self.need(c, "fp pq", pm * 3 * 1024 * 2);
        self.need(c, "fp pk", pk * 3 * 1024 * 2);
        self.need(c, "fp att", pq * 1024 * 2);
    }

    fn run_vox(&mut self, c: &Ctx, q0: &[f32], lat: &[f32], nk: usize) -> Res<Vec<f32>> {
        let dq = 512usize;
        let nq = q0.len() / dq;
        let dl = lat.len() / nk;
        let mut t = std::time::Instant::now();
        {
            let w = self.plane("vox.input_linear")?;
            if w.n != dq || w.k != dl {
                return Err("the voxel decoder's input projection is not 32 → 512".into());
            }
        }
        self.need(c, "fv q", pr(nq) * dq * 4);
        self.need(c, "fv kv", pr(nk) * dq * 4);
        self.need(c, "fv up", nk * dl * 4);
        self.need_perceiver(c, nq, nk);
        write(self.b("fv q"), 0, q0);
        write(self.b("fv up"), 0, lat);
        let (q, kv, up) = (self.b("fv q"), self.b("fv kv"), self.b("fv up"));
        let mut r = Rec::new(c, self.prof);
        self.narrow(&mut r, "vox.input_linear", up, nk, kv, dq)?;
        let mut i = 0;
        while self.at.contains_key(&format!("vox.net.encoder.blocks.{i}.ca_ln.weight")) {
            self.perceiver(&mut r, &format!("vox.net.encoder.blocks.{i}"), q, nq, dq, kv, nk, dq, crate::flito::VOX_HEADS, &[])?;
            i += 1;
        }
        let (xn, y) = (self.b("fp xn"), self.b("fp y"));
        self.norm16(&mut r, q, nq, dq, self.v("vox.final_layer.norm_final.weight")?, self.v("vox.final_layer.norm_final.bias")?, 1e-6, 0, 0, xn);
        let w = self.lin(&mut r, "vox.final_layer.linear", xn, nq, y, true, 0, false)?;
        r.finish("voxel decoder")?;
        self.lap(&mut t, "voxel decoder");
        Ok(read(self.b("fp y"), nq * w))
    }

    /// A 3x3x3 convolution of `x16` `[s³][ci]` into `y` `[s³][co]` f32 (the
    /// bias added when `bias`).
    fn conv3(&self, r: &mut Rec, name: &str, x16: &Buffer, s: usize, y: &Buffer, bias: bool) -> Res<usize> {
        let pl = self.plane(name)?;
        let vox = s * s * s;
        let (c8, kp8) = (pl.k / 27 / 8, pl.kp / 8);
        let total = vox * kp8;
        let col = self.b("fs col");
        go1(r, "im2col", &self.p.im2col, &[x16, col], &[s as u32, c8 as u32, kp8 as u32, total as u32], total);
        self.lin(r, name, col, vox, y, bias, 0, false)
    }

    fn run_ss(&mut self, c: &Ctx, z: &[f32], s0: usize) -> Res<(Vec<f32>, usize)> {
        let mut t = std::time::Instant::now();
        let mut s = s0;
        let ci0 = z.len() / (s * s * s);
        if ci0 % 8 != 0 {
            return Err(format!("{ci0} latent channels, not a multiple of 8"));
        }
        // every convolution's grid: the widest im2col, output and input
        let (mut colw, mut big) = (0usize, z.len());
        {
            let mut lv = s;
            let mut see = |name: String, lv: usize| -> Res<()> {
                let pl = self.plane(&name)?;
                let rows = pr(lv * lv * lv);
                colw = colw.max(rows * pl.kp);
                big = big.max(rows * pl.n.max(pl.k / 27));
                Ok(())
            };
            see("ss.input_layer".into(), lv)?;
            let mut i = 0;
            while self.planes.contains_key(&format!("ss.middle_block.{i}.conv1")) {
                see(format!("ss.middle_block.{i}.conv1"), lv)?;
                see(format!("ss.middle_block.{i}.conv2"), lv)?;
                i += 1;
            }
            let mut i = 0;
            loop {
                let p = format!("ss.blocks.{i}");
                if self.planes.contains_key(&format!("{p}.conv1")) {
                    see(format!("{p}.conv1"), lv)?;
                    see(format!("{p}.conv2"), lv)?;
                } else if self.planes.contains_key(&format!("{p}.conv")) {
                    see(format!("{p}.conv"), lv)?;
                    lv *= 2;
                } else {
                    break;
                }
                i += 1;
            }
            see("ss.out_layer.2".into(), lv)?;
        }
        self.need(c, "fs ha", big * 4);
        self.need(c, "fs hb", big * 4);
        self.need(c, "fs ht", big * 4);
        self.need(c, "fs h16", big * 2);
        self.need(c, "fs col", colw * 2);
        write(self.b("fs ht"), 0, z);
        let (mut h, mut h2, tb, h16) = (self.b("fs ha"), self.b("fs hb"), self.b("fs ht"), self.b("fs h16"));
        let mut r = Rec::new(c, self.prof);
        self.norm16(&mut r, tb, s * s * s, ci0, NONE, NONE, 0.0, 2, 0, h16);
        let mut ch = self.conv3(&mut r, "ss.input_layer", h16, s, h, true)?;
        let res = |r: &mut Rec, p: &str, h: &Buffer, s: usize, ch: usize| -> Res<()> {
            let vox = s * s * s;
            self.norm16(r, h, vox, ch, self.v(&format!("{p}.norm1.weight"))?, self.v(&format!("{p}.norm1.bias"))?, 1e-5, 0, 3, h16);
            self.conv3(r, &format!("{p}.conv1"), h16, s, tb, true)?;
            self.norm16(r, tb, vox, ch, self.v(&format!("{p}.norm2.weight"))?, self.v(&format!("{p}.norm2.bias"))?, 1e-5, 0, 3, h16);
            self.conv3(r, &format!("{p}.conv2"), h16, s, tb, true)?;
            self.resid(r, h, 0, tb, 0, vox, ch, NONE, NONE);
            Ok(())
        };
        let mut i = 0;
        while self.planes.contains_key(&format!("ss.middle_block.{i}.conv1")) {
            res(&mut r, &format!("ss.middle_block.{i}"), h, s, ch)?;
            i += 1;
        }
        let mut i = 0;
        loop {
            let p = format!("ss.blocks.{i}");
            if self.planes.contains_key(&format!("{p}.conv1")) {
                res(&mut r, &p, h, s, ch)?;
            } else if self.planes.contains_key(&format!("{p}.conv")) {
                let vox = s * s * s;
                self.norm16(&mut r, h, vox, ch, NONE, NONE, 0.0, 2, 0, h16);
                let co = self.conv3(&mut r, &format!("{p}.conv"), h16, s, tb, true)?;
                let cn = co / 8;
                let total = 8 * vox * cn;
                go1(&mut r, "elem", &self.p.shuffle, &[tb, h2], &[s as u32, cn as u32, total as u32, 0], total);
                std::mem::swap(&mut h, &mut h2);
                s *= 2;
                ch = cn;
            } else {
                break;
            }
            i += 1;
            r.cut();
        }
        let vox = s * s * s;
        self.norm16(&mut r, h, vox, ch, self.v("ss.out_layer.0.weight")?, self.v("ss.out_layer.0.bias")?, 1e-5, 0, 3, h16);
        self.conv3(&mut r, "ss.out_layer.2", h16, s, tb, true)?;
        r.finish("sparse-structure decoder")?;
        self.lap(&mut t, "sparse-structure decoder");
        Ok((read(tb, vox), s))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gs(&mut self, c: &Ctx, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Res<GsOut> {
        let n = inp.len() / cols;
        let dq = 512usize;
        let mut t = std::time::Instant::now();
        let kp = self.plane("gs.point_linear")?.kp;
        let pn = pr(n);
        let per = crate::flito::GS_PER_CELL;
        self.need(c, "fg q", pn * dq * 4);
        self.need(c, "fg tmp", pn * dq * 4);
        self.need(c, "fg kv", pr(nk) * 32 * 4);
        self.need(c, "fg up", n * cols * 4);
        self.need(c, "fg i16", pn * kp * 2);
        self.need(c, "fg so", pn * 640 * 4);
        self.need(c, "fg co", pn * 3136 * 4);
        self.need_perceiver(c, n, nk);
        // the windows' tables in one upload: order, window of each position, starts
        let mut tab: Vec<u32> = Vec::new();
        let mut wins = Vec::new();
        for w in windows {
            if w.order.len() != n {
                return Err("a window set does not cover the points".into());
            }
            let mut win = vec![0u32; w.order.len()];
            for g in 0..w.count() {
                for p in w.starts[g]..w.starts[g + 1] {
                    win[p as usize] = g as u32;
                }
            }
            let o = tab.len() as u32;
            let l = w.order.len() as u32;
            tab.extend_from_slice(&w.order);
            tab.extend_from_slice(&win);
            tab.extend_from_slice(&w.starts);
            wins.push((o, o + l, o + 2 * l));
        }
        self.need(c, "fg tab", tab.len() * 4);
        if let Some(cl) = cells {
            if cl.len() != n {
                return Err("cells and point inputs differ in number".into());
            }
            self.need(c, "fg cells", n * 12);
            self.need(c, "fg gauss", n * per * 60 * 4);
            write(self.b("fg cells"), 0, cl.as_flattened());
        }
        write(self.b("fg tab"), 0, &tab);
        write(self.b("fg up"), 0, inp);
        write(self.b("fg kv"), 0, lat);
        let (q, tmp, kv, up, i16, so, co) = (self.b("fg q"), self.b("fg tmp"), self.b("fg kv"), self.b("fg up"), self.b("fg i16"), self.b("fg so"), self.b("fg co"));
        let mut r = Rec::new(c, self.prof);
        self.half(&mut r, up, n, cols, kp, i16);
        self.lin(&mut r, "gs.point_linear", i16, n, tmp, true, 0, false)?;
        self.head(&mut r, "gs.point_mlp", tmp, n, dq, q)?;
        let mut i = 0;
        while self.at.contains_key(&format!("gs.perceiver.blocks.{i}.ca_ln.weight")) {
            self.perceiver(&mut r, &format!("gs.perceiver.blocks.{i}"), q, n, dq, kv, nk, 32, crate::flito::GS_HEADS, &wins)?;
            i += 1;
            r.cut();
        }
        let rs = self.head(&mut r, "gs.gs_output_shape_mlp", q, n, dq, so)?;
        let rc = self.head(&mut r, "gs.gs_output_color_mlp", q, n, dq, co)?;
        if cells.is_none() {
            r.finish("gaussian decoder")?;
            self.lap(&mut t, "gaussian decoder");
            return Ok(GsOut::Raw(read(so, n * rs), read(co, n * rc)));
        };
        use crate::flito::{MIN_SCALING, OPACITY_BIAS, REGION_SCALING, SCALING_SCALAR};
        if rs != per * 10 || rc != per * 49 {
            return Err("the heads' widths do not match the Gaussians'".into());
        }
        let total = n * per;
        let gb = self.b("fg gauss");
        let pr = [total as u32, per as u32, rs as u32, rc as u32, REGION_SCALING.to_bits(), SCALING_SCALAR.to_bits(), MIN_SCALING.to_bits(), OPACITY_BIAS.to_bits()];
        go1(&mut r, "elem", &self.p.gauss, &[so, co, self.b("fg cells"), gb], &pr, total);
        r.finish("gaussian decoder")?;
        self.lap(&mut t, "gaussian decoder");
        assert!(total * 60 * 4 <= gb.length() as usize);
        // SAFETY: in range (asserted); the command buffers have completed.
        let f = unsafe { std::slice::from_raw_parts(gb.contents() as *const f32, total * 60) };
        let mut g = Gaussians {
            xyz: vec![[0.0; 3]; total],
            rot: vec![[0.0; 4]; total],
            scale: vec![[0.0; 3]; total],
            opacity: vec![0.0; total],
            opacity_logit: vec![0.0; total],
            sh: vec![[0.0; 48]; total],
        };
        g.xyz.as_flattened_mut().copy_from_slice(&f[..3 * total]);
        g.rot.as_flattened_mut().copy_from_slice(&f[3 * total..7 * total]);
        g.scale.as_flattened_mut().copy_from_slice(&f[7 * total..10 * total]);
        g.opacity.copy_from_slice(&f[10 * total..11 * total]);
        g.opacity_logit.copy_from_slice(&f[11 * total..12 * total]);
        g.sh.as_flattened_mut().copy_from_slice(&f[12 * total..60 * total]);
        self.lap(&mut t, "gaussian download");
        Ok(GsOut::Gaussians(g))
    }

    fn ctx() -> Res<&'static Ctx> {
        super::ctx().ok_or_else(|| "no Metal device".to_string())
    }

    fn checked(&self, what: &str, v: &[f32]) -> Res<()> {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(format!("the {what} gave a non-finite value"));
        }
        Ok(())
    }
}

impl FlitoDevice for FlitoMetal {
    fn cond(&mut self, x: &[f32], n: usize, layers: usize, take: &[usize], rgba_cols: &[f32]) -> Result<Vec<f32>, String> {
        self.cond_key = None;
        let o = self.run_cond(Self::ctx()?, x, n, layers, take, rgba_cols)?;
        self.checked("encoder", &o)?;
        Ok(o)
    }
    fn dit(&mut self, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize) -> Result<Vec<f32>, String> {
        let here = self.cond_key == Some(key_of(cond));
        let o = self.run_dit(Self::ctx()?, x0, time, cond, nc, blocks, here)?;
        self.checked("transformer", &o)?;
        Ok(o)
    }
    fn vox(&mut self, q: &[f32], lat: &[f32], nk: usize) -> Result<Vec<f32>, String> {
        let o = self.run_vox(Self::ctx()?, q, lat, nk)?;
        self.checked("voxel decoder", &o)?;
        Ok(o)
    }
    fn ss(&mut self, z: &[f32], s: usize) -> Result<(Vec<f32>, usize), String> {
        let o = self.run_ss(Self::ctx()?, z, s)?;
        self.checked("sparse-structure decoder", &o.0)?;
        Ok(o)
    }
    fn gs(&mut self, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Result<GsOut, String> {
        self.run_gs(Self::ctx()?, inp, cols, lat, nk, windows, cells)
    }
}

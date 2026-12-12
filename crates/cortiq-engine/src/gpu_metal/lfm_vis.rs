//! The LFM3-VL vision tower on Metal (`gpu::lfm3_vis_encode`): the patch
//! embedding, every layer and the projector with the activations on the
//! device, one upload of the patches and one readback of the text rows.
//!
//! The kernels are the encoders': the f32 GEMM of `egemma2` with the f16
//! file rows bound where they are mapped (`eg_mm_nt_h`: no copy of the
//! weights on the host or the device), its RMS norm, q/k norm + RoPE and
//! 64-wide flash attention, `vit`'s LayerNorm and bias + GELU, `lfm_set`'s
//! SiLU gate and residual add. The gated 3×3 convolution over the patch grid
//! (`lfm_vis_msl.metal`) is the tower's own.

use super::egemma2::{self, Arena, EgFlash, EgMm, EgQkv, Prog, Rec, Scratch, proj, set_p, write};
use super::{Ctx, WeightArena, file_buffer, lfm_set, tensor_mm, vit};
use crate::gpu::{Lfm3VisArgs, Lfm3VisMixer, SetW};
use cortiq_core::{CmfModel, TensorDtype};
use tensor_mm::X;
use metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const VMSL: &str = include_str!("lfm_vis_msl.metal");

static CONV: OnceLock<Result<ComputePipelineState, String>> = OnceLock::new();

fn conv_pipe(c: &Ctx) -> Option<&'static ComputePipelineState> {
    let r = CONV.get_or_init(|| {
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V3_0);
        let lib = c
            ._device
            .new_library_with_source(VMSL, &opts)
            .map_err(|e| format!("lfm_vis MSL compile: {e}"))?;
        let f = lib.get_function("lv_conv", None).map_err(|e| format!("kernel lv_conv: {e}"))?;
        c._device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline lv_conv: {e}"))
    });
    match r {
        Ok(p) => Some(p),
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("LFM3-VL Metal kernels unavailable ({e}) — the host runs the tower");
            }
            None
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LvConv {
    d: u32,
    gh: u32,
    gw: u32,
    m: u32,
    k: u32,
    pad: [u32; 3],
}

/// A layer's small f32 tensors: both norms, then the taps `[k·k][channel]`,
/// or the q and k norms.
struct LayerB {
    op_norm: Buffer,
    ffn_norm: Buffer,
    a: Buffer,
    b: Option<Buffer>,
}

/// What is not a projection, kept per model.
struct Tower {
    uid: u64,
    emb_norm: Buffer,
    layers: Vec<LayerB>,
    ln_w: Buffer,
    ln_b: Buffer,
    l1_b: Buffer,
    l2_b: Buffer,
}

static TOWER: Mutex<Option<Tower>> = Mutex::new(None);
static SCRATCH: Mutex<Scratch> = Mutex::new(Scratch::new());

const S_PIX: usize = 0;
const S_X: usize = 1;
const S_XN: usize = 2;
const S_WIDE: usize = 3;
const S_MIX: usize = 4;
const S_T: usize = 5;
const S_COS: usize = 6;
const S_SIN: usize = 7;
const S_POS: usize = 8;
const S_SEG: usize = 9;
const S_P1: usize = 10;
const S_P2: usize = 11;
const S_ITEMS: usize = 12;

/// The file offset of a projection the GEMM can read in place: f16,
/// `[rows, cols]`, k a multiple of its tile, aligned to a `half4`.
fn at(model: &CmfModel, safe_len: usize, (idx, rows, cols): SetW) -> Option<usize> {
    let e = model.tensors.get(idx)?;
    let abs = model.entry_abs_offset(e)?;
    (e.dtype == TensorDtype::F16
        && e.shape.as_slice() == [rows, cols]
        && cols % 32 == 0
        && abs % 8 == 0
        && abs + rows * cols * 2 <= safe_len)
        .then_some(abs)
}

/// The mapped file and, on a device with matrix units, their GEMM.
struct Weights {
    fbuf: std::sync::Arc<WeightArena>,
    units: Option<(&'static tensor_mm::TensorMm, tensor_mm::Operands)>,
}

/// `items[i]` with the f16 weights at `ws[i]` of the file.
fn mm(g: &mut Prog, w: &Weights, x: &Buffer, ws: &[usize], y: &Buffer, items: &[EgMm]) -> Option<()> {
    let fbuf = &w.fbuf;
    if let Some((u, o)) = &w.units {
        let enc = g.rec.enc("gemm");
        for (i, (it, &abs)) in items.iter().zip(ws).enumerate() {
            debug_assert!(it.ldx == it.k && it.x_off == 0 && it.alpha == 1.0);
            u.encode(
                enc,
                fbuf,
                o,
                &tensor_mm::Gemm {
                    codec: tensor_mm::Codec::F16,
                    abs,
                    rows: it.m as usize,
                    cols: it.k as usize,
                    x: if i == 0 { X::Rows(x) } else { X::Again(x) },
                    nb: it.n as usize,
                    y,
                    ldy: it.ldy as usize,
                    y_off: it.y_off as usize,
                },
            );
        }
        return Some(());
    }
    let off = g.arena.push(items).ok()?;
    let gx = items.iter().map(|i| i.n as u64).max()?.div_ceil(64);
    let gy = items.iter().map(|i| i.m as u64).max()?.div_ceil(64);
    let p = g.p;
    let items_b = g.arena.buf.clone();
    let enc = g.rec.enc("gemm");
    enc.set_compute_pipeline_state(&p.mm_nt_h);
    enc.set_buffer(0, Some(x), 0);
    for s in 0..3 {
        fbuf.bind(enc, 1 + s as u64, ws[s.min(ws.len() - 1)]);
    }
    enc.set_buffer(4, Some(y), 0);
    enc.set_buffer(5, Some(&items_b), off);
    enc.dispatch_thread_groups(MTLSize::new(gx, gy, items.len() as u64), MTLSize::new(128, 1, 1));
    Some(())
}

/// `x += y` over `[n, d]`.
fn add(g: &mut Prog, sp: &lfm_set::Pipes, x: &Buffer, y: &Buffer, n: usize, d: usize) {
    let enc = g.rec.enc("rows");
    enc.set_compute_pipeline_state(&sp.norm_add);
    enc.set_buffer(0, Some(x), 0);
    enc.set_buffer(1, Some(y), 0);
    enc.set_buffer(2, Some(y), 0);
    lfm_set::set_u32(enc, 3, d as u32);
    lfm_set::set_u32(enc, 4, 0);
    lfm_set::set_f32(enc, 5, 0.0);
    lfm_set::set_u32(enc, 6, 0);
    enc.dispatch_thread_groups(MTLSize::new(n as u64, 1, 1), MTLSize::new(256, 1, 1));
}

/// The tower over `patches`; `false` = outside these kernels.
pub fn encode(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> bool {
    encode_opt(a, patches, out).is_some()
}

fn encode_opt(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> Option<()> {
    let c = super::ctx()?;
    let t0 = std::time::Instant::now();
    let (conv, vp, sp) = (conv_pipe(c)?, vit::pipes(c)?, lfm_set::pipes(c)?);
    let p = egemma2::pipes(c).ok()?;
    let (gt, gh, gw) = a.grid;
    let (l, n) = (gh * gw, gt * gh * gw);
    let (d, hd, inter) = (a.hidden, a.head_dim, a.inter);
    let (qd, kvd) = (a.heads * hd, a.kv_heads * hd);
    let (pd, ph, th) = (a.patchifier.2, a.l1.1, a.l2.1);
    let tokens = n / (a.merge * a.merge);
    // The flash kernel is 64 wide; the row kernels walk float4 lanes.
    if hd != 64 || d % 32 != 0 || inter % 32 != 0 || ph % 32 != 0 || th % 4 != 0 {
        return None;
    }
    let (fbuf, safe_len) = file_buffer(c, a.model)?;
    let w = |m: SetW| at(a.model, safe_len, m);
    // Every projection resolves before anything is encoded.
    let embed = w(a.patchifier)?;
    let (l1, l2) = (w(a.l1)?, w(a.l2)?);
    let mut ws = Vec::with_capacity(a.layers.len());
    for y in &a.layers {
        let mix = match &y.mixer {
            Lfm3VisMixer::Conv { in_proj, out_proj, .. } => [w(*in_proj)?, 0, 0, w(*out_proj)?],
            Lfm3VisMixer::Attn { q, k, v, o, .. } => [w(*q)?, w(*k)?, w(*v)?, w(*o)?],
        };
        ws.push((mix, [w(y.w1)?, w(y.w3)?, w(y.w2)?]));
    }
    let uid = a.model.uid();
    let mut guard = TOWER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|t| t.uid != uid || t.layers.len() != a.layers.len()) {
        let up = |v: &[f32]| {
            c._device.new_buffer_with_data(
                v.as_ptr() as *const c_void,
                (v.len().max(1) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let kk = a.kernel * a.kernel;
        let layers = a
            .layers
            .iter()
            .map(|y| {
                let (first, second) = match &y.mixer {
                    Lfm3VisMixer::Conv { taps, .. } => {
                        let turned: Vec<f32> = (0..kk * d).map(|i| taps[(i % d) * kk + i / d]).collect();
                        (up(&turned), None)
                    }
                    Lfm3VisMixer::Attn { q_norm, k_norm, .. } => (up(q_norm), Some(up(k_norm))),
                };
                LayerB { op_norm: up(y.op_norm), ffn_norm: up(y.ffn_norm), a: first, b: second }
            })
            .collect();
        *guard = Some(Tower {
            uid,
            emb_norm: up(a.emb_norm),
            layers,
            ln_w: up(a.ln_w),
            ln_b: up(a.ln_b),
            l1_b: up(a.l1_b),
            l2_b: up(a.l2_b),
        });
    }
    let t = guard.as_ref().expect("set above");
    let ld = qd + 2 * kvd;
    let mut sc = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let bpix = sc.get(c, S_PIX, n * pd * 4);
    let bx = sc.get(c, S_X, n * d * 4);
    let bn = sc.get(c, S_XN, n * d * 4);
    // [B|C|X] rows, q|k|v rows with 32 rows of padding (a flash tail block
    // reads past the last frame), or the FFN's two planes.
    let bwide = sc.get(c, S_WIDE, ((n + 32) * ld).max(n * 3 * d).max(2 * n * inter) * 4);
    let bmix = sc.get(c, S_MIX, n * d.max(qd) * 4);
    let bt = sc.get(c, S_T, n * d * 4);
    let bcos = sc.get(c, S_COS, l * hd / 2 * 4);
    let bsin = sc.get(c, S_SIN, l * hd / 2 * 4);
    let bpos = sc.get(c, S_POS, n * 4);
    let bseg = sc.get(c, S_SEG, gt * 8);
    let bp1 = sc.get(c, S_P1, tokens * ph * 4);
    let bp2 = sc.get(c, S_P2, tokens * th * 4);
    let cap = (a.layers.len() * 8 + 8) * (3 * std::mem::size_of::<EgMm>() + 256);
    let bi = sc.get(c, S_ITEMS, cap);
    write(&bpix, patches);
    write(&bcos, a.cos);
    write(&bsin, a.sin);
    write(&bpos, &(0..n).map(|r| (r % l) as u32).collect::<Vec<_>>());
    write(&bseg, &(0..gt).flat_map(|f| [(f * l) as u32, l as u32]).collect::<Vec<_>>());
    let t_up = t0.elapsed().as_secs_f64();

    let x_max = (n * d.max(pd).max(qd).max(inter)).max(tokens * a.l1.2.max(ph));
    let weights = Weights { fbuf, units: tensor_mm::get(c).map(|u| (u, u.operands(c, n, x_max, 0))) };
    let mut g = Prog { p, rec: Rec::new(c), arena: Arena { buf: bi, cap, off: 0 }, eps: a.norm_eps };
    mm(&mut g, &weights, &bpix, &[embed], &bt, &[proj(n, d, pd, pd, d, 0)])?;
    g.rms(&bt, &t.emb_norm, &bx, d, n, 1.0);
    for ((y, b), (mix, ffn)) in a.layers.iter().zip(&t.layers).zip(&ws) {
        g.rms(&bx, &b.op_norm, &bn, d, n, 1.0);
        match &y.mixer {
            Lfm3VisMixer::Conv { .. } => {
                mm(&mut g, &weights, &bn, &[mix[0]], &bwide, &[proj(n, 3 * d, d, d, 3 * d, 0)])?;
                let enc = g.rec.enc("conv");
                enc.set_compute_pipeline_state(conv);
                enc.set_buffer(0, Some(&bwide), 0);
                enc.set_buffer(1, Some(&b.a), 0);
                enc.set_buffer(2, Some(&bmix), 0);
                set_p(
                    enc,
                    3,
                    &LvConv {
                        d: d as u32,
                        gh: gh as u32,
                        gw: gw as u32,
                        m: a.merge as u32,
                        k: a.kernel as u32,
                        ..Default::default()
                    },
                );
                enc.dispatch_threads(MTLSize::new(d as u64 / 4, n as u64, 1), MTLSize::new(32, 8, 1));
                mm(&mut g, &weights, &bmix, &[mix[3]], &bt, &[proj(n, d, d, d, d, 0)])?;
            }
            Lfm3VisMixer::Attn { .. } => {
                let items = [
                    proj(n, qd, d, d, ld, 0),
                    proj(n, kvd, d, d, ld, qd),
                    proj(n, kvd, d, d, ld, qd + kvd),
                ];
                mm(&mut g, &weights, &bn, &mix[..3], &bwide, &items)?;
                // `eg_qkv_prep` also norms the values it is told of; here they
                // stay as projected, so q and k each go as its queries.
                for (norm, heads, off) in [(&b.a, a.heads, 0), (b.b.as_ref()?, a.kv_heads, qd)] {
                    let prm = EgQkv {
                        ld: ld as u32,
                        hd: hd as u32,
                        nq: heads as u32,
                        q_off: off as u32,
                        eps: a.norm_eps,
                        sec: hd as u32,
                        ..Default::default()
                    };
                    g.qkv(&bwide, norm, norm, (&bcos, &bsin), &bpos, prm, n);
                }
                let enc = g.rec.enc("attn");
                enc.set_compute_pipeline_state(&p.flash64s);
                enc.set_buffer(0, Some(&bwide), 0);
                enc.set_buffer(1, Some(&bmix), 0);
                enc.set_buffer(2, Some(&bseg), 0);
                set_p(
                    enc,
                    3,
                    &EgFlash {
                        ld: ld as u32,
                        q_off: 0,
                        k_off: qd as u32,
                        v_off: (qd + kvd) as u32,
                        ldo: qd as u32,
                        nq: a.heads as u32,
                        group: (a.heads / a.kv_heads) as u32,
                        scale: (hd as f32).powf(-0.5),
                    },
                );
                enc.dispatch_thread_groups(
                    MTLSize::new((l as u64).div_ceil(64), a.heads as u64, gt as u64),
                    MTLSize::new(256, 1, 1),
                );
                mm(&mut g, &weights, &bmix, &[mix[3]], &bt, &[proj(n, d, qd, qd, d, 0)])?;
            }
        }
        add(&mut g, sp, &bx, &bt, n, d);
        g.rms(&bx, &b.ffn_norm, &bn, d, n, 1.0);
        let items = [proj(n, inter, d, d, inter, 0), proj(n, inter, d, d, inter, n * inter)];
        mm(&mut g, &weights, &bn, &ffn[..2], &bwide, &items)?;
        let up = (n * inter * 4) as u64;
        if let Some((u, o)) = &weights.units {
            let x = X::Gated([(&bwide, 0), (&bwide, up)]);
            let (codec, abs) = (tensor_mm::Codec::F16, ffn[2]);
            let gemm = tensor_mm::Gemm { codec, abs, rows: d, cols: inter, x, nb: n, y: &bt, ldy: d, y_off: 0 };
            u.encode(g.rec.enc("gemm"), &weights.fbuf, o, &gemm);
        } else {
            let enc = g.rec.enc("rows");
            enc.set_compute_pipeline_state(&sp.silu_mul);
            enc.set_buffer(0, Some(&bwide), 0);
            enc.set_buffer(1, Some(&bwide), up);
            enc.set_buffer(2, Some(&bwide), 0);
            lfm_set::set_u32(enc, 3, (n * inter) as u32);
            enc.dispatch_threads(MTLSize::new((n * inter) as u64, 1, 1), MTLSize::new(256, 1, 1));
            mm(&mut g, &weights, &bwide, &[ffn[2]], &bt, &[proj(n, d, inter, inter, d, 0)])?;
        }
        add(&mut g, sp, &bx, &bt, n, d);
        // The device starts on a layer while the host encodes the next.
        g.rec.close();
    }
    vit::layer_norm(&mut g, vp, &bx, &t.ln_w, &t.ln_b, &bn, n, d, a.ln_eps);
    mm(&mut g, &weights, &bn, &[l1], &bp1, &[proj(tokens, ph, a.l1.2, a.l1.2, ph, 0)])?;
    vit::bias_act(&mut g, vp, &bp1, &t.l1_b, tokens, ph, ph, 1);
    mm(&mut g, &weights, &bp1, &[l2], &bp2, &[proj(tokens, th, ph, ph, th, 0)])?;
    vit::bias_act(&mut g, vp, &bp2, &t.l2_b, tokens, th, th, 0);
    let t_enc = t0.elapsed().as_secs_f64();
    let times = match g.rec.finish() {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("LFM3-VL tower failed on the device: {e}");
            return None;
        }
    };
    // SAFETY: the command buffers completed; bp2 holds tokens·th floats, which
    // is out's length (`Lfm3VisArgs::consistent`).
    unsafe {
        std::ptr::copy_nonoverlapping(bp2.contents() as *const f32, out.as_mut_ptr(), tokens * th);
    }
    if a.prof {
        eprintln!(
            "lfm3-vl metal: {n} patches, {} layers: upload {:.1} ms, encode {:.1} ms, total {:.1} ms, GPU {times:.1?}",
            a.layers.len(),
            t_up * 1e3,
            (t_enc - t_up) * 1e3,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    Some(())
}

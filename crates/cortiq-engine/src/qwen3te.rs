//! Qwen3-VL as MiniMax-H3's prompt encoder: token ids → the
//! unnormalized hidden state after layer 50.
//!
//! The conditioning checkpoint is the 32 B model truncated at layer 50,
//! and the DiT consumes that stream directly — no final norm, no LM
//! head, and no chat template either: the H3 presentation is raw prompt
//! text with no special tokens at all.
//!
//! Same shape as the Gemma encoder next door and deliberately as plain:
//! a full-sequence causal forward, no KV cache, no sampling. Qwen3
//! specifics carried exactly — per-head RMSNorm on q and k BEFORE the
//! rotation, GQA 64/8, split-half RoPE at θ=5e6, SwiGLU, plain-w
//! RMSNorm (not Gemma's 1+w) and no embedding scale.
//!
//! The rotation is Qwen3-VL's interleaved MRoPE. A text token's three
//! axis positions are equal, so every frequency slot sees the same
//! angle and the interleave is invisible; an image span pins the time
//! axis and lays its merged grid out on the other two, and the tokens
//! after it resume from the grid's larger side rather than from the
//! span's length. `encode` is the text-only entry point and
//! `encode_with_images` the general one.
//!
//! Deepstack features go in at LM layers 0, 1, 2 — the FIRST layers.
//! `deepstack_visual_indexes` (8, 16, 24) names the vision layers the
//! features are taken FROM, which is a different list and an easy one
//! to conflate.

use crate::dit::Proj;
use crate::pool::Pool;
use crate::qtensor::QTensor;
use cortiq_core::CmfModel;
use std::sync::Arc;

struct Layer {
    input_norm: Vec<f32>,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: Vec<f32>, // [head_dim]
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    gate: Proj,
    up: Proj,
    down: Proj,
    /// Directory indices of the seven projections, in `PROJ_NAMES` order.
    idx: [Option<usize>; 7],
}

/// From this many tokens the attention runs as per-head GEMMs
/// ([`Qwen3Encoder::attention_gemm`]); below it, the exact per-pair loop.
/// (The projections stay on `matmat`: a dequantize-and-host-GEMM arm
/// measured 29 → 55 s for 1064 tokens on a 28-core AVX2 host.)
const GEMM_ATTN_MIN: usize = 256;

pub struct Qwen3Encoder {
    model: Arc<CmfModel>,
    embed: QTensor,
    layers: Vec<Layer>,
    final_norm: Option<Vec<f32>>,
    proj: Option<ClipProj>,
    /// Optional vision-row twin (`te.proj.vis.*`): a projection fitted
    /// on VISION activations, routed to image-span rows only. The base
    /// projection was fitted on text and holds R^2 0.65 there while
    /// actively wrong on vision (-0.57); one affine map cannot serve
    /// both distributions — measured, 2026-08-15.
    proj_vis: Option<ClipProj>,
    pool: Option<Arc<Pool>>,
    pub hidden: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    theta: f32,
    eps: f64,
    /// Weight-only exact q8 projections (`q8_exact_matmat`); off by
    /// default — the Z-Image pipeline turns it on.
    exact_q8: bool,
    /// Projections (bit per `PROJ_NAMES` entry) that go through the
    /// device GEMM of their codec (`QTensor::device_matmat`) before the
    /// host kernels — the device-text-encoder experiment (vk2). 0 = off.
    dev_ops: u8,
    /// The device chain takes every codec with a plane, the 16-bit
    /// projections included ([`Self::set_device_codecs`]).
    any_codec: bool,
    /// Layers the device ran in the last forward.
    chained: std::sync::atomic::AtomicUsize,
}

/// Projection names, in `dev_ops` bit order.
pub const PROJ_NAMES: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

fn rms_norm_into(x: &[f32], w: &[f32], eps: f64, dst: &mut [f32]) {
    let ss = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    for ((d, &v), &g) in dst.iter_mut().zip(x).zip(w) {
        *d = (v as f64 * inv) as f32 * g;
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    /// SAFETY: caller guarantees disjoint `[off, off+len)` per worker.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, off: usize, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// Gauss error function, Abramowitz & Stegun 7.1.26 (|ε| < 1.5e-7).
/// `nn.GELU()` with no `approximate=` is the erf form, and the residual
/// this feeds was fitted through exactly that.
fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    s * y
}

fn gelu(v: f32) -> f32 {
    (0.5 * v as f64 * (1.0 + erf(v as f64 / std::f64::consts::SQRT_2))) as f32
}

/// The GELU residual of a `-mlp` ClipProj: `d_in → hidden → d_out`,
/// added to the ridge matrix's output in the STANDARDIZED space.
struct ProjMlp {
    w0: Vec<f32>, // [hidden, d_in], torch Linear layout
    b0: Vec<f32>,
    w2: Vec<f32>, // [d_out, hidden]
    b2: Vec<f32>,
    hidden: usize,
}

/// ClipProj: the fitted map that lets a SMALL Qwen3-VL stand in for the
/// 32 B prompt encoder.
///
/// ```text
/// cond = ((h - mean_in) / std_in) @ W [+ mlp(...)] * std_out + mean_out
/// ```
///
/// Token 0 is not projected but OVERWRITTEN with `sink_out`: it is the
/// attention sink, an outlier the ridge fit cannot represent and would
/// otherwise smear across the whole conditioning.
struct ClipProj {
    w: Vec<f32>, // [d_in, d_out], so the product is a plain row sweep
    mean_in: Vec<f32>,
    std_in: Vec<f32>,
    mean_out: Vec<f32>,
    std_out: Vec<f32>,
    sink_out: Vec<f32>,
    mlp: Option<ProjMlp>,
    d_in: usize,
    d_out: usize,
}

impl ClipProj {
    /// `[n, d_in]` tapped hidden state → `[n, d_out]` conditioning.
    fn apply(&self, h: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        self.apply_inner(h, n, pool, true)
    }

    /// `sink=false` skips the token-0 overwrite — for span-gathered
    /// rows, whose first row is NOT the sequence's attention sink.
    fn apply_inner(&self, h: &[f32], n: usize, pool: Option<&Pool>, sink: bool) -> Vec<f32> {
        let (di, dout) = (self.d_in, self.d_out);
        let mut out = vec![0f32; n * dout];
        let ptr = SendPtr(out.as_mut_ptr());
        let work = |lo: usize, hi: usize| {
            let mut xn = vec![0f32; di];
            let mut g = vec![0f32; self.mlp.as_ref().map_or(0, |m| m.hidden)];
            for p in lo..hi {
                let hp = &h[p * di..(p + 1) * di];
                for i in 0..di {
                    xn[i] = (hp[i] - self.mean_in[i]) / self.std_in[i];
                }
                // SAFETY: workers own disjoint token ranges.
                let o = unsafe { ptr.row(p * dout, dout) };
                o.fill(0.0);
                for i in 0..di {
                    let x = xn[i];
                    let row = &self.w[i * dout..(i + 1) * dout];
                    for (d, &wv) in o.iter_mut().zip(row) {
                        *d += x * wv;
                    }
                }
                if let Some(m) = &self.mlp {
                    for (oi, gv) in g.iter_mut().enumerate() {
                        let row = &m.w0[oi * di..(oi + 1) * di];
                        let mut s = m.b0[oi];
                        for (&r, &x) in row.iter().zip(&xn) {
                            s += r * x;
                        }
                        *gv = gelu(s);
                    }
                    for (j, d) in o.iter_mut().enumerate() {
                        let row = &m.w2[j * m.hidden..(j + 1) * m.hidden];
                        let mut s = m.b2[j];
                        for (&r, &gv) in row.iter().zip(&g) {
                            s += r * gv;
                        }
                        *d += s;
                    }
                }
                for (j, d) in o.iter_mut().enumerate() {
                    *d = *d * self.std_out[j] + self.mean_out[j];
                }
            }
        };
        match pool {
            Some(pl) => pl.run_rows(n, &work),
            None => work(0, n),
        }
        if sink && n > 0 {
            out[..dout].copy_from_slice(&self.sink_out);
        }
        out
    }
}

/// One image spliced into the prompt: where its tokens start, how many
/// there are, and the merged patch grid they came from.
pub struct ImageSpan {
    pub start: usize,
    pub len: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl Qwen3Encoder {
    pub fn from_cmf(model: &Arc<CmfModel>) -> Result<Self, String> {
        let cfg: serde_json::Value = serde_json::from_slice(
            model
                .tensor_bytes("te.config_json")
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("te.config_json: {e}"))?;
        let u = |k: &str, d: usize| cfg[k].as_u64().map(|v| v as usize).unwrap_or(d);
        // `CMF_TE_TAP` runs FEWER layers than the file carries. The tap
        // a ClipProj was fitted on is an index, and index conventions
        // differ by one between frameworks; packing one layer spare and
        // calibrating against the teacher beats repacking to find out.
        let nl = match std::env::var("CMF_TE_TAP")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            Some(t) if t > 0 && t <= u("num_hidden_layers", 0) => t,
            _ => u("num_hidden_layers", 0),
        };
        let f32v = |n: &str| crate::dit::cmf_f32(model, n);
        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("te.layers.{l}");
            layers.push(Layer {
                input_norm: f32v(&format!("{p}.input_layernorm.weight"))?,
                q: Proj::from_model(model, &format!("{p}.self_attn.q_proj.weight"))?,
                k: Proj::from_model(model, &format!("{p}.self_attn.k_proj.weight"))?,
                v: Proj::from_model(model, &format!("{p}.self_attn.v_proj.weight"))?,
                o: Proj::from_model(model, &format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: f32v(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: f32v(&format!("{p}.self_attn.k_norm.weight"))?,
                post_attn_norm: f32v(&format!("{p}.post_attention_layernorm.weight"))?,
                gate: Proj::from_model(model, &format!("{p}.mlp.gate_proj.weight"))?,
                up: Proj::from_model(model, &format!("{p}.mlp.up_proj.weight"))?,
                down: Proj::from_model(model, &format!("{p}.mlp.down_proj.weight"))?,
                idx: PROJ_NAMES.map(|w| {
                    let part = if w.len() == 1 { "self_attn" } else { "mlp" };
                    model.tensor_index(&format!("{p}.{part}.{w}_proj.weight"))
                }),
            });
        }
        let hidden = u("hidden_size", 0);
        let proj = match model.tensor_bytes("te.proj.config_json") {
            Ok(b) => {
                let pc: serde_json::Value =
                    serde_json::from_slice(b).map_err(|e| format!("te.proj.config_json: {e}"))?;
                let pu = |k: &str| pc[k].as_u64().unwrap_or(0) as usize;
                let (d_in, d_out) = (pu("d_in"), pu("d_out"));
                if d_in != hidden {
                    return Err(format!(
                        "te.proj expects a {d_in}-wide encoder, the packed one is {hidden}: \
                         the projection and the encoder come from different models"
                    ));
                }
                let mlp = match pc["mlp"].as_bool() {
                    Some(true) => Some(ProjMlp {
                        w0: f32v("te.proj.mlp.0.weight")?,
                        b0: f32v("te.proj.mlp.0.bias")?,
                        w2: f32v("te.proj.mlp.2.weight")?,
                        b2: f32v("te.proj.mlp.2.bias")?,
                        hidden: pu("mlp_hidden"),
                    }),
                    _ => None,
                };
                Some(ClipProj {
                    w: f32v("te.proj.W")?,
                    mean_in: f32v("te.proj.mean_in")?,
                    std_in: f32v("te.proj.std_in")?,
                    mean_out: f32v("te.proj.mean_out")?,
                    std_out: f32v("te.proj.std_out")?,
                    sink_out: f32v("te.proj.sink_out")?,
                    mlp,
                    d_in,
                    d_out,
                })
            }
            Err(_) => None,
        };
        let proj_vis = match (&proj, model.tensor_bytes("te.proj.vis.W").is_ok()) {
            (Some(base), true) => {
                let g = |n: &str| crate::dit::cmf_f32(model, n);
                Some(ClipProj {
                    w: g("te.proj.vis.W")?,
                    mean_in: g("te.proj.vis.mean_in")?,
                    std_in: g("te.proj.vis.std_in")?,
                    mean_out: g("te.proj.vis.mean_out")?,
                    std_out: g("te.proj.vis.std_out")?,
                    // vision rows never include token 0; the base sink is
                    // authoritative. Kept for struct uniformity.
                    sink_out: base.sink_out.clone(),
                    mlp: None,
                    d_in: base.d_in,
                    d_out: base.d_out,
                })
            }
            _ => None,
        };
        Ok(Self {
            model: model.clone(),
            embed: QTensor::from_model(model, "te.embed_tokens.weight")?,
            layers,
            final_norm: match cfg["final_norm"].as_bool() {
                Some(false) | None => None,
                Some(true) => Some(f32v("te.norm.weight")?),
            },
            proj,
            proj_vis,
            pool: Pool::from_env(),
            hidden,
            nh: u("num_attention_heads", 0),
            nkv: u("num_key_value_heads", 0),
            hd: u("head_dim", 128),
            theta: cfg["rope_theta"].as_f64().unwrap_or(5e6) as f32,
            eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6),
            exact_q8: false,
            dev_ops: 0,
            any_codec: false,
            chained: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Weight-only exact q8 projections (f32 activations; see
    /// `q8_exact_matmat`). Off by default, so every existing caller keeps
    /// its numbers; Z-Image turns it on.
    pub fn set_exact_q8(&mut self, on: bool) {
        self.exact_q8 = on;
    }

    /// Let the device run the stack whatever codecs its projections are in
    /// (q4tp, q8_row, q8_2f, f16, bf16, any mix). Off by default: the stack
    /// then goes to the device only where every projection is quantized (and
    /// on wgpu and Metal only in q4tp), and an encoder that keeps one matrix
    /// at 16 bits runs on the host as a whole.
    pub fn set_device_codecs(&mut self, on: bool) {
        self.any_codec = on;
    }

    /// How many of the encoder's layers the device ran in the last forward.
    pub fn device_layers(&self) -> usize {
        self.chained.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Route the named projections (`all`, or a comma list of
    /// `PROJ_NAMES`) through the device GEMM of their codec; the host
    /// kernels stay the fallback. Experiment knob (`CMF_ZIMAGE_TE_DEV` in the Z-Image pipeline, `ZC_TE_DEV` in examples/zimage_techeck.rs).
    pub fn set_device_ops(&mut self, spec: &str) {
        self.dev_ops = 0;
        for t in spec.split(',').map(str::trim) {
            if t == "all" {
                self.dev_ops = 0x7f;
            } else if let Some(i) = PROJ_NAMES.iter().position(|n| *n == t) {
                self.dev_ops |= 1 << i;
            }
        }
    }

    fn mm(&self, p: &Proj, which: usize, xs: &[f32], n: usize, out: &mut [f32], pool: Option<&Pool>) {
        if self.dev_ops & (1 << which) != 0 {
            if let Proj::Q(q) = p {
                if q.device_matmat(&xs[..n * q.cols()], n, &mut out[..n * q.rows()]) {
                    return;
                }
            }
        }
        if self.exact_q8 && q8_exact_matmat(p, xs, n, out, pool).is_some() {
            return;
        }
        // The projections kept at 16 bit (Z-Image: layer 6's down_proj,
        // the massive-activation layer) are F32 here, and `matmat` sends a
        // large F32 GEMM to the device whenever the device is on — the
        // cooperative f32 GEMM, which is tf32-class (vk2: it alone moved
        // the residual by 2.2e-4 at layer 6 and kept it there). The exact
        // mode keeps them on the host f32 GEMM (0.5 GFLOP at 22 tokens).
        if self.exact_q8 {
            if let Proj::F32 { w, rows, cols } = p {
                crate::fcd_ops::gemm_nt_host(xs, w, out, n, *cols, *rows, pool);
                return;
            }
        }
        p.matmat(xs, n, out, pool);
    }

    /// Per-head RMSNorm then split-half RoPE over the whole head, in
    /// place across a `[n, heads·hd]` buffer.
    fn norm_rope(&self, all: &mut [f32], n: usize, heads: usize, w: &[f32], pos: &[[f32; 3]]) {
        let hd = self.hd;
        let half = hd / 2;
        let pool = self.pool.as_deref();
        let ptr = SendPtr(all.as_mut_ptr());
        let work = |lo: usize, hi: usize| {
            for p in lo..hi {
                for h in 0..heads {
                    // SAFETY: workers own disjoint token ranges.
                    let x = unsafe { ptr.row((p * heads + h) * hd, hd) };
                    let ss = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hd as f64;
                    let inv = 1.0 / (ss + self.eps).sqrt();
                    for (d, &g) in x.iter_mut().zip(w) {
                        *d = (*d as f64 * inv) as f32 * g;
                    }
                    for i in 0..half {
                        let freq = 1.0 / self.theta.powf(2.0 * i as f32 / hd as f32);
                        // Qwen3-VL's interleaved MRoPE: the time axis by
                        // default, with height and width taking every
                        // third slot below 3·rope_dims. All three axes
                        // carry the same value on a text token, so this
                        // is `p` there whatever the slot.
                        let axis = if i < 60 && i % 3 == 1 {
                            1
                        } else if i < 60 && i % 3 == 2 {
                            2
                        } else {
                            0
                        };
                        let (s, c) = (pos[p][axis] * freq).sin_cos();
                        let (a, b) = (x[i], x[i + half]);
                        x[i] = a * c - b * s;
                        x[i + half] = a * s + b * c;
                    }
                }
            }
        };
        match pool {
            Some(pl) => pl.run_rows(n, &work),
            None => work(0, n),
        }
    }

    /// Causal attention of a long sequence as two GEMMs per head
    /// (`Q·Kᵀ`, masked row softmax, `P·V`) on the host GEMM — an
    /// image-conditioned prompt is ~1–4k tokens, where the per-pair dot
    /// loop above costs tens of seconds. Short prompts keep the loop (and
    /// its exact numbers).
    fn attention_gemm(&self, q_all: &[f32], k_all: &[f32], v_all: &[f32], n: usize, attn: &mut [f32]) {
        use crate::zimage::host_gemm;
        let (nh, nkv, hd) = (self.nh, self.nkv, self.hd);
        let hpk = nh / nkv;
        let pool = self.pool.as_deref();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut qh = vec![0f32; n * hd];
        let mut kh = vec![0f32; n * hd];
        let mut vt = vec![0f32; hd * n];
        let mut scores = vec![0f32; n * n];
        let mut oh = vec![0f32; n * hd];
        let mut kv_cur = usize::MAX;
        for hh in 0..nh {
            let kv = hh / hpk;
            for p in 0..n {
                for d in 0..hd {
                    qh[p * hd + d] = q_all[(p * nh + hh) * hd + d] * scale;
                }
            }
            if kv != kv_cur {
                kv_cur = kv;
                for p in 0..n {
                    kh[p * hd..(p + 1) * hd].copy_from_slice(&k_all[(p * nkv + kv) * hd..(p * nkv + kv + 1) * hd]);
                    for d in 0..hd {
                        vt[d * n + p] = v_all[(p * nkv + kv) * hd + d];
                    }
                }
            }
            host_gemm::gemm_nt(&qh, &kh, &mut scores, n, hd, n, pool);
            {
                let sp = SendPtr(scores.as_mut_ptr());
                let soft = |lo: usize, hi: usize| {
                    for r in lo..hi {
                        // SAFETY: workers own disjoint score rows.
                        let row = unsafe { sp.row(r * n, n) };
                        let (live, dead) = row.split_at_mut(r + 1);
                        let mx = live.iter().cloned().fold(f32::MIN, f32::max);
                        let mut den = 0f32;
                        for x in live.iter_mut() {
                            *x = (*x - mx).exp();
                            den += *x;
                        }
                        let inv = 1.0 / den;
                        for x in live.iter_mut() {
                            *x *= inv;
                        }
                        dead.fill(0.0);
                    }
                };
                match pool {
                    Some(pl) => pl.run_rows(n, &soft),
                    None => soft(0, n),
                }
            }
            host_gemm::gemm_nt(&scores, &vt, &mut oh, n, n, hd, pool);
            for p in 0..n {
                attn[(p * nh + hh) * hd..(p * nh + hh + 1) * hd].copy_from_slice(&oh[p * hd..(p + 1) * hd]);
            }
        }
    }

    /// Causal full-sequence forward. Returns `[n, hidden]` — the
    /// residual stream leaving the last layer, normed only if the
    /// config says the checkpoint has a final norm (H3's does not).
    pub fn encode(&self, ids: &[u32]) -> Vec<f32> {
        self.encode_with_images(ids, &[], &[], &[])
    }

    /// The 3-axis MRoPE position of every token.
    ///
    /// Text runs sequentially on all three axes; an image span pins the
    /// time axis and lays its merged grid out on the other two, and
    /// everything after it resumes from the grid's larger side rather
    /// than from the span's length. With no image the three axes are
    /// equal and this reduces to `0..n` — which is why the text-only
    /// path can ignore the interleave entirely.
    fn mrope_positions(&self, n: usize, spans: &[ImageSpan]) -> Vec<[f32; 3]> {
        let mut pos: Vec<[f32; 3]> = (0..n).map(|i| [i as f32; 3]).collect();
        let mut offset = 0i64;
        for sp in spans {
            let (start, end) = (sp.start, sp.start + sp.len);
            let len_max = sp.merged_h.max(sp.merged_w) as i64;
            let base = start as i64 + offset;
            for i in start..end {
                let k = i - start;
                pos[i] = [
                    base as f32,
                    (base + (k / sp.merged_w) as i64) as f32,
                    (base + (k % sp.merged_w) as i64) as f32,
                ];
            }
            let next = len_max + start as i64;
            for (j, p) in pos.iter_mut().enumerate().skip(end) {
                let v = (next + offset + (j - end) as i64) as f32;
                *p = [v; 3];
            }
            offset += len_max - sp.len as i64;
        }
        pos
    }

    /// The leading layers on the device's resident chain; returns how many
    /// ran (0: none, and `h` is untouched). A deepstack feature lands on
    /// the visual rows after its layer, so the stack is cut there and the
    /// addition done on the host between two runs of the chain.
    fn chain(
        &self,
        h: &mut [f32],
        n: usize,
        pos: &[[f32; 3]],
        deepstack: &[Vec<f32>],
        visual: &[usize],
        taps: &[usize],
        sink: &mut Vec<Vec<f32>>,
    ) -> usize {
        let hs = self.hidden;
        let half = self.hd / 2;
        let mapped = |p: &Proj| match p {
            Proj::Q(q) => q.mapped_device_gemm().map(|(_, i)| i),
            Proj::F32 { .. } => None,
        };
        let model = &self.model;
        let at = |p: &Proj, idx: Option<usize>| match p {
            Proj::F32 { .. } if self.any_codec => {
                use cortiq_core::TensorDtype as T;
                idx.filter(|&i| model.tensors.get(i).is_some_and(|e| matches!(e.dtype, T::F16 | T::Bf16)))
            }
            p => mapped(p),
        };
        let layers: Option<Vec<crate::gpu::TeChainLayer>> = self
            .layers
            .iter()
            .map(|l| {
                Some(crate::gpu::TeChainLayer {
                    q: at(&l.q, l.idx[0])?,
                    k: at(&l.k, l.idx[1])?,
                    v: at(&l.v, l.idx[2])?,
                    o: at(&l.o, l.idx[3])?,
                    gate: at(&l.gate, l.idx[4])?,
                    up: at(&l.up, l.idx[5])?,
                    down: at(&l.down, l.idx[6])?,
                    input_norm: &l.input_norm,
                    post_norm: &l.post_attn_norm,
                    q_norm: &l.q_norm,
                    k_norm: &l.k_norm,
                })
            })
            .collect();
        let Some(layers) = layers else { return 0 };
        // (cos, sin) of every row's rotation: `norm_rope`'s angles.
        let mut cs = Vec::with_capacity(n * half * 2);
        for p in pos.iter().take(n) {
            for i in 0..half {
                let freq = 1.0 / self.theta.powf(2.0 * i as f32 / self.hd as f32);
                let axis = if i < 60 && i % 3 == 1 {
                    1
                } else if i < 60 && i % 3 == 2 {
                    2
                } else {
                    0
                };
                let (sn, c) = (p[axis] * freq).sin_cos();
                cs.push(c);
                cs.push(sn);
            }
        }
        let inter = self.layers[0].gate.rows();
        let mut done = 0usize;
        // With taps, nothing past the last tapped layer runs.
        let end = taps.last().map_or(layers.len(), |&t| (t + 1).min(layers.len()));
        while done < end {
            // up to and including the next layer a deepstack feature follows
            let stop = if done < deepstack.len() { done + 1 } else { end };
            // the tapped layers of this run
            let mine: Vec<usize> = taps.iter().filter(|&&t| t >= done && t < stop).map(|&t| t - done).collect();
            let mut kept = vec![0f32; mine.len() * n * hs];
            let job = crate::gpu::TeChain {
                model,
                layers: &layers[done..stop],
                n,
                hidden: hs,
                heads: self.nh,
                kv_heads: self.nkv,
                head_dim: self.hd,
                inter,
                eps: self.eps as f32,
                cs: &cs,
                taps: &mine,
                any_codec: self.any_codec,
            };
            if !crate::gpu::te_chain(&job, h, &mut kept) {
                return done;
            }
            sink.extend(kept.chunks_exact((n * hs).max(1)).map(<[f32]>::to_vec));
            for li in done..stop {
                if let Some(f) = deepstack.get(li) {
                    for (k, &row) in visual.iter().enumerate() {
                        for c in 0..hs {
                            h[row * hs + c] += f[k * hs + c];
                        }
                    }
                }
            }
            done = stop;
        }
        done
    }

    /// Full forward with images. `embeds` replaces the token embedding
    /// at `[span.start, span.start + span.len)` with the vision tower's
    /// merged tokens; `deepstack[k]` is added at the visual positions
    /// after LM layer k — the first layers, not the vision layers the
    /// features were taken from.
    pub fn encode_with_images(
        &self,
        ids: &[u32],
        spans: &[ImageSpan],
        embeds: &[Vec<f32>],
        deepstack: &[Vec<f32>],
    ) -> Vec<f32> {
        self.encode_inner(ids, spans, embeds, deepstack, &[], &mut Vec::new())
    }

    /// Text-only forward that returns the residual stream leaving each
    /// layer in `taps` (0-based, ascending; before any final norm), in
    /// `taps` order — the hidden states an image DiT conditions on
    /// (Ideogram 4.6 concatenates 13 of them). The layers after the last
    /// tap are not run.
    pub fn encode_taps(&self, ids: &[u32], taps: &[usize]) -> Result<Vec<Vec<f32>>, String> {
        if taps.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("encode_taps: taps {taps:?} must be strictly ascending"));
        }
        match taps.last() {
            Some(&t) if t < self.layers.len() => {}
            Some(&t) => {
                return Err(format!("encode_taps: tap {t} but the file has {} layers", self.layers.len()))
            }
            None => return Ok(Vec::new()),
        }
        let mut sink = Vec::with_capacity(taps.len());
        self.encode_inner(ids, &[], &[], &[], taps, &mut sink);
        if sink.len() != taps.len() {
            return Err(format!("encode_taps: {} of {} taps captured", sink.len(), taps.len()));
        }
        Ok(sink)
    }

    fn encode_inner(
        &self,
        ids: &[u32],
        spans: &[ImageSpan],
        embeds: &[Vec<f32>],
        deepstack: &[Vec<f32>],
        taps: &[usize],
        sink: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let n = ids.len();
        // With taps, stop after the last tapped layer.
        let n_layers = taps.last().map_or(self.layers.len(), |&t| t + 1);
        let hs = self.hidden;
        let (nh, nkv, hd) = (self.nh, self.nkv, self.hd);
        let hpk = nh / nkv;
        let pool = self.pool.as_deref();
        let scale = 1.0 / (hd as f32).sqrt();

        let mut h = vec![0f32; n * hs];
        for (i, &id) in ids.iter().enumerate() {
            self.embed
                .row_f32(id as usize, &mut h[i * hs..(i + 1) * hs]);
        }
        for (sp, e) in spans.iter().zip(embeds) {
            h[sp.start * hs..(sp.start + sp.len) * hs].copy_from_slice(&e[..sp.len * hs]);
        }
        let pos = self.mrope_positions(n, spans);
        // Which rows a deepstack feature lands on, in span order.
        let visual: Vec<usize> = spans
            .iter()
            .flat_map(|s| s.start..s.start + s.len)
            .collect();
        let mut xn = vec![0f32; n * hs];
        let mut q_all = vec![0f32; n * nh * hd];
        let mut k_all = vec![0f32; n * nkv * hd];
        let mut v_all = vec![0f32; n * nkv * hd];
        let mut attn = vec![0f32; n * nh * hd];
        let mut proj = vec![0f32; n * hs];

        // `CMF_TE_TAPS=<dir>`: the residual after every layer and the
        // intermediates of every layer (parity work).
        let tap_dir = std::env::var("CMF_TE_TAPS").ok();
        let tap = |name: String, v: &[f32]| {
            if let Some(dir) = &tap_dir {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(
                    std::path::Path::new(dir).join(format!("{name}.f32")),
                    v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
                );
            }
        };
        // The stack on the card as one resident chain where the backend has
        // one: the stream goes up once, every layer's weights pass through
        // on their way to a GEMM, and nothing but the result comes back.
        // `CMF_TE_CHAIN=0` keeps the per-op path; the taps need it.
        let chained = if tap_dir.is_none()
            && std::env::var("CMF_TE_CHAIN").as_deref() != Ok("0")
            && crate::gpu::enabled_here()
            && crate::gpu::h3_chain_available()
        {
            self.chain(&mut h, n, &pos, deepstack, &visual, taps, sink)
        } else {
            0
        };
        self.chained.store(chained, std::sync::atomic::Ordering::Relaxed);
        for (li, layer) in self.layers.iter().enumerate().take(n_layers).skip(chained) {
            for (o, src) in xn.chunks_exact_mut(hs).zip(h.chunks_exact(hs)) {
                rms_norm_into(src, &layer.input_norm, self.eps, o);
            }
            self.mm(&layer.q, 0, &xn, n, &mut q_all, pool);
            self.mm(&layer.k, 1, &xn, n, &mut k_all, pool);
            self.mm(&layer.v, 2, &xn, n, &mut v_all, pool);
            self.norm_rope(&mut q_all, n, nh, &layer.q_norm, &pos);
            self.norm_rope(&mut k_all, n, nkv, &layer.k_norm, &pos);

            attn.fill(0.0);
            let ap = SendPtr(attn.as_mut_ptr());
            let heads = |lo: usize, hi: usize| {
                let mut row = vec![0f32; n];
                for hh in lo..hi {
                    let kv = hh / hpk;
                    for p in 0..n {
                        let qv = &q_all[(p * nh + hh) * hd..(p * nh + hh + 1) * hd];
                        for (j, r) in row[..=p].iter_mut().enumerate() {
                            let kvv = &k_all[(j * nkv + kv) * hd..(j * nkv + kv + 1) * hd];
                            *r = qv.iter().zip(kvv).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        }
                        let mx = row[..=p].iter().cloned().fold(f32::MIN, f32::max);
                        let mut den = 0f32;
                        for r in row[..=p].iter_mut() {
                            *r = (*r - mx).exp();
                            den += *r;
                        }
                        let inv = 1.0 / den;
                        // SAFETY: workers own disjoint head ranges, and
                        // one head's slice is disjoint per token.
                        let out = unsafe { ap.row((p * nh + hh) * hd, hd) };
                        for (j, &rw) in row[..=p].iter().enumerate() {
                            let vv = &v_all[(j * nkv + kv) * hd..(j * nkv + kv + 1) * hd];
                            let wgt = rw * inv;
                            for (o, &s) in out.iter_mut().zip(vv) {
                                *o += wgt * s;
                            }
                        }
                    }
                }
            };
            if n >= GEMM_ATTN_MIN {
                self.attention_gemm(&q_all, &k_all, &v_all, n, &mut attn);
            } else {
                match pool {
                    Some(pl) => pl.run_rows(nh, &heads),
                    None => heads(0, nh),
                }
            }

            tap(format!("layer{li}_q"), &q_all);
            tap(format!("layer{li}_attn"), &attn);
            self.mm(&layer.o, 3, &attn, n, &mut proj, pool);
            for (d, &v) in h.iter_mut().zip(&proj) {
                *d += v;
            }
            tap(format!("layer{li}_h_mid"), &h);

            for (o, src) in xn.chunks_exact_mut(hs).zip(h.chunks_exact(hs)) {
                rms_norm_into(src, &layer.post_attn_norm, self.eps, o);
            }
            let inter = layer.gate.rows();
            let mut g = vec![0f32; n * inter];
            let mut u = vec![0f32; n * inter];
            self.mm(&layer.gate, 4, &xn, n, &mut g, pool);
            self.mm(&layer.up, 5, &xn, n, &mut u, pool);
            tap(format!("layer{li}_gate"), &g);
            for (a, &b) in g.iter_mut().zip(&u) {
                *a = silu(*a) * b;
            }
            tap(format!("layer{li}_act"), &g);
            self.mm(&layer.down, 6, &g, n, &mut proj, pool);
            tap(format!("layer{li}_down"), &proj);
            for (d, &v) in h.iter_mut().zip(&proj) {
                *d += v;
            }
            tap(format!("layer{li}"), &h);
            if taps.contains(&li) {
                sink.push(h.clone());
            }
            if let Some(f) = deepstack.get(li) {
                for (k, &row) in visual.iter().enumerate() {
                    for c in 0..hs {
                        h[row * hs + c] += f[k * hs + c];
                    }
                }
            }
        }
        if let Some(w) = &self.final_norm {
            let mut out = vec![0f32; n * hs];
            for (o, src) in out.chunks_exact_mut(hs).zip(h.chunks_exact(hs)) {
                rms_norm_into(src, w, self.eps, o);
            }
            return out;
        }
        // A ClipProj file makes this a STAND-IN encoder: the stream
        // leaving the tap is in the small model's space and the DiT
        // never sees it raw.
        // `CMF_CP_DUMP=<path>`: the RAW tapped hidden state, before the
        // projection — one side of a (student, teacher) pair a refit
        // regresses on. Same [u64 n][u64 width] + f32 rows framing as
        // CMF_TE_DUMP, so one reader serves both.
        if let (Ok(path), Some(_)) = (std::env::var("CMF_CP_DUMP"), &self.proj) {
            let mut b = Vec::with_capacity(16 + h.len() * 4);
            b.extend_from_slice(&(n as u64).to_le_bytes());
            b.extend_from_slice(&(self.hidden as u64).to_le_bytes());
            for v in &h {
                b.extend_from_slice(&v.to_le_bytes());
            }
            if let Err(e) = std::fs::write(&path, &b) {
                tracing::warn!("CMF_CP_DUMP {path}: {e}");
            } else {
                eprintln!("cp dump: {n} tokens x {} -> {path}", self.hidden);
            }
        }
        match &self.proj {
            Some(p) => {
                let mut out = p.apply(&h, n, self.pool.as_deref());
                // Vision rows go through their own map when the file
                // ships one: gather span rows, project, scatter back.
                if let Some(pv) = &self.proj_vis {
                    if !visual.is_empty() {
                        let (din, dout) = (pv.d_in, pv.d_out);
                        let mut hv = Vec::with_capacity(visual.len() * din);
                        for &r in &visual {
                            hv.extend_from_slice(&h[r * din..(r + 1) * din]);
                        }
                        let ov = pv.apply_inner(&hv, visual.len(), self.pool.as_deref(), false);
                        for (i, &r) in visual.iter().enumerate() {
                            out[r * dout..(r + 1) * dout]
                                .copy_from_slice(&ov[i * dout..(i + 1) * dout]);
                        }
                    }
                }
                out
            }
            None => h,
        }
    }

    /// Width of what `encode` returns — the DiT's conditioning width,
    /// which is the projection's output when one is packed and the
    /// encoder's own hidden size otherwise.
    pub fn out_hidden(&self) -> usize {
        self.proj.as_ref().map_or(self.hidden, |p| p.d_out)
    }
}

// ── Exact q8 projections (Z-Image, B2) ───────────────────────────────
//
// The default CPU q8 matmat quantizes the ACTIVATIONS to int8 too (the
// a8w8 / SDOT contract). For the Z-Image caption that costs a factor of
// three in accuracy: h_m2 rel 1.35e-2 against the fp32 oracle, against
// 4.1e-3 weight-only (and 8.7e-3 for diffusers bf16). The exact scalar
// path (`CMF_SDOT=0`) gets 4.1e-3 but is 7× slower (3.2 s for 22
// tokens). This kernel is weight-only exact AND fast: f32 activations
// pre-multiplied by the q8_2f column field, int8 rows widened to f32 in
// registers, f32 FMA, the row scale applied once per output
// (x86_64 AVX2+FMA; elsewhere the caller keeps the default path).

/// `Some(())` when `p` is a q8_row / q8_2f weight the fast exact kernel
/// handled; `None` = run the default `matmat`.
fn q8_exact_matmat(p: &Proj, xs: &[f32], n: usize, out: &mut [f32], pool: Option<&Pool>) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::qtensor::QTensor;
        use cortiq_core::TensorDtype as T;
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return None;
        }
        let Proj::Q(QTensor::Mapped { model, idx, dtype, rows, cols, row_scale, col_field, .. }) = p else {
            return None;
        };
        if !matches!(dtype, T::Q8_2f | T::Q8Row) || row_scale.len() != *rows {
            return None;
        }
        let (rows, cols) = (*rows, *cols);
        let bytes = model.entry_bytes(&model.tensors[*idx]);
        if bytes.len() < rows * cols || xs.len() < n * cols || out.len() < n * rows {
            return None;
        }
        // x' = x ⊙ col_field (q8_2f), so w·x = rs · Σ q·x'.
        let xs2: Vec<f32> = if *dtype == T::Q8_2f && col_field.len() == cols {
            xs[..n * cols].chunks_exact(cols).flat_map(|r| r.iter().zip(col_field).map(|(a, c)| a * c)).collect()
        } else {
            xs[..n * cols].to_vec()
        };
        let q = &bytes[..rows * cols];
        let op = SendPtr(out.as_mut_ptr());
        let work = |lo: usize, hi: usize| {
            for o in lo..hi {
                let wrow = &q[o * cols..(o + 1) * cols];
                let mut b0 = 0;
                while b0 < n {
                    let nb = (n - b0).min(4);
                    let mut acc = [0f32; 4];
                    // SAFETY: AVX2+FMA checked above; slices sized above.
                    unsafe { q8_dot4(wrow, &xs2[b0 * cols..], cols, nb, &mut acc) };
                    for (k, a) in acc.iter().take(nb).enumerate() {
                        // SAFETY: each (token, row) cell has one writer.
                        unsafe { op.row((b0 + k) * rows + o, 1)[0] = a * row_scale[o] };
                    }
                    b0 += nb;
                }
            }
        };
        match pool {
            Some(pl) => pl.run_rows(rows, &work),
            None => work(0, rows),
        }
        Some(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (p, xs, n, out, pool);
        None
    }
}

/// Σ_j w[j]·x_k[j] for up to 4 activation rows x_k = xs[k·cols..].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_dot4(w: &[u8], xs: &[f32], cols: usize, nb: usize, acc: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    unsafe {
        let mut a = [_mm256_setzero_ps(); 4];
        let wp = w.as_ptr() as *const i8;
        let xp = xs.as_ptr();
        let mut j = 0;
        while j + 8 <= cols {
            let wi = _mm_loadl_epi64(wp.add(j) as *const __m128i);
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi));
            for k in 0..4 {
                if k < nb {
                    a[k] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp.add(k * cols + j)), a[k]);
                }
            }
            j += 8;
        }
        for k in 0..nb {
            let v = a[k];
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_hadd_ps(s, s);
            let s = _mm_hadd_ps(s, s);
            let mut t = _mm_cvtss_f32(s);
            for jj in j..cols {
                t += (w[jj] as i8) as f32 * *xp.add(k * cols + jj);
            }
            acc[k] = t;
        }
    }
}

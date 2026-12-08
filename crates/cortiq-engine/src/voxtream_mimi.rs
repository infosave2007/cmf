//! Kyutai's Mimi codec as VoXtream3 uses it: a one-shot encoder for the
//! voice prompt (24 kHz audio → 32 codes a 80 ms frame) and a streaming
//! decoder for the generated frames (semantic code + 256-d acoustic latent →
//! 1920 samples).
//!
//! Layout is time-major (`[T][C]`) throughout; convolutions run as matrix
//! products (im2col for the causal convolutions, a product then overlap-add
//! for the transposed ones). The reference is moshi 0.2.13
//! (`modules/{conv,seanet,transformer,resample}.py`,
//! `quantization/{vq,core_vq}.py`, `models/compression.py`) at f32.

use crate::host_gemm::gemm_nt;
use crate::pool::Pool;
use crate::voxtream::{Lin, Table, par_add, par_map, par_rows};
use cortiq_core::CmfModel;
use std::sync::Arc;

const C: usize = 512;
const HEADS: usize = 8;
const HD: usize = 64;
/// Decoder transformer context (positions at 25 Hz).
const CONTEXT: usize = 250;

fn load_f32(model: &Arc<CmfModel>, name: &str) -> Result<Vec<f32>, String> {
    Ok(Table::load(model, name)?.all())
}

fn shape(model: &Arc<CmfModel>, name: &str) -> Result<Vec<usize>, String> {
    model.tensor(name).map(|e| e.shape.clone()).ok_or_else(|| format!("mimi: no tensor {name}"))
}

fn elu(x: &mut [f32], pool: Option<&Pool>) {
    par_map(pool, x, &|v| if v < 0.0 { v.exp_m1() } else { v });
}

/// Causal Conv1d: weight `[out][in·k]` (row `o`, column `i·k + j`).
struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
}

impl Conv {
    fn load(model: &Arc<CmfModel>, name: &str, stride: usize) -> Result<Self, String> {
        let s = shape(model, &format!("{name}.weight"))?;
        let b = if model.tensor(&format!("{name}.bias")).is_some() { load_f32(model, &format!("{name}.bias"))? } else { vec![0.0; s[0]] };
        Ok(Self { w: load_f32(model, &format!("{name}.weight"))?, b, cout: s[0], cin: s[1], k: s[2], stride })
    }
    /// Left context the convolution keeps.
    fn pad(&self) -> usize {
        self.k - self.stride
    }
    /// `xx` = `[pad + T][cin]` (context first); returns `[T / stride][cout]`.
    fn run(&self, xx: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let rows = xx.len() / self.cin;
        let t_out = (rows - self.pad()) / self.stride;
        let kk = self.cin * self.k;
        let mut y = vec![0f32; t_out * self.cout];
        if self.k == 1 && self.stride == 1 {
            // A 1×1 convolution is the product itself.
            gemm_nt(&xx[..t_out * kk], &self.w, &mut y, t_out, kk, self.cout, pool);
        } else {
            let mut col = vec![0f32; t_out * kk];
            par_rows(pool, &mut col, kk, &|t, dst| {
                for j in 0..self.k {
                    let src = &xx[(t * self.stride + j) * self.cin..(t * self.stride + j + 1) * self.cin];
                    for (i, &v) in src.iter().enumerate() {
                        dst[i * self.k + j] = v;
                    }
                }
            });
            gemm_nt(&col, &self.w, &mut y, t_out, kk, self.cout, pool);
        }
        par_rows(pool, &mut y, self.cout, &|_, row| {
            for (v, b) in row.iter_mut().zip(&self.b) {
                *v += b;
            }
        });
        y
    }
}

/// Streaming state of one causal convolution: the last `pad` input rows.
struct ConvState {
    prev: Vec<f32>,
}

impl ConvState {
    fn new(c: &Conv) -> Self {
        Self { prev: vec![0.0; c.pad() * c.cin] }
    }
    fn step(&mut self, c: &Conv, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let mut xx = Vec::with_capacity(self.prev.len() + x.len());
        xx.extend_from_slice(&self.prev);
        xx.extend_from_slice(x);
        let y = c.run(&xx, pool);
        let keep = self.prev.len();
        self.prev.copy_from_slice(&xx[xx.len() - keep..]);
        y
    }
}

/// Transposed Conv1d (groups 1): weight kept as `[out·k][in]`.
struct ConvT {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
}

impl ConvT {
    fn load(model: &Arc<CmfModel>, name: &str, stride: usize) -> Result<Self, String> {
        let s = shape(model, &format!("{name}.weight"))?;
        let (cin, cout, k) = (s[0], s[1], s[2]);
        let w = load_f32(model, &format!("{name}.weight"))?;
        let mut wt = vec![0f32; cout * k * cin];
        for i in 0..cin {
            for o in 0..cout {
                for j in 0..k {
                    wt[(o * k + j) * cin + i] = w[(i * cout + o) * k + j];
                }
            }
        }
        Ok(Self { w: wt, b: load_f32(model, &format!("{name}.bias"))?, cin, cout, k, stride })
    }
    /// Streaming overlap-add: `partial` = `[k − stride][cout]`, no bias.
    fn step(&self, x: &[f32], partial: &mut [f32], pool: Option<&Pool>) -> Vec<f32> {
        let t = x.len() / self.cin;
        let (k, s, co) = (self.k, self.stride, self.cout);
        let mut prod = vec![0f32; t * co * k];
        gemm_nt(x, &self.w, &mut prod, t, self.cin, co * k, pool);
        let full = t * s + k - s;
        let mut y = vec![0f32; full * co];
        // Overlap-add: output rows overlap across input steps, output
        // channels never do — split the channels.
        let yp = crate::pool::SendMutT::new(y.as_mut_ptr());
        crate::voxtream::par_blocks(pool, co, t * k, &|o0, o1| {
            for ti in 0..t {
                for o in o0..o1 {
                    for j in 0..k {
                        // SAFETY: channel o is this block's alone.
                        unsafe { *yp.at((ti * s + j) * co + o) += prod[ti * co * k + o * k + j] };
                    }
                }
            }
        });
        for (v, p) in y.iter_mut().zip(partial.iter()) {
            *v += p;
        }
        partial.copy_from_slice(&y[t * s * co..]);
        y.truncate(t * s * co);
        par_rows(pool, &mut y, co, &|_, row| {
            for (v, b) in row.iter_mut().zip(&self.b) {
                *v += b;
            }
        });
        y
    }
}

/// SEANet residual block: `x + conv1x1(elu(conv3(elu(x))))`.
struct Res {
    c1: Conv,
    c2: Conv,
}

struct ResState {
    s1: ConvState,
}

impl Res {
    fn load(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        Ok(Self { c1: Conv::load(model, &format!("{name}.block.1"), 1)?, c2: Conv::load(model, &format!("{name}.block.3"), 1)? })
    }
    fn step(&self, st: &mut ResState, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let mut h = x.to_vec();
        elu(&mut h, pool);
        let mut h = st.s1.step(&self.c1, &h, pool);
        elu(&mut h, pool);
        let mut h = self.c2.run(&h, pool);
        par_add(pool, &mut h, x);
        h
    }
}

/// One Mimi transformer layer (pre-LayerNorm, RoPE, GELU MLP; layer scales
/// folded into `out_proj` / `linear2`).
struct TfLayer {
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    n2w: Vec<f32>,
    n2b: Vec<f32>,
    in_proj: Lin,
    out_proj: Lin,
    l1: Lin,
    l2: Lin,
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    for (xr, or) in x.chunks(C).zip(out.chunks_mut(C)) {
        let mean = xr.iter().sum::<f32>() / C as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / C as f32;
        let r = 1.0 / (var + 1e-5).sqrt();
        for i in 0..C {
            or[i] = (xr[i] - mean) * r * w[i] + b[i];
        }
    }
}

/// RoPE angles of Mimi (max period 10000, interleaved pairs).
fn rope(v: &mut [f32], pos: usize) {
    for h in 0..HEADS {
        let x = &mut v[h * HD..(h + 1) * HD];
        for i in 0..HD / 2 {
            let f = (-(10000f32.ln()) * 2.0 * i as f32 / HD as f32).exp();
            let a = pos as f32 * f;
            let (s, c) = (a as f64).sin_cos();
            let (s, c) = (s as f32, c as f32);
            let (r, im) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = r * c - im * s;
            x[2 * i + 1] = r * s + im * c;
        }
    }
}

struct Transformer {
    layers: Vec<TfLayer>,
}

/// Decoder transformer state: per layer a key/value ring, and the next
/// absolute position.
struct TfState {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    cap: usize,
    pos: usize,
}

impl Transformer {
    fn load(model: &Arc<CmfModel>, side: &str) -> Result<Self, String> {
        let mut layers = Vec::new();
        for l in 0..8 {
            let p = format!("mimi.{side}_tf.{l}");
            layers.push(TfLayer {
                n1w: load_f32(model, &format!("{p}.norm1.weight"))?,
                n1b: load_f32(model, &format!("{p}.norm1.bias"))?,
                n2w: load_f32(model, &format!("{p}.norm2.weight"))?,
                n2b: load_f32(model, &format!("{p}.norm2.bias"))?,
                in_proj: Lin::load(model, &format!("{p}.in_proj"))?,
                out_proj: Lin::load(model, &format!("{p}.out_proj"))?,
                l1: Lin::load(model, &format!("{p}.linear1"))?,
                l2: Lin::load(model, &format!("{p}.linear2"))?,
            });
        }
        Ok(Self { layers })
    }

    fn state(&self, cap: usize) -> TfState {
        TfState { k: vec![vec![0f32; HEADS * cap * HD]; 8], v: vec![vec![0f32; HEADS * cap * HD]; 8], cap, pos: 0 }
    }

    /// Run `t` new positions. Key `k` is visible to query `q` when
    /// `lo(q) ≤ k ≤ q`: the streaming decoder's per-call window (`lo(q)` =
    /// end of q's two-position call − 249) or the encoder's plain window.
    fn run(&self, x: &mut [f32], st: &mut TfState, lo: &(dyn Fn(usize) -> usize + Sync), pool: Option<&Pool>) {
        let t = x.len() / C;
        let base = st.pos;
        let cap = st.cap;
        let mut h = vec![0f32; t * C];
        let mut att = vec![0f32; t * C];
        let scale = 1.0 / (HD as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            layer_norm(x, &l.n1w, &l.n1b, &mut h);
            let mut qkv = l.in_proj.apply(&h, t, pool);
            for j in 0..t {
                let row = &mut qkv[j * 3 * C..(j + 1) * 3 * C];
                rope(&mut row[..C], base + j);
                rope(&mut row[C..2 * C], base + j);
                for hh in 0..HEADS {
                    let slot = (base + j) % cap;
                    st.k[li][(hh * cap + slot) * HD..][..HD].copy_from_slice(&row[C + hh * HD..C + (hh + 1) * HD]);
                    st.v[li][(hh * cap + slot) * HD..][..HD].copy_from_slice(&row[2 * C + hh * HD..2 * C + (hh + 1) * HD]);
                }
            }
            let (kk, vv) = (&st.k[li], &st.v[li]);
            let ap = crate::pool::SendMutT::new(att.as_mut_ptr());
            let q = &qkv;
            crate::host_gemm::run_tasks(pool, t * HEADS, &|task| {
                let (j, hh) = (task / HEADS, task % HEADS);
                let qp = base + j;
                let qv = &q[j * 3 * C + hh * HD..][..HD];
                let first = lo(qp);
                let mut sc = Vec::with_capacity(qp + 1 - first);
                let mut mx = f32::NEG_INFINITY;
                for kp in first..=qp {
                    let kr = &kk[(hh * cap + kp % cap) * HD..][..HD];
                    let d: f32 = qv.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(d);
                    sc.push(d);
                }
                let mut sum = 0f32;
                for v in sc.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let out = unsafe { std::slice::from_raw_parts_mut(ap.at(j * C + hh * HD), HD) };
                out.fill(0.0);
                for (kp, p) in (first..=qp).zip(&sc) {
                    let vr = &vv[(hh * cap + kp % cap) * HD..][..HD];
                    let w = p / sum;
                    for (o, a) in out.iter_mut().zip(vr) {
                        *o += w * a;
                    }
                }
            });
            let o = l.out_proj.apply(&att, t, pool);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += b;
            }
            layer_norm(x, &l.n2w, &l.n2b, &mut h);
            let mut f = l.l1.apply(&h, t, pool);
            for v in f.iter_mut() {
                *v = crate::inference::gelu_erf(*v);
            }
            let o = l.l2.apply(&f, t, pool);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += b;
            }
        }
        st.pos = base + t;
    }
}

/// The SEANet decoder stages: (transposed conv, stride), residual block.
const DEC_STAGES: [(usize, usize, usize); 4] = [(2, 3, 8), (5, 6, 6), (8, 9, 5), (11, 12, 4)];
/// The SEANet encoder stages: residual block, (conv, stride).
const ENC_STAGES: [(usize, usize, usize); 4] = [(1, 3, 4), (4, 6, 5), (7, 9, 6), (10, 12, 8)];

pub struct Mimi {
    sem_decoded: Table,
    rest_out: Vec<f32>,
    latent_scale: f32,
    upsample: Vec<f32>,
    dec_tf: Transformer,
    dec_in: Conv,
    dec_up: Vec<(ConvT, Res)>,
    dec_out: Conv,
    // Encoder.
    enc_in: Conv,
    enc_down: Vec<(Res, Conv)>,
    enc_out: Conv,
    enc_tf: Transformer,
    downsample: Conv,
    first_in: Vec<f32>,
    first_cb: Vec<f32>,
    rest_in: Vec<f32>,
    rest_cb: Table,
}

/// Streaming decoder state (reset per utterance).
pub struct DecState {
    up_partial: Vec<f32>,
    tf: TfState,
    s_in: ConvState,
    s_up: Vec<(Vec<f32>, ResState)>,
    s_out: ConvState,
}

impl Mimi {
    pub fn from_model(model: &Arc<CmfModel>, latent_scale: f32) -> Result<Self, String> {
        let mut dec_up = Vec::new();
        for (ct, rb, s) in DEC_STAGES {
            dec_up.push((ConvT::load(model, &format!("mimi.decoder.model.{ct}"), s)?, Res::load(model, &format!("mimi.decoder.model.{rb}"))?));
        }
        let mut enc_down = Vec::new();
        for (rb, cv, s) in ENC_STAGES {
            enc_down.push((Res::load(model, &format!("mimi.encoder.model.{rb}"))?, Conv::load(model, &format!("mimi.encoder.model.{cv}"), s)?));
        }
        let ds_w = load_f32(model, "mimi.downsample")?;
        Ok(Self {
            sem_decoded: Table::load(model, "mimi.rvq_first.decoded")?,
            rest_out: load_f32(model, "mimi.rvq_rest.output_proj")?,
            latent_scale,
            upsample: load_f32(model, "mimi.upsample")?,
            dec_tf: Transformer::load(model, "decoder")?,
            dec_in: Conv::load(model, "mimi.decoder.model.0", 1)?,
            dec_up,
            dec_out: Conv::load(model, "mimi.decoder.model.14", 1)?,
            enc_in: Conv::load(model, "mimi.encoder.model.0", 1)?,
            enc_down,
            enc_out: Conv::load(model, "mimi.encoder.model.14", 1)?,
            enc_tf: Transformer::load(model, "encoder")?,
            downsample: Conv { w: ds_w, b: vec![0.0; C], cin: C, cout: C, k: 4, stride: 2 },
            first_in: load_f32(model, "mimi.rvq_first.input_proj")?,
            first_cb: load_f32(model, "mimi.rvq_first.codebook")?,
            rest_in: load_f32(model, "mimi.rvq_rest.input_proj")?,
            rest_cb: Table::load(model, "mimi.rvq_rest.codebooks")?,
        })
    }

    /// A fresh decoder for up to `chunk` frames a call.
    pub fn decoder(&self, chunk: usize) -> DecState {
        DecState {
            up_partial: vec![0.0; 2 * C],
            tf: self.dec_tf.state(CONTEXT + 2 * chunk.max(1)),
            s_in: ConvState::new(&self.dec_in),
            s_up: self.dec_up.iter().map(|(ct, rb)| (vec![0f32; (ct.k - ct.stride) * ct.cout], ResState { s1: ConvState::new(&rb.c1) })).collect(),
            s_out: ConvState::new(&self.dec_out),
        }
    }

    /// Decode frames given as (semantic code, 256-d acoustic latent):
    /// 1920 samples each.
    pub fn decode(&self, st: &mut DecState, frames: &[(u32, Vec<f32>)], pool: Option<&Pool>) -> Vec<f32> {
        let n = frames.len();
        // 512-d frame latents at 12.5 Hz.
        let mut z = vec![0f32; n * C];
        for (f, (sem, lat)) in frames.iter().enumerate() {
            let dst = &mut z[f * C..(f + 1) * C];
            self.sem_decoded.add_row((*sem).min(2047) as usize, 1.0, dst);
            for (o, d) in dst.iter_mut().enumerate() {
                let w = &self.rest_out[o * 256..(o + 1) * 256];
                *d += self.latent_scale * w.iter().zip(lat).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        // Depthwise transposed upsample ×2 (k 4).
        let mut x = vec![0f32; 2 * n * C];
        for f in 0..n {
            let mut full = vec![0f32; 4 * C];
            for c in 0..C {
                for j in 0..4 {
                    full[j * C + c] = z[f * C + c] * self.upsample[c * 4 + j];
                }
            }
            for i in 0..2 * C {
                full[i] += st.up_partial[i];
            }
            st.up_partial.copy_from_slice(&full[2 * C..]);
            x[2 * f * C..(2 * f + 2) * C].copy_from_slice(&full[..2 * C]);
        }
        // Transformer: a two-position call's window ends at its odd position.
        let lo = |q: usize| (q | 1).saturating_sub(CONTEXT - 1);
        self.dec_tf.run(&mut x, &mut st.tf, &lo, pool);
        // SEANet decoder.
        let mut h = st.s_in.step(&self.dec_in, &x, pool);
        for ((ct, rb), (partial, rs)) in self.dec_up.iter().zip(st.s_up.iter_mut()) {
            elu(&mut h, pool);
            let y = ct.step(&h, partial, pool);
            h = rb.step(rs, &y, pool);
        }
        elu(&mut h, pool);
        st.s_out.step(&self.dec_out, &h, pool)
    }

    /// Encode 24 kHz audio to codes `[32][T]`, T = ⌈n / 1920⌉.
    pub fn encode(&self, wav: &[f32], pool: Option<&Pool>) -> Vec<Vec<u32>> {
        let t = wav.len().div_ceil(1920).max(1);
        let mut x = wav.to_vec();
        x.resize(t * 1920, 0.0);
        let causal = |c: &Conv, x: &[f32], pool| {
            let mut xx = vec![0f32; c.pad() * c.cin];
            xx.extend_from_slice(x);
            c.run(&xx, pool)
        };
        let mut h = causal(&self.enc_in, &x, pool);
        for (rb, cv) in &self.enc_down {
            let mut st = ResState { s1: ConvState::new(&rb.c1) };
            let r = rb.step(&mut st, &h, pool);
            let mut r = r;
            elu(&mut r, pool);
            h = causal(cv, &r, pool);
        }
        elu(&mut h, pool);
        let mut h = causal(&self.enc_out, &h, pool);
        let mut st = self.enc_tf.state(2 * t + 1);
        let lo = |q: usize| q.saturating_sub(CONTEXT - 1);
        self.enc_tf.run(&mut h, &mut st, &lo, pool);
        // Downsample 25 → 12.5 Hz, replicate padding.
        let mut xx = Vec::with_capacity((2 + 2 * t) * C);
        xx.extend_from_slice(&h[..C]);
        xx.extend_from_slice(&h[..C]);
        xx.extend_from_slice(&h);
        let z = self.downsample.run(&xx, pool);
        // Split RVQ.
        let mut codes = vec![vec![0u32; t]; 32];
        let proj = |w: &[f32]| {
            let mut u = vec![0f32; t * 256];
            gemm_nt(&z, w, &mut u, t, C, 256, pool);
            u
        };
        let u0 = proj(&self.first_in);
        let first = nearest(&u0, &self.first_cb, t, pool);
        codes[0] = first.iter().map(|&c| c as u32).collect();
        let mut u = proj(&self.rest_in);
        let mut cb = vec![0f32; 2048 * 256];
        for k in 0..31 {
            par_rows(pool, &mut cb, 256, &|r, row| {
                row.fill(0.0);
                self.rest_cb.add_row(k * 2048 + r, 1.0, row);
            });
            let best = nearest(&u, &cb, t, pool);
            for (j, &c) in best.iter().enumerate() {
                codes[k + 1][j] = c as u32;
                for i in 0..256 {
                    u[j * 256 + i] -= cb[c * 256 + i];
                }
            }
        }
        codes
    }
}

/// Index of the nearest codebook row (L2) for each of `t` vectors.
fn nearest(u: &[f32], cb: &[f32], t: usize, pool: Option<&Pool>) -> Vec<usize> {
    let n = cb.len() / 256;
    let mut dots = vec![0f32; t * n];
    gemm_nt(u, cb, &mut dots, t, 256, n, pool);
    let mut norms = vec![0f32; n];
    par_rows(pool, &mut norms, 1, &|c, v| v[0] = cb[c * 256..(c + 1) * 256].iter().map(|v| v * v).sum());
    let mut best = vec![0usize; t];
    let bp = crate::pool::SendMutT::new(best.as_mut_ptr());
    crate::voxtream::par_blocks(pool, t, n, &|lo, hi| {
        for j in lo..hi {
            let mut b = (f32::INFINITY, 0usize);
            for (c, nn) in norms.iter().enumerate() {
                let d = nn - 2.0 * dots[j * n + c];
                if d < b.0 {
                    b = (d, c);
                }
            }
            // SAFETY: entry j is this block's alone.
            unsafe { *bp.at(j) = b.1 };
        }
    });
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// Direct causal convolution: `y[t][o] = b[o] + Σ_i Σ_j w[o][i·k + j] · x[t·s + j][i]`.
    fn naive(c: &Conv, xx: &[f32]) -> Vec<f32> {
        let t_out = (xx.len() / c.cin - c.pad()) / c.stride;
        let mut y = vec![0f32; t_out * c.cout];
        for t in 0..t_out {
            for o in 0..c.cout {
                let mut acc = c.b[o];
                for i in 0..c.cin {
                    for j in 0..c.k {
                        acc += c.w[o * c.cin * c.k + i * c.k + j] * xx[(t * c.stride + j) * c.cin + i];
                    }
                }
                y[t * c.cout + o] = acc;
            }
        }
        y
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn conv_paths_match_the_direct_sum() {
        let pool = Pool::new(3);
        // A 1×1 convolution (no im2col) and a strided one wide enough for
        // the pooled im2col, each with and without the pool.
        for (cin, cout, k, stride, t) in [(48, 40, 1, 1, 50), (64, 24, 4, 2, 600)] {
            let c = Conv { w: noise(cout * cin * k, 1), b: noise(cout, 2), cin, cout, k, stride };
            let xx = noise((c.pad() + t * stride) * cin, 3);
            let want = naive(&c, &xx);
            close(&c.run(&xx, None), &want);
            close(&c.run(&xx, Some(&pool)), &want);
        }
    }

    #[test]
    fn transposed_conv_streams_in_any_chunks() {
        let pool = Pool::new(3);
        let (cin, cout, k, stride) = (32, 96, 8, 4);
        let ct = ConvT { w: noise(cout * k * cin, 4), b: noise(cout, 5), cin, cout, k, stride };
        let x = noise(6 * cin, 6);
        let mut whole_partial = vec![0f32; (k - stride) * cout];
        let whole = ct.step(&x, &mut whole_partial, Some(&pool));
        let mut partial = vec![0f32; (k - stride) * cout];
        let mut steps = Vec::new();
        for t in 0..6 {
            steps.extend(ct.step(&x[t * cin..(t + 1) * cin], &mut partial, None));
        }
        close(&whole, &steps);
        close(&whole_partial, &partial);
    }
}

//! MiniCPM-o 5.5 Token2wav: offline and incremental conditional flow matching.
//!
//! The two classifier-free guidance lanes share GEMMs and time embeddings,
//! but not attention or convolution history. Frames are contiguous [time, 80]
//! here, rather than the [batch, 80, time] used by the reference solver.

use crate::{
    host_gemm::gemm_nt_auto,
    inference::{gelu_tanh, silu},
    onevision2::{attend_host, layer_norm_rows},
    pool::Pool,
    sampler::SplitMix64,
    voxtream::{par_map, par_rows},
};
use cortiq_core::{CmfModel, types::TensorDtype};
use std::{borrow::Cow, sync::Arc};

mod stream;
pub use stream::FlowStream;

const MEL: usize = 80;
const D: usize = 512;
const HD: usize = 64;
const HEADS: usize = D / HD;
const FREQ: usize = 256;
const BLOCKS: usize = 16;
const STEPS: usize = 10;
const CFG: f32 = 0.7;
const MAX_FRAMES: usize = 30_000;

type Weights<'a> = Cow<'a, [f32]>;

fn tensor<'a>(model: &'a CmfModel, key: &str, shape: &[usize]) -> Result<Weights<'a>, String> {
    let name = format!("token2wav.flow.decoder.estimator.{key}");
    let t = model
        .tensor(&name)
        .ok_or_else(|| format!("MiniCPM-o flow: missing {name}"))?;
    if t.dtype != TensorDtype::F32
        || t.shape != shape
        || t.nbytes != (4 * shape.iter().product::<usize>()) as u64
    {
        return Err(format!(
            "MiniCPM-o flow: expected {name} F32 {shape:?}, got {:?} {:?}",
            t.dtype, t.shape
        ));
    }
    // Keep stable mmap addresses: the GEMM backend can reuse device weights
    // across all ten Euler steps and subsequent utterances.
    let raw = model.entry_bytes(t);
    if cfg!(target_endian = "little") {
        // SAFETY: every f32 bit pattern is valid; align_to returns only
        // aligned elements, borrowed immutably for the model's lifetime.
        let (prefix, data, tail) = unsafe { raw.align_to::<f32>() };
        if prefix.is_empty() && tail.is_empty() {
            return Ok(Cow::Borrowed(data));
        }
    }
    Ok(Cow::Owned(
        raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    ))
}

struct Linear<'a> {
    w: Weights<'a>,
    b: Weights<'a>,
}

impl<'a> Linear<'a> {
    fn load(m: &'a CmfModel, key: &str, shape: &[usize]) -> Result<Self, String> {
        Ok(Self {
            w: tensor(m, &format!("{key}.weight"), shape)?,
            b: tensor(m, &format!("{key}.bias"), &[shape[0]])?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        self.apply_with(x, out, pool, |v| v);
    }

    // Fold the activation into the bias pass, avoiding another full scan
    // and worker rendezvous for every MLP in every flow step.
    fn apply_with(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>, f: impl Fn(f32) -> f32 + Sync) {
        let cols = self.b.len();
        let k = self.w.len() / cols;
        let rows = x.len() / k;
        assert_eq!(out.len(), rows * cols);
        gemm_nt_auto(x, &self.w, out, rows, k, cols, pool);
        par_rows(pool, out, cols, &|_, row| {
            for (v, b) in row.iter_mut().zip(self.b.iter()) {
                *v = f(*v + b);
            }
        });
    }

    fn norm(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        layer_norm_rows(x, &self.w, &self.b, 1e-5, out, pool);
    }
}

fn time(i: usize) -> f32 {
    1.0 - (i as f32 / STEPS as f32 * std::f32::consts::FRAC_PI_2).cos()
}

fn frequencies() -> Vec<f32> {
    let half = FREQ / 2;
    let mut out = vec![0.; STEPS * FREQ];
    for j in 0..half {
        let freq = (-10_000f32.ln() * j as f32 / half as f32).exp();
        for (s, row) in out.chunks_exact_mut(FREQ).enumerate() {
            let (sin, cos) = (time(s) * 1000. * freq).sin_cos();
            row[j] = cos;
            row[half + j] = sin;
        }
    }
    out
}

fn time_embeddings(m: &CmfModel, pool: Option<&Pool>) -> Result<Vec<f32>, String> {
    let mut h = vec![0.; STEPS * D];
    let mut emb = vec![0.; STEPS * D];
    Linear::load(m, "t_embedder.mlp.0", &[D, FREQ])?.apply(&frequencies(), &mut h, pool);
    par_map(pool, &mut h, &silu);
    Linear::load(m, "t_embedder.mlp.2", &[D, D])?.apply(&h, &mut emb, pool);
    // Each block's adaLN_modulation begins with the same SiLU.
    par_map(pool, &mut emb, &silu);
    Ok(emb)
}

// All time-dependent shifts/scales/gates can be computed in a single
// ten-row projection per block, rather than streaming the weights ten times.
fn modulation(
    m: &CmfModel,
    key: &str,
    times: &[f32],
    width: usize,
    pool: Option<&Pool>,
) -> Result<Vec<f32>, String> {
    let mut ada = vec![0.; STEPS * width];
    Linear::load(m, &format!("{key}.adaLN_modulation.1"), &[width, D])?
        .apply(times, &mut ada, pool);
    for row in ada.chunks_exact_mut(width) {
        for group in row.chunks_mut(3 * D) {
            for scale in &mut group[D..2 * D] {
                *scale += 1.;
            }
        }
    }
    Ok(ada)
}

fn modulate(h: &[f32], ada: &[f32], a: &mut [f32], pool: Option<&Pool>) {
    layer_norm_rows(h, &ada[D..2 * D], &ada[..D], 1e-6, a, pool);
}

fn residual(h: &mut [f32], ada: &[f32], b: &[f32], pool: Option<&Pool>) {
    let gate = &ada[2 * D..3 * D];
    par_rows(pool, h, D, &|i, row| {
        let y = &b[i * D..(i + 1) * D];
        for c in 0..D {
            row[c] += gate[c] * y[c];
        }
    });
}

// [lane, frame, head, channel] -> [lane, head, frame, channel].
fn to_heads(x: &[f32], out: &mut [f32], n: usize, pool: Option<&Pool>) {
    par_rows(pool, out, HD, &|r, head| {
        let start = ((r / (n * HEADS)) * n + r % n) * D + (r / n % HEADS) * HD;
        head.copy_from_slice(&x[start..start + HD]);
    });
}

// One projection of [Q; K; V] instead of three device round trips.
// Keep the addresses used by device weight caches stable across sessions.
struct PackedQkv(Vec<Linear<'static>>);

fn pack_qkv(q: &Linear<'_>, k: &Linear<'_>, v: &Linear<'_>) -> Linear<'static> {
    Linear {
        w: Cow::Owned([q.w.as_ref(), k.w.as_ref(), v.w.as_ref()].concat()),
        b: Cow::Owned([q.b.as_ref(), k.b.as_ref(), v.b.as_ref()].concat()),
    }
}

// [lane, frame, projection, head, channel] -> [projection, lane, head,
// frame, channel]. Normalize Q and K with the same per-head host kernel
// as separate projections. The outer loop already owns the worker pool.
fn packed_heads(
    x: &[f32],
    out: &mut [f32],
    n: usize,
    q_norm: &Linear<'_>,
    k_norm: &Linear<'_>,
    pool: Option<&Pool>,
) {
    par_rows(pool, out, HD, &|r, dst| {
        let p = r / (2 * n * HEADS);
        let lane = r / (n * HEADS) % 2;
        let start = ((lane * n + r % n) * 3 + p) * D + (r / n % HEADS) * HD;
        let src = &x[start..start + HD];
        match p {
            0 => q_norm.norm(src, dst, None),
            1 => k_norm.norm(src, dst, None),
            _ => dst.copy_from_slice(src),
        }
    });
}

fn attention(qkv: &[f32], out: &mut [f32], n: usize, pool: Option<&Pool>) {
    let len = out.len();
    let (q, kv) = qkv.split_at(len);
    let (k, v) = kv.split_at(len);
    let scale = (HD as f32).sqrt().recip();
    for (lane, y) in out.chunks_exact_mut(n * D).enumerate() {
        let start = lane * n * D;
        let range = start..start + n * D;
        let (ql, kl, vl) = (&q[range.clone()], &k[range.clone()], &v[range]);
        if n >= 64
            && crate::gpu::enabled_here()
            && crate::gpu::dit_attention(ql, kl, vl, HEADS, HEADS, n, HD, scale, y)
        {
            continue;
        }
        attend_host(ql, kl, vl, HEADS, HD, n, scale, y, pool);
    }
}

// Match PyTorch's [out, in, tap] layout without repacking the CMF weights.
// Each lane has two independent left taps. Streaming caches the input of
// each convolution (before conv1 and after norm + Mish for conv2).
fn causal_windows(
    x: &[f32],
    out: &mut [f32],
    n: usize,
    pool: Option<&Pool>,
    history: Option<&mut [f32]>,
) {
    let zero = [0.; 4 * D];
    let past = history.as_deref().unwrap_or(&zero);
    par_rows(pool, out, 3 * D, &|r, row| {
        let p = r * D;
        let t = r % n;
        let left = &past[(r / n) * 2 * D..];
        let a = if t >= 2 {
            &x[p - 2 * D..p - D]
        } else {
            &left[t * D..(t + 1) * D]
        };
        let b = if t >= 1 {
            &x[p - D..p]
        } else {
            &left[D..2 * D]
        };
        let c = &x[p..p + D];
        for (i, taps) in row.chunks_exact_mut(3).enumerate() {
            taps.copy_from_slice(&[a[i], b[i], c[i]]);
        }
    });
    if let Some(cache) = history {
        for (prev, lane) in cache.chunks_exact_mut(2 * D).zip(x.chunks_exact(n * D)) {
            if n == 1 {
                prev.copy_within(D.., 0);
                prev[D..].copy_from_slice(lane);
            } else {
                prev.copy_from_slice(&lane[(n - 2) * D..]);
            }
        }
    }
}

fn mish(x: f32) -> f32 {
    if x > 20. {
        x
    } else {
        x * x.exp().ln_1p().tanh()
    }
}

struct Block<'a> {
    ada: Vec<f32>,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    q_norm: Linear<'a>,
    k_norm: Linear<'a>,
    proj: Linear<'a>,
    conv1: Linear<'a>,
    conv_norm: Linear<'a>,
    conv2: Linear<'a>,
    fc1: Linear<'a>,
    fc2: Linear<'a>,
}

impl<'a> Block<'a> {
    fn load(
        m: &'a CmfModel,
        index: usize,
        times: &[f32],
        pool: Option<&Pool>,
    ) -> Result<Self, String> {
        let key = format!("blocks.{index}");
        let load = |name: &str, shape: &[usize]| Linear::load(m, &format!("{key}.{name}"), shape);
        Ok(Self {
            ada: modulation(m, &key, times, 9 * D, pool)?,
            q: load("attn.to_q", &[D, D])?,
            k: load("attn.to_k", &[D, D])?,
            v: load("attn.to_v", &[D, D])?,
            q_norm: load("attn.q_norm", &[HD])?,
            k_norm: load("attn.k_norm", &[HD])?,
            proj: load("attn.proj", &[D, D])?,
            conv1: load("conv.block.1", &[D, D, 3])?,
            conv_norm: load("conv.block.3", &[D])?,
            conv2: load("conv.block.6", &[D, D, 3])?,
            fc1: load("mlp.fc1", &[4 * D, D])?,
            fc2: load("mlp.fc2", &[D, 4 * D])?,
        })
    }

    fn forward(
        &self,
        h: &mut [f32],
        step: usize,
        tmp: &mut [f32],
        packed: Option<&Linear<'_>>,
        pool: Option<&Pool>,
        history: Option<(&mut stream::BlockCache, &mut stream::AttentionScratch)>,
    ) {
        let len = h.len();
        let n = len / (2 * D);
        let ada = &self.ada[step * 9 * D..(step + 1) * 9 * D];
        // The checkpoint stores attn, MLP, conv, but executes attn, conv, MLP.
        let (att, rest) = ada.split_at(3 * D);
        let (mlp, conv) = rest.split_at(3 * D);
        // Repartition the same six panels: [QKV | packed] or
        // [QKV | input, projection, norm]. No extra activation buffer.
        let (qkv, scratch) = tmp.split_at_mut(3 * len);
        if let Some(w) = packed {
            modulate(h, att, &mut qkv[..len], pool);
            w.apply(&qkv[..len], scratch, pool);
            packed_heads(scratch, qkv, n, &self.q_norm, &self.k_norm, pool);
        } else {
            let (a, rest) = scratch.split_at_mut(len);
            let (b, normed) = rest.split_at_mut(len);
            modulate(h, att, a, pool);
            self.q.apply(a, b, pool);
            self.q_norm.norm(b, normed, pool);
            to_heads(normed, &mut qkv[..len], n, pool);
            self.k.apply(a, b, pool);
            self.k_norm.norm(b, normed, pool);
            to_heads(normed, &mut qkv[len..2 * len], n, pool);
            self.v.apply(a, b, pool);
            to_heads(b, &mut qkv[2 * len..], n, pool);
        }
        let a = &mut scratch[..len];
        let (cnn1, cnn2) = if let Some((cache, work)) = history {
            cache.attend(qkv, a, n, pool, work);
            let (c1, c2) = cache.convolutions();
            (Some(c1), Some(c2))
        } else {
            attention(qkv, a, n, pool);
            (None, None)
        };
        let b = &mut qkv[..len];
        self.proj.apply(a, b, pool);
        residual(h, att, b, pool);

        let (wide, rest) = tmp.split_at_mut(4 * len);
        let (a, b) = rest.split_at_mut(len);
        modulate(h, conv, a, pool);
        let windows = &mut wide[..3 * len];
        causal_windows(a, windows, n, pool, cnn1);
        self.conv1.apply(windows, b, pool);
        self.conv_norm.norm(b, a, pool);
        par_map(pool, a, &mish);
        causal_windows(a, windows, n, pool, cnn2);
        self.conv2.apply(windows, b, pool);
        residual(h, conv, b, pool);

        modulate(h, mlp, a, pool);
        self.fc1.apply_with(a, wide, pool, gelu_tanh);
        self.fc2.apply(wide, b, pool);
        residual(h, mlp, b, pool);
    }
}

fn validate(mu: &[f32], spk: &[f32], prompt: &[f32]) -> Result<(), String> {
    if !mu.len().is_multiple_of(MEL)
        || mu.len() > MAX_FRAMES * MEL
        || !prompt.len().is_multiple_of(MEL)
        || prompt.len() >= mu.len()
        || spk.len() != MEL
    {
        return Err(format!(
            "MiniCPM-o flow: expected mu[n,80], projected speaker[80], prompt[p,80], p < n <= {MAX_FRAMES}; got {} / {} / {} values",
            mu.len(),
            spk.len(),
            prompt.len()
        ));
    }
    if !mu.iter().chain(spk).chain(prompt).all(|x| x.is_finite()) {
        return Err("MiniCPM-o flow: non-finite conditioning".into());
    }
    Ok(())
}

fn conditioning(mu: &[f32], spk: &[f32], prompt: &[f32]) -> Vec<f32> {
    // Conditional: [x, mu, speaker, prompt or zero]. Unconditional: [x, 0, 0, 0].
    let mut input = vec![0.; 8 * mu.len()];
    for (i, row) in input[..4 * mu.len()].chunks_exact_mut(4 * MEL).enumerate() {
        let p = i * MEL;
        row[MEL..2 * MEL].copy_from_slice(&mu[p..p + MEL]);
        row[2 * MEL..3 * MEL].copy_from_slice(spk);
        if p < prompt.len() {
            row[3 * MEL..].copy_from_slice(&prompt[p..p + MEL]);
        }
    }
    input
}

fn euler_step(x: &mut [f32], velocity: &[f32], dt: f32) {
    let (pos, neg) = velocity.split_at(x.len());
    for ((v, p), n) in x.iter_mut().zip(pos).zip(neg) {
        *v += dt * ((1. + CFG) * p - CFG * n);
    }
}

fn gaussian(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut noise = vec![0.; len];
    for pair in noise.chunks_exact_mut(2) {
        let r = (-2. * (1. - rng.next_f32()).ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * rng.next_f32()).sin_cos();
        pair[0] = r * c;
        pair[1] = r * s;
    }
    noise
}

/// Synthesize continuation mel frames. The prompt is a prefix of mu's
/// timeline; only the new frames are returned. Speaker is already projected.
pub fn decode(
    model: &Arc<CmfModel>,
    mu: &[f32],
    spk: &[f32],
    prompt_mels: &[f32],
    seed: u64,
) -> Result<Vec<f32>, String> {
    validate(mu, spk, prompt_mels)?;
    solve(model, mu, spk, prompt_mels, gaussian(seed, mu.len()))
}

/// Same solver with externally supplied, frame-major x0 for reference tests.
/// The seeded native RNG need not match a particular Torch device's RNG.
pub fn decode_with_noise(
    model: &Arc<CmfModel>,
    mu: &[f32],
    spk: &[f32],
    prompt_mels: &[f32],
    noise: &[f32],
) -> Result<Vec<f32>, String> {
    validate(mu, spk, prompt_mels)?;
    if noise.len() != mu.len() || !noise.iter().all(|v| v.is_finite()) {
        return Err("MiniCPM-o flow: x0 must be finite and match mu".into());
    }
    solve(model, mu, spk, prompt_mels, noise.to_vec())
}

fn solve(
    model: &CmfModel,
    mu: &[f32],
    spk: &[f32],
    prompt: &[f32],
    x: Vec<f32>,
) -> Result<Vec<f32>, String> {
    let solver = Solver::load(model, &|| false, Pool::from_env())?;
    let mut x = solver.run(mu, spk, prompt, x, None, &|| false)?;
    // Offline prompt frames participate in the full ODE before slicing.
    x.drain(..prompt.len());
    Ok(x)
}

fn check_interrupt(cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("MiniCPM-o flow: interrupted".into())
    } else {
        Ok(())
    }
}

// All chunks share mapped projections, timestep modulation and workers.
struct Solver<'a> {
    workers: Option<Arc<Pool>>,
    input: Linear<'a>,
    blocks: Vec<Block<'a>>,
    packed: Option<Arc<PackedQkv>>,
    final_ada: Vec<f32>,
    output: Linear<'a>,
}

impl<'a> Solver<'a> {
    fn load(model: &'a CmfModel, cancelled: &dyn Fn() -> bool, workers: Option<Arc<Pool>>) -> Result<Self, String> {
        check_interrupt(cancelled)?;
        let pool = workers.as_deref();
        let times = time_embeddings(model, pool)?;
        let input = Linear::load(model, "in_proj", &[D, 4 * MEL])?;
        let blocks = (0..BLOCKS)
            .map(|i| {
                check_interrupt(cancelled)?;
                Block::load(model, i, &times, pool)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let final_ada = modulation(model, "final_layer", &times, 2 * D, pool)?;
        let output = Linear::load(model, "final_layer.linear", &[MEL, D])?;
        // Use the same stable slab for every worker on this model. A
        // packed panel takes no more device space than its three source
        // matrices (CUDA reserves the latter conservatively). Do not claim
        // the derived slot of a routed model or displace an existing user.
        let packed = if (crate::gpu::wgpu_active() || crate::gpu::cuda_active())
            && crate::gpu::enabled_here()
            && model.header.router.is_none()
        {
            model.derived(|| PackedQkv(blocks.iter().map(|b| pack_qkv(&b.q, &b.k, &b.v)).collect()))
        } else {
            None
        };
        Ok(Self {
            workers,
            input,
            blocks,
            packed,
            final_ada,
            output,
        })
    }

    fn run(
        &self,
        mu: &[f32],
        spk: &[f32],
        prompt: &[f32],
        mut x: Vec<f32>,
        mut cache: Option<&mut [stream::BlockCache]>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        let pool = self.workers.as_deref();
        let mut attn_work = stream::AttentionScratch::default();

        let len = 2 * (mu.len() / MEL) * D;
        // Preserve the original F32 host path for very short final chunks
        // (the separate GEMMs are below the device threshold).
        let packed = self
            .packed
            .as_ref()
            .filter(|_| len >= (1 << 22) / D && crate::gpu::enabled_here());
        let mut h = vec![0.; len];
        let mut tmp = vec![0.; 6 * len];
        let mut features = conditioning(mu, spk, prompt);
        let mut velocity = vec![0.; 2 * mu.len()];
        for step in 0..STEPS {
            check_interrupt(cancelled)?;
            for lane in features.chunks_exact_mut(4 * x.len()) {
                for (row, frame) in lane.chunks_exact_mut(4 * MEL).zip(x.chunks_exact(MEL)) {
                    row[..MEL].copy_from_slice(frame);
                }
            }
            self.input.apply(&features, &mut h, pool);
            for (i, block) in self.blocks.iter().enumerate() {
                check_interrupt(cancelled)?;
                let history = match cache.as_deref_mut() {
                    Some(entries) => Some((&mut entries[step * BLOCKS + i], &mut attn_work)),
                    None => None,
                };
                block.forward(
                    &mut h,
                    step,
                    &mut tmp,
                    packed.map(|p| &p.0[i]),
                    pool,
                    history,
                );
            }
            modulate(
                &h,
                &self.final_ada[step * 2 * D..(step + 1) * 2 * D],
                &mut tmp[..len],
                pool,
            );
            self.output.apply(&tmp[..len], &mut velocity, pool);
            euler_step(&mut x, &velocity, time(step + 1) - time(step));
            if !x.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "MiniCPM-o flow: non-finite mel at Euler step {}",
                    step + 1
                ));
            }
        }
        check_interrupt(cancelled)?;
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplex_fused_bias_activation_preserves_bits() {
        let _cpu = crate::gpu::enter_cpu_scope();
        let layer = Linear {
            w: Cow::Owned((0..17 * 13).map(|i| (i % 13) as f32 / 31. - 0.2).collect()),
            b: Cow::Owned((0..17).map(|i| i as f32 / 19. - 0.5).collect()),
        };
        let x: Vec<_> = (0..97 * 13).map(|i| (i % 43) as f32 / 11. - 2.).collect();
        let pool = Pool::new(2);
        let mut expected = vec![0.; 97 * 17];
        let mut actual = expected.clone();
        layer.apply(&x, &mut expected, Some(&pool));
        par_map(Some(&pool), &mut expected, &gelu_tanh);
        layer.apply_with(&x, &mut actual, Some(&pool), gelu_tanh);
        assert!(actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn packed_projection_matches_separate_biased_heads_in_both_lanes() {
        // Small exact dyadic products isolate panel order and normalization
        // from rounding differences between GEMM backends.
        let _cpu = crate::gpu::enter_cpu_scope();
        let pool = Pool::new(2);
        let data = |len, tag| {
            (0..len)
                .map(|j: usize| ((j * tag % 43) as f32 - 21.) / 32.)
                .collect::<Vec<_>>()
        };
        let linear = |rows, cols, tag| Linear {
            w: Cow::Owned(data(rows * cols, tag)),
            b: Cow::Owned(data(rows, tag + 1)),
        };
        let (q, k, v) = (linear(D, 8, 3), linear(D, 8, 5), linear(D, 8, 7));
        let norms = [linear(HD, 1, 11), linear(HD, 1, 17)];
        let packed = pack_qkv(&q, &k, &v);
        for n in [1, 25] {
            let len = 2 * n * D;
            let x = data(2 * n * 8, 23);
            let mut raw = vec![0.; 3 * len];
            let mut actual = vec![0.; 3 * len];
            packed.apply(&x, &mut raw, Some(&pool));
            packed_heads(&raw, &mut actual, n, &norms[0], &norms[1], Some(&pool));
            for (i, w) in [&q, &k, &v].into_iter().enumerate() {
                let mut y = vec![0.; len];
                let mut expected = vec![0.; len];
                w.apply(&x, &mut y, None);
                if let Some(norm) = norms.get(i) {
                    norm.norm(&y, &mut raw[..len], None);
                    y.copy_from_slice(&raw[..len]);
                }
                to_heads(&y, &mut expected, n, None);
                assert!(
                    actual[i * len..(i + 1) * len] == expected,
                    "projection {i}, n={n}"
                );
            }
        }
    }

    #[test]
    fn validates_prompt_and_projected_speaker() {
        let mu = [0.; 2 * MEL];
        let speaker = [0.; MEL];
        assert!(validate(&mu, &speaker, &[]).is_ok());
        assert!(validate(&mu, &speaker, &mu[..MEL]).is_ok());
        assert!(validate(&mu, &speaker, &mu).is_err());
        assert!(validate(&mu, &[0.; 192], &[]).is_err());
        assert!(validate(&mu, &speaker, &[0.]).is_err());
        assert!(validate(&[f32::NAN; MEL], &speaker, &[]).is_err());
    }

    #[test]
    fn conditioning_keeps_prompt_in_first_lane_only() {
        let features = conditioning(&[2.; 2 * MEL], &[3.; MEL], &[4.; MEL]);
        assert_eq!(&features[..MEL], &[0.; MEL]);
        assert_eq!(&features[MEL..2 * MEL], &[2.; MEL]);
        assert_eq!(&features[2 * MEL..3 * MEL], &[3.; MEL]);
        assert_eq!(&features[3 * MEL..4 * MEL], &[4.; MEL]);
        assert_eq!(&features[6 * MEL..7 * MEL], &[3.; MEL]);
        assert_eq!(&features[7 * MEL..], &[0.; 9 * MEL]);
    }

    #[test]
    fn causal_windows_respect_kernel_order_and_lane_boundary() {
        let x = (0..6 * D).map(|i| (i + 1) as f32).collect::<Vec<_>>();
        let mut out = vec![f32::NAN; x.len() * 3];
        causal_windows(&x, &mut out, 3, None, None);
        for c in [0, 13, D - 1] {
            let taps = |i: usize| {
                let p = (i * D + c) * 3;
                [out[p], out[p + 1], out[p + 2]]
            };
            assert_eq!(taps(0), [0., 0., x[c]]);
            assert_eq!(taps(1), [0., x[c], x[D + c]]);
            assert_eq!(taps(2), [x[c], x[D + c], x[2 * D + c]]);
            assert_eq!(taps(3), [0., 0., x[3 * D + c]]);
        }
    }

    #[test]
    fn full_attention_never_mixes_cfg_lanes() {
        // Zero Q/K makes every head average *all* frames in its lane,
        // including future ones. Distinct values expose a head/row swap.
        let n = 2;
        let len = 2 * n * D;
        let values = (0..len).map(|i| i as f32).collect::<Vec<_>>();
        let mut qkv = vec![0.; 3 * len];
        to_heads(&values, &mut qkv[2 * len..], n, None);
        let mut out = vec![0.; len];
        attention(&qkv, &mut out, n, None);
        for (i, &value) in out.iter().enumerate() {
            let expected = i / (n * D) * n * D + D / 2 + i % D;
            assert!((value - expected as f32).abs() < 1e-4);
        }
    }

    #[test]
    fn cosine_time_embeddings_and_cfg_euler() {
        let freq = frequencies();
        assert_eq!(&freq[..FREQ / 2], &[1.; FREQ / 2]);
        assert_eq!(&freq[FREQ / 2..FREQ], &[0.; FREQ / 2]);
        assert!((time(5) - 0.29289323).abs() < 1e-6);
        assert!((freq[5 * FREQ] - (1000. * time(5)).cos()).abs() < 1e-6);
        let mut x = [1., 2.];
        for i in 0..STEPS {
            let dt = time(i + 1) - time(i);
            assert!(dt > 0.);
            euler_step(&mut x, &[3., -1., 1., -1.], dt);
        }
        assert!((x[0] - 5.4).abs() < 1e-5);
        assert!((x[1] - 1.).abs() < 1e-5);
    }

    #[test]
    fn native_noise_is_reproducible_and_finite() {
        let a = gaussian(0, 2 * MEL);
        assert_eq!(a, gaussian(0, 2 * MEL));
        assert_ne!(a, gaussian(1, 2 * MEL));
        assert!(a.iter().all(|v| v.is_finite()));
    }
}

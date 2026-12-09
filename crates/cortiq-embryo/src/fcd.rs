//! FCD — Frozen Core Decomposition (O. Kirichenko, Zenodo 18006952), in its
//! LLM form (FCD-LoRA) over a frozen genome.
//!
//! Every target projection `W` of the genome (rows × cols, row-major as the
//! trainer's arena and the export hold it) runs for task `t` as
//!
//! ```text
//! W_t = W0 + U · (S ×₃ v_t) · V,    M_t = S ×₃ v_t = Σ_i S[:, :, i] · v_t[i]
//! ```
//!
//! with `U` rows × r, `V` r × cols, `S` r × r × k per target (the core) and
//! `v_t` (k values per target) the task's own parameters. `W0` (the genome)
//! never changes. Task 0 trains the core and `v_0`; after it the core is
//! frozen and every later task trains only its `v_t`, initialised orthogonal
//! to the earlier tasks' vectors and kept apart from them by the separation
//! loss `λ Σ_{p<t} cos²(v_t, v_p)`. An earlier task's `W_p` is therefore
//! bit-identical after any later task (no forgetting by construction). The
//! task is picked per request by router v2 (the papers take it as given).
//!
//! The GPU computes `∂L/∂W` of the materialised `W_t`; the factor gradients
//! follow on the host:
//! `∂U = G Vᵀ M_tᵀ`, `∂V = (U M_t)ᵀ G`, `∂M = Uᵀ G Vᵀ`,
//! `∂S[:, :, i] = v_t[i] ∂M`, `∂v_t[i] = ⟨S[:, :, i], ∂M⟩`.

use crate::model::Layout;
use std::io::{Read, Write};
use std::path::Path;

/// The projections FCD adapts by default: the mixers' in / out projections
/// and the shared FFN of every layer (trainer names after `layers.{l}.`).
pub const DEFAULT_LEAVES: &[&str] = &[
    "gdn.in_qkv", "gdn.in_z", "gdn.o", "attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate", "ffn.up", "ffn.down",
];
/// Leaves whose input side is not the hidden size (rows = hidden).
const OUT_LEAVES: &[&str] = &["gdn.o", "attn.o", "ffn.down"];
const MAGIC: &str = "cmf-embryo-fcd-v1";

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct FcdTarget {
    pub name: String,
    pub off: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Default, Clone)]
struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32, t: u32) {
        if self.m.is_empty() {
            self.m = vec![0.0; p.len()];
            self.v = vec![0.0; p.len()];
        }
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let c1 = 1.0 - b1.powi(t as i32);
        let c2 = 1.0 - b2.powi(t as i32);
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
    }
}

pub struct Fcd {
    pub r: usize,
    pub k: usize,
    pub targets: Vec<FcdTarget>,
    /// per target: U (rows × r), V (r × cols), S (r × r × k, index (a·r + b)·k + i)
    pub u: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub s: Vec<Vec<f32>>,
    /// task vectors: [task][target] → k values
    pub tv: Vec<Vec<Vec<f32>>>,
    /// the task trained now
    pub task: usize,
    adam_u: Vec<Adam>,
    adam_v: Vec<Adam>,
    adam_s: Vec<Adam>,
    adam_t: Vec<Adam>,
    t: u32,
}

/// Deterministic N(0, 1) stream (xorshift64* + Box–Muller).
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.next_f64(), self.next_f64());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The FCD targets of a genome: `layers.{l}.{leaf}` for every leaf given.
pub fn targets(lay: &Layout, hidden: usize, leaves: &[String]) -> anyhow::Result<Vec<FcdTarget>> {
    let mut out = Vec::new();
    for (name, off, len) in &lay.names {
        let Some(rest) = name.strip_prefix("layers.") else { continue };
        let Some((_, leaf)) = rest.split_once('.') else { continue };
        if !leaves.iter().any(|l| l == leaf) {
            continue;
        }
        let (rows, cols) = if OUT_LEAVES.contains(&leaf) { (hidden, len / hidden) } else { (len / hidden, hidden) };
        anyhow::ensure!(rows * cols == *len, "{name}: {len} values are not a {rows} × {cols} matrix");
        out.push(FcdTarget { name: name.clone(), off: *off, rows, cols });
    }
    anyhow::ensure!(!out.is_empty(), "FCD: no tensor matches the leaves {leaves:?}");
    Ok(out)
}

impl Fcd {
    /// A fresh core for task 0: U = 0 (so W_0 = W0 at the start: the task
    /// begins as the genome), V ~ N(0, 1/cols), S = I ⊗ w + noise with v_0 = w
    /// (a unit vector), so M_0 ≈ I.
    pub fn new(targets: Vec<FcdTarget>, r: usize, k: usize, seed: u64) -> Self {
        let mut rng = Rng(seed | 1);
        let n = targets.len();
        let (mut u, mut v, mut s, mut v0) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in &targets {
            u.push(vec![0.0; t.rows * r]);
            let sc = 1.0 / (t.cols as f32).sqrt();
            v.push((0..r * t.cols).map(|_| rng.normal() * sc).collect());
            let mut w: Vec<f32> = (0..k).map(|_| rng.normal()).collect();
            let nw = dot(&w, &w).sqrt();
            w.iter_mut().for_each(|x| *x /= nw);
            let mut st = vec![0.0f32; r * r * k];
            for a in 0..r {
                for b in 0..r {
                    for i in 0..k {
                        let id = if a == b { w[i] } else { 0.0 };
                        st[(a * r + b) * k + i] = id + 0.1 * rng.normal() / (r as f32).sqrt();
                    }
                }
            }
            s.push(st);
            v0.push(w);
        }
        Fcd {
            r,
            k,
            targets,
            u,
            v,
            s,
            tv: vec![v0],
            task: 0,
            adam_u: vec![Adam::default(); n],
            adam_v: vec![Adam::default(); n],
            adam_s: vec![Adam::default(); n],
            adam_t: vec![Adam::default(); n],
            t: 0,
        }
    }

    /// Is the core trained now? Only by task 0 (the paper's protocol).
    pub fn core_trains(&self) -> bool {
        self.task == 0
    }

    /// Select `task` for training: an existing one continues, `task ==
    /// tasks()` adds a new vector per target orthogonal (Gram–Schmidt) to the
    /// earlier tasks' vectors.
    pub fn select_task(&mut self, task: usize, seed: u64) -> anyhow::Result<()> {
        anyhow::ensure!(task <= self.tv.len(), "FCD task {task}: the file has {} tasks", self.tv.len());
        anyhow::ensure!(
            task < self.k,
            "FCD task {task}: at most k = {} mutually orthogonal task vectors",
            self.k
        );
        if task == self.tv.len() {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut vt = Vec::with_capacity(self.targets.len());
            for j in 0..self.targets.len() {
                let mut x: Vec<f32> = (0..self.k).map(|_| rng.normal()).collect();
                for p in &self.tv {
                    let pr = dot(&x, &p[j]) / dot(&p[j], &p[j]).max(1e-20);
                    x.iter_mut().zip(&p[j]).for_each(|(a, b)| *a -= pr * b);
                }
                let nx = dot(&x, &x).sqrt().max(1e-20);
                x.iter_mut().for_each(|a| *a /= nx);
                vt.push(x);
            }
            self.tv.push(vt);
        }
        self.task = task;
        Ok(())
    }

    fn m_of(&self, j: usize, task: usize) -> Vec<f32> {
        let (r, k) = (self.r, self.k);
        let (s, vt) = (&self.s[j], &self.tv[task][j]);
        (0..r * r).map(|ab| dot(&s[ab * k..ab * k + k], vt)).collect()
    }

    /// W_t of every target written into `p` (the arena) from `w0`.
    pub fn materialize(&self, w0: &[f32], p: &mut [f32], task: usize) {
        let ptr = SendPtr(p.as_mut_ptr());
        let work = std::sync::atomic::AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    let ptr = &ptr;
                    loop {
                        let j = work.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if j >= self.targets.len() {
                            break;
                        }
                        let t = &self.targets[j];
                        let (r, rows, cols) = (self.r, t.rows, t.cols);
                        let m = self.m_of(j, task);
                        let (u, v) = (&self.u[j], &self.v[j]);
                        // each target owns a disjoint range of the arena
                        let w = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(t.off), rows * cols) };
                        let base = &w0[t.off..t.off + rows * cols];
                        let mut prow = vec![0.0f32; r];
                        for i in 0..rows {
                            for (b, pb) in prow.iter_mut().enumerate() {
                                *pb = (0..r).map(|a| u[i * r + a] * m[a * r + b]).sum();
                            }
                            let wr = &mut w[i * cols..(i + 1) * cols];
                            wr.copy_from_slice(&base[i * cols..(i + 1) * cols]);
                            for (b, &pb) in prow.iter().enumerate() {
                                if pb != 0.0 {
                                    let vr = &v[b * cols..(b + 1) * cols];
                                    wr.iter_mut().zip(vr).for_each(|(x, y)| *x += pb * y);
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    /// One optimizer step from the arena gradient `g` (scaled by `gscale` to
    /// the mean gradient): factor gradients, the separation loss on the task
    /// vector, global-norm clipping, Adam. Returns (pre-clip norm, separation
    /// loss).
    pub fn step(&mut self, g: &[f32], gscale: f32, lr: f32, clip: f32, sep: f32) -> (f32, f32) {
        let n = self.targets.len();
        let core = self.core_trains();
        let task = self.task;
        let (r, k) = (self.r, self.k);
        // per target: (dU, dV, dS, dv)
        let mut grads: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>> = (0..n).map(|_| None).collect();
        {
            let work = std::sync::atomic::AtomicUsize::new(0);
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let slots: Vec<std::sync::Mutex<Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            let me = &*self;
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| loop {
                        let j = work.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if j >= n {
                            break;
                        }
                        let t = &me.targets[j];
                        let (rows, cols) = (t.rows, t.cols);
                        let gm = &g[t.off..t.off + rows * cols];
                        let m = me.m_of(j, task);
                        let (u, v) = (&me.u[j], &me.v[j]);
                        // GVt = G Vᵀ (rows × r); dV = (U M)ᵀ G (r × cols)
                        let mut gvt = vec![0.0f32; rows * r];
                        let mut dv = if core { vec![0.0f32; r * cols] } else { Vec::new() };
                        let mut prow = vec![0.0f32; r];
                        for i in 0..rows {
                            let gr = &gm[i * cols..(i + 1) * cols];
                            for b in 0..r {
                                gvt[i * r + b] = dot(gr, &v[b * cols..(b + 1) * cols]) * gscale;
                            }
                            if core {
                                for (b, pb) in prow.iter_mut().enumerate() {
                                    *pb = (0..r).map(|a| u[i * r + a] * m[a * r + b]).sum::<f32>() * gscale;
                                }
                                for (b, &pb) in prow.iter().enumerate() {
                                    if pb != 0.0 {
                                        dv[b * cols..(b + 1) * cols].iter_mut().zip(gr).for_each(|(x, y)| *x += pb * y);
                                    }
                                }
                            }
                        }
                        // dM = Uᵀ GVt (r × r)
                        let mut dm = vec![0.0f32; r * r];
                        for i in 0..rows {
                            for a in 0..r {
                                let ua = u[i * r + a];
                                if ua != 0.0 {
                                    for b in 0..r {
                                        dm[a * r + b] += ua * gvt[i * r + b];
                                    }
                                }
                            }
                        }
                        // dU = GVt Mᵀ: dU[i][a] = Σ_b GVt[i][b] M[a][b]
                        let du = if core {
                            let mut du = vec![0.0f32; rows * r];
                            for i in 0..rows {
                                for a in 0..r {
                                    du[i * r + a] = dot(&gvt[i * r..i * r + r], &m[a * r..a * r + r]);
                                }
                            }
                            du
                        } else {
                            Vec::new()
                        };
                        let vt = &me.tv[task][j];
                        let s = &me.s[j];
                        let ds = if core {
                            let mut ds = vec![0.0f32; r * r * k];
                            for ab in 0..r * r {
                                for i in 0..k {
                                    ds[ab * k + i] = dm[ab] * vt[i];
                                }
                            }
                            ds
                        } else {
                            Vec::new()
                        };
                        let dvt: Vec<f32> = (0..k).map(|i| (0..r * r).map(|ab| s[ab * k + i] * dm[ab]).sum()).collect();
                        *slots[j].lock().unwrap() = Some((du, dv, ds, dvt));
                    });
                }
            });
            for (j, sl) in slots.into_iter().enumerate() {
                grads[j] = sl.into_inner().unwrap();
            }
        }
        // separation loss on the task vector (later tasks only)
        let mut sep_loss = 0.0f32;
        if task > 0 && sep > 0.0 {
            for (j, gr) in grads.iter_mut().enumerate() {
                let dvt = &mut gr.as_mut().unwrap().3;
                let vt = &self.tv[task][j];
                let nt = dot(vt, vt).sqrt().max(1e-20);
                for p in 0..task {
                    let vp = &self.tv[p][j];
                    let np = dot(vp, vp).sqrt().max(1e-20);
                    let c = dot(vt, vp) / (nt * np);
                    sep_loss += sep * c * c;
                    for i in 0..k {
                        dvt[i] += sep * 2.0 * c * (vp[i] / (nt * np) - c * vt[i] / (nt * nt));
                    }
                }
            }
        }
        let sq: f64 = grads
            .iter()
            .map(|gr| {
                let (a, b, c, d) = gr.as_ref().unwrap();
                [a, b, c, d].iter().map(|x| x.iter().map(|y| (*y as f64) * (*y as f64)).sum::<f64>()).sum::<f64>()
            })
            .sum();
        let gnorm = sq.sqrt() as f32;
        let f = if clip > 0.0 && gnorm > clip { clip / gnorm } else { 1.0 };
        self.t += 1;
        let t = self.t;
        for (j, gr) in grads.into_iter().enumerate() {
            let (mut du, mut dv, mut ds, mut dvt) = gr.unwrap();
            for x in [&mut du, &mut dv, &mut ds, &mut dvt] {
                x.iter_mut().for_each(|y| *y *= f);
            }
            if core {
                self.adam_u[j].step(&mut self.u[j], &du, lr, t);
                self.adam_v[j].step(&mut self.v[j], &dv, lr, t);
                self.adam_s[j].step(&mut self.s[j], &ds, lr, t);
            }
            self.adam_t[j].step(&mut self.tv[task][j], &dvt, lr, t);
        }
        (gnorm, sep_loss)
    }

    /// Mean |cos| between the task vectors of different tasks (the paper's
    /// orthogonality score is 1 − this).
    pub fn mean_abs_cos(&self) -> f32 {
        let nt = self.tv.len();
        if nt < 2 {
            return 0.0;
        }
        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for j in 0..self.targets.len() {
            for a in 0..nt {
                for b in a + 1..nt {
                    let (x, y) = (&self.tv[a][j], &self.tv[b][j]);
                    acc += (dot(x, y) / (dot(x, x).sqrt() * dot(y, y).sqrt()).max(1e-20)).abs() as f64;
                    cnt += 1;
                }
            }
        }
        (acc / cnt as f64) as f32
    }

    pub fn n_core(&self) -> usize {
        self.u.iter().chain(&self.v).chain(&self.s).map(|x| x.len()).sum()
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let hdr = serde_json::json!({
            "format": MAGIC, "r": self.r, "k": self.k, "tasks": self.tv.len(),
            "targets": self.targets,
            "method": "FCD (Kirichenko, Zenodo 18006952): W_t = W0 + U·(S ×₃ v_t)·V; core trained by task 0, then frozen",
        });
        let h = serde_json::to_vec(&hdr)?;
        let tmp = path.with_extension("tmp");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&(h.len() as u64).to_le_bytes())?;
        f.write_all(&h)?;
        let mut put = |x: &[f32]| -> std::io::Result<()> {
            for v in x {
                f.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };
        for j in 0..self.targets.len() {
            put(&self.u[j])?;
            put(&self.v[j])?;
            put(&self.s[j])?;
        }
        for task in &self.tv {
            for x in task {
                put(x)?;
            }
        }
        drop(put);
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path, expect: &[FcdTarget]) -> anyhow::Result<Self> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut n8 = [0u8; 8];
        f.read_exact(&mut n8)?;
        let mut h = vec![0u8; u64::from_le_bytes(n8) as usize];
        f.read_exact(&mut h)?;
        let hdr: serde_json::Value = serde_json::from_slice(&h)?;
        anyhow::ensure!(hdr["format"] == MAGIC, "{}: not an FCD factor file", path.display());
        let r = hdr["r"].as_u64().unwrap_or(0) as usize;
        let k = hdr["k"].as_u64().unwrap_or(0) as usize;
        let ntask = hdr["tasks"].as_u64().unwrap_or(0) as usize;
        let targets: Vec<FcdTarget> = serde_json::from_value(hdr["targets"].clone())?;
        anyhow::ensure!(targets == expect, "{}: its targets differ from this genome's / --fcd-leaves", path.display());
        let mut get = |n: usize| -> anyhow::Result<Vec<f32>> {
            let mut b = vec![0u8; n * 4];
            f.read_exact(&mut b)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let (mut u, mut v, mut s) = (Vec::new(), Vec::new(), Vec::new());
        for t in &targets {
            u.push(get(t.rows * r)?);
            v.push(get(r * t.cols)?);
            s.push(get(r * r * k)?);
        }
        let mut tv = Vec::new();
        for _ in 0..ntask {
            let mut x = Vec::new();
            for _ in &targets {
                x.push(get(k)?);
            }
            tv.push(x);
        }
        let n = targets.len();
        Ok(Fcd {
            r,
            k,
            targets,
            u,
            v,
            s,
            tv,
            task: 0,
            adam_u: vec![Adam::default(); n],
            adam_v: vec![Adam::default(); n],
            adam_s: vec![Adam::default(); n],
            adam_t: vec![Adam::default(); n],
            t: 0,
        })
    }
}

struct SendPtr(*mut f32);
unsafe impl Sync for SendPtr {}
unsafe impl Send for SendPtr {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The factor gradients agree with finite differences of
    /// L = ⟨G, W_t⟩ (a linear loss, so ∂L/∂W = G exactly).
    #[test]
    fn factor_gradients_match_finite_differences() {
        let t = FcdTarget { name: "x".into(), off: 3, rows: 5, cols: 7 };
        let mut f = Fcd::new(vec![t.clone()], 3, 4, 11);
        let mut rng = Rng(5);
        f.u[0].iter_mut().for_each(|x| *x = rng.normal() * 0.3);
        let total = 3 + 35;
        let w0: Vec<f32> = (0..total).map(|_| rng.normal()).collect();
        let g: Vec<f32> = (0..total).map(|_| rng.normal()).collect();
        let loss = |f: &Fcd| {
            let mut p = w0.clone();
            f.materialize(&w0, &mut p, 0);
            (3..total).map(|i| (g[i] * p[i]) as f64).sum::<f64>()
        };
        // L is linear in each factor: a forward difference is exact up to rounding
        let eps = 1e-2f32;
        let base = loss(&f);
        let mut fd = f.clone_factors();
        fd.u[0][4] += eps;
        let num_u = (loss(&fd) - base) / eps as f64;
        let mut fd = f.clone_factors();
        fd.v[0][6] += eps;
        let num_v = (loss(&fd) - base) / eps as f64;
        let mut fd = f.clone_factors();
        fd.tv[0][0][2] += eps;
        let num_t = (loss(&fd) - base) / eps as f64;
        // the closed forms `step` uses, on the same entries
        let m = f.m_of(0, 0);
        let (r, rows, cols) = (3, 5, 7);
        let gm = &g[3..];
        let gvt: Vec<f32> = (0..rows * r)
            .map(|ib| {
                let (i, b) = (ib / r, ib % r);
                dot(&gm[i * cols..(i + 1) * cols], &f.v[0][b * cols..(b + 1) * cols])
            })
            .collect();
        let du4 = {
            let (i, a) = (4 / r, 4 % r);
            dot(&gvt[i * r..i * r + r], &m[a * r..a * r + r])
        };
        let dv6 = {
            let (b, c) = (6 / cols, 6 % cols);
            (0..rows)
                .map(|i| (0..r).map(|a| f.u[0][i * r + a] * m[a * r + b]).sum::<f32>() * gm[i * cols + c])
                .sum::<f32>()
        };
        let mut dm = vec![0.0f32; r * r];
        for i in 0..rows {
            for a in 0..r {
                for b in 0..r {
                    dm[a * r + b] += f.u[0][i * r + a] * gvt[i * r + b];
                }
            }
        }
        let dt2: f32 = (0..r * r).map(|ab| f.s[0][ab * 4 + 2] * dm[ab]).sum();
        assert!((num_u - du4 as f64).abs() < 2e-2, "dU {num_u} vs {du4}");
        assert!((num_v - dv6 as f64).abs() < 2e-2, "dV {num_v} vs {dv6}");
        assert!((num_t - dt2 as f64).abs() < 2e-2, "dv_t {num_t} vs {dt2}");
    }

    /// A later task leaves the core and every earlier task's W bit-identical.
    #[test]
    fn later_task_keeps_earlier_tasks_exact() {
        let t = FcdTarget { name: "x".into(), off: 0, rows: 4, cols: 6 };
        let mut f = Fcd::new(vec![t], 2, 3, 7);
        let mut rng = Rng(9);
        let w0: Vec<f32> = (0..24).map(|_| rng.normal()).collect();
        let g: Vec<f32> = (0..24).map(|_| rng.normal()).collect();
        for _ in 0..3 {
            f.step(&g, 1.0, 1e-2, 1.0, 0.5);
        }
        let mut p0 = w0.clone();
        f.materialize(&w0, &mut p0, 0);
        let core = (f.u.clone(), f.v.clone(), f.s.clone());
        f.select_task(1, 3).unwrap();
        assert!(!f.core_trains());
        assert!(dot(&f.tv[0][0], &f.tv[1][0]).abs() < 1e-5, "new task vector orthogonal at the start");
        for _ in 0..3 {
            f.step(&g, 1.0, 1e-2, 1.0, 0.5);
        }
        assert_eq!((f.u.clone(), f.v.clone(), f.s.clone()), core, "the core is frozen after task 0");
        let mut p0b = w0.clone();
        f.materialize(&w0, &mut p0b, 0);
        assert_eq!(p0, p0b, "task 0's weights are bit-identical after task 1");
    }

    /// U = 0 at the start: task 0 begins exactly as the genome.
    #[test]
    fn fresh_core_is_the_genome() {
        let t = FcdTarget { name: "x".into(), off: 2, rows: 3, cols: 4 };
        let f = Fcd::new(vec![t], 2, 3, 1);
        let w0: Vec<f32> = (0..14).map(|i| i as f32 * 0.25 - 1.0).collect();
        let mut p = vec![9.0; 14];
        p[..2].copy_from_slice(&w0[..2]);
        f.materialize(&w0, &mut p, 0);
        assert_eq!(p, w0);
    }

    impl Fcd {
        fn clone_factors(&self) -> Fcd {
            let n = self.targets.len();
            Fcd {
                r: self.r,
                k: self.k,
                targets: self.targets.clone(),
                u: self.u.clone(),
                v: self.v.clone(),
                s: self.s.clone(),
                tv: self.tv.clone(),
                task: self.task,
                adam_u: vec![Adam::default(); n],
                adam_v: vec![Adam::default(); n],
                adam_s: vec![Adam::default(); n],
                adam_t: vec![Adam::default(); n],
                t: 0,
            }
        }
    }
}

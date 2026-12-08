//! ReDimNet2-B3 (PalabraAI/redimnet2, `b3-vb2+vox2+cnc2_v0-lm`): the speaker
//! encoder VoXtream3 conditions on. 16 kHz audio → 72 log-mel bands (a
//! learned-kernel STFT) → a stem and six 2D/1D stages whose outputs are
//! mixed by learned softmax weights → attentive statistics pooling → a
//! 192-d embedding (L2-normalized by the caller).
//!
//! Feature maps are kept time-major as `[T][F][C]`: the network's
//! `to1d`/`to2d` reshapes (channel index `f·C + c`) are then free and every
//! 1×1 convolution is one matrix product over the `T·F` positions.

use crate::host_gemm::gemm_nt;
use crate::pool::Pool;
use crate::voxtream::{Table, par_add, par_map, par_rows};
use cortiq_core::CmfModel;
use std::sync::Arc;

const C1D: usize = 1728;
const HC: usize = 72;

fn t(model: &Arc<CmfModel>, name: &str) -> Result<Vec<f32>, String> {
    Ok(Table::load(model, &format!("spk.{name}"))?.all())
}

/// Eval BatchNorm folded to `y = x·s + b`.
struct Bn {
    s: Vec<f32>,
    b: Vec<f32>,
}

impl Bn {
    fn load(model: &Arc<CmfModel>, p: &str, eps: f32) -> Result<Self, String> {
        let (w, b, m, v) = (t(model, &format!("{p}.weight"))?, t(model, &format!("{p}.bias"))?, t(model, &format!("{p}.running_mean"))?, t(model, &format!("{p}.running_var"))?);
        let s: Vec<f32> = w.iter().zip(&v).map(|(w, v)| w / (v + eps).sqrt()).collect();
        let b = b.iter().zip(&m).zip(&s).map(|((b, m), s)| b - m * s).collect();
        Ok(Self { s, b })
    }
    fn apply(&self, x: &mut [f32], pool: Option<&Pool>) {
        par_rows(pool, x, self.s.len(), &|_, row| {
            for ((v, s), b) in row.iter_mut().zip(&self.s).zip(&self.b) {
                *v = *v * s + b;
            }
        });
    }
}

/// A 1×1 convolution / linear layer: `[out][in]` + bias.
struct Pw {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
}

impl Pw {
    fn load(model: &Arc<CmfModel>, p: &str) -> Result<Self, String> {
        let w = t(model, &format!("{p}.weight"))?;
        let b = t(model, &format!("{p}.bias"))?;
        let cout = b.len();
        Ok(Self { cin: w.len() / cout, w, b, cout })
    }
    fn apply(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let n = x.len() / self.cin;
        let mut y = vec![0f32; n * self.cout];
        gemm_nt(x, &self.w, &mut y, n, self.cin, self.cout, pool);
        par_rows(pool, &mut y, self.cout, &|_, row| {
            for (v, b) in row.iter_mut().zip(&self.b) {
                *v += b;
            }
        });
        y
    }
}

/// LayerNorm over the channel (last) axis.
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32, pool: Option<&Pool>) {
    let c = w.len();
    par_rows(pool, x, c, &|_, row| {
        let m = row.iter().sum::<f32>() / c as f32;
        let v = row.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / c as f32;
        let r = 1.0 / (v + eps).sqrt();
        for ((x, w), b) in row.iter_mut().zip(w).zip(b) {
            *x = (*x - m) * r * w + b;
        }
    });
}

/// GroupNorm(24, 1728) of `[T][1728]`: a group is 72 consecutive channels
/// over all T.
fn group_norm(x: &mut [f32], w: &[f32], b: &[f32], pool: Option<&Pool>) {
    let tn = x.len() / C1D;
    // Statistics a group at a time (each in the serial order), then the
    // normalization a time row at a time.
    let mut stats = vec![[0f64; 2]; 24];
    let sp = crate::pool::SendMutT::new(stats.as_mut_ptr());
    let xr: &[f32] = x;
    crate::host_gemm::run_tasks(if tn * C1D >= 1 << 16 { pool } else { None }, 24, &|g| {
        let (mut s, mut ss) = (0f64, 0f64);
        for ti in 0..tn {
            for &v in &xr[ti * C1D + g * 72..ti * C1D + g * 72 + 72] {
                s += v as f64;
                ss += v as f64 * v as f64;
            }
        }
        let n = (tn * 72) as f64;
        let m = s / n;
        let r = 1.0 / ((ss / n - m * m).max(0.0) + 1e-5).sqrt();
        // SAFETY: entry g is this task's alone.
        unsafe { *sp.at(g) = [m, r] };
    });
    par_rows(pool, x, C1D, &|_, row| {
        for (c, v) in row.iter_mut().enumerate() {
            let [m, r] = stats[c / 72];
            *v = ((*v as f64 - m) * r) as f32 * w[c] + b[c];
        }
    });
}

/// Depthwise 3×3 conv over (F, T), padding 1, no bias, on `[T][F][C]`.
fn dw3x3(x: &[f32], tn: usize, f: usize, c: usize, w: &[f32], pool: Option<&Pool>) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    par_rows(pool, &mut y, f * c, &|ti, yrow| {
        for fi in 0..f {
            let out = &mut yrow[fi * c..(fi + 1) * c];
            for di in 0..3 {
                let ff = fi as isize + di as isize - 1;
                if ff < 0 || ff >= f as isize {
                    continue;
                }
                for dj in 0..3 {
                    let tt = ti as isize + dj as isize - 1;
                    if tt < 0 || tt >= tn as isize {
                        continue;
                    }
                    let inp = &x[((tt as usize) * f + ff as usize) * c..][..c];
                    for ch in 0..c {
                        out[ch] += w[ch * 9 + di * 3 + dj] * inp[ch];
                    }
                }
            }
        }
    });
    y
}

struct ResBlock {
    c1: Vec<f32>,
    p1: Pw,
    bn1: Bn,
    c2: Vec<f32>,
    p2: Pw,
    bn2: Bn,
}

impl ResBlock {
    fn load(model: &Arc<CmfModel>, p: &str) -> Result<Self, String> {
        Ok(Self {
            c1: t(model, &format!("{p}.conv1.weight"))?,
            p1: Pw::load(model, &format!("{p}.conv1pw"))?,
            bn1: Bn::load(model, &format!("{p}.bn1"), 1e-5)?,
            c2: t(model, &format!("{p}.conv2.weight"))?,
            p2: Pw::load(model, &format!("{p}.conv2pw"))?,
            bn2: Bn::load(model, &format!("{p}.bn2"), 1e-5)?,
        })
    }
    fn apply(&self, x: &[f32], tn: usize, f: usize, pool: Option<&Pool>) -> Vec<f32> {
        let c = self.bn1.s.len();
        let h = dw3x3(x, tn, f, c, &self.c1, pool);
        let mut h = self.p1.apply(&h, pool);
        par_map(pool, &mut h, &|v| v.max(0.0));
        self.bn1.apply(&mut h, pool);
        let h = dw3x3(&h, tn, f, c, &self.c2, pool);
        let mut h = self.p2.apply(&h, pool);
        self.bn2.apply(&mut h, pool);
        par_add(pool, &mut h, x);
        par_map(pool, &mut h, &|v| v.max(0.0));
        h
    }
}

struct ConvNext {
    dw: Vec<f32>,
    dwb: Vec<f32>,
    k: usize,
    bn: Bn,
    pw: Pw,
}

struct Tcm {
    red: Pw,
    red_ln: (Vec<f32>, Vec<f32>),
    convs: Vec<ConvNext>,
    q: Pw,
    k: Pw,
    v: Pw,
    o: Pw,
    ln1: (Vec<f32>, Vec<f32>),
    ff1: Pw,
    ff2: Pw,
    ln2: (Vec<f32>, Vec<f32>),
    exp: Pw,
}

impl Tcm {
    fn load(model: &Arc<CmfModel>, p: &str) -> Result<Self, String> {
        let mut convs = Vec::new();
        for i in 0..4 {
            let q = format!("{p}.tcm.{i}");
            let dw = t(model, &format!("{q}.dwconvs.0.weight"))?;
            convs.push(ConvNext {
                k: dw.len() / HC,
                dw,
                dwb: t(model, &format!("{q}.dwconvs.0.bias"))?,
                bn: Bn::load(model, &format!("{q}.norm"), 1e-5)?,
                pw: Pw::load(model, &format!("{q}.pwconv1"))?,
            });
        }
        let a = format!("{p}.tcm.4");
        let ln = |n: &str| -> Result<(Vec<f32>, Vec<f32>), String> { Ok((t(model, &format!("{n}.weight"))?, t(model, &format!("{n}.bias"))?)) };
        Ok(Self {
            red: Pw::load(model, &format!("{p}.red_dim_conv.0"))?,
            red_ln: ln(&format!("{p}.red_dim_conv.1"))?,
            convs,
            q: Pw::load(model, &format!("{a}.attention.q_proj"))?,
            k: Pw::load(model, &format!("{a}.attention.k_proj"))?,
            v: Pw::load(model, &format!("{a}.attention.v_proj"))?,
            o: Pw::load(model, &format!("{a}.attention.out_proj"))?,
            ln1: ln(&format!("{a}.layer_norm"))?,
            ff1: Pw::load(model, &format!("{a}.feed_forward.intermediate_dense"))?,
            ff2: Pw::load(model, &format!("{a}.feed_forward.output_dense"))?,
            ln2: ln(&format!("{a}.final_layer_norm"))?,
            exp: Pw::load(model, &format!("{p}.exp_dim_conv"))?,
        })
    }

    /// `x` = `[T][1728]`, updated in place.
    fn apply(&self, x: &mut [f32], pool: Option<&Pool>) {
        let tn = x.len() / C1D;
        let mut h = self.red.apply(x, pool);
        layer_norm(&mut h, &self.red_ln.0, &self.red_ln.1, 1e-6, pool);
        for cv in &self.convs {
            let pad = (cv.k - 1) / 2;
            let mut d = vec![0f32; tn * HC];
            let hr: &[f32] = &h;
            par_rows(pool, &mut d, HC, &|ti, out| {
                out.copy_from_slice(&cv.dwb);
                for j in 0..cv.k {
                    let tt = ti as isize + j as isize - pad as isize;
                    if tt < 0 || tt >= tn as isize {
                        continue;
                    }
                    let inp = &hr[tt as usize * HC..][..HC];
                    for c in 0..HC {
                        out[c] += cv.dw[c * cv.k + j] * inp[c];
                    }
                }
            });
            cv.bn.apply(&mut d, pool);
            par_map(pool, &mut d, &crate::inference::gelu_erf);
            let y = cv.pw.apply(&d, pool);
            par_add(pool, &mut h, &y);
        }
        // Post-LN transformer layer, 4 heads of 18, no mask.
        let (q, k, v) = (self.q.apply(&h, pool), self.k.apply(&h, pool), self.v.apply(&h, pool));
        let mut att = vec![0f32; tn * HC];
        let scale = 1.0 / (18f32).sqrt();
        let ap = crate::pool::SendMutT::new(att.as_mut_ptr());
        crate::host_gemm::run_tasks(pool, tn * 4, &|task| {
            let (ti, hh) = (task / 4, task % 4);
            let qv = &q[ti * HC + hh * 18..][..18];
            let mut sc: Vec<f32> = (0..tn).map(|j| qv.iter().zip(&k[j * HC + hh * 18..][..18]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0f32;
            for e in sc.iter_mut() {
                *e = (*e - m).exp();
                s += *e;
            }
            let out = unsafe { std::slice::from_raw_parts_mut(ap.at(ti * HC + hh * 18), 18) };
            for (j, p) in sc.iter().enumerate() {
                let vv = &v[j * HC + hh * 18..][..18];
                for (o, a) in out.iter_mut().zip(vv) {
                    *o += p / s * a;
                }
            }
        });
        let o = self.o.apply(&att, pool);
        par_add(pool, &mut h, &o);
        layer_norm(&mut h, &self.ln1.0, &self.ln1.1, 1e-6, pool);
        let mut f = self.ff1.apply(&h, pool);
        par_map(pool, &mut f, &|v| 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044715 * v * v * v)).tanh()));
        let f = self.ff2.apply(&f, pool);
        par_add(pool, &mut h, &f);
        layer_norm(&mut h, &self.ln2.0, &self.ln2.1, 1e-6, pool);
        let e = self.exp.apply(&h, pool);
        par_add(pool, x, &e);
    }
}

struct Stage {
    mix: Vec<f32>,
    /// (c_in, f_in, sf, stt, mult)
    geo: (usize, usize, usize, usize, usize),
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    blocks: Vec<ResBlock>,
    squeeze: Option<(Pw, Bn)>,
    tcm: Tcm,
    gn: (Vec<f32>, Vec<f32>),
}

/// Softmax mix of feature maps: `w` = `[N][1728]` logits.
fn mix(w: &[f32], outs: &[Vec<f32>], pool: Option<&Pool>) -> Vec<f32> {
    let n = outs.len();
    let tn = outs[0].len() / C1D;
    let mut a = vec![0f32; n * C1D];
    for ch in 0..C1D {
        let m = (0..n).map(|i| w[i * C1D + ch]).fold(f32::NEG_INFINITY, f32::max);
        let s: f32 = (0..n).map(|i| (w[i * C1D + ch] - m).exp()).sum();
        for i in 0..n {
            a[i * C1D + ch] = (w[i * C1D + ch] - m).exp() / s;
        }
    }
    let mut x = vec![0f32; tn * C1D];
    par_rows(pool, &mut x, C1D, &|ti, row| {
        for (i, o) in outs.iter().enumerate() {
            for ch in 0..C1D {
                row[ch] += a[i * C1D + ch] * o[ti * C1D + ch];
            }
        }
    });
    x
}

pub struct Redim {
    real: Vec<f32>,
    imag: Vec<f32>,
    mel: Vec<f32>,
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    stem_ln: (Vec<f32>, Vec<f32>),
    stem_gn: (Vec<f32>, Vec<f32>),
    stages: Vec<Stage>,
    fin: Vec<f32>,
    head: Pw,
    pool1: Pw,
    pool2: Pw,
    bn: Bn,
    linear: Pw,
}

/// (stride (f, t), blocks, expansion) of the six stages (ReDimNet2Wrap defaults).
const STAGES: [((usize, usize), usize, usize); 6] = [((1, 1), 2, 4), ((2, 1), 3, 3), ((1, 2), 4, 2), ((2, 1), 5, 1), ((1, 2), 4, 1), ((2, 1), 3, 1)];

impl Redim {
    pub fn from_model(model: &Arc<CmfModel>) -> Result<Self, String> {
        let mut stages = Vec::new();
        let (mut c, mut f, mut stt) = (24usize, 72usize, 1usize);
        for (si, ((sf, st), nb, exp)) in STAGES.into_iter().enumerate() {
            stt *= st;
            let p = format!("backbone.stage{si}");
            let (c_in, f_in) = (c, f);
            let mult = sf * exp;
            let blocks = (0..nb).map(|b| ResBlock::load(model, &format!("{p}.{}.conv_block", 3 + b))).collect::<Result<Vec<_>, _>>()?;
            let mut idx = 3 + nb;
            let squeeze = if exp != 1 {
                let s = (Pw::load(model, &format!("{p}.{idx}.0"))?, Bn::load(model, &format!("{p}.{idx}.1"), 1e-6)?);
                idx += 1;
                Some(s)
            } else {
                None
            };
            let tcm = Tcm::load(model, &format!("{p}.{}", idx + 1))?;
            let gn = (t(model, &format!("{p}.{}.weight", idx + 3))?, t(model, &format!("{p}.{}.bias", idx + 3))?);
            stages.push(Stage {
                mix: t(model, &format!("{p}.0.w"))?,
                geo: (c_in, f_in, sf, stt, mult),
                conv_w: t(model, &format!("{p}.2.weight"))?,
                conv_b: t(model, &format!("{p}.2.bias"))?,
                blocks,
                squeeze,
                tcm,
                gn,
            });
            c *= sf;
            f /= sf;
        }
        let ln = |n: &str| -> Result<(Vec<f32>, Vec<f32>), String> { Ok((t(model, &format!("{n}.weight"))?, t(model, &format!("{n}.bias"))?)) };
        Ok(Self {
            real: t(model, "spec.torchfbank.2.real_kernel_pt")?,
            imag: t(model, "spec.torchfbank.2.image_kernel_pt")?,
            mel: t(model, "spec.torchfbank.2.melbanks_pt")?,
            stem_w: t(model, "backbone.stem.0.weight")?,
            stem_b: t(model, "backbone.stem.0.bias")?,
            stem_ln: ln("backbone.stem.1")?,
            stem_gn: ln("backbone.stem_gnorm")?,
            stages,
            fin: t(model, "backbone.fin_wght1d.w")?,
            head: Pw::load(model, "backbone.head")?,
            pool1: Pw::load(model, "pool.linear1")?,
            pool2: Pw::load(model, "pool.linear2")?,
            bn: Bn::load(model, "bn", 1e-5)?,
            linear: Pw::load(model, "linear")?,
        })
    }

    /// Log-mel features `[T][72]` of 16 kHz audio (normalized, pre-emphasized,
    /// mean-subtracted over time).
    fn features(&self, wav: &[f32], pool: Option<&Pool>) -> (Vec<f32>, usize) {
        let n = wav.len();
        let mean = wav.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var = wav.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        let x: Vec<f32> = wav.iter().map(|&v| ((v as f64 - mean) / (var.sqrt() + 1e-8)) as f32).collect();
        let mut y = vec![0f32; n];
        for i in 0..n {
            let prev = if i == 0 { x[1.min(n - 1)] } else { x[i - 1] };
            y[i] = x[i] - 0.97 * prev;
        }
        let tn = (n + 160 - 400) / 160 + 1;
        let mut frames = vec![0f32; tn * 400];
        for j in 0..tn {
            for k in 0..400 {
                let p = (j * 160 + k) as isize - 80;
                if p >= 0 && (p as usize) < n {
                    frames[j * 400 + k] = y[p as usize];
                }
            }
        }
        let mut kern = self.real.clone();
        kern.extend_from_slice(&self.imag);
        let mut spec = vec![0f32; tn * 512];
        gemm_nt(&frames, &kern, &mut spec, tn, 400, 512, pool);
        let mut power = vec![0f32; tn * 256];
        for j in 0..tn {
            for k in 0..256 {
                let (re, im) = (spec[j * 512 + k], spec[j * 512 + 256 + k]);
                power[j * 256 + k] = (re * re + im * im).clamp(1e-8, 1e8);
            }
        }
        let mut mel = vec![0f32; tn * 72];
        gemm_nt(&power, &self.mel, &mut mel, tn, 256, 72, pool);
        for v in mel.iter_mut() {
            *v = (v.clamp(1e-8, 1e8) + 1e-8).ln();
        }
        for m in 0..72 {
            let mu = (0..tn).map(|j| mel[j * 72 + m]).sum::<f32>() / tn as f32;
            for j in 0..tn {
                mel[j * 72 + m] -= mu;
            }
        }
        (mel, tn)
    }

    /// The raw (unnormalized) 192-d embedding of 16 kHz audio.
    pub fn embed(&self, wav: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let (feat, tn) = self.features(wav, pool);
        let tn = tn / 4 * 4;
        // Stem: 3×3 conv 1 → 24 (padding 1), LayerNorm over channels, GroupNorm.
        let mut x = vec![0f32; tn * C1D];
        par_rows(pool, &mut x, C1D, &|ti, xrow| {
            for fi in 0..72 {
                let out = &mut xrow[fi * 24..(fi + 1) * 24];
                out.copy_from_slice(&self.stem_b);
                for di in 0..3 {
                    let ff = fi as isize + di as isize - 1;
                    if !(0..72).contains(&ff) {
                        continue;
                    }
                    for dj in 0..3 {
                        let tt = ti as isize + dj as isize - 1;
                        if tt < 0 || tt >= tn as isize {
                            continue;
                        }
                        let v = feat[tt as usize * 72 + ff as usize];
                        for c in 0..24 {
                            out[c] += self.stem_w[c * 9 + di * 3 + dj] * v;
                        }
                    }
                }
            }
        });
        layer_norm(&mut x, &self.stem_ln.0, &self.stem_ln.1, 1e-6, pool);
        group_norm(&mut x, &self.stem_gn.0, &self.stem_gn.1, pool);
        let mut outs = vec![x];
        for st in &self.stages {
            let (c_in, f_in, sf, stt, mult) = st.geo;
            let xin = mix(&st.mix, &outs, pool);
            // Grouped patch conv: (sf, stt) patches, each output channel o
            // from input channel o / mult.
            let (tn2, f2, cout) = (tn / stt, f_in / sf, c_in * mult);
            let mut h = vec![0f32; tn2 * f2 * cout];
            par_rows(pool, &mut h, f2 * cout, &|ti, hrow| {
                for fi in 0..f2 {
                    let out = &mut hrow[fi * cout..(fi + 1) * cout];
                    for o in 0..cout {
                        let ci = o / mult;
                        let mut acc = st.conv_b[o];
                        for i in 0..sf {
                            for j in 0..stt {
                                acc += st.conv_w[(o * sf + i) * stt + j] * xin[((ti * stt + j) * f_in + fi * sf + i) * c_in + ci];
                            }
                        }
                        out[o] = acc;
                    }
                }
            });
            for b in &st.blocks {
                h = b.apply(&h, tn2, f2, pool);
            }
            if let Some((pw, bn)) = &st.squeeze {
                h = pw.apply(&h, pool);
                bn.apply(&mut h, pool);
            }
            st.tcm.apply(&mut h, pool);
            // Nearest upsample back to full rate, GroupNorm.
            let mut up = vec![0f32; tn * C1D];
            for ti in 0..tn {
                up[ti * C1D..(ti + 1) * C1D].copy_from_slice(&h[(ti / stt) * C1D..(ti / stt + 1) * C1D]);
            }
            group_norm(&mut up, &st.gn.0, &st.gn.1, pool);
            outs.push(up);
        }
        let x = mix(&self.fin, &outs, pool);
        // Head: to2d (9, 192) → 1×1 conv 192 → 224 → channels c·9 + f.
        let h = self.head.apply(&x, pool);
        let ch = 224 * 9;
        let mut z = vec![0f32; tn * ch];
        for ti in 0..tn {
            for fi in 0..9 {
                for c in 0..224 {
                    z[ti * ch + c * 9 + fi] = h[(ti * 9 + fi) * 224 + c];
                }
            }
        }
        // Attentive statistics pooling with global context.
        let mut mu = vec![0f32; ch];
        let mut sd = vec![0f32; ch];
        for c in 0..ch {
            let m = (0..tn).map(|ti| z[ti * ch + c] as f64).sum::<f64>() / tn as f64;
            let v = (0..tn).map(|ti| (z[ti * ch + c] as f64 - m).powi(2)).sum::<f64>() / (tn as f64 - 1.0).max(1.0);
            mu[c] = m as f32;
            sd[c] = ((v + 1e-7) as f32).sqrt();
        }
        let mut xin = vec![0f32; tn * 3 * ch];
        for ti in 0..tn {
            xin[ti * 3 * ch..ti * 3 * ch + ch].copy_from_slice(&z[ti * ch..(ti + 1) * ch]);
            xin[ti * 3 * ch + ch..ti * 3 * ch + 2 * ch].copy_from_slice(&mu);
            xin[ti * 3 * ch + 2 * ch..(ti + 1) * 3 * ch].copy_from_slice(&sd);
        }
        let mut a = self.pool1.apply(&xin, pool);
        a.iter_mut().for_each(|v| *v = v.tanh());
        let a = self.pool2.apply(&a, pool);
        let mut pooled = vec![0f32; 2 * ch];
        for c in 0..ch {
            let m = (0..tn).map(|ti| a[ti * ch + c]).fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = (0..tn).map(|ti| ((a[ti * ch + c] - m) as f64).exp()).sum();
            let (mut mean, mut sq) = (0f64, 0f64);
            for ti in 0..tn {
                let w = ((a[ti * ch + c] - m) as f64).exp() / s;
                let v = z[ti * ch + c] as f64;
                mean += w * v;
                sq += w * v * v;
            }
            pooled[c] = mean as f32;
            pooled[ch + c] = ((sq - mean * mean).max(1e-7)).sqrt() as f32;
        }
        self.bn.apply(&mut pooled, pool);
        self.linear.apply(&pooled, pool)
    }
}

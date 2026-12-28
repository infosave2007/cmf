//! Fish Audio's codec (`modded_dac_vq`, the DAC of S2-Pro and Drama 3):
//! 44.1 kHz mono speech ↔ frames of 10 codes, 2048 samples a frame.
//!
//! Decoding: each codebook's 8-dim vector through its `out_proj`, summed →
//! a windowed causal transformer (`quantizer.post_module`) → two ×2
//! upsamplings, a ConvNeXt block after each → the DAC decoder (×8 ×8 ×4 ×2,
//! Snake, residual dilations 1, 3, 9) → tanh. Encoding is the mirror, the
//! nearest codebook row on unit-length vectors residual by residual. Every
//! convolution is causal, so the waveform decoder runs in windows with
//! enough left context to be exact. Rows are time, `[T][channels]`.

use crate::inference::silu;
use crate::pool::Pool;
use crate::qwen3_tts::{Conv, ConvNext, ConvT, DacOp, Lin, SendMut, Snake, par_rows, rms, vec_n};
use cortiq_core::CmfModel;
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 44_100;
/// Samples of one frame of codes.
pub const FRAME_SAMPLES: usize = 2048;
/// Codebooks of a frame: the semantic one, then 9 residual.
pub const CODEBOOKS: usize = 10;

const LATENT: usize = 1024;
const CODE_DIM: usize = 8;
const HEAD: usize = 64;
const DECODER_DIM: usize = 1536;
const DECODER_RATES: [usize; 4] = [8, 8, 4, 2];
const ENCODER_DIM: usize = 64;
const ENCODER_RATES: [usize; 4] = [2, 4, 8, 8];
/// Latent rows the waveform decoder takes at once, and the ones before them
/// it reads for context: its receptive field is 6 rows at the input, 78 of
/// the ×8 stage's (10 rows), 78 of the ×64 stage's (2) and less than one
/// after, under 20 in all.
const WINDOW: usize = 256;
const CONTEXT: usize = 32;

struct Layer {
    attn_norm: Vec<f32>,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    attn_scale: Vec<f32>,
    ffn_norm: Vec<f32>,
    w1: Lin,
    w3: Lin,
    w2: Lin,
    ffn_scale: Vec<f32>,
}

/// `WindowLimitedTransformer`: causal, each row attends `window` rows, itself
/// included.
struct Transformer {
    layers: Vec<Layer>,
    norm: Vec<f32>,
    window: usize,
}

/// The nearest bfloat16 (ties to even): the reference keeps its rotary table
/// in bf16 and rotates in f32.
fn bf16(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

impl Transformer {
    fn load(model: &CmfModel, p: &str, layers: usize, window: usize) -> Result<Self, String> {
        let d = LATENT;
        let layers = (0..layers)
            .map(|l| {
                let b = format!("{p}.layers.{l}");
                let w = vec_n(model, &format!("{b}.attention.wqkv.weight"), 3 * d * d)?;
                let part = |i: usize| Lin::of(w[i * d * d..(i + 1) * d * d].to_vec(), d, d);
                Ok(Layer {
                    attn_norm: vec_n(model, &format!("{b}.attention_norm.weight"), d)?,
                    q: part(0),
                    k: part(1),
                    v: part(2),
                    o: Lin::load(model, &format!("{b}.attention.wo"), d, d, false)?,
                    attn_scale: vec_n(model, &format!("{b}.attention_layer_scale.gamma"), d)?,
                    ffn_norm: vec_n(model, &format!("{b}.ffn_norm.weight"), d)?,
                    w1: Lin::load(model, &format!("{b}.feed_forward.w1"), 3 * d, d, false)?,
                    w3: Lin::load(model, &format!("{b}.feed_forward.w3"), 3 * d, d, false)?,
                    w2: Lin::load(model, &format!("{b}.feed_forward.w2"), d, 3 * d, false)?,
                    ffn_scale: vec_n(model, &format!("{b}.ffn_layer_scale.gamma"), d)?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { layers, norm: vec_n(model, &format!("{p}.norm.weight"), d)?, window })
    }

    fn apply(&self, x: &[f32], t: usize, pool: Option<&Pool>) -> Vec<f32> {
        const EPS: f32 = 1e-5;
        let (d, heads, pairs) = (LATENT, LATENT / HEAD, HEAD / 2);
        // cos, sin of every row's pairs
        let table: Vec<(f32, f32)> = (0..t)
            .flat_map(|r| {
                (0..pairs).map(move |j| {
                    let a = r as f32 * (1.0 / 10000f32.powf((2 * j) as f32 / HEAD as f32));
                    (bf16(a.cos()), bf16(a.sin()))
                })
            })
            .collect();
        let rotate = |x: &mut [f32]| {
            let xp = SendMut(x.as_mut_ptr());
            par_rows(pool, t, &|lo, hi| {
                // SAFETY: rows lo..hi of `x` belong to this worker alone
                let rows = unsafe { std::slice::from_raw_parts_mut(xp.get().add(lo * d), (hi - lo) * d) };
                for (r, row) in rows.chunks_exact_mut(d).enumerate() {
                    let cs = &table[(lo + r) * pairs..(lo + r + 1) * pairs];
                    for h in row.chunks_exact_mut(HEAD) {
                        for (p, &(c, s)) in h.chunks_exact_mut(2).zip(cs) {
                            (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
                        }
                    }
                }
            });
        };
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> { x.chunks_exact(d).flat_map(|r| rms(r, w, EPS)).collect() };
        let add = |x: &mut [f32], y: &[f32], g: &[f32]| {
            for (a, b) in x.chunks_exact_mut(d).zip(y.chunks_exact(d)) {
                for ((a, &b), &g) in a.iter_mut().zip(b).zip(g) {
                    *a += g * b;
                }
            }
        };
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut x = x.to_vec();
        for l in &self.layers {
            let n = normed(&x, &l.attn_norm);
            let (mut q, mut k, v) = (l.q.apply(&n, t, pool), l.k.apply(&n, t, pool), l.v.apply(&n, t, pool));
            rotate(&mut q);
            rotate(&mut k);
            let mut y = vec![0f32; t * d];
            let yp = SendMut(y.as_mut_ptr());
            par_rows(pool, t, &|lo, hi| {
                // SAFETY: rows lo..hi of `y` belong to this worker alone
                let rows = unsafe { std::slice::from_raw_parts_mut(yp.get().add(lo * d), (hi - lo) * d) };
                let mut w = vec![0f32; self.window];
                for (r, row) in rows.chunks_exact_mut(d).enumerate() {
                    let r = lo + r;
                    let from = (r + 1).saturating_sub(self.window);
                    for (h, out) in row.chunks_exact_mut(HEAD).enumerate() {
                        let at = |x: usize| x * d + h * HEAD;
                        let qh = &q[at(r)..at(r) + HEAD];
                        let w = &mut w[..r + 1 - from];
                        let mut top = f32::NEG_INFINITY;
                        for (j, w) in w.iter_mut().enumerate() {
                            *w = qh.iter().zip(&k[at(from + j)..at(from + j) + HEAD]).map(|(a, b)| a * b).sum::<f32>() * scale;
                            top = top.max(*w);
                        }
                        let mut sum = 0f32;
                        for w in w.iter_mut() {
                            *w = (*w - top).exp();
                            sum += *w;
                        }
                        for (j, &w) in w.iter().enumerate() {
                            let w = w / sum;
                            for (o, &v) in out.iter_mut().zip(&v[at(from + j)..at(from + j) + HEAD]) {
                                *o += w * v;
                            }
                        }
                    }
                }
            });
            debug_assert_eq!(heads * HEAD, d);
            add(&mut x, &l.o.apply(&y, t, pool), &l.attn_scale);
            let n = normed(&x, &l.ffn_norm);
            let (mut a, b) = (l.w1.apply(&n, t, pool), l.w3.apply(&n, t, pool));
            for (a, &b) in a.iter_mut().zip(&b) {
                *a = silu(*a) * b;
            }
            add(&mut x, &l.w2.apply(&a, t, pool), &l.ffn_scale);
        }
        normed(&x, &self.norm)
    }
}

/// Snake, a 7-tap dilated convolution, Snake, a 1-tap one, added back.
struct Unit {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
}

impl Unit {
    fn load(model: &CmfModel, p: &str, c: usize, dil: usize) -> Result<Self, String> {
        Ok(Self {
            s1: Snake::plain(model, &format!("{p}.block.0"), c)?,
            c1: Conv::load(model, &format!("{p}.block.1.conv"), c, c, 7, dil, true)?,
            s2: Snake::plain(model, &format!("{p}.block.2"), c)?,
            c2: Conv::load(model, &format!("{p}.block.3.conv"), c, c, 1, 1, true)?,
        })
    }

    fn three(model: &CmfModel, p: &str, first: usize, c: usize) -> Result<Vec<Self>, String> {
        [1usize, 3, 9].into_iter().enumerate().map(|(i, dil)| Self::load(model, &format!("{p}.{}", first + i), c, dil)).collect()
    }

    fn ops(&self) -> [DacOp<'_>; 6] {
        [DacOp::Keep, DacOp::Snake(&self.s1), DacOp::Conv(&self.c1, 1), DacOp::Snake(&self.s2), DacOp::Conv(&self.c2, 1), DacOp::Add]
    }

    fn apply(&self, x: &mut [f32], t: usize, pool: Option<&Pool>) {
        let mut y = x.to_vec();
        self.s1.apply(&mut y, pool);
        let mut y = self.c1.apply(&y, t, pool);
        self.s2.apply(&mut y, pool);
        for (a, b) in x.iter_mut().zip(self.c2.apply(&y, t, pool)) {
            *a += b;
        }
    }
}

/// A codebook on its 8-dim space.
struct Book {
    /// `[codes][8]`.
    rows: Vec<f32>,
    out: Lin,
}

fn book_name(b: usize) -> String {
    if b == 0 { "d3.codec.quantizer.semantic_quantizer.quantizers.0".into() } else { format!("d3.codec.quantizer.quantizer.quantizers.{}", b - 1) }
}

fn books(model: &CmfModel) -> Result<Vec<Book>, String> {
    (0..CODEBOOKS)
        .map(|b| {
            let p = book_name(b);
            Ok(Book { rows: crate::dit::cmf_f32(model, &format!("{p}.codebook.weight"))?, out: Lin::load(model, &format!("{p}.out_proj"), LATENT, CODE_DIM, true)? })
        })
        .collect()
}

/// The sum of the codebooks' vectors, `[T][1024]`; a code past its codebook
/// reads the last row (the reference clamps).
fn from_codes(books: &[Book], frames: &[[u32; CODEBOOKS]], pool: Option<&Pool>) -> Vec<f32> {
    let mut z = vec![0f32; frames.len() * LATENT];
    for (b, book) in books.iter().enumerate() {
        let last = book.rows.len() / CODE_DIM - 1;
        let e: Vec<f32> = frames
            .iter()
            .flat_map(|f| {
                let c = (f[b] as usize).min(last);
                book.rows[c * CODE_DIM..(c + 1) * CODE_DIM].iter().copied()
            })
            .collect();
        for (a, v) in z.iter_mut().zip(book.out.apply(&e, frames.len(), pool)) {
            *a += v;
        }
    }
    z
}

/// Codes → samples.
pub struct Decoder {
    books: Vec<Book>,
    post: Transformer,
    ups: Vec<(ConvT, ConvNext)>,
    first: Conv,
    blocks: Vec<(Snake, ConvT, Vec<Unit>)>,
    snake: Snake,
    last: Conv,
    pool: Option<Arc<Pool>>,
}

impl Decoder {
    pub fn from_model(model: &CmfModel, pool: Option<Arc<Pool>>) -> Result<Self, String> {
        let (q, m) = ("d3.codec.quantizer", "d3.codec.decoder.model");
        let blocks = DECODER_RATES
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let (cin, cout, b) = (DECODER_DIM >> i, DECODER_DIM >> (i + 1), format!("{m}.{}.block", i + 1));
                Ok((Snake::plain(model, &format!("{b}.0"), cin)?, ConvT::load(model, &format!("{b}.1.conv"), cin, cout, 2 * s, s)?, Unit::three(model, &b, 2, cout)?))
            })
            .collect::<Result<_, String>>()?;
        let out = DECODER_DIM >> DECODER_RATES.len();
        Ok(Self {
            books: books(model)?,
            post: Transformer::load(model, &format!("{q}.post_module"), 8, 128)?,
            ups: (0..2)
                .map(|i| Ok((ConvT::load(model, &format!("{q}.upsample.{i}.0.conv"), LATENT, LATENT, 2, 2)?, ConvNext::load(model, &format!("{q}.upsample.{i}.1"), LATENT)?)))
                .collect::<Result<_, String>>()?,
            first: Conv::load(model, &format!("{m}.0.conv"), LATENT, DECODER_DIM, 7, 1, true)?,
            blocks,
            snake: Snake::plain(model, &format!("{m}.5"), out)?,
            last: Conv::load(model, &format!("{m}.6.conv"), out, 1, 7, 1, true)?,
            pool,
        })
    }

    /// The latent rows of `frames`, four a frame: `[4T][1024]`.
    pub fn latents(&self, frames: &[[u32; CODEBOOKS]]) -> Vec<f32> {
        let pool = self.pool.as_deref();
        let mut t = frames.len();
        if t == 0 {
            return Vec::new();
        }
        let mut x = self.post.apply(&from_codes(&self.books, frames, pool), t, pool);
        for (up, block) in &self.ups {
            x = up.apply(&x, t, pool);
            t *= up.s;
            x = block.apply(&x, t, pool);
        }
        x
    }

    fn wave(&self, x: &[f32], mut t: usize) -> Vec<f32> {
        let pool = self.pool.as_deref();
        let mut x = self.first.apply(x, t, pool);
        for (snake, up, units) in &self.blocks {
            snake.apply(&mut x, pool);
            x = up.apply(&x, t, pool);
            t *= up.s;
            for u in units {
                u.apply(&mut x, t, pool);
            }
        }
        self.snake.apply(&mut x, pool);
        let mut y = self.last.apply(&x, t, pool);
        for v in &mut y {
            *v = v.tanh();
        }
        y
    }

    /// The waveform decoder as a device chain.
    fn ops(&self) -> Vec<DacOp<'_>> {
        let mut ops = vec![DacOp::Conv(&self.first, 1)];
        for (snake, up, units) in &self.blocks {
            ops.extend([DacOp::Snake(snake), DacOp::ConvT(up)]);
            for u in units {
                ops.extend(u.ops());
            }
        }
        ops.extend([DacOp::Snake(&self.snake), DacOp::Conv(&self.last, 1)]);
        ops
    }

    /// `frames.len() · 2048` samples at 44.1 kHz.
    pub fn decode(&self, frames: &[[u32; CODEBOOKS]]) -> Vec<f32> {
        let z = self.latents(frames);
        let hop: usize = DECODER_RATES.iter().product();
        let t = z.len() / LATENT;
        // (first row, rows of context before it, end)
        let windows: Vec<(usize, usize, usize)> = (0..t).step_by(WINDOW).map(|at| (at, at.min(CONTEXT), (at + WINDOW).min(t))).collect();
        let parts: Vec<&[f32]> = windows.iter().map(|&(at, ctx, to)| &z[(at - ctx) * LATENT..to * LATENT]).collect();
        let waves = crate::gpu::dac_chain(&self.ops(), &parts).map(|mut w| {
            w.iter_mut().flatten().for_each(|v| *v = v.tanh());
            w
        });
        let mut out = Vec::with_capacity(t * hop);
        for (i, (&(at, ctx, to), x)) in windows.iter().zip(&parts).enumerate() {
            match &waves {
                Some(w) => out.extend_from_slice(&w[i][ctx * hop..]),
                None => out.extend_from_slice(&self.wave(x, to + ctx - at)[ctx * hop..]),
            }
        }
        out
    }
}

/// Samples → codes, for a voice reference.
pub struct Encoder {
    first: Conv,
    blocks: Vec<(Vec<Unit>, Snake, Conv, usize)>,
    transformer: Transformer,
    snake: Snake,
    last: Conv,
    downs: Vec<(Conv, ConvNext)>,
    pre: Transformer,
    books: Vec<Book>,
    ins: Vec<Lin>,
    pool: Option<Arc<Pool>>,
}

impl Encoder {
    pub fn from_model(model: &CmfModel, pool: Option<Arc<Pool>>) -> Result<Self, String> {
        let (q, m) = ("d3.codec.quantizer", "d3.codec.encoder.block");
        let blocks = ENCODER_RATES
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let (cin, cout, b) = (ENCODER_DIM << i, ENCODER_DIM << (i + 1), format!("{m}.{}.block", i + 1));
                Ok((Unit::three(model, &b, 0, cin)?, Snake::plain(model, &format!("{b}.3"), cin)?, Conv::load(model, &format!("{b}.4.conv"), cin, cout, 2 * s, 1, true)?, s))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            first: Conv::load(model, &format!("{m}.0.conv"), 1, ENCODER_DIM, 7, 1, true)?,
            blocks,
            transformer: Transformer::load(model, &format!("{m}.4.block.5"), 4, 512)?,
            snake: Snake::plain(model, &format!("{m}.5"), LATENT)?,
            last: Conv::load(model, &format!("{m}.6.conv"), LATENT, LATENT, 3, 1, true)?,
            downs: (0..2)
                .map(|i| Ok((Conv::load(model, &format!("{q}.downsample.{i}.0.conv"), LATENT, LATENT, 2, 1, true)?, ConvNext::load(model, &format!("{q}.downsample.{i}.1"), LATENT)?)))
                .collect::<Result<_, String>>()?,
            pre: Transformer::load(model, &format!("{q}.pre_module"), 8, 128)?,
            books: books(model)?,
            ins: (0..CODEBOOKS).map(|b| Lin::load(model, &format!("{}.in_proj", book_name(b)), CODE_DIM, LATENT, true)).collect::<Result<_, String>>()?,
            pool,
        })
    }

    /// What the quantizers read, one row a frame, `[T][1024]`.
    pub fn latents(&self, wav: &[f32]) -> Vec<f32> {
        let pool = self.pool.as_deref();
        let mut t = wav.len().next_multiple_of(FRAME_SAMPLES);
        let mut x = wav.to_vec();
        x.resize(t, 0.0);
        let mut ops = vec![DacOp::Conv(&self.first, 1)];
        for (units, snake, down, s) in &self.blocks {
            ops.extend(units.iter().flat_map(Unit::ops));
            ops.extend([DacOp::Snake(snake), DacOp::Conv(down, *s)]);
        }
        if let Some(y) = crate::gpu::dac_chain(&ops, &[&x]).and_then(|mut y| y.pop()) {
            x = y;
            t /= ENCODER_RATES.iter().product::<usize>();
        } else {
            x = self.first.apply(&x, t, pool);
            for (units, snake, down, s) in &self.blocks {
                for u in units {
                    u.apply(&mut x, t, pool);
                }
                snake.apply(&mut x, pool);
                x = down.apply_strided(&x, t, *s, pool);
                t = t.div_ceil(*s);
            }
        }
        x = self.transformer.apply(&x, t, pool);
        self.snake.apply(&mut x, pool);
        x = self.last.apply(&x, t, pool);
        for (down, block) in &self.downs {
            x = down.apply_strided(&x, t, 2, pool);
            t = t.div_ceil(2);
            x = block.apply(&x, t, pool);
        }
        self.pre.apply(&x, t, pool)
    }

    /// The codes of mono 44.1 kHz audio, the tail padded to a whole frame.
    pub fn encode(&self, wav: &[f32]) -> Vec<[u32; CODEBOOKS]> {
        if wav.is_empty() {
            return Vec::new();
        }
        let pool = self.pool.as_deref();
        let mut z = self.latents(wav);
        let t = z.len() / LATENT;
        let mut frames = vec![[0u32; CODEBOOKS]; t];
        for (b, (book, proj)) in self.books.iter().zip(&self.ins).enumerate() {
            let e = proj.apply(&z, t, pool);
            let unit = |r: &[f32]| -> Vec<f32> {
                let n = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                r.iter().map(|v| v / n).collect()
            };
            let rows: Vec<f32> = book.rows.chunks_exact(CODE_DIM).flat_map(unit).collect();
            let mut picked = Vec::with_capacity(t * CODE_DIM);
            for (f, r) in frames.iter_mut().zip(e.chunks_exact(CODE_DIM)) {
                let r = unit(r);
                let score = |c: &[f32]| c.iter().zip(&r).map(|(a, b)| a * b).sum::<f32>();
                let best = rows.chunks_exact(CODE_DIM).map(score).enumerate().fold((0, f32::NEG_INFINITY), |m, (i, s)| if s > m.1 { (i, s) } else { m }).0;
                f[b] = best as u32;
                picked.extend_from_slice(&book.rows[best * CODE_DIM..(best + 1) * CODE_DIM]);
            }
            for (a, v) in z.iter_mut().zip(book.out.apply(&picked, t, pool)) {
                *a -= v;
            }
        }
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_the_nearest_even() {
        assert_eq!(bf16(1.0), 1.0);
        assert_eq!(bf16(1.0 + 1.0 / 256.0), 1.0); // a tie, to the even side
        assert_eq!(bf16(1.0 + 3.0 / 256.0), 1.0 + 2.0 / 128.0);
        assert_eq!(bf16(-0.123456), -0.12353515625);
    }
}

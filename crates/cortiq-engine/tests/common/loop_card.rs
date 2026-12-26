//! What the card tests of the stack of `glm_loop` share: small random models in the tiled codecs for the card, the same numbers as f32
//! for the host, and how far apart their answers may be.

use super::tiled_synth::{encode_q2tp_synth, encode_q4tp_synth};
use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::quant::{dequant_q2tp, dequant_q4tp, dequant_q8_2f, encode_q8_2f};
use cortiq_core::types::{ModelArch, TensorDtype};
use cortiq_engine::glm_loop::{self, Cfg, Globals, Layer, State};
use cortiq_engine::gpu;
use std::sync::Arc;

pub const DIM: usize = 256;
pub const VOCAB: usize = 512;
/// The spread of the smaller weights: a stack of them passes a rounding on without making it much larger, so that the card's
/// errors have bounds of their own there. One of full size (1.0) makes some choices of experts and positions fall the other way at
/// a rounding, on the host as well: there the bound is what the host does itself.
pub const SMALL: f32 = 0.5;
/// What a rounding to f16, which the card's matrices go through, changes a number by.
pub const DUST: f32 = 1.0 / 4096.0;
/// So many roundings: which choice falls the other way, and how far that carries, differs from one to the next.
pub const ROUGH: usize = 8;

pub struct Rng(u64);

impl Rng {
    pub fn next(&mut self) -> f32 {
        (self.0 ^= self.0 << 13, self.0 ^= self.0 >> 7, self.0 ^= self.0 << 17);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Normal numbers of spread `s`.
    pub fn normal(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| ((0..12).map(|_| self.next()).sum::<f32>() - 6.0) * s).collect()
    }
}

/// The files: as the card takes it, its numbers as f32, and those a rounding to f16 away, several times, for how far the model
/// itself carries such a difference.
pub struct Files {
    tiled: CmfStreamWriter,
    plain: CmfStreamWriter,
    rough: Vec<CmfStreamWriter>,
    pub rng: Rng,
    dust: Rng,
    /// Of the weights, over the root of a row's length.
    pub spread: f32,
}

impl Files {
    pub fn vec(&mut self, name: &str, v: &[f32], shape: &[usize]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        for f in [&mut self.tiled, &mut self.plain].into_iter().chain(&mut self.rough) {
            f.push(name, TensorDtype::F32, shape, &b).unwrap();
        }
    }

    /// Weights about one.
    pub fn norm(&mut self, name: &str, n: usize) {
        let v: Vec<f32> = self.rng.normal(n, 0.2).iter().map(|x| 1.0 + x).collect();
        self.vec(name, &v, &[n]);
    }

    pub fn mat(&mut self, name: &str, rows: usize, cols: usize, dtype: TensorDtype) {
        let v = self.rng.normal(rows * cols, self.spread * (cols as f32).powf(-0.5));
        let mut back = vec![0f32; rows * cols];
        let packed = match dtype {
            TensorDtype::Q4TiledP => {
                let b = encode_q4tp_synth(&v, rows, cols);
                dequant_q4tp(&b, rows, cols, &mut back);
                b
            }
            TensorDtype::Q2TiledP => {
                let b = encode_q2tp_synth(&v, rows, cols);
                dequant_q2tp(&b, rows, cols, &mut back);
                b
            }
            _ => {
                let b = encode_q8_2f(&v, rows, cols);
                dequant_q8_2f(&b, rows, cols, &mut back);
                b
            }
        };
        self.tiled.push(name, dtype, &[rows, cols], &packed).unwrap();
        let b: Vec<u8> = back.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.plain.push(name, TensorDtype::F32, &[rows, cols], &b).unwrap();
        for f in &mut self.rough {
            let dust = self.dust.normal(rows * cols, DUST);
            let b: Vec<u8> = back.iter().zip(dust).flat_map(|(x, d)| (x * (1.0 + d)).to_le_bytes()).collect();
            f.push(name, TensorDtype::F32, &[rows, cols], &b).unwrap();
        }
    }

    pub fn glu(&mut self, p: &str, inter: usize, up: TensorDtype) {
        self.mat(&format!("{p}.gate_proj.weight"), inter, DIM, up);
        self.mat(&format!("{p}.up_proj.weight"), inter, DIM, up);
        self.mat(&format!("{p}.down_proj.weight"), DIM, inter, TensorDtype::Q4TiledP);
    }

    /// Files of the test `name`, and where they are.
    pub fn new(name: &str, spread: f32) -> (Self, Vec<std::path::PathBuf>) {
        static BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let b = BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let at = |k: String| std::env::temp_dir().join(format!("{name}_{}_{b}_{k}.cmf", std::process::id()));
        let paths: Vec<_> = ["tiled".into(), "plain".into()].into_iter().chain((0..ROUGH).map(|i| format!("rough{i}"))).map(at).collect();
        let mut to = paths.iter().map(|p| CmfStreamWriter::new(p, 1 << 18).unwrap());
        let w = Self { tiled: to.next().unwrap(), plain: to.next().unwrap(), rough: to.collect(), rng: Rng(0x5EED_CAFE_BEEF_1234), dust: Rng(0xD057_D057_1234_5678), spread };
        (w, paths)
    }

    /// The models of the files, the card's first.
    pub fn finish(self, header: &CmfHeader, arch: &ModelArch, paths: Vec<std::path::PathBuf>) -> Vec<Side> {
        for f in [self.tiled, self.plain].into_iter().chain(self.rough) {
            f.finish(header, None, None).unwrap();
        }
        let side = |p: std::path::PathBuf| {
            let model = Arc::new(CmfModel::open(&p).unwrap());
            let (g, layers, cfg, _) = glm_loop::load(&model, arch).unwrap();
            Side { g, layers, cfg, _file: File(p) }
        };
        paths.into_iter().map(side).collect()
    }
}

pub struct Side {
    pub g: Globals,
    pub layers: Vec<Layer>,
    pub cfg: Cfg,
    _file: File,
}

/// Goes with the model: a shelf of experts reads the file as long as it is used.
pub struct File(std::path::PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub struct Card<'a> {
    pub s: &'a Side,
    pub id: u64,
}

impl Card<'_> {
    /// `ids` at `pos`, the logits of the last `want` rows.
    pub fn run(&self, ids: &[u32], pos: usize, want: usize) -> Vec<f32> {
        let mut lg = Vec::new();
        assert!(gpu::glm_loop_forward(&self.s.g, &self.s.layers, &self.s.cfg, self.id, ids, pos, want, &mut lg, None).is_ok(), "the card did not take {} rows at {pos}", ids.len());
        assert_eq!(lg.len(), want * VOCAB);
        lg
    }
}

/// Checks that failed: all of them run first.
pub static BAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The rows' errors over the reference's spread: the median and the worst below bounds, the same best tokens but a few.
/// `choice`: past the index's topk, where a random model has near ties at every choice and one that falls the other way is
/// seen in all that follows. `rough`: the host's own answers with weights a rounding away; the card may not be much further off than
/// the furthest of them.
pub fn check(label: &str, got: &[f32], (want, rough): (&[f32], Vec<&[f32]>), choice: bool, small: bool) {
    assert!(got.len() == want.len() && rough.iter().all(|r| r.len() == want.len()));
    let far = |g: &[f32], w: &[f32]| (g.iter().zip(w).map(|(g, w)| (g - w) * (g - w)).sum::<f32>() / w.iter().map(|w| w * w).sum::<f32>()).sqrt();
    let best = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let own: Vec<Vec<f32>> = rough
        .iter()
        .map(|r| {
            let mut e: Vec<f32> = r.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)).map(|(r, w)| far(r, w)).collect();
            e.sort_by(f32::total_cmp);
            e
        })
        .collect();
    let own_same = rough.iter().map(|r| r.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)).filter(|(r, w)| best(r) == best(w)).count()).min().unwrap();
    let (mut errs, mut same) = (Vec::new(), 0);
    for (g, w) in got.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)) {
        assert!(g.iter().all(|x| x.is_finite()), "[{label}] numbers that are none");
        errs.push(far(g, w));
        same += usize::from(best(g) == best(w));
    }
    let n = errs.len();
    let mut sorted = errs.clone();
    sorted.sort_by(f32::total_cmp);
    let over = |v: &[f32]| v.iter().filter(|&&e| e > 0.1).count();
    let most = |i: usize| own.iter().map(|e| e[i]).fold(0.0, f32::max);
    let (own_mid, own_worst, own_over) = (most(n / 2), most(n - 1), own.iter().map(|e| over(e)).max().unwrap());
    println!("[{label}]: median {:.2e}, worst {:.2e}, best tokens {same}/{n}, {} rows over 0.1; the host a rounding away: {:.2e}, {:.2e}, {}, best tokens {own_same}", sorted[n / 2], sorted[n - 1], over(&errs), own_mid, own_worst, own_over);
    if sorted[n - 1] > 0.1 {
        println!("  by row: {}", errs.iter().map(|e| format!("{e:.1e}")).collect::<Vec<_>>().join(" "));
    }
    let (mid, worst, few) = match (small, choice) {
        (true, true) => (0.1, 0.6, n / 4),
        (true, false) => (5e-3, 0.3, n / 16),
        _ => (f32::MAX, f32::MAX, n),
    };
    let bad = [
        (sorted[n / 2] >= mid, "median"),
        (sorted[n - 1] >= worst, "worst"),
        (same + 1 + few < n, "best tokens"),
        (sorted[n / 2] > 4.0 * own_mid, "median against the host's own"),
        (over(&errs) > own_over + n / 8 + 2, "rows over 0.1 against the host's own"),
        (same + n / 8 + 2 < own_same, "best tokens against the host's own"),
    ];
    for (is, what) in bad {
        if is {
            println!("  !! {what}");
            BAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Rows `a .. b` of the host's answers: of the numbers the card has, and of those a rounding away.
pub fn part(of: &[Vec<f32>], a: usize, b: usize) -> (&[f32], Vec<&[f32]>) {
    (&of[0][a * VOCAB..b * VOCAB], of[1..].iter().map(|r| &r[a * VOCAB..b * VOCAB]).collect())
}

/// The text after `prompt`, and how many drafts held.
pub fn greedy(s: &Side, prompt: &[u32], n: usize, drafts: bool) -> (Vec<u32>, usize) {
    let (mut st, mut lg) = (State::new(&s.cfg, s.layers.len()), Vec::new());
    glm_loop::forward_prompt(&s.g, &s.layers, &s.cfg, &mut st, prompt, 0, None, &mut lg, None);
    let mut ids = prompt.to_vec();
    let best = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0 as u32;
    ids.push(best(&lg));
    let mut held = 0;
    while ids.len() < prompt.len() + n {
        let pos = ids.len() - 1;
        let r = if drafts { glm_loop::spec_round(&s.g, &s.layers, &s.cfg, &mut st, pos, &ids, 5, None, &|_| false, None) } else { None };
        match r {
            Some(r) => {
                held += r.accepted.len();
                ids.extend(&r.accepted);
                ids.push(r.bonus.unwrap());
            }
            None => {
                glm_loop::forward_token(&s.g, &s.layers, &s.cfg, &mut st, ids[pos], pos, None, &mut lg, true, None);
                ids.push(best(&lg));
            }
        }
    }
    ids.truncate(prompt.len() + n);
    (ids[prompt.len()..].to_vec(), held)
}

/// Short prompts, and tokens after them, while a long one is read, until some have gone between its layers: the host's answers for all.
/// `ids`, `long`: the texts and the host's rows; `small`: as [`check`] has it.
pub fn beside(tag: &dyn Fn(&str) -> String, card: &Side, (ids, want): (&[u32], &[Vec<f32>]), (long, told): (&[u32], &[Vec<f32>]), small: bool) {
    let start = glm_loop::read_aside();
    // on Vulkan a pass takes 256 rows at most: nobody waits long for its end
    let long_passes = std::env::var("CMF_GPU").as_deref() == Ok("cuda");
    let read = |st: &mut State, ids: &[u32]| {
        let mut lg = Vec::new();
        glm_loop::forward_prompt(&card.g, &card.layers, &card.cfg, st, ids, 0, None, &mut lg, None);
        lg
    };
    let (mut longs, mut shorts, mut rounds) = (Vec::new(), vec![Vec::new(); 3], 0);
    const TEXTS: [usize; 3] = [21, 60, 163];
    while rounds < 3 || (long_passes && rounds < 60 && glm_loop::read_aside() < start + 40) {
        rounds += 1;
        let done = std::sync::atomic::AtomicBool::new(false);
        let (a, b) = std::thread::scope(|s| {
            let one = s.spawn(|| {
                let lg = read(&mut State::new(&card.cfg, card.layers.len()), long);
                done.store(true, std::sync::atomic::Ordering::Relaxed);
                lg
            });
            let two: Vec<_> = (0..2)
                .map(|i| {
                    let done = &done;
                    s.spawn(move || {
                        let mut got = Vec::new();
                        while !done.load(std::sync::atomic::Ordering::Relaxed) {
                            let which = (got.len() + i) % 3;
                            let n = TEXTS[which];
                            let mut st = State::new(&card.cfg, card.layers.len());
                            let mut rows = read(&mut st, &ids[..n]);
                            for p in n..n + 3 {
                                let mut lg = Vec::new();
                                glm_loop::forward_token(&card.g, &card.layers, &card.cfg, &mut st, ids[p], p, None, &mut lg, true, None);
                                rows.extend(lg);
                            }
                            got.push((which, rows));
                        }
                        got
                    })
                })
                .collect();
            (one.join().unwrap(), two.into_iter().flat_map(|t| t.join().unwrap()).collect::<Vec<_>>())
        });
        longs.push(a);
        b.into_iter().for_each(|(which, rows)| shorts[which].push(rows));
    }
    let parts = glm_loop::read_aside() - start;
    println!("{}: {parts} parts of {} short prompts between the layers of {rounds} long ones", tag("beside a long one"), shorts.iter().map(Vec::len).sum::<usize>());
    assert!(parts > 0 || !long_passes, "no short prompt went between the layers of a long one");
    // the same rows many times: the worst of them counts as one text's
    let worst = |all: &[Vec<f32>], want: &[f32]| {
        let far = |g: &[f32]| g.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum::<f32>();
        all.iter().max_by(|a, b| far(a).total_cmp(&far(b))).cloned()
    };
    for (which, n) in TEXTS.into_iter().enumerate() {
        let rows = part(want, n - 1, n + 3);
        if let Some(got) = worst(&shorts[which], rows.0) {
            check(&tag(&format!("a prompt of {n} beside a long one, the worst of {}", shorts[which].len())), &got, rows, n + 3 > 64, small);
        }
    }
    let rows = part(told, long.len() - 1, long.len());
    check(&tag(&format!("the long one, the worst of {rounds}")), &worst(&longs, rows.0).unwrap(), rows, true, small);
}

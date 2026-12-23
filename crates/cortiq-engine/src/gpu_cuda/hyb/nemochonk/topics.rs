//! Cores by topic. An answer asks for fewer experts than the cards hold, but every subject has its own: four misses of
//! five are experts the answer at hand has not used before. So the use that past answers made of the experts is kept, in
//! a file beside the profile, and by what an answer has asked for so far its likeness to each of them tells which
//! experts it will ask for next. `CMF_NC_TOPICS=0` turns it off.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

/// Answers remembered; the two most alike become one when there are more.
const KEEP: usize = 96;
/// An answer shorter than this many steps says too little to be kept.
const SHORT: usize = 24;
/// How much of what was asked for a step leaves to the next, as evidence.
const FADE: f32 = 0.98;
/// The picks of a step hang together, one says much less than its chance would have it.
const TEMPER: f32 = 0.01;
/// Steps of use the forecast stands for beside the uses counted.
const WEIGHT: f32 = 30.0;
/// Rows of a prompt that count as evidence at most.
const PROMPT_ROWS: f32 = 128.0;
/// Uses to come below which an expert is not fetched ahead.
pub(super) const LEAST: f32 = 0.1;
/// Experts waiting for a card beside which none is fetched ahead.
pub(super) const LINE: usize = 12;
const MAGIC: &[u8; 8] = b"NCTOPIC1";

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_TOPICS").as_deref() != Ok("0"))
}

/// The file of the topics that belong to a profile.
pub(super) fn path(profile: &std::path::Path) -> std::path::PathBuf {
    let mut p = profile.as_os_str().to_os_string();
    p.push(".topics");
    p.into()
}

enum Seen {
    /// The experts a step's rows asked for, as `layer * experts + expert`, and the rows.
    Step(Vec<u32>, usize),
    /// How often a prompt's rows asked for each expert of a layer, and the rows.
    Prompt(Vec<(u32, u32)>, usize),
}

/// What the step's thread has of it.
pub(super) struct Topics {
    tx: Sender<Seen>,
    step: Mutex<(usize, Vec<u32>)>,
    /// The forecast (uses of every expert, layer by layer) and how many there have been.
    told: Arc<(AtomicU32, Mutex<Arc<Vec<f32>>>)>,
    experts: usize,
}

impl Topics {
    /// `usual`: the profile's counts, layer by layer; `from` the file to begin with, `to` the one to keep.
    pub(super) fn new(
        usual: &[Vec<u64>],
        experts: usize,
        from: Option<std::path::PathBuf>,
        to: Option<std::path::PathBuf>,
    ) -> Option<Self> {
        let layers = usual.len();
        let mut rate = Vec::with_capacity(layers * experts);
        for row in usual {
            // a row of a step asks for ten experts of a layer
            let sum = row.iter().sum::<u64>().max(1) as f32;
            rate.extend((0..experts).map(|e| row.get(e).copied().unwrap_or(0) as f32 * 10.0 / sum));
        }
        let mut mind = Mind::new(rate, layers, experts, to);
        if let Some(p) = from.filter(|p| p.exists()) {
            match mind.load(&p) {
                Ok(n) => tracing::info!("mistral_large5: {n} topics of past answers from {}", p.display()),
                Err(e) => tracing::warn!("mistral_large5: the topics of {} are not used: {e}", p.display()),
            }
        }
        let told = Arc::new((AtomicU32::new(0), Mutex::new(Arc::new(Vec::new()))));
        let (tx, rx) = std::sync::mpsc::channel();
        let out = told.clone();
        std::thread::Builder::new().name("nc-topics".into()).spawn(move || mind.run(&rx, &out)).ok()?;
        Some(Self { tx, step: Mutex::new((usize::MAX, Vec::new())), told, experts })
    }

    /// The experts layer `li` was asked for by a step's `n` rows. The layers of a step come in their order.
    pub(super) fn step(&self, li: usize, picks: &[i32], n: usize) {
        let mut s = self.step.lock().unwrap();
        if li <= s.0 && !s.1.is_empty() {
            let _ = self.tx.send(Seen::Step(std::mem::take(&mut s.1), n));
        }
        s.0 = li;
        s.1.extend(picks.iter().filter(|&&p| (p as usize) < self.experts).map(|&p| (li * self.experts) as u32 + p as u32));
    }

    /// The same of a prompt's `rows` rows: `uses` by expert.
    pub(super) fn prompt(&self, li: usize, uses: impl Iterator<Item = (usize, u32)>, rows: usize) {
        let at = (li * self.experts) as u32;
        let _ = self.tx.send(Seen::Prompt(uses.filter(|u| u.1 > 0).map(|(e, n)| (at + e as u32, n)).collect(), rows));
    }

    /// The forecast for layer `li` when it is another than number `had`: its number, into `out`.
    pub(super) fn tell(&self, li: usize, had: &mut u32, out: &mut Vec<f32>) {
        let now = self.told.0.load(Ordering::Acquire);
        if now == *had {
            return;
        }
        *had = now;
        let told = self.told.1.lock().unwrap().clone();
        out.clear();
        out.extend_from_slice(told.get(li * self.experts..(li + 1) * self.experts).unwrap_or(&[]));
    }
}

struct Core {
    /// Uses by a row, every expert of every layer.
    rate: Vec<f32>,
    steps: f32,
}

struct Mind {
    layers: usize,
    experts: usize,
    /// The use by all that was ever asked, by a row.
    usual: Vec<f32>,
    cores: Vec<Core>,
    /// Logarithms of the cores' rates, the cores of an expert side by side.
    logs: Vec<f32>,
    like: Vec<f32>,
    /// The answer at hand: its uses, steps and rows.
    now: Vec<f32>,
    steps: usize,
    rows: f32,
    /// Rows a step has had of late.
    width: f32,
    to: Option<std::path::PathBuf>,
}

impl Mind {
    fn new(usual: Vec<f32>, layers: usize, experts: usize, to: Option<std::path::PathBuf>) -> Self {
        let now = vec![0.0; usual.len()];
        Self { layers, experts, usual, cores: Vec::new(), logs: Vec::new(), like: Vec::new(), now, steps: 0, rows: 0.0, width: 2.7, to }
    }

    fn run(mut self, rx: &Receiver<Seen>, out: &(AtomicU32, Mutex<Arc<Vec<f32>>>)) {
        while let Ok(first) = rx.recv() {
            let (mut all, mut turn) = (vec![first], false);
            all.extend(rx.try_iter());
            for seen in all {
                match seen {
                    Seen::Step(picks, n) => {
                        self.like.iter_mut().for_each(|l| *l *= FADE);
                        for &i in &picks {
                            self.now[i as usize] += 1.0;
                            self.count(i as usize, 1.0);
                        }
                        self.steps += 1;
                        self.rows += n as f32;
                        self.width += 0.05 * (n as f32 - self.width);
                        turn |= self.steps % 4 == 1;
                    }
                    Seen::Prompt(uses, rows) => {
                        // a prompt after steps: another answer begins
                        if self.steps > 0 {
                            self.keep();
                        }
                        let part = (PROMPT_ROWS / rows.max(1) as f32).min(1.0);
                        uses.iter().for_each(|&(i, n)| self.count(i as usize, n as f32 * part));
                        turn = true;
                    }
                }
            }
            if turn && !self.cores.is_empty() {
                *out.1.lock().unwrap() = Arc::new(self.forecast());
                out.0.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// `n` more uses of expert `i` as evidence.
    fn count(&mut self, i: usize, n: f32) {
        let k = self.like.len();
        for (l, g) in self.like.iter_mut().zip(&self.logs[i * k..(i + 1) * k]) {
            *l += n * g;
        }
    }

    /// The uses to come: the cores' rates by their likeness to the answer at hand.
    fn forecast(&self) -> Vec<f32> {
        let top = self.like.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let share: Vec<f32> = self.like.iter().map(|l| ((l - top) * TEMPER).exp()).collect();
        let sum: f32 = share.iter().sum();
        let mut out = vec![0.0f32; self.usual.len()];
        for (c, s) in self.cores.iter().zip(share) {
            let s = s / sum;
            if s > 0.003 {
                out.iter_mut().zip(&c.rate).for_each(|(o, r)| *o += s * WEIGHT * self.width * r);
            }
        }
        out
    }

    /// The answer at hand has ended: it is a core of its own, or a part of the one it is most like.
    fn keep(&mut self) {
        if self.steps >= SHORT {
            let rate = self.now.iter().map(|u| u / self.rows.max(1.0)).collect();
            self.cores.push(Core { rate, steps: self.steps as f32 });
            if self.cores.len() > KEEP {
                self.join();
            }
            self.learn();
            if let Some(p) = &self.to
                && let Err(e) = self.save(p)
            {
                tracing::warn!("mistral_large5: the topics are not saved to {}: {e}", p.display());
            }
        }
        self.like.iter_mut().for_each(|l| *l = 0.0);
        self.now.iter_mut().for_each(|u| *u = 0.0);
        (self.steps, self.rows) = (0, 0.0);
    }

    /// The two cores most alike become one.
    fn join(&mut self) {
        let long: Vec<f32> = self.cores.iter().map(|c| c.rate.iter().map(|r| r * r).sum::<f32>().sqrt().max(1e-9)).collect();
        let mut best = (f32::NEG_INFINITY, 0, 1);
        for b in 1..self.cores.len() {
            for a in 0..b {
                let dot: f32 = self.cores[a].rate.iter().zip(&self.cores[b].rate).map(|(x, y)| x * y).sum();
                let like = dot / (long[a] * long[b]);
                if like > best.0 {
                    best = (like, a, b);
                }
            }
        }
        let b = self.cores.remove(best.2);
        let a = &mut self.cores[best.1];
        let part = b.steps / (a.steps + b.steps);
        a.rate.iter_mut().zip(&b.rate).for_each(|(x, y)| *x += part * (y - *x));
        // an old core still learns from new answers
        a.steps = (a.steps + b.steps).min(2000.0);
    }

    /// The logarithms and the likeness for the cores there are now.
    fn learn(&mut self) {
        let k = self.cores.len();
        self.like = vec![0.0; k];
        self.logs = vec![0.0; k * self.usual.len()];
        for (j, c) in self.cores.iter().enumerate() {
            for (i, (r, u)) in c.rate.iter().zip(&self.usual).enumerate() {
                self.logs[i * k + j] = (0.9 * r + 0.1 * u + 4e-5).ln();
            }
        }
    }

    fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = MAGIC.to_vec();
        for n in [self.layers, self.experts, self.cores.len()] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        for c in &self.cores {
            out.extend_from_slice(&c.steps.to_le_bytes());
            out.extend(c.rate.iter().map(|r| (r * 255.0).round().clamp(0.0, 255.0) as u8));
        }
        let tmp = path.with_extension("topics.tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)
    }

    fn load(&mut self, path: &std::path::Path) -> Result<usize, String> {
        let all = std::fs::read(path).map_err(|e| e.to_string())?;
        let word = |at: usize| all.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let (Some(layers), Some(experts), Some(n)) = (word(8), word(12), word(16)) else { return Err("it is cut short".into()) };
        let size = 4 + self.usual.len();
        if !all.starts_with(MAGIC) || (layers as usize, experts as usize) != (self.layers, self.experts) {
            return Err("it is of another model".into());
        }
        if all.len() != 20 + n as usize * size {
            return Err("it is cut short".into());
        }
        self.cores = all[20..]
            .chunks_exact(size)
            .map(|c| Core {
                steps: f32::from_le_bytes(c[..4].try_into().unwrap()),
                rate: c[4..].iter().map(|&b| b as f32 / 255.0).collect(),
            })
            .collect();
        self.learn();
        Ok(self.cores.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of eight experts; answers of kind 0 ask for experts 0 and 1, of kind 1 for 6 and 7.
    fn answer(m: &mut Mind, kind: usize, steps: usize) {
        for _ in 0..steps {
            for i in [0usize, 1, 8, 9].map(|i| i + 6 * kind) {
                m.now[i] += 1.0;
                m.count(i, 1.0);
            }
            m.steps += 1;
            m.rows += 1.0;
        }
    }

    #[test]
    fn an_answer_is_told_by_those_like_it() {
        let dir = std::env::temp_dir().join(format!("nc-topics-{}", std::process::id()));
        let new = || Mind::new(vec![1.25; 16], 2, 8, Some(dir.clone()));
        let mut m = new();
        answer(&mut m, 0, 30);
        m.keep();
        answer(&mut m, 1, 30);
        m.keep();
        // too short to be kept
        answer(&mut m, 1, 3);
        m.keep();
        assert_eq!(m.cores.len(), 2);

        let mut m = new();
        assert_eq!(m.load(&dir), Ok(2));
        answer(&mut m, 1, 200);
        let told = m.forecast();
        assert!(told[7] > 50.0 && told[14] > 50.0, "{told:?}");
        assert!(told[0] < 1.0 && told[3] == 0.0, "{told:?}");
        assert!(Mind::new(vec![1.0; 8], 1, 8, None).load(&dir).is_err());
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn the_two_most_alike_become_one() {
        let mut m = Mind::new(vec![1.25; 16], 2, 8, None);
        for kind in (0..KEEP + 1).map(|i| usize::from(i == 5)) {
            answer(&mut m, kind, SHORT);
            m.keep();
        }
        assert_eq!(m.cores.len(), KEEP);
        assert_eq!(m.cores.iter().filter(|c| c.rate[6] > 0.0).count(), 1);
    }
}

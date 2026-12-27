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
/// Experts waiting for a card beside which none is fetched ahead (`CMF_NC_TOPICS_LINE=N`, 2: with 12 a guess took the way of an
/// expert a step had asked for).
pub(super) fn line() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_NC_TOPICS_LINE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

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

/// A prompt gets its own publication target. The worker can finish a slow
/// forecast for the previous answer without making it visible to this one.
type Forecast = Arc<(AtomicU32, Mutex<Arc<Vec<f32>>>)>;

enum Seen {
    Begin(Forecast),
    /// The experts a step's rows asked for, as `layer * experts + expert`, and the rows.
    Step(Vec<u32>, usize),
    /// How often a prompt's rows asked for each expert of a layer, and the rows.
    Prompt(Vec<(u32, u32)>, usize),
}

/// What the step's thread has of it.
pub(super) struct Topics {
    tx: Sender<Seen>,
    picks: Mutex<Vec<u32>>,
    /// The forecast (uses of every expert, layer by layer) and how many there have been.
    told: Forecast,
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
        let told = Forecast::default();
        let (tx, rx) = std::sync::mpsc::channel();
        let out = told.clone();
        std::thread::Builder::new().name("nc-topics".into()).spawn(move || mind.run(&rx, out)).ok()?;
        Some(Self { tx, picks: Mutex::default(), told, experts })
    }

    /// Called before any of the prompt's layers, while the keeper is idle.
    pub(super) fn begin_prompt(&mut self) {
        self.told = Forecast::default();
        let _ = self.tx.send(Seen::Begin(self.told.clone()));
    }

    /// A layer may be counted inline or by the keeper. Layer order is not
    /// a step boundary; both lanes belong to the same round.
    pub(super) fn collect(&self, li: usize, picks: &[i32]) {
        let at = (li * self.experts) as u32;
        self.picks.lock().unwrap().extend(picks.iter().filter(|&&p| (p as usize) < self.experts).map(|&p| at + p as u32));
    }

    /// The keeper has finished all layers of this step. Short prompt
    /// blocks use the decode kernels too, but are not answer evidence.
    pub(super) fn finish(&self, rows: usize, prompt: bool, complete: bool) {
        let picks = std::mem::take(&mut *self.picks.lock().unwrap());
        if !complete || picks.is_empty() {
            return;
        }
        let event = if prompt {
            Seen::Prompt(picks.into_iter().map(|p| (p, 1)).collect(), rows)
        } else {
            Seen::Step(picks, rows)
        };
        let _ = self.tx.send(event);
    }

    /// A large prompt block or span: `uses` by expert for this layer.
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
        if now == 0 {
            out.clear();
            return;
        }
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
    /// Lower triangle: a pair changes only when one of its cores is merged.
    similarity: Vec<Vec<Option<f32>>>,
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
        Self {
            layers, experts, usual, cores: Vec::new(), similarity: Vec::new(), logs: Vec::new(), like: Vec::new(),
            now, steps: 0, rows: 0.0, width: 2.7, to,
        }
    }

    fn run(mut self, rx: &Receiver<Seen>, mut out: Forecast) {
        // Revisions stay distinct across prompts. Zero means no forecast yet.
        let mut revision = 0u32;
        // Populate a full profile's triangle once during model warm-up.
        if self.cores.len() == KEEP {
            self.closest();
        }
        while let Ok(first) = rx.recv() {
            let (mut all, mut turn) = (vec![first], false);
            all.extend(rx.try_iter());
            for seen in all {
                match seen {
                    Seen::Begin(next) => {
                        out = next;
                        turn = false;
                        if self.steps > 0 {
                            self.keep();
                        }
                    }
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
                        // Another conversation can decode between two layers of a long prompt.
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
                revision = revision.wrapping_add(1).max(1);
                out.0.store(revision, Ordering::Release);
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

    /// Keep the scan order and the first maximum on ties. After warm-up
    /// only the incoming and last merged cores need new dot products.
    fn closest(&mut self) -> (usize, usize) {
        let long: Vec<f32> = self.cores.iter().map(|c| c.rate.iter().map(|r| r * r).sum::<f32>().sqrt().max(1e-9)).collect();
        let mut best = (f32::NEG_INFINITY, 0, 1);
        self.similarity.resize_with(self.cores.len(), Vec::new);
        for (b, row) in self.similarity.iter_mut().enumerate() {
            row.resize(b, None);
            for (a, pair) in row.iter_mut().enumerate() {
                let like = *pair.get_or_insert_with(|| {
                    let dot: f32 = self.cores[a].rate.iter().zip(&self.cores[b].rate).map(|(x, y)| x * y).sum();
                    dot / (long[a] * long[b])
                });
                if like > best.0 {
                    best = (like, a, b);
                }
            }
        }
        (best.1, best.2)
    }

    /// The two cores most alike become one.
    fn join(&mut self) {
        let (a, b) = self.closest();
        self.similarity.remove(b);
        for (i, row) in self.similarity.iter_mut().enumerate() {
            if i >= b {
                row.remove(b);
            }
            if i == a {
                row.fill(None);
            } else if i > a {
                row[a] = None;
            }
        }
        let b = self.cores.remove(b);
        let a = &mut self.cores[a];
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
        // The on-disk profile never has more than KEEP cores. Bound the
        // pair table before accepting a profile from outside this process.
        if n as usize > KEEP {
            return Err("too many topics".into());
        }
        if all.len() != 20 + n as usize * size {
            return Err("it is cut short".into());
        }
        self.similarity.clear();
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

    fn recorder() -> (Topics, Receiver<Seen>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (Topics { tx, picks: Mutex::default(), told: Forecast::default(), experts: 8 }, rx)
    }

    #[test]
    fn each_round_reaches_the_worker_before_the_next_prompt_with_its_own_rows() {
        let (mut t, rx) = recorder();
        // A layer counted inline may arrive before an earlier queued one.
        t.collect(1, &[2, 3, -1, 8]);
        t.collect(0, &[4, 4]);
        t.finish(2, false, true);
        t.collect(0, &[1]);
        t.finish(1, false, true);
        t.begin_prompt();
        t.prompt(1, [(4, 3), (5, 0)].into_iter(), 17);
        t.finish(17, true, true); // no duplicate event for a large block
        assert!(matches!(rx.try_recv(), Ok(Seen::Step(p, 2)) if p == [10, 11, 4, 4]));
        assert!(matches!(rx.try_recv(), Ok(Seen::Step(p, 1)) if p == [1]));
        assert!(matches!(rx.try_recv(), Ok(Seen::Begin(_))));
        assert!(matches!(rx.try_recv(), Ok(Seen::Prompt(p, 17)) if p == [(12, 3)]));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn short_prompts_are_not_answer_steps_and_failed_rounds_leave_no_picks() {
        let (t, rx) = recorder();
        t.collect(1, &[6]);
        t.finish(1, false, false);
        t.collect(0, &[2, 2, 1]);
        t.finish(3, true, true);
        assert!(matches!(rx.try_recv(), Ok(Seen::Prompt(p, 3)) if p == [(2, 1), (2, 1), (1, 1)]));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn a_late_forecast_cannot_replace_the_new_prompts_scores() {
        let (mut t, rx) = recorder();
        let old = t.told.clone();
        let (mut had, mut ahead) = (7, vec![1.0; 8]);
        // The answer reaches the retention threshold on its very last step.
        for _ in 0..SHORT {
            t.collect(0, &[1, 1]);
            t.finish(2, false, true);
        }
        t.begin_prompt();
        *old.1.lock().unwrap() = Arc::new(vec![9.0; 8]);
        old.0.store(8, Ordering::Release);
        t.tell(0, &mut had, &mut ahead);
        assert!(ahead.is_empty());
        t.prompt(0, [(1, 1)].into_iter(), 32);
        let current = t.told.clone();
        drop(t);
        Mind::new(vec![1.25; 8], 1, 8, None).run(&rx, old);
        let rates = current.1.lock().unwrap();
        assert_eq!(rates.len(), 8);
        assert!(rates[1] > 0.0 && rates[0] == 0.0);
    }

    #[test]
    fn cached_pairs_match_a_full_scan_after_repeated_merges() {
        let mut m = Mind::new(vec![1.0; 16], 2, 8, None);
        let mut seed = 37u32;
        for i in 0..90 {
            let rate = (0..16).map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 5 == 0 { 0.25 } else { (seed >> 24) as f32 / 255.0 }
            }).collect();
            m.cores.push(Core { rate, steps: 1.0 });
            if m.cores.len() > 9 {
                let cached = m.closest();
                let saved = std::mem::take(&mut m.similarity);
                assert_eq!(cached, m.closest());
                assert_eq!(saved, m.similarity);
                m.join();
            }
        }
    }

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

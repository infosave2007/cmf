//! Steps of several conversations in common passes of one device.
//!
//! A device's matvec reads a few rows for the price of one, so answers that are written at the same time are decoded
//! together. There is no thread of its own: a step is put in the queue, and whoever finds a pass due and the device
//! free runs it for all that wait. Alone, a step waits for nobody. A long prompt that holds the device lets a pass of
//! the others' answers in between two of its layers ([`Passes::between`]).

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::time::{Duration, Instant};

/// A step of an answer: `ids` from position `pos` on in the text of `seq`; `snap`: those after the first are drafts.
pub(crate) struct Step<S> {
    pub id: u64,
    pub seq: Arc<Mutex<S>>,
    pub ids: Vec<u32>,
    pub pos: usize,
    pub loops: usize,
    pub snap: bool,
}

struct Waiting<S> {
    ticket: u64,
    came: Instant,
    step: Step<S>,
}

struct Queue<S> {
    waiting: Vec<Waiting<S>>,
    done: HashMap<u64, Result<Vec<f32>, String>>,
    /// Who took part in the last passes, and when.
    recent: Vec<(u64, Instant)>,
    /// A pass takes about so long.
    pass: Duration,
    ended: Instant,
    busy: bool,
    tickets: u64,
}

impl<S> Queue<S> {
    /// Conversations that are being answered now, beside `id`.
    fn others(&mut self, id: u64) -> usize {
        let window = self.pass * 2 + Duration::from_millis(20);
        self.recent.retain(|r| r.1.elapsed() < window);
        self.recent.iter().filter(|r| r.0 != id).count()
    }

    /// How long those that wait are to wait on for others that are likely to come.
    fn left(&mut self, most: usize) -> Duration {
        let Some(first) = self.waiting.iter().map(|w| w.came).min() else { return Duration::from_millis(1) };
        self.others(0);
        let here = |id: u64| self.waiting.iter().any(|w| w.step.id == id);
        if self.waiting.iter().map(|w| w.step.ids.len()).sum::<usize>() >= most || self.recent.iter().all(|r| here(r.0)) {
            return Duration::ZERO;
        }
        let patience = (self.pass / 4).clamp(Duration::from_micros(300), Duration::from_millis(6));
        // who came during the last pass waits for those that were in it: else the two go on in turns
        patience.saturating_sub(first.max(self.ended).elapsed())
    }

    /// The steps of the next pass: up to `most` rows, one loop count. In the order of their conversations, whoever came
    /// first: what a device has recorded for a pass serves the next one of the same talkers.
    fn take(&mut self, most: usize) -> (Vec<u64>, Vec<Step<S>>) {
        let loops = self.waiting.first().map_or(0, |w| w.step.loops);
        let (mut rows, mut out, mut rest) = (0, Vec::new(), Vec::new());
        for w in self.waiting.drain(..) {
            if w.step.loops == loops && rows + w.step.ids.len() <= most {
                rows += w.step.ids.len();
                out.push(w);
            } else {
                rest.push(w);
            }
        }
        self.waiting = rest;
        self.busy = !out.is_empty();
        out.sort_by_key(|w| w.step.id);
        out.into_iter().map(|w| (w.ticket, w.step)).unzip()
    }
}

/// Who waits for a device's next pass. `most`: rows of a pass; `vocab`: logits of a row.
pub(crate) struct Passes<S> {
    q: Mutex<Queue<S>>,
    bell: Condvar,
    most: usize,
    vocab: usize,
}

impl<S> Passes<S> {
    pub fn new(most: usize, vocab: usize) -> Self {
        let q = Queue { waiting: Vec::new(), done: HashMap::new(), recent: Vec::new(), pass: Duration::from_millis(5), ended: Instant::now(), busy: false, tickets: 0 };
        Self { q: Mutex::new(q), bell: Condvar::new(), most, vocab }
    }

    /// How many conversations beside `id` are being answered now.
    pub fn others(&self, id: u64) -> usize {
        self.q.lock().unwrap().others(id)
    }

    /// The logits of every row of `step`, in a pass with whoever answers at the same time. `run` takes the steps of a
    /// pass and gives their rows' logits in that order.
    pub fn step<D>(&self, step: Step<S>, dev: &Mutex<D>, run: impl Fn(&mut D, &[Step<S>]) -> Result<Vec<f32>, String>) -> Result<Vec<f32>, String> {
        let ticket = {
            let mut q = self.q.lock().unwrap();
            q.tickets += 1;
            let ticket = q.tickets;
            q.waiting.push(Waiting { ticket, came: Instant::now(), step });
            ticket
        };
        self.bell.notify_all();
        let mut q = self.q.lock().unwrap();
        loop {
            if let Some(r) = q.done.remove(&ticket) {
                return r;
            }
            let left = if q.busy { Duration::from_millis(1) } else { q.left(self.most) };
            if !left.is_zero() {
                q = self.bell.wait_timeout(q, left.min(Duration::from_millis(1))).unwrap().0;
                continue;
            }
            // a prompt that has the device runs the pass between two of its layers
            match dev.try_lock() {
                Ok(mut d) => {
                    let batch = q.take(self.most);
                    drop(q);
                    self.pass(batch, |s| run(&mut d, s));
                    drop(d);
                    q = self.q.lock().unwrap();
                }
                Err(TryLockError::WouldBlock) => q = self.bell.wait_timeout(q, Duration::from_micros(300)).unwrap().0,
                Err(TryLockError::Poisoned(e)) => return Err(e.to_string()),
            }
        }
    }

    /// One pass; whoever waits for it is told.
    fn pass(&self, (tickets, steps): (Vec<u64>, Vec<Step<S>>), run: impl FnOnce(&[Step<S>]) -> Result<Vec<f32>, String>) {
        if steps.is_empty() {
            return;
        }
        let t0 = Instant::now();
        let said = run(&steps);
        let took = t0.elapsed();
        tracing::debug!("a pass of {} rows for {} in {:.1} ms", steps.iter().map(|s| s.ids.len()).sum::<usize>(), steps.len(), took.as_secs_f64() * 1e3);
        let shares: Vec<_> = match said {
            Ok(o) if steps.len() == 1 => vec![Ok(o)],
            said => {
                let mut at = 0;
                let share = |s: &Step<S>| {
                    let from = at;
                    at += s.ids.len() * self.vocab;
                    said.as_ref().map(|o| o[from..at].to_vec()).map_err(String::clone)
                };
                steps.iter().map(share).collect()
            }
        };
        let mut q = self.q.lock().unwrap();
        q.busy = false;
        q.ended = Instant::now();
        q.pass = (q.pass * 3 + took) / 4;
        for ((ticket, s), share) in tickets.into_iter().zip(&steps).zip(shares) {
            q.recent.retain(|r| r.0 != s.id);
            q.recent.push((s.id, Instant::now()));
            q.done.insert(ticket, share);
        }
        drop(q);
        self.bell.notify_all();
    }

    /// Between two layers of `id`'s prompt: a pass of the others' answers when one is due. They and the prompt share the
    /// device by halves. `sync` waits for the prompt's work so far, so that the pass waits for none of it.
    pub fn between(&self, id: u64, sync: impl FnOnce() -> Result<(), String>, run: impl FnOnce(&[Step<S>]) -> Result<Vec<f32>, String>) -> Result<(), String> {
        let mut q = self.q.lock().unwrap();
        if q.waiting.is_empty() && q.others(id) == 0 {
            return Ok(());
        }
        drop(q);
        sync()?;
        let mut q = self.q.lock().unwrap();
        if q.busy || q.waiting.is_empty() || q.ended.elapsed() < q.pass || !q.left(self.most).is_zero() {
            return Ok(());
        }
        let batch = q.take(self.most);
        drop(q);
        self.pass(batch, run);
        Ok(())
    }
}

/// A model on a device, and who waits for it.
pub(crate) struct Card<D, S> {
    uid: u64,
    pub dev: Mutex<D>,
    pub passes: Passes<S>,
}

/// A conversation: its own rows and states, and the model it talks to.
pub(crate) struct Talk<D, S> {
    pub card: Arc<Card<D, S>>,
    pub seq: Arc<Mutex<S>>,
}

impl<D, S> Clone for Talk<D, S> {
    fn clone(&self) -> Self {
        Self { card: self.card.clone(), seq: self.seq.clone() }
    }
}

/// The models and the conversations of a backend. The weights and the working buffers are there once a model.
pub(crate) struct Talks<D, S> {
    cards: Mutex<Vec<Arc<Card<D, S>>>>,
    talks: Mutex<Vec<(u64, Talk<D, S>)>>,
    /// Sequences the device gave up: the host runs them to their end.
    declined: Mutex<Vec<u64>>,
}

impl<D, S> Talks<D, S> {
    pub const fn new() -> Self {
        Self { cards: Mutex::new(Vec::new()), talks: Mutex::new(Vec::new()), declined: Mutex::new(Vec::new()) }
    }

    pub fn get(&self, id: u64) -> Option<Talk<D, S>> {
        self.talks.lock().unwrap().iter().find(|t| t.0 == id).map(|t| t.1.clone())
    }

    /// Conversation `id` with the model `uid`; `build` puts that model on the device when it is not there yet.
    pub fn open(&self, id: u64, uid: u64, passes: impl FnOnce() -> Passes<S>, build: impl FnOnce() -> Result<D, String>, seq: impl FnOnce(&D) -> Result<S, String>) -> Result<Talk<D, S>, String> {
        if let Some(t) = self.get(id) {
            return Ok(t);
        }
        let card = {
            let mut cards = self.cards.lock().unwrap();
            match cards.iter().find(|k| k.uid == uid) {
                Some(k) => k.clone(),
                None => {
                    // a model nobody talks to any more makes room
                    cards.retain(|k| Arc::strong_count(k) > 1);
                    let k = Arc::new(Card { uid, dev: Mutex::new(build()?), passes: passes() });
                    cards.push(k.clone());
                    k
                }
            }
        };
        let seq = seq(&card.dev.lock().unwrap())?;
        let t = Talk { card, seq: Arc::new(Mutex::new(seq)) };
        self.talks.lock().unwrap().push((id, t.clone()));
        Ok(t)
    }

    pub fn remove(&self, id: u64) -> Option<Talk<D, S>> {
        let mut t = self.talks.lock().unwrap();
        let i = t.iter().position(|t| t.0 == id)?;
        Some(t.swap_remove(i).1)
    }

    pub fn decline(&self, id: u64) {
        self.declined.lock().unwrap().push(id);
    }

    pub fn declined(&self, id: u64) -> bool {
        self.declined.lock().unwrap().contains(&id)
    }

    /// A new text may try the device again.
    pub fn forgive(&self, id: u64) {
        self.declined.lock().unwrap().retain(|&x| x != id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four talkers: every one gets its own rows, and passes are shared.
    #[test]
    fn steps_share_passes() {
        let p: Arc<Passes<u32>> = Arc::new(Passes::new(4, 2));
        let dev = Arc::new(Mutex::new((0usize, 0usize)));
        let threads: Vec<_> = (0..4u32)
            .map(|t| {
                let (p, dev) = (p.clone(), dev.clone());
                std::thread::spawn(move || {
                    let seq = Arc::new(Mutex::new(t));
                    for i in 0..40u32 {
                        let id = t * 100 + i;
                        let out = p.step(Step { id: t as u64 + 1, seq: seq.clone(), ids: vec![id], pos: i as usize, loops: 1, snap: false }, &dev, |d, s| {
                            std::thread::sleep(Duration::from_millis(2));
                            d.0 += 1;
                            d.1 += s.len();
                            assert!(s.len() <= 4);
                            Ok(s.iter().flat_map(|s| [s.ids[0] as f32, *s.seq.lock().unwrap() as f32]).collect())
                        });
                        assert_eq!(out.unwrap(), vec![id as f32, t as f32]);
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        let (passes, steps) = *dev.lock().unwrap();
        assert_eq!(steps, 160);
        assert!(passes < 120, "{passes} passes for 160 steps");
    }

    /// A failed pass is told to all that waited for it, and the next one runs.
    #[test]
    fn a_failed_pass_is_told() {
        let p: Passes<()> = Passes::new(4, 1);
        let dev = Mutex::new(());
        let seq = Arc::new(Mutex::new(()));
        let one = |ok: bool| p.step(Step { id: 1, seq: seq.clone(), ids: vec![7], pos: 0, loops: 1, snap: false }, &dev, |_, _| if ok { Ok(vec![1.0]) } else { Err("no".into()) });
        assert_eq!(one(false), Err("no".into()));
        assert_eq!(one(true), Ok(vec![1.0]));
    }
}

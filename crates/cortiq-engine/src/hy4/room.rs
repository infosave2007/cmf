//! The room of a CUDA card for the conversations a server takes at once. A prompt read in long calls borrows several GB for
//! them; every conversation says here what it may come to hold before it takes anything, so that two that start together do not
//! both count on the same room, and a long prompt goes on in shorter calls as soon as another conversation waits for its own.
//! One whose answer is over keeps its caches for its next turn, until a prompt has more use for their room (`given`).

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// Rows of a call that needs no more of a sliding layer than an answer does (`Caches::cuda`).
pub const SMALL: usize = 256;
/// What the driver rounds up, and the driver's own.
const SLACK: usize = 3 << 27;
/// What a call costs beside its rows, in rows (`q4tp` on 96 GB: 512 rows take 0.39 s, 2,048 rows 1.31).
const CALL: f64 = 140.0;
/// After so many seconds a conversation that is over is half as likely to go on as right behind its answer, after twice as many a
/// third (a guess: no traffic has been counted).
const BACK: f64 = 5.0;

#[derive(Clone)]
struct Seat {
    id: u64,
    /// Bytes its caches come to between calls.
    base: usize,
    /// What `base` goes back to when it goes on after its answer.
    need: usize,
    /// Rows of its calls while its prompt is read, 0 after that.
    rows: usize,
    /// Since when its answer has been over, and the tokens its next turn would have to read again (0: it cannot go on).
    over: Option<(Instant, usize)>,
}

/// The card, as the conversation whose prompt is read sees it.
pub trait Card {
    /// Bytes for all the conversations together.
    fn total(&self) -> usize;
    /// Bytes the caches of conversation `id` hold.
    fn held(&self, id: u64) -> usize;
    /// The caches of `id` go.
    fn free(&self, id: u64);
    /// What longer calls of its own took is given back.
    fn shrink(&self);
    /// The buffers calls work in may take so many bytes from now on.
    fn work(&self, bytes: usize);
    /// The request has been stopped.
    fn stopped(&self) -> bool;
}

pub struct Room {
    seats: Mutex<Vec<Seat>>,
    changed: Condvar,
    /// Answers that have ended since `seats` were last looked at: whoever holds those may be waiting for the card, and an answer
    /// ends without.
    ended: Mutex<Vec<(u64, Instant, usize)>>,
}

impl Room {
    const fn new() -> Self {
        Self { seats: Mutex::new(Vec::new()), changed: Condvar::new(), ended: Mutex::new(Vec::new()) }
    }
}

pub static ROOM: Room = Room::new();

/// Bytes of the buffers calls of `rows` work in: nine sixteenths of what the rows take in the sliding layers (`row` each) and
/// what does not grow with them (measured with 256, 512, 1,174 and 2,048 rows).
fn work(rows: usize, row: usize) -> usize {
    row * rows / 16 * 9 + (448 << 20)
}

/// The rows of the next call of `me`, `most` or a half, a quarter.. of them, and the bytes that leaves the buffers calls work in;
/// None: not even `SMALL` rows fit. `row`: bytes of a row in the sliding layers, which a call's rows past `SMALL` add to its
/// conversation's caches. The buffers are there once, as large as the largest call.
fn fit(seats: &[Seat], me: &Seat, most: usize, row: usize, total: usize) -> Option<(usize, usize)> {
    let more = |rows: usize| row * rows.saturating_sub(SMALL);
    let (mut held, mut wide) = (me.base + SLACK, SMALL);
    for s in seats.iter().filter(|s| s.id != me.id) {
        held += s.base + more(s.rows);
        wide = wide.max(s.rows);
    }
    let mut rows = most;
    loop {
        let left = total.saturating_sub(held + more(rows));
        if work(wide.max(rows), row) <= left {
            return Some((rows, left));
        }
        if rows <= SMALL {
            return None;
        }
        rows = (rows / 2).max(SMALL);
    }
}

/// Which of the conversations that are over give their room to `me`, whose prompt has `left` rows to go, so that it goes on in
/// longer calls, or at all: those with which its calls and what would have to be read again cost least. A conversation costs its
/// tokens, as likely as it is to go on by now. Where no choice makes room for a call, all of them.
fn given(seats: &[Seat], me: &Seat, most: usize, left: usize, row: usize, total: usize) -> Vec<u64> {
    let mut over: Vec<(f64, u64)> = seats
        .iter()
        .filter(|s| s.id != me.id)
        .filter_map(|s| s.over.map(|(since, tokens)| (tokens as f64 / (1.0 + since.elapsed().as_secs_f64() / BACK), s.id)))
        .collect();
    over.sort_by(|a, b| a.0.total_cmp(&b.0));
    // (every choice among the eight cheapest is weighed)
    let gone = |set: usize| over.iter().take(8).enumerate().filter(move |(i, _)| (set >> i) & 1 == 1).map(|(_, o)| *o);
    let cost = |set: usize| {
        let stay: Vec<Seat> = seats.iter().filter(|s| !gone(set).any(|o| o.1 == s.id)).cloned().collect();
        let (rows, _) = fit(&stay, me, most, row, total)?;
        Some(left as f64 * CALL / rows as f64 + gone(set).map(|o| o.0).sum::<f64>())
    };
    let best = (0..1usize << over.len().min(8)).filter_map(|set| Some((cost(set)?, set))).min_by(|a, b| a.0.total_cmp(&b.0));
    best.map_or_else(|| over.iter().map(|o| o.1).collect(), |(_, set)| gone(set).map(|o| o.1).collect())
}

impl Room {
    fn seats(&self) -> MutexGuard<'_, Vec<Seat>> {
        self.seats.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn ended(&self) -> MutexGuard<'_, Vec<(u64, Instant, usize)>> {
        self.ended.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The answers that have ended, in their seats: with what they hold, and without those that hold nothing.
    fn settle(&self, seats: &mut Vec<Seat>, card: &impl Card) {
        // (a statement of its own: the list is free again before the card is asked, which may be in a long call)
        let ended = std::mem::take(&mut *self.ended());
        for (id, since, tokens) in ended {
            let need = seats.iter().find(|s| s.id == id).map_or(0, |s| s.need);
            seats.retain(|s| s.id != id);
            let base = card.held(id);
            if base > 0 {
                seats.push(Seat { id, base, need: need.max(base), rows: 0, over: Some((since, tokens)) });
            }
        }
    }

    fn free(seats: &mut Vec<Seat>, card: &impl Card, gone: &[u64]) {
        gone.iter().for_each(|&id| card.free(id));
        seats.retain(|s| !gone.contains(&s.id));
    }

    /// Rows of the next call of `id`'s prompt, `most` at most, whose caches come to `base` bytes and which has `left` rows to go.
    /// A conversation that is `new` on the card and finds no room waits while another prompt can still go on in shorter calls;
    /// None: it has been stopped meanwhile.
    #[allow(clippy::too_many_arguments)]
    pub fn rows(&self, id: u64, base: usize, new: bool, most: usize, left: usize, row: usize, card: &impl Card) -> Option<usize> {
        let mut seats = self.seats();
        self.ended().retain(|e| e.0 != id);
        if !seats.iter().any(|s| s.id == id) {
            seats.push(Seat { id, base, need: base, rows: 0, over: None });
        }
        let me = |rows: usize| Seat { id, base, need: base, rows, over: None };
        loop {
            self.settle(&mut seats, card);
            let others = seats.iter().any(|s| s.id != id && s.rows > SMALL);
            let total = card.total();
            let mut found = fit(&seats, &me(0), most, row, total);
            let gone = if found.is_none() && others {
                // the other prompt's next call is a shorter one: only what that will not bring is taken from anybody
                let short: Vec<Seat> = seats.iter().map(|s| Seat { rows: s.rows.min(SMALL), ..s.clone() }).collect();
                if fit(&short, &me(0), most, row, total).is_some() { Vec::new() } else { given(&short, &me(0), most, left, row, total) }
            } else {
                given(&seats, &me(0), most, left, row, total)
            };
            if !gone.is_empty() {
                Self::free(&mut seats, card, &gone);
                found = fit(&seats, &me(0), most, row, card.total());
            }
            if found.is_none() && new && others {
                if card.stopped() {
                    seats.retain(|s| s.id != id);
                    self.changed.notify_all();
                    return None;
                }
                // (counted by the others' next call)
                if let Some(s) = seats.iter_mut().find(|s| s.id == id) {
                    *s = me(0);
                }
                seats = self.changed.wait_timeout(seats, std::time::Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner()).0;
                continue;
            }
            let (rows, spare) = found.unwrap_or((SMALL.min(most), 0));
            if let Some(s) = seats.iter_mut().find(|s| s.id == id) {
                if rows < s.rows {
                    card.shrink();
                }
                *s = me(rows);
            }
            card.work(spare);
            self.changed.notify_all();
            return Some(rows);
        }
    }

    /// The card has no room for the shortest call: the caches of all that are over go. False: there are none.
    pub fn clear(&self, card: &impl Card) -> bool {
        let mut seats = self.seats();
        self.settle(&mut seats, card);
        let gone: Vec<u64> = seats.iter().filter(|s| s.over.is_some()).map(|s| s.id).collect();
        Self::free(&mut seats, card, &gone);
        !gone.is_empty()
    }

    /// The prompt of `id` is read.
    pub fn read(&self, id: u64) {
        if let Some(s) = self.seats().iter_mut().find(|s| s.id == id) {
            s.rows = 0;
        }
        self.changed.notify_all();
    }

    /// The answer of `id` is over: its caches wait for its next turn, which would read `tokens` again without them.
    pub fn over(&self, id: u64, tokens: usize) {
        self.ended().push((id, Instant::now(), tokens));
        self.changed.notify_all();
    }

    /// `id` goes on: from here on nobody takes its caches, and they count with the room to grow again (a turn of one row
    /// does not come to `rows`).
    pub fn back(&self, id: u64) {
        let mut seats = self.seats();
        self.ended().retain(|e| e.0 != id);
        if let Some(s) = seats.iter_mut().find(|s| s.id == id) {
            (s.base, s.over) = (s.need, None);
        }
    }

    /// `id` holds nothing of the card any more.
    pub fn leave(&self, id: u64) {
        let mut seats = self.seats();
        self.ended().retain(|e| e.0 != id);
        seats.retain(|s| s.id != id);
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: usize = 1_966_080;
    const TALK: usize = 2_666_000_000;

    fn seat(id: u64, rows: usize) -> Seat {
        Seat { id, base: TALK, need: TALK, rows, over: None }
    }

    #[test]
    fn long_calls_take_what_the_others_leave() {
        let rows = |seats: &[Seat], total: usize| fit(seats, &seat(1, 0), 2048, ROW, total).map(|f| f.0);
        let total = 11_490_000_000;
        assert_eq!(rows(&[], total), Some(2048));
        assert_eq!(rows(&[seat(1, 2048)], total), Some(2048));
        assert_eq!(rows(&[seat(2, 0)], total), Some(1024));
        assert_eq!(rows(&[seat(2, 0), seat(3, 0)], total), Some(512));
        assert_eq!(rows(&[seat(2, 512), seat(3, 512)], total), Some(512));
        assert_eq!(rows(&[seat(2, 2048)], total), None);
        assert_eq!(rows(&[seat(2, 0), seat(3, 0), seat(4, 0)], total), None);
        let packed = 13_235_000_000;
        assert_eq!(rows(&[seat(2, 0), seat(3, 0), seat(4, 0)], packed), Some(512));
        // four short prompts at once leave no room for the buffers of the long one before them
        let four = fit(&[seat(2, 256), seat(3, 256), seat(4, 256)], &seat(1, 0), 256, ROW, packed).unwrap();
        assert!(four.0 == 256 && four.1 >= work(256, ROW) && four.1 < work(2048, ROW), "{four:?}");
    }

    /// A card on which every conversation holds `TALK` bytes, those of `empty` none.
    #[derive(Default)]
    struct Fake<'a> {
        total: usize,
        empty: Vec<u64>,
        /// Bytes the caches are short of `TALK`.
        short: usize,
        gone: Mutex<Vec<u64>>,
        shrunk: std::sync::atomic::AtomicUsize,
        stop: bool,
        room: Option<&'a Room>,
    }

    impl Fake<'_> {
        fn of(total: usize) -> Self {
            Self { total, ..Self::default() }
        }

        fn ask(&self, room: &Room, id: u64, new: bool) -> Option<usize> {
            room.rows(id, TALK, new, 2048, 8192, ROW, self)
        }

        fn gone(&self) -> Vec<u64> {
            self.gone.lock().unwrap().clone()
        }
    }

    impl Card for Fake<'_> {
        fn total(&self) -> usize {
            self.total
        }
        fn held(&self, id: u64) -> usize {
            // whoever ends an answer meanwhile does not wait for the card
            assert!(self.room.is_none_or(|r| r.ended.try_lock().is_ok()));
            if self.empty.contains(&id) { 0 } else { TALK - self.short }
        }
        fn free(&self, id: u64) {
            self.gone.lock().unwrap().push(id);
        }
        fn shrink(&self) {
            self.shrunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        fn work(&self, _: usize) {}
        fn stopped(&self) -> bool {
            self.stop
        }
    }

    /// `id` waits until it is in its seat beside `n - 1` others, then `f` runs, and the rows `id` has got.
    fn beside(card: &Fake<'_>, room: &Room, id: u64, n: usize, f: impl FnOnce()) -> Option<usize> {
        std::thread::scope(|sc| {
            let new = sc.spawn(|| card.ask(room, id, true));
            while room.seats().len() < n {
                std::thread::yield_now();
            }
            f();
            new.join().unwrap()
        })
    }

    #[test]
    fn a_new_conversation_waits_for_a_shorter_call() {
        let (room, card) = (Room::new(), Fake::of(11_490_000_000));
        assert_eq!(card.ask(&room, 1, true), Some(2048));
        assert_eq!(beside(&card, &room, 2, 2, || assert_eq!(card.ask(&room, 1, false), Some(1024))), Some(1024));
        assert_eq!(card.shrunk.load(std::sync::atomic::Ordering::Relaxed), 1);
        // one that is stopped while it waits leaves its place
        room.leave(2);
        assert_eq!(card.ask(&room, 1, false), Some(2048));
        assert_eq!(Fake { stop: true, ..Fake::of(11_490_000_000) }.ask(&room, 3, true), None);
        room.read(1);
        assert_eq!(card.ask(&room, 4, true), Some(1024));
    }

    #[test]
    fn one_that_is_over_makes_room() {
        let total = 11_490_000_000;
        let ago = |secs: u64| Instant::now().checked_sub(std::time::Duration::from_secs(secs)).unwrap();
        let over = |id: u64, secs: u64, tokens: usize| Seat { over: Some((ago(secs), tokens)), ..seat(id, 0) };
        let given = |seats: &[Seat], left: usize| given(seats, &seat(1, 0), 2048.min(left), left, ROW, total);
        // short ones at once, long ones later, and no more than pays
        assert_eq!(given(&[over(2, 1, 400), over(3, 2, 400)], 6784), vec![3, 2]);
        assert_eq!(given(&[over(2, 1, 700), over(3, 2, 700)], 6784), vec![3]);
        assert_eq!(given(&[over(2, 1, 9000), over(3, 2, 9000)], 6784), Vec::<u64>::new());
        assert_eq!(given(&[over(2, 61, 9000), over(3, 1, 9000)], 6784), vec![2]);
        assert_eq!(given(&[over(3, 200, 9000)], 6784), vec![3]);
        // a prompt that fits as it is takes nothing
        assert_eq!(given(&[over(2, 200, 9000)], 1000), Vec::<u64>::new());
        // those that are answered keep theirs
        assert_eq!(given(&[seat(2, 0), seat(3, 0)], 6784), Vec::<u64>::new());
        // no room for any call: the one that costs least goes, and no other; all of them where that is not enough
        assert_eq!(given(&[seat(2, 0), seat(3, 0), over(4, 1, 9000)], 6784), vec![4]);
        assert_eq!(given(&[over(2, 1, 9000), over(3, 3, 9000), over(4, 2, 9000)], 6784), vec![3]);
        assert_eq!(given(&[seat(2, 0), seat(3, 0), seat(4, 0), over(5, 1, 9000), over(6, 2, 9000)], 6784), vec![6, 5]);
    }

    #[test]
    fn nobody_loses_what_a_shorter_call_brings() {
        // a new conversation beside a long prompt, and a long prompt beside another one
        let (room, card) = (Room::new(), Fake::of(13_235_000_000));
        assert!(card.ask(&room, 3, true).is_some());
        room.read(3);
        room.over(3, 9000);
        assert_eq!(card.ask(&room, 1, true), Some(2048));
        assert_eq!(beside(&card, &room, 2, 3, || assert_eq!(card.ask(&room, 1, false), Some(1024))), Some(1024));
        let last = beside(&card, &room, 4, 4, || {
            assert_eq!(card.ask(&room, 1, false), Some(SMALL));
            assert_eq!(card.ask(&room, 2, false), Some(512));
        });
        assert_eq!((last, card.gone()), (Some(512), Vec::new()));
    }

    #[test]
    fn one_that_goes_on_keeps_its_caches() {
        let (room, card) = (Room::new(), Fake { empty: vec![5], ..Fake::of(11_490_000_000) });
        assert_eq!(card.ask(&room, 1, true), Some(2048));
        room.read(1);
        room.over(1, 300);
        room.back(1);
        assert_eq!(card.ask(&room, 2, true), Some(1024));
        assert!(card.gone().is_empty());
        room.read(2);
        room.over(1, 300);
        assert_eq!(card.ask(&room, 2, false), Some(2048));
        assert_eq!(card.gone(), vec![1]);
        room.read(2);
        // one stopped before its first call holds nothing, and takes nobody's room
        assert_eq!(card.ask(&room, 5, true), Some(1024));
        room.read(5);
        room.over(5, 0);
        assert_eq!(card.ask(&room, 2, false), Some(2048));
        assert_eq!(card.gone(), vec![1]);
        // the last resort: all that are over, those without a seat too
        let card = Fake { room: Some(&room), gone: Mutex::new(vec![1]), ..Fake::of(0) };
        assert!(!room.clear(&card));
        room.over(2, 9000);
        room.over(6, 0);
        assert!(room.clear(&card) && room.seats().is_empty());
        assert_eq!(card.gone(), vec![1, 2, 6]);
    }

    /// While it is over a conversation counts with what it holds, and with what it may grow to as soon as it goes on, though a
    /// turn of one row asks for no room.
    #[test]
    fn one_that_goes_on_counts_in_full() {
        let (room, card) = (Room::new(), Fake { short: 600_000_000, ..Fake::of(11_490_000_000) });
        let base = |id: u64| room.seats().iter().find(|s| s.id == id).map(|s| s.base);
        card.ask(&room, 1, true);
        room.read(1);
        for _ in 0..2 {
            room.over(1, 9000);
            card.ask(&room, 2, true);
            assert!(card.gone().is_empty() && base(1) == Some(TALK - 600_000_000));
            room.back(1);
            assert_eq!(base(1), Some(TALK));
        }
    }
}

//! The room of a CUDA card for the conversations a server takes at once. A prompt read in long calls borrows several GB for
//! them; every conversation says here what it may come to hold before it takes anything, so that two that start together do not
//! both count on the same room, and a long prompt goes on in shorter calls as soon as another conversation waits for its own.

use std::sync::{Condvar, Mutex, MutexGuard};

/// Rows of a call that needs no more of a sliding layer than an answer does (`Caches::cuda`).
pub const SMALL: usize = 256;
/// What the driver rounds up, and the driver's own.
const SLACK: usize = 3 << 27;

struct Seat {
    id: u64,
    /// Positions its prompt ends at.
    to: usize,
    /// Bytes its caches come to between calls.
    base: usize,
    /// Rows of its calls while its prompt is read, 0 after that.
    rows: usize,
}

pub struct Room {
    seats: Mutex<Vec<Seat>>,
    changed: Condvar,
}

pub static ROOM: Room = Room { seats: Mutex::new(Vec::new()), changed: Condvar::new() };

/// Bytes of the buffers calls of `rows` work in, up to position `to`: four fifths of what the rows take in the sliding layers
/// (`row` each), and the sparse layers' scores and shares, a tile of 640 MB at most.
fn work(rows: usize, to: usize, row: usize) -> usize {
    row * rows / 5 * 4 + (24 * rows * to).min(640 << 20)
}

/// The rows of the next call of `me`, `most` or a half, a quarter.. of them, and the bytes that leaves the buffers calls work in;
/// None: not even `SMALL` rows fit. `row`: bytes of a row in the sliding layers, which a call's rows past `SMALL` add to its
/// conversation's caches. The buffers are there once, as large as the largest call.
fn fit(seats: &[Seat], me: &Seat, most: usize, row: usize, total: usize) -> Option<(usize, usize)> {
    let more = |rows: usize| row * rows.saturating_sub(SMALL);
    let (mut held, mut wide, mut to) = (me.base + SLACK, SMALL, me.to);
    for s in seats.iter().filter(|s| s.id != me.id) {
        held += s.base + more(s.rows);
        if s.rows > 0 {
            (wide, to) = (wide.max(s.rows), to.max(s.to));
        }
    }
    let mut rows = most;
    loop {
        let left = total.saturating_sub(held + more(rows));
        if work(wide.max(rows), to, row) <= left {
            return Some((rows, left));
        }
        if rows <= SMALL {
            return None;
        }
        rows = (rows / 2).max(SMALL);
    }
}

impl Room {
    fn seats(&self) -> MutexGuard<'_, Vec<Seat>> {
        self.seats.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Rows of the next call of `id`'s prompt, which ends at position `to` and whose caches come to `base` bytes, on a card with
    /// `total` bytes for all the conversations. `shrink` gives back what its own longer calls took, `work` hears how large the
    /// buffers calls work in may be from now on. A conversation that is `new` on the card and finds no room waits while another
    /// prompt can still go on in shorter calls; None: `stopped` meanwhile.
    #[allow(clippy::too_many_arguments)]
    pub fn rows(&self, id: u64, to: usize, base: usize, new: bool, most: usize, row: usize, total: impl Fn() -> usize, shrink: impl Fn(), work: impl Fn(usize), stopped: impl Fn() -> bool) -> Option<usize> {
        let mut seats = self.seats();
        if !seats.iter().any(|s| s.id == id) {
            seats.push(Seat { id, to, base, rows: 0 });
        }
        let me = |rows: usize| Seat { id, to, base, rows };
        loop {
            let found = fit(&seats, &me(0), most, row, total());
            let others = seats.iter().any(|s| s.id != id && s.rows > SMALL);
            if found.is_none() && new && others {
                if stopped() {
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
                    shrink();
                }
                *s = me(rows);
            }
            work(spare);
            self.changed.notify_all();
            return Some(rows);
        }
    }

    /// The prompt of `id` is read.
    pub fn read(&self, id: u64) {
        if let Some(s) = self.seats().iter_mut().find(|s| s.id == id) {
            s.rows = 0;
        }
        self.changed.notify_all();
    }

    /// `id` holds nothing of the card any more.
    pub fn leave(&self, id: u64) {
        self.seats().retain(|s| s.id != id);
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: usize = 1_966_080;
    const TALK: usize = 2_666_000_000;

    fn seat(id: u64, rows: usize) -> Seat {
        Seat { id, to: 25_000, base: TALK, rows }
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
        assert!(four.0 == 256 && four.1 >= work(256, 25_000, ROW) && four.1 < work(2048, 25_000, ROW), "{four:?}");
    }

    #[test]
    fn a_new_conversation_waits_for_a_shorter_call() {
        let room = Room { seats: Mutex::new(Vec::new()), changed: Condvar::new() };
        let ask = |id: u64, new: bool, shrink: &dyn Fn(), stop: bool| room.rows(id, 25_000, TALK, new, 2048, ROW, || 11_490_000_000, shrink, |_| (), || stop);
        assert_eq!(ask(1, true, &|| (), false), Some(2048));
        let gave = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            let new = sc.spawn(|| room.rows(2, 25_000, TALK, true, 2048, ROW, || 11_490_000_000, || (), |_| (), || false));
            while room.seats().len() < 2 {
                std::thread::yield_now();
            }
            let shrink = || {
                gave.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            };
            assert_eq!(ask(1, false, &shrink, false), Some(1024));
            assert_eq!(new.join().unwrap(), Some(1024));
        });
        assert_eq!(gave.into_inner(), 1);
        // one that is stopped while it waits leaves its place
        room.leave(2);
        assert_eq!(ask(1, false, &|| (), false), Some(2048));
        assert_eq!(ask(3, true, &|| (), true), None);
        room.read(1);
        assert_eq!(ask(4, true, &|| (), false), Some(1024));
    }
}

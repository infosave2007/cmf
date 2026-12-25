//! Experts wanted before they are asked for, for a few rows: while the card is on its way from one layer's experts to the
//! next one's, the bus, the disk and the host's memory have nothing to do. The next visit's router says on this visit's rows
//! whom it will want; how often that comes true is counted visit by visit as the steps go, and only guesses that mostly do are
//! worth the bus or the disk. A wrong one costs time, never a different answer: the router itself asks as before.

/// Guesses a row (`NEAR` in `glm_loop.cu`).
pub(super) const NEAR: usize = 16;

/// How far a guess lies over the row's cut, between the last expert picked and the first one left, in the spread of the
/// row's scores: the borders of what is counted together.
const EDGES: [f32; 15] = [-0.5, -0.3, -0.2, -0.12, -0.06, 0.0, 0.06, 0.12, 0.2, 0.3, 0.45, 0.65, 0.9, 1.3, 2.0];
const BINS: usize = EDGES.len() + 1;
/// Guesses a count remembers, more or less, and what the visits' common count weighs in each one's.
const KEPT: f32 = 4000.0;
const PRIOR: f32 = 8.0;

/// What came true of the guesses in a bin.
#[derive(Clone, Copy, Default)]
struct Count {
    made: f32,
    right: f32,
}

impl Count {
    fn add(&mut self, right: bool) {
        if self.made > KEPT {
            (self.made, self.right) = (self.made * 0.5, self.right * 0.5);
        }
        self.made += 1.0;
        self.right += f32::from(right);
    }
}

/// A guess about a row of the next visit.
#[derive(Clone, Copy)]
struct Guess {
    row: usize,
    expert: usize,
    bin: usize,
}

pub(super) struct Odds {
    by_visit: Vec<[Count; BINS]>,
    all: [Count; BINS],
    /// The guesses about a visit that has not come yet.
    open: (usize, Vec<Guess>),
    /// Guesses acted on, and those of them somebody asked for.
    pub(super) sent: (u64, u64),
    acted: Vec<usize>,
}

impl Odds {
    pub(super) fn new(visits: usize) -> Self {
        Self { by_visit: vec![[Count::default(); BINS]; visits], all: [Count::default(); BINS], open: (usize::MAX, Vec::new()), sent: (0, 0), acted: Vec::new() }
    }

    fn chance(&self, visit: usize, bin: usize) -> f32 {
        // before anything is known, over the cut is worth a try and under it is not
        let a = &self.all[bin];
        let all = (a.right + if bin > EDGES.len() / 2 { PRIOR } else { 0.0 }) / (a.made + PRIOR);
        let v = &self.by_visit[visit][bin];
        (v.right + PRIOR * all) / (v.made + PRIOR)
    }

    /// Of what the rows say of visit `to`, (row, expert, over the cut), the experts some row will ask for, the surest first,
    /// with their chances.
    pub(super) fn guess(&mut self, to: usize, near: impl Iterator<Item = (usize, usize, f32)>) -> Vec<(usize, f32)> {
        self.open.0 = to;
        self.open.1.clear();
        self.acted.clear();
        self.open.1.extend(near.map(|(row, expert, over)| Guess { row, expert, bin: EDGES.partition_point(|&e| e <= over) }));
        let mut of: Vec<(usize, f32)> = Vec::new();
        for g in &self.open.1 {
            let not = 1.0 - self.chance(to, g.bin);
            match of.iter_mut().find(|o| o.0 == g.expert) {
                Some(o) => o.1 *= not,
                None => of.push((g.expert, not)),
            }
        }
        of.iter_mut().for_each(|o| o.1 = 1.0 - o.1);
        of.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        of
    }

    /// Expert `expert` is on its way because of the last guess.
    pub(super) fn act(&mut self, expert: usize) {
        self.acted.push(expert);
    }

    /// Visit `visit` has come: `asked(row, expert)` is whether the row did ask for it.
    pub(super) fn came(&mut self, visit: usize, asked: impl Fn(usize, usize) -> bool) {
        let (to, open) = (self.open.0, std::mem::take(&mut self.open.1));
        if to == visit {
            for g in &open {
                let right = asked(g.row, g.expert);
                self.by_visit[visit][g.bin].add(right);
                self.all[g.bin].add(right);
            }
            self.sent.0 += self.acted.len() as u64;
            self.sent.1 += self.acted.iter().filter(|&&e| open.iter().any(|g| g.expert == e && asked(g.row, e))).count() as u64;
        }
        self.acted.clear();
        self.open = (usize::MAX, open);
        self.open.1.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chances_follow_what_comes_true() {
        let mut o = Odds::new(3);
        assert!(o.guess(1, [(0, 7, 1.0), (0, 8, -0.4)].into_iter())[0].0 == 7);
        // far over the cut comes true nine times of ten, right at it once in ten, on visit 1; on visit 2 never
        for i in 0..400 {
            o.guess(1, [(0, 7, 1.0), (0, 8, 0.01)].into_iter());
            o.came(1, |_, e| if e == 7 { i % 10 != 0 } else { i % 10 == 0 });
            o.guess(2, [(0, 7, 1.0)].into_iter());
            o.came(2, |_, _| false);
        }
        let g = o.guess(1, [(0, 8, 0.01), (0, 7, 1.0)].into_iter());
        assert!(g[0].0 == 7 && (g[0].1 - 0.9).abs() < 0.03 && (g[1].1 - 0.1).abs() < 0.03, "{g:?}");
        assert!(o.guess(2, [(0, 7, 1.0)].into_iter())[0].1 < 0.05);
        // two rows that want the same one
        let g = o.guess(1, [(0, 8, 0.01), (1, 8, 0.02)].into_iter());
        assert!(g.len() == 1 && (g[0].1 - 0.19).abs() < 0.04, "{g:?}");
    }

    #[test]
    fn guesses_about_another_visit_count_nothing() {
        let mut o = Odds::new(2);
        o.guess(1, [(0, 3, 1.0)].into_iter());
        o.act(3);
        o.came(0, |_, _| true);
        assert_eq!(o.sent, (0, 0));
        o.came(1, |_, _| true);
        assert_eq!(o.sent, (0, 0));
        o.guess(1, [(0, 3, 1.0), (1, 4, 1.0)].into_iter());
        (o.act(3), o.act(4));
        o.came(1, |_, e| e == 3);
        assert_eq!(o.sent, (2, 1));
    }
}

//! The cards' places belong to no layer. The experts a step asked for in vain take the places of the coldest experts of
//! all the layers.
//!
//! A layer gives its places away right after its own part of the step: nobody reads them until the next one, and the
//! copies are spread over the step. What a layer may give away goes by a line under the coldest places of all the layers,
//! as each of them last saw its own. `CMF_NC_SHARE_PLACES=0`: every layer keeps the places it had at the start.

use super::super::super::Ctx;
use super::*;

/// The line lies above so many places: more than a step takes, or most of it would wait for the layer with the coldest.
const UNDER: usize = 256;

/// Every card has a line of its own. Under one for all of them nearly every place is the first card's, whose experts are the
/// coldest ([`weight`]), and the ways to the other cards lie idle while its own has a queue. `CMF_NC_LINE=0`: one for all.
fn by_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_LINE").as_deref() != Ok("0"))
}
/// Places a layer gives away in a step.
const GIVE: usize = 6;
/// Cold places among which the card is chosen.
const CHOICE: usize = 12;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SHARE_PLACES").as_deref() != Ok("0")) && cache_policy_heat()
}

/// What a use of an expert on the first card counts for beside one on another: that card has the layers' own work as well.
/// Four V100: 10 and 1000 leave it so few that more of them stay with the host than its time saves.
pub(super) fn weight(card: usize) -> f32 {
    if card > 0 || !cache_policy_heat() { 1.0 } else { 3.0 }
}

/// The most moves of a step for experts nobody has asked for yet (`CMF_NC_TOPICS_AHEAD=N`, 0: none).
fn ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_NC_TOPICS_AHEAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

struct Want {
    score: f32,
    li: usize,
    e: usize,
    need: usize,
    asked: bool,
}

#[derive(Default)]
pub(super) struct Places {
    /// By line and layer: the scores of the coldest places at the layer's last turn.
    cold: Vec<Vec<Vec<f32>>>,
    /// Scratch for the global cutoff, reused across layers and steps.
    scores: Vec<f32>,
    /// By layer and card: the scores of its experts there. A layer takes as long as the card with the most of its work.
    load: Vec<Vec<f32>>,
    /// The experts that wait for a place.
    wants: Vec<Want>,
    /// The moves ahead since the first layer's turn.
    ahead: usize,
    last: usize,
}

impl Places {
    /// Even queued misses have scores from the previous answer and the
    /// prompt can bring them in before their turn. Keep the allocations,
    /// not those candidates or the old cutoffs. No transfers are cancelled.
    pub(super) fn forget_predictions(&mut self) {
        self.wants.clear();
        self.cold.iter_mut().flatten().for_each(Vec::clear);
        self.load.iter_mut().for_each(|cards| cards.fill(0.0));
        self.ahead = 0;
    }
}

#[test]
fn a_new_prompt_drops_stale_candidates_and_scores() {
    let mut p = Places::default();
    for (e, asked) in [false, true, false].into_iter().enumerate() {
        p.wants.push(Want { li: 0, e, need: 1, score: 1.0, asked });
    }
    p.cold.push(vec![vec![2.0]]);
    p.load.push(vec![5.0, 4.0]);
    p.forget_predictions();
    assert!(p.wants.is_empty() && p.cold[0][0].is_empty());
    assert_eq!(p.load[0], [0.0, 0.0]);
}

/// The score at zero-based rank UNDER across the sorted layers, exactly
/// as if we flattened them. First select on the last of every full block:
/// at least (UNDER / BLOCK + 1) * BLOCK scores cannot exceed that bound.
/// Only the shorter prefixes strictly below it need a second selection.
fn cold_line(cold: &[Vec<f32>], scores: &mut Vec<f32>) -> f32 {
    const BLOCK: usize = 16;
    scores.clear();
    for layer in cold {
        scores.extend(layer.chunks_exact(BLOCK).map(|b| b[BLOCK - 1]));
    }
    let bound = if scores.len() > UNDER / BLOCK {
        Some(*scores.select_nth_unstable_by(UNDER / BLOCK, f32::total_cmp).1)
    } else {
        None
    };
    scores.clear();
    for layer in cold {
        let n = bound.map_or(layer.len(), |b| layer.partition_point(|v| v.total_cmp(&b).is_lt()));
        scores.extend_from_slice(&layer[..n]);
    }
    if scores.len() > UNDER {
        *scores.select_nth_unstable_by(UNDER, f32::total_cmp).1
    } else {
        bound.unwrap_or(f32::INFINITY)
    }
}

/// Avoid evicting a resident for a one-off miss the topic did not predict.
/// With no forecast yet, keep admitting first uses. Picks include the prompt
/// and all rows of the current batch, even though `missed` is deduplicated.
fn admit(uses: u32, forecast: Option<f32>, room: bool, min_hits: u32) -> bool {
    room || uses >= min_hits || forecast.is_none_or(|score| score > topics::LEAST)
}

#[test]
fn only_cold_unpredicted_singletons_wait_for_another_pick() {
    assert!(admit(1, Some(0.0), false, 1));
    assert!(admit(1, None, false, 2));
    assert!(admit(1, Some(0.0), true, 2));
    assert!(admit(1, Some(topics::LEAST * 2.0), false, 2));
    assert!(!admit(1, Some(topics::LEAST), false, 2));
    assert!(!admit(1, Some(0.0), false, 2));
    assert!(admit(2, Some(0.0), false, 2));
}

/// Layer `li` has counted the uses of its part of a step, in which it missed `missed`.
pub(super) fn turn(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, li: usize, missed: &[usize]) -> Res<()> {
    let (Some(promoter), FfnD::Moe(m), FfnBlock::Moe(m_cpu)) = (&d.promoter, &d.layers[li].ffn, &layers[li].ffn) else {
        return Ok(());
    };
    let Some(cache) = &m.cache else { return Ok(()) };
    let p = &mut *d.places.lock().unwrap();
    if li <= p.last {
        p.ahead = 0;
    }
    p.last = li;
    let line_of = |card: usize| if by_card() { card } else { 0 };
    p.cold.resize(1 + line_of(d.remotes.len()), Vec::new());
    p.cold.iter_mut().for_each(|l| l.resize(d.layers.len(), Vec::new()));
    p.load.resize_with(d.layers.len(), || vec![0.0; 1 + d.remotes.len()]);
    p.wants.retain(|w| w.li != li);
    let mut mine;
    {
        let cache = &*cache.lock().unwrap();
        mine = Vec::with_capacity(cache.slots.len());
        let tick = cache.tick;
        p.load[li].fill(0.0);
        for (i, s) in cache.slots.iter().enumerate() {
            let score = s.resident.map_or(-1.0, |e| cache.score(e));
            if s.resident.is_some() {
                p.load[li][s.card] += score * weight(s.card);
            }
            if s.promoting || s.lent || cache.stays(s) || s.resident.is_some() && s.last_used + 2 > tick {
                continue;
            }
            mine.push((score, i, s.card, s.bytes));
        }
        let off = |e: usize| cache.exp_to_slot[e].is_none() && !cache.inflight_exps[e] && in_background(&m_cpu.experts[e]);
        let want = |e: usize, asked| Want { score: cache.score(e), li, e, need: cache.need[e], asked };
        let min_hits = if c.is_volta() { cache_admit_hits() } else { 1 };
        let ask = |e: usize| off(e) && admit(cache.hit_count[e], cache.ahead.get(e).copied(), cache.has_room(e), min_hits);
        p.wants.extend(missed.iter().filter(|&&e| ask(e)).map(|&e| want(e, true)));
        let expected = (0..if ahead() > 0 { cache.ahead.len() } else { 0 }).filter(|&e| cache.ahead[e] > topics::LEAST && off(e) && !missed.contains(&e));
        p.wants.extend(expected.map(|e| want(e, false)));
    }
    mine.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for (k, cold) in p.cold.iter_mut().enumerate() {
        cold[li].clear();
        cold[li].extend(mine.iter().filter(|v| line_of(v.2) == k).map(|v| v.0).take(UNDER));
    }
    p.wants.sort_unstable_by(|a, b| b.asked.cmp(&a.asked).then(b.score.total_cmp(&a.score)));
    if mine.is_empty() || p.wants.is_empty() {
        return Ok(());
    }
    let lines: Vec<f32> = p.cold.iter().map(|cold| cold_line(cold, &mut p.scores)).collect();
    let (mut given, mut i) = (0, 0);
    while given < GIVE && i < p.wants.len() {
        let w = &p.wants[i];
        if !w.asked && p.ahead >= ahead() {
            break;
        }
        let queue = if w.asked { promo_q_prefill() } else { topics::line() };
        let fits = |v: &(f32, usize, usize, usize)| {
            v.3 >= w.need && (v.2 == 0 || d.remotes[v.2 - 1].layers[w.li].is_some()) && promoter.can_accept(v.2, queue)
        };
        let place = mine
            .iter()
            .enumerate()
            .take_while(|(_, v)| w.score > v.0 * heat_margin())
            .filter(|(_, v)| v.0 <= lines[line_of(v.2)] && fits(v))
            .take(CHOICE)
            .min_by(|a, b| {
                let then = |card: usize| p.load[w.li][card] + w.score * weight(card);
                // Given equal load, keep a larger slot for a wider expert.
                then(a.1.2).total_cmp(&then(b.1.2)).then(a.1.3.cmp(&b.1.3))
            })
            .map(|(k, _)| k);
        let Some(k) = place else {
            i += 1;
            continue;
        };
        let (_, slot, card, _) = mine.remove(k);
        let w = p.wants.remove(i);
        p.ahead += usize::from(!w.asked);
        p.load[w.li][card] += w.score * weight(card);
        given += 1;
        hand_over(c, d, layers, cfg, (li, slot, card), &w)?;
    }
    Ok(())
}

#[test]
fn cold_line_matches_flat_selection() {
    let mut scores = Vec::new();
    let mut check = |cold: &[Vec<f32>]| {
        let mut all: Vec<_> = cold.iter().flatten().copied().collect();
        let expected = if all.len() > UNDER {
            *all.select_nth_unstable_by(UNDER, f32::total_cmp).1
        } else {
            f32::INFINITY
        };
        assert_eq!(cold_line(cold, &mut scores).to_bits(), expected.to_bits());
    };
    check(&[]);
    check(&[vec![1.0; UNDER]]);
    check(&[vec![1.0; UNDER], vec![0.0]]);
    check(&[vec![2.0; UNDER], vec![2.0; UNDER]]);
    let mut cold = vec![vec![]; 52];
    let mut seed = 1u32;
    for step in 0..256 {
        let layer = &mut cold[step % 52];
        layer.clear();
        for _ in 0..(step * 31 % (UNDER + 1)) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            // Repeated scores, empty slots, and the full total_cmp order.
            layer.push(if step < 100 { (seed % 17) as f32 - 1.0 } else { f32::from_bits(seed) });
        }
        layer.sort_unstable_by(f32::total_cmp);
        check(&cold);
    }
}

/// The place `slot` leaves layer `li` with its expert dropped, and `w` starts on its way there from the host's memory.
fn hand_over(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, (li, slot, card): (usize, usize, usize), w: &Want) -> Res<()> {
    let cache_of = |li: usize| match &d.layers[li].ffn {
        FfnD::Moe(m) => m.cache.as_ref().map(|k| (m, k)),
        _ => None,
    };
    let (Some((m, from)), Some((_, to)), FfnBlock::Moe(m_cpu)) = (cache_of(li), cache_of(w.li), &layers[w.li].ffn) else {
        return Ok(());
    };
    let (base_ptr, bytes, after) = {
        let mut cache = from.lock().unwrap();
        let resident = cache.slots[slot].resident;
        let after = match resident {
            Some(e) => Some(drop_jobs(c, d, li, m, card, e)?),
            None => None,
        };
        match resident {
            Some(e) => {
                cache.homes[e] = ExpHome::CpuPool;
                cache.exp_to_slot[e] = None;
            }
            None => cache.free_count -= 1,
        }
        // nothing goes there and nothing leaves it until another place takes its number
        let s = &mut cache.slots[slot];
        let (base_ptr, bytes) = (std::mem::take(&mut s.base_ptr), std::mem::take(&mut s.bytes));
        (s.resident, s.promoting, s.prefetched_unused) = (None, true, false);
        cache.gone.push(slot);
        (base_ptr, bytes, after)
    };
    let mut cache = to.lock().unwrap();
    let place = CacheSlot {
        card,
        base_ptr,
        bytes,
        resident: None,
        last_used: cache.tick,
        promoting: true,
        prefetched_unused: false,
        pinned: false,
        lent: false,
    };
    let sidx = match cache.gone.pop() {
        Some(i) => {
            cache.slots[i] = place;
            i
        }
        None => {
            cache.slots.push(place);
            cache.slots.len() - 1
        }
    };
    cache.inflight_exps[w.e] = true;
    let [ew1, ew2] = &m_cpu.experts[w.e];
    let task = PromoTask::new(w.li, sidx, w.e, &cache.slots[sidx], [ew1, ew2], cfg, !w.asked, after);
    if !d.promoter.as_ref().is_some_and(|p| p.enqueue(task)) {
        cache.inflight_exps[w.e] = false;
        cache.slots[sidx].promoting = false;
        cache.free_count += 1;
        if let Some(ev) = after {
            // the next to take the place would not know what still reads it
            let _on = (card > 0).then(|| super::super::super::CardGuard::enter(d.remotes[card - 1].c));
            unsafe { cu::event::synchronize(ev) }.map_err(derr)?;
            destroy_event(after);
        }
    }
    Ok(())
}

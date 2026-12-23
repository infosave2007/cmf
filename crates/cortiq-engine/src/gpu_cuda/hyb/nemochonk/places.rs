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
    /// By layer: the scores of its coldest places at its last turn.
    cold: Vec<Vec<f32>>,
    /// By layer and card: the scores of its experts there. A layer takes as long as the card with the most of its work.
    load: Vec<Vec<f32>>,
    /// The experts that wait for a place.
    wants: Vec<Want>,
    /// The moves ahead since the first layer's turn.
    ahead: usize,
    last: usize,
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
    p.cold.resize(d.layers.len(), Vec::new());
    p.load.resize(d.layers.len(), vec![0.0; 1 + d.remotes.len()]);
    p.wants.retain(|w| w.li != li);
    let mut mine: Vec<(f32, usize, usize, usize)> = Vec::new();
    {
        let cache = &*cache.lock().unwrap();
        let tick = cache.tick;
        p.load[li].fill(0.0);
        for (i, s) in cache.slots.iter().enumerate() {
            if let Some(e) = s.resident {
                p.load[li][s.card] += cache.score(e) * weight(s.card);
            }
            if s.promoting || s.lent || cache.stays(s) || s.resident.is_some() && s.last_used + 2 > tick {
                continue;
            }
            mine.push((s.resident.map_or(-1.0, |e| cache.score(e)), i, s.card, s.bytes));
        }
        let off = |e: usize| cache.exp_to_slot[e].is_none() && !cache.inflight_exps[e] && in_background(&m_cpu.experts[e]);
        let want = |e: usize, asked| Want { score: cache.score(e), li, e, need: cache.need[e], asked };
        p.wants.extend(missed.iter().filter(|&&e| off(e)).map(|&e| want(e, true)));
        let expected = (0..if ahead() > 0 { cache.ahead.len() } else { 0 }).filter(|&e| cache.ahead[e] > topics::LEAST && off(e) && !missed.contains(&e));
        p.wants.extend(expected.map(|e| want(e, false)));
    }
    if mine.len() > UNDER {
        mine.select_nth_unstable_by(UNDER, |a, b| a.0.total_cmp(&b.0));
        mine.truncate(UNDER);
    }
    mine.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    p.cold[li].clear();
    p.cold[li].extend(mine.iter().map(|v| v.0));
    let mut all: Vec<f32> = p.cold.iter().flatten().copied().collect();
    let line = match all.len() > UNDER {
        true => *all.select_nth_unstable_by(UNDER, f32::total_cmp).1,
        false => f32::INFINITY,
    };
    p.wants.sort_unstable_by(|a, b| b.asked.cmp(&a.asked).then(b.score.total_cmp(&a.score)));
    let (mut given, mut i) = (0, 0);
    while given < GIVE && i < p.wants.len() {
        let w = &p.wants[i];
        if !w.asked && p.ahead >= ahead() {
            break;
        }
        let queue = if w.asked { promo_q_prefill() } else { topics::LINE };
        let fits = |v: &(f32, usize, usize, usize)| {
            v.3 >= w.need && (v.2 == 0 || d.remotes[v.2 - 1].layers[w.li].is_some()) && promoter.can_accept(v.2, queue)
        };
        let place = mine
            .iter()
            .enumerate()
            .take_while(|(_, v)| v.0 <= line && w.score > v.0 * heat_margin())
            .filter(|(_, v)| fits(v))
            .take(CHOICE)
            .min_by(|a, b| {
                let then = |card: usize| p.load[w.li][card] + w.score * weight(card);
                then(a.1.2).total_cmp(&then(b.1.2))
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

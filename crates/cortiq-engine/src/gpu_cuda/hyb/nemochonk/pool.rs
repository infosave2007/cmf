//! Memory that moves: the conversation's keys and values and the buffers of a long prompt take pages as they grow, from the
//! least used experts of the card, and give them back. Kernels and tables see the same addresses throughout (CUDA's virtual
//! memory), so nothing is copied but an expert that is worth more than one that stays.
use super::super::super::qwen4::VmMem;
use super::*;

/// Positions whose keys and values always have their memory, and the step it grows by.
const STEP: usize = 8192;
/// Rows of a prompt whose buffers always have theirs.
const SHORT: usize = 1024;
/// Pages of the experts' places move in pieces of this size.
const PIECE: usize = 32 << 20;

/// `CMF_NC_ELASTIC=0|1`; by default where prompts go in spans, several cards under 40 GB.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_NC_ELASTIC").as_deref().map(str::trim) {
        Ok("0") => false,
        Ok("1") => true,
        _ => span::by_default(),
    })
}

/// Positions of the `cap` a conversation may have whose memory is taken at the start.
pub(super) fn first_positions(cap: usize) -> usize {
    if on() { STEP.min(cap) } else { cap }
}

/// Rows of the `span` a prompt may go by whose memory is taken at the start.
pub(super) fn first_rows(span: usize) -> usize {
    if on() { SHORT.min(span) } else { span }
}

/// Bytes of the index's scores with `have` positions: a step's rows stand as far apart as the longest conversation needs, a
/// block's only as far as this one does.
pub(super) fn score_bytes(block: usize, cap: usize, have: usize) -> usize {
    NMAX * cap * 4 + block * have * 4
}

/// Bytes the first card's conversation and prompts may grow by.
pub(super) fn grows(cfg: &Cfg, layers: &[Layer], block: usize, cap: usize) -> usize {
    if !on() {
        return 0;
    }
    let of = |m: &Mixer| match m {
        Mixer::Dsa(m) => 2 * cfg.mqa_kv_heads * cfg.mqa_hd * 2 + if m.indexer.is_some() { cfg.ix_hd * 2 } else { 0 },
        Mixer::Gdp(_) => 0,
    };
    let talk: usize = layers.iter().map(|l| of(&l.mixer)).sum::<usize>() + span::score_rows(block) * 4;
    let prompt = ((cfg.num_residuals + 1) * cfg.dim + 3 * cfg.latent_dim) * 4 + cfg.top_k * 8;
    let span = span::span_rows();
    talk * (cap - first_positions(cap)) + prompt * (span - first_rows(span))
}

fn peers() -> Vec<i32> {
    super::super::super::device_list()
}

/// Memory with `per` bytes a row (or position) and `extra` beside them, of which the first rows are there.
struct Grown {
    vm: VmMem,
    per: usize,
    extra: usize,
}

impl Grown {
    fn new(c: &Ctx, per: usize, extra: usize, rows: usize, first: usize) -> Res<Self> {
        // vector loads read past the last row
        let extra = extra + 4096;
        let piece = (per * SHORT).clamp(2 << 20, PIECE).next_multiple_of(2 << 20);
        let vm = VmMem::sized(rows * per + extra, first * per + extra, c.ordinal, piece, &peers())?;
        Ok(Self { vm, per, extra })
    }

    /// Bytes missing for `rows`.
    fn lacks(&self, rows: usize) -> usize {
        self.vm.lacks(rows * self.per + self.extra)
    }
}

/// A buffer over memory another owns.
fn over(vm: &VmMem, bytes: usize) -> Buf {
    Buf { ptr: vm.ptr(), bytes, owned: false, slab: None }
}

/// The memory of one card: the experts' places, what grows with the conversation, what grows with a prompt.
#[derive(Default)]
pub(super) struct Pool {
    places: Option<VmMem>,
    talk: Vec<Grown>,
    prompt: Vec<Grown>,
    /// What was free on the card once all was built: the libraries', the driver's and the pictures' as they go.
    spare: usize,
    /// What a picture on its way through the vision tower needs beside that.
    pictures: usize,
}

impl Pool {
    /// The experts' places, `bytes` of them.
    pub(super) fn places(&mut self, c: &Ctx, bytes: usize) -> Res<Buf> {
        if !on() {
            return Buf::direct(bytes);
        }
        let vm = VmMem::sized(bytes, bytes, c.ordinal, PIECE, &peers())?;
        let b = over(&vm, bytes);
        self.places = Some(vm);
        Ok(b)
    }

    /// A buffer with `per` bytes for each of `cap` positions.
    pub(super) fn talk(&mut self, c: &Ctx, per: usize, extra: usize, cap: usize) -> Res<Buf> {
        if !on() {
            return Buf::new(per * cap + extra + 64);
        }
        let g = Grown::new(c, per, extra, cap, first_positions(cap))?;
        let b = over(&g.vm, per * cap + extra);
        self.talk.push(g);
        Ok(b)
    }

    /// A buffer with `per` bytes for each of the `rows` of a span.
    pub(super) fn prompt(&mut self, c: &Ctx, per: usize, rows: usize) -> Res<Buf> {
        if !on() {
            return Buf::direct(per * rows + 64);
        }
        let g = Grown::new(c, per, 0, rows, first_rows(rows))?;
        let b = over(&g.vm, per * rows);
        self.prompt.push(g);
        Ok(b)
    }
}

/// What the pools hold now.
#[derive(Clone, Copy)]
pub(super) struct Held {
    pub(super) positions: usize,
    rows: usize,
}

impl Held {
    pub(super) fn new(cap: usize) -> Self {
        Self { positions: first_positions(cap), rows: first_rows(span::span_rows()) }
    }
}

fn free(d: &Dev, card: usize) -> usize {
    let Ok(_on) = enter(d, card) else { return 0 };
    super::super::super::card_free()
}

/// All is built: what is free on each card now stays so.
pub(super) fn settle(d: &mut Dev) {
    for card in 0..d.pools.len() {
        d.pools[card].spare = free(d, card);
    }
}

/// Room for `end` positions, and with `fresh` (a conversation starts) no more than it needs.
pub(super) fn talk(c: &Ctx, d: &mut Dev, layers: &[Layer], cfg: &Cfg, end: usize, fresh: bool) -> Res<()> {
    if !on() {
        return Ok(());
    }
    // with the drafts that follow it
    let want = (end + 64).next_multiple_of(STEP).min(d.all);
    if want > d.held.positions {
        let need = d.pools[0].talk.iter().map(|g| g.lacks(want)).sum();
        room(c, d, layers, cfg, 0, need)?;
        for g in &mut d.pools[0].talk {
            g.vm.map_to(want * g.per + g.extra)?;
        }
        d.held.positions = want;
    } else if fresh && want < d.held.positions {
        quiet(d, 0)?;
        for g in &mut d.pools[0].talk {
            g.vm.unmap_to(want * g.per + g.extra);
        }
        d.held.positions = want;
        give_back(d, 0)?;
    }
    Ok(())
}

/// Room for a span of `rows`.
pub(super) fn prompt(c: &Ctx, d: &mut Dev, layers: &[Layer], cfg: &Cfg, rows: usize) -> Res<()> {
    if !on() || rows <= d.held.rows {
        return Ok(());
    }
    for card in 0..d.pools.len() {
        let need = d.pools[card].prompt.iter().map(|g| g.lacks(rows)).sum();
        room(c, d, layers, cfg, card, need)?;
        for g in &mut d.pools[card].prompt {
            g.vm.map_to(rows * g.per + g.extra)?;
        }
    }
    d.held.rows = rows;
    Ok(())
}

/// The prompt is read: its memory goes back to the experts.
pub(super) fn prompt_read(d: &mut Dev) -> Res<()> {
    let first = first_rows(span::span_rows());
    if !on() || d.held.rows <= first {
        return Ok(());
    }
    for card in 0..d.pools.len() {
        quiet(d, card)?;
        for g in &mut d.pools[card].prompt {
            g.vm.unmap_to(first * g.per + g.extra);
        }
        give_back(d, card)?;
    }
    d.held.rows = first;
    Ok(())
}

/// `bytes` free on a card for the vision tower and a picture's buffers, and kept so until this is called with none: on `at`
/// (a device's number), else on the last card.
pub(super) fn pictures(c: &Ctx, d: &mut Dev, layers: &[Layer], cfg: &Cfg, bytes: usize, at: Option<i32>) -> Res<()> {
    if !on() || d.pools.is_empty() {
        return Ok(());
    }
    let last = d.pools.len() - 1;
    let card = at.map_or(Some(last), |o| (0..=last).find(|&k| if k == 0 { c.ordinal == o } else { d.remotes[k - 1].c.ordinal == o }));
    for k in (0..=last).filter(|&k| Some(k) != card || bytes == 0) {
        if std::mem::take(&mut d.pools[k].pictures) > 0 {
            give_back(d, k)?;
        }
    }
    let Some(card) = card.filter(|_| bytes > 0) else { return Ok(()) };
    d.pools[card].pictures = bytes;
    room(c, d, layers, cfg, card, 1)
}

/// The card's context current, until the guard is dropped.
pub(super) fn enter(d: &Dev, card: usize) -> Res<super::super::super::CardGuard> {
    let c = if card == 0 { super::super::super::ctx().ok_or("no card")? } else { d.remotes[card - 1].c };
    Ok(super::super::super::CardGuard::enter(c))
}

/// Nothing runs on the card any more, on whichever stream.
fn quiet(d: &Dev, card: usize) -> Res<()> {
    let _on = enter(d, card)?;
    curesult(unsafe { cs::cuCtxSynchronize() }, "wait for a card")
}

/// `need` bytes free on the card beside what stays free, from the experts' places if they have to.
fn room(c: &Ctx, d: &mut Dev, layers: &[Layer], cfg: &Cfg, card: usize, need: usize) -> Res<()> {
    let short = (need + d.pools[card].spare + d.pools[card].pictures).saturating_sub(free(d, card));
    let Some(vm) = d.pools[card].places.as_ref().filter(|_| need > 0 && short > 0) else { return Ok(()) };
    let (start, to) = (vm.ptr(), vm.mapped().saturating_sub(short.next_multiple_of(PIECE)));
    lend(c, d, layers, cfg, card, start + to as u64)?;
    quiet(d, card)?;
    if let Some(vm) = &mut d.pools[card].places {
        vm.unmap_to(to);
    }
    Ok(())
}

/// The experts leave the card's places that reach past `end`: into the place of one less used that stays, or off the card.
fn lend(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, card: usize, end: u64) -> Res<()> {
    let past = |s: &CacheSlot| s.card == card && s.base_ptr + s.bytes as u64 > end;
    let hj = std::mem::size_of::<HyJob>();
    for (li, l) in d.layers.iter().enumerate() {
        let (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) = (&l.ffn, &layers[li].ffn) else { continue };
        let Some(cache) = &m.cache else { continue };
        // an expert on its way to such a place arrives first
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while cache.lock().unwrap().slots.iter().any(|s| past(s) && s.promoting && !s.lent) {
            drain_ready_promos(c, d)?;
            if std::time::Instant::now() > until {
                return Err("an expert never arrived at its place".into());
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        let mut cache = cache.lock().unwrap();
        let tabs = match card {
            0 => [m.w1_tab.ptr, m.w2_tab.ptr],
            k => d.remotes[k - 1].layers[li].as_ref().map_or([0; 2], |rl| [rl.w1_tab.ptr, rl.w2_tab.ptr]),
        };
        let _on = enter(d, card)?;
        let leave: Vec<usize> = (0..cache.slots.len()).filter(|&i| past(&cache.slots[i]) && !cache.slots[i].lent).collect();
        for i in leave {
            match cache.slots[i].resident {
                None => cache.free_count -= 1,
                Some(e) => {
                    let to = (0..cache.slots.len())
                        .filter(|&k| {
                            let s = &cache.slots[k];
                            s.card == card && !past(s) && !s.promoting && !cache.stays(s) && s.bytes >= cache.need[e]
                                && s.resident.is_none_or(|r| cache.only[e] || cache.score(r) < cache.score(e))
                        })
                        .min_by(|&a, &b| cache.colder(&cache.slots[a], &cache.slots[b]));
                    let set = |e: usize, jobs: [HyJob; 2]| -> Res<()> {
                        for (tab, job) in tabs.into_iter().zip(jobs) {
                            unsafe { htod(tab + (e * hj) as u64, &[job])? };
                        }
                        Ok(())
                    };
                    set(e, [job_zero(), job_zero()])?;
                    if let Some(k) = to {
                        let (mats, used) = span::placed(cache.slots[k].base_ptr, &m_cpu.experts[e])?;
                        if let Some(prev) = cache.slots[k].resident {
                            set(prev, [job_zero(), job_zero()])?;
                            cache.homes[prev] = ExpHome::CpuPool;
                            cache.exp_to_slot[prev] = None;
                        } else {
                            cache.free_count -= 1;
                        }
                        let (from, bytes) = (cache.slots[i].base_ptr, used.min(cache.slots[i].bytes));
                        // the tables no longer name either; the launches that did are waited for here
                        curesult(unsafe { cs::cuCtxSynchronize() }, "wait for a card")?;
                        curesult(unsafe { cs::cuMemcpyDtoD_v2(cache.slots[k].base_ptr, from, bytes) }, "move an expert")?;
                        set(e, [mats[0].job, own_cols(mats[1].job, mats[1].cols, cfg.exp_hidden_dim)])?;
                        cache.slots[k].resident = Some(e);
                        cache.slots[k].last_used = cache.slots[i].last_used;
                        cache.slots[k].prefetched_unused = false;
                        cache.exp_to_slot[e] = Some(k);
                    } else {
                        cache.homes[e] = ExpHome::CpuPool;
                        cache.exp_to_slot[e] = None;
                    }
                }
            }
            let s = &mut cache.slots[i];
            (s.resident, s.lent, s.promoting, s.prefetched_unused) = (None, true, true, false);
        }
    }
    Ok(())
}

/// The experts' places take what is free on the card again, empty: the next steps fill them.
fn give_back(d: &mut Dev, card: usize) -> Res<()> {
    let more = free(d, card).saturating_sub(d.pools[card].spare + d.pools[card].pictures) / PIECE * PIECE;
    let Some(vm) = d.pools[card].places.as_mut().filter(|vm| more > 0 && vm.lacks(usize::MAX) > 0) else { return Ok(()) };
    let _ = vm.map_to(vm.mapped() + more);
    let end = vm.ptr() + vm.mapped() as u64;
    for l in &d.layers {
        let FfnD::Moe(m) = &l.ffn else { continue };
        let Some(cache) = &m.cache else { continue };
        let cache = &mut *cache.lock().unwrap();
        for s in cache.slots.iter_mut().filter(|s| s.lent && s.card == card && s.base_ptr + s.bytes as u64 <= end) {
            (s.lent, s.promoting) = (false, false);
            cache.free_count += 1;
        }
    }
    Ok(())
}

/// Where each layer's places begin, `layers[li]` being their bytes: the last ones of every layer lie at the end together.
pub(super) fn laid_out(layers: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut order: Vec<(f64, usize, usize)> = layers
        .iter()
        .enumerate()
        .flat_map(|(li, l)| (0..l.len()).map(move |i| ((i + 1) as f64 / l.len() as f64, li, i)))
        .collect();
    if on() {
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let mut at: Vec<Vec<usize>> = layers.iter().map(|l| vec![0; l.len()]).collect();
    let mut cursor = 0usize;
    for (_, li, i) in order {
        at[li][i] = cursor;
        cursor += layers[li][i];
    }
    at
}

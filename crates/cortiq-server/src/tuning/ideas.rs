//! What to measure next: the engine's own list, and what the model proposes.
//!
//! Neither is trusted. Every proposal passes the same checks as a value of
//! the Settings page, keeps the person's limits, and is only a candidate:
//! the measurement decides.

use super::machine::Facts;
use super::{Goal, Job, Limits, State};
use crate::settings::{Engine, check};
use serde_json::{Map, Value};

/// Longest reason kept of a proposal.
const WHY: usize = 180;
const REASON: &str = "one short sentence";
/// The settings a search may change without being told.
const FREE: [&str; 8] = ["context", "device", "memory_mb", "cards", "drafts", "draft_depth", "slots", "threads"];

/// The settings with the engine's own choice named where it is known, so
/// that "automatic" and the same value written out are one variant.
pub fn plain(f: &Facts, start: &Engine, e: &Engine) -> Engine {
    let mut p = e.clone();
    // What the engine chose is known only for what the first start left to it.
    let own = |x: Option<usize>, first: Option<usize>, now: usize| x.or(first.is_none().then_some(now));
    p.context = own(p.context, start.context, f.context);
    p.slots = own(p.slots, start.slots, f.slots);
    p.threads = own(p.threads, start.threads, f.workers);
    if p.device.is_none() && start.device.is_none() {
        p.device = Some(f.device().into());
    }
    let has = |v: &str| f.choices.drafts.iter().any(|d| d == v);
    if p.drafts.is_none() && has("mtp") && !has("dflash") {
        p.drafts = Some("mtp".into());
    }
    if p.drafts.as_deref().is_some_and(|d| d != "mtp") {
        p.draft_depth = None;
    }
    if p.vision.as_deref() == Some("on") {
        p.vision = None;
    }
    if p.attention.as_deref() == Some("off") {
        p.attention = None;
    }
    if p.device.as_deref() == Some("0") {
        (p.memory_mb, p.cards) = (None, None);
    }
    if !busy_host(f, &p) {
        p.threads = None;
    }
    p
}

/// What of the settings the speed follows: two variants of one kind are the
/// same variant. Where everything has room, less context or a ceiling that
/// is not reached change nothing.
pub fn kind(f: &Facts, l: &Limits, start: &Engine, e: &Engine) -> Engine {
    let mut p = plain(f, start, e);
    if p.device.as_deref() == Some("0") || room(f, &p, f.size.model_bytes).is_some_and(|(need, have)| need <= have) {
        p.context = p.context.max(plain(f, start, start).context);
        if l.memory_mb.is_none() {
            p.memory_mb = None;
        }
    }
    // One answer holds the card at a time, however many may wait for it.
    if f.size.single_gpu_slot && p.device.as_deref() != Some("0") {
        p.slots = None;
    }
    p
}

/// The processor computes, or a part of the model waits in the computer's
/// memory: only then do its threads matter.
fn busy_host(f: &Facts, p: &Engine) -> bool {
    p.device.as_deref() == Some("0") || spills(f, p) || (f.size.is_moe && room(f, p, f.size.model_bytes).is_none())
}

/// The settings raised to the person's limits.
pub fn lift(f: &Facts, l: &Limits, start: &Engine, e: &Engine) -> Engine {
    let (mut e, p) = (e.clone(), plain(f, start, e));
    if p.context.is_some_and(|n| n < l.context) {
        e.context = Some(l.context);
    }
    if !f.size.single_gpu_slot && p.slots.is_some_and(|n| n < l.people) {
        e.slots = Some(l.people);
    }
    if let Some(most) = l.memory_mb.filter(|_| p.device.as_deref() != Some("0")) {
        e.memory_mb = Some(e.memory_mb.map_or(most, |n| n.min(most)));
    }
    e
}

/// Bytes the settings need on the cards and bytes there are, when both are
/// known: the whole model beside its context.
fn room(f: &Facts, p: &Engine, model: u64) -> Option<(u64, u64)> {
    if p.device.as_deref() == Some("0") {
        return None;
    }
    let chosen: Vec<usize> = match &p.cards {
        Some(list) => list.split(',').filter_map(|n| n.trim().parse().ok()).collect(),
        None => f.active.clone(),
    };
    let cap = p.memory_mb.unwrap_or(u64::MAX);
    let mut have: u64 = f.cards.iter().filter(|c| chosen.contains(&c.index)).map(|c| c.memory_total_mb.min(cap)).sum();
    if have == 0 {
        have = f.card_limit_mb?.min(cap);
    }
    let slots = if f.size.single_gpu_slot { 1 } else { p.slots.unwrap_or(1) as u64 };
    let contexts = if f.size.shared_contexts > 0 { slots.min(f.size.shared_contexts) } else { slots };
    let state = f.size.kv_bytes_per_token * p.context.unwrap_or(f.context) as u64 * contexts + f.size.fixed_state_bytes * slots;
    Some((model + state + (1 << 30), have << 20))
}

/// The model is larger than the cards: a part of it is computed or read
/// from the computer's memory.
fn spills(f: &Facts, p: &Engine) -> bool {
    room(f, p, f.size.model_bytes).is_some_and(|(need, have)| need > have)
}

/// What cannot work is not worth a start.
fn hopeless(f: &Facts, p: &Engine) -> bool {
    let least = if f.size.is_moe { f.size.dense_base_bytes } else { 0 };
    least > 0 && room(f, p, least).is_some_and(|(need, have)| need > have)
}

/// Thread counts worth a try beside `now`: the nearest of the usual ones.
fn threads_beside(f: &Facts, now: usize) -> Vec<usize> {
    let (c, t) = (f.cores.max(1), f.threads.max(1));
    let mut list = vec![c, c.saturating_sub(1), c / 2, c * 3 / 4, t, t.saturating_sub(1), t / 2, t * 3 / 4];
    list.retain(|n| (1..=t).contains(n) && n.abs_diff(now) * 8 > now);
    list.sort_unstable();
    list.dedup();
    let below = list.iter().rev().find(|n| **n < now).copied();
    let above = list.iter().find(|n| **n > now).copied();
    // On the processor the memory is the bound: fewer threads first.
    below.into_iter().chain(above).collect()
}

/// The engine's own ideas around the best settings so far, the most
/// promising first. The word names the reason for the page.
pub fn own(f: &Facts, l: &Limits, goal: Goal, start: &Engine, best: &Engine) -> Vec<(Engine, &'static str)> {
    let base = lift(f, l, start, best);
    let p = plain(f, start, &base);
    let c = &f.choices;
    let on = |d: &str| p.device.as_deref() == Some(d);
    let may = |name: &str| !l.keep.iter().any(|k| k == name);
    let mut out: Vec<(Engine, &'static str)> = Vec::new();
    let mut add = |why: &'static str, change: &dyn Fn(&mut Engine)| {
        let mut e = base.clone();
        change(&mut e);
        out.push((e, why));
    };
    if base != *best {
        add("limits", &|_| {});
    }
    if may("memory_mb") && l.memory_mb.is_none() && base.memory_mb.is_some() {
        add("cap", &|e| e.memory_mb = None);
    }
    let threads: Vec<usize> = if busy_host(f, &p) && may("threads") { threads_beside(f, p.threads.unwrap_or(f.workers)) } else { Vec::new() };
    if on("0") {
        for n in &threads {
            add("threads", &|e| e.threads = Some(*n));
        }
    }
    if may("drafts") {
        for d in &c.drafts {
            if p.drafts.as_ref() != Some(d) {
                add(if d == "off" { "draftsOff" } else { "drafts" }, &|e| {
                    e.drafts = Some(d.clone());
                    e.draft_depth = None;
                });
            }
        }
    }
    if may("device") {
        let has = |d: &str| c.device.iter().any(|x| x == d);
        let card = !f.api.is_empty() || !f.cards.is_empty();
        let to = |e: &mut Engine, d: &str| {
            e.device = Some(d.into());
            if d != "cuda" {
                e.cards = None;
            }
            if d == "0" {
                e.memory_mb = None;
            }
        };
        if has("cuda") && !on("cuda") && !c.cards.is_empty() {
            add("device", &|e| to(e, "cuda"));
        }
        // Vulkan works with one card: what several hardly hold is far slower there.
        let several = p.cards.as_ref().map_or(f.active.len(), |s| s.split(',').count()) > 1;
        let on_one = c.cards.iter().max_by_key(|x| x.memory_total_mb).map(|x| Engine { cards: Some(x.index.to_string()), ..p.clone() });
        let crowded = several && on_one.is_some_and(|e| spills(f, &e));
        if has("wgpu") && !on("wgpu") && card && !crowded {
            add("device", &|e| to(e, "wgpu"));
        }
        // The processor wins only with a small model, or when a card holds little of a large one.
        let little = room(f, &p, f.size.model_bytes).is_some_and(|(need, have)| need > have.saturating_mul(3));
        if has("0") && !on("0") && (f.size.model_bytes < 2 << 30 || (little && !f.size.is_moe)) {
            add("processor", &|e| to(e, "0"));
        }
    }
    if may("cards") && on("cuda") && c.cards.len() > 1 {
        let used = p.cards.as_ref().map_or(f.active.len(), |s| s.split(',').count());
        let biggest = c.cards.iter().max_by_key(|x| x.memory_total_mb).map(|x| x.index.to_string());
        let one = biggest.map(|i| Engine { cards: Some(i), ..p.clone() });
        if let Some(one) = one.filter(|e| used > 1 && !spills(f, e)) {
            add("oneCard", &|e| e.cards = one.cards.clone());
        }
        if used < c.cards.len() && spills(f, &p) {
            let all = c.cards.iter().map(|x| x.index.to_string()).collect::<Vec<_>>().join(",");
            add("allCards", &|e| e.cards = Some(all.clone()));
        }
    }
    // A smaller context and fewer answers at once leave the card more of the model.
    if spills(f, &p) {
        if may("context") && p.context.is_some_and(|n| n > l.context) {
            add("lessContext", &|e| e.context = Some(l.context));
        }
        if may("slots") && !f.size.single_gpu_slot && p.slots.is_some_and(|n| n > l.people) {
            add("fewerSlots", &|e| e.slots = Some(l.people));
        }
        if l.allow.iter().any(|a| a == "vision") && c.vision.iter().any(|v| v == "off") && p.vision.is_none() {
            add("vision", &|e| e.vision = Some("off".into()));
        }
    }
    if !on("0") {
        for n in &threads {
            add("threads", &|e| e.threads = Some(*n));
        }
    }
    if l.allow.iter().any(|a| a == "attention") && c.attention.iter().any(|v| v == "all") && p.attention.is_none() {
        add("attention", &|e| e.attention = Some("all".into()));
    }
    if may("draft_depth") && !c.draft_depth.is_empty() && p.drafts.as_deref() == Some("mtp") {
        // The helper's own confidence decides, where a number was fixed.
        if p.draft_depth.is_some() {
            add("depth", &|e| (e.drafts, e.draft_depth) = (Some("mtp".into()), None));
        }
        for n in [3, 5, 2] {
            if c.draft_depth.contains(&n) && p.draft_depth != Some(n) {
                add("depth", &|e| (e.drafts, e.draft_depth) = (Some("mtp".into()), Some(n)));
            }
        }
    }
    // Room to spare: twice the context for the same speed.
    let twice = p.context.unwrap_or(f.context) * 2;
    let wider = Engine { context: Some(twice), ..p.clone() };
    if may("context") && goal == Goal::Long && twice <= f.model_context && room(f, &wider, f.size.model_bytes).is_some_and(|(need, have)| need < have / 10 * 9) {
        add("moreContext", &|e| e.context = Some(twice));
    }
    out
}

// ── The model's proposals ──────────────────────────────────────────

/// Every object of a text that names settings, with its reason: what a
/// model writes around the JSON, or a cut end, does no harm.
pub fn parse(text: &str) -> Vec<(Map<String, Value>, String)> {
    const NAMES: [&str; 10] = ["context", "device", "memory_mb", "cards", "drafts", "draft_depth", "slots", "threads", "vision", "attention"];
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(n) = text[at..].find('{') {
        at += n;
        let mut one = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        let Some(Ok(Value::Object(mut o))) = one.next() else {
            at += 1;
            continue;
        };
        let end = at + one.byte_offset();
        let why = o.get("why").and_then(|w| w.as_str()).unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
        // A small model hands the example's own words back.
        let why: String = if why.eq_ignore_ascii_case(REASON) { String::new() } else { why.chars().take(WHY).collect() };
        if let Some(Value::Object(set)) = o.remove("set") {
            out.push((set, why));
        } else if o.keys().any(|k| NAMES.contains(&k.as_str())) {
            o.remove("why");
            out.push((o, why));
        } else {
            at += 1;
            continue;
        }
        at = end;
    }
    out
}

/// A number however a model writes it: 32768, "32768", "32k", "32 000".
fn number(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(n) = v.as_f64() {
        return (n >= 0.0 && n.fract() == 0.0).then_some(n as u64);
    }
    let s: String = v.as_str()?.to_lowercase().chars().filter(|c| !matches!(c, ' ' | ',' | '_' | '\u{a0}')).collect();
    match s.strip_suffix(['k', 'к']) {
        Some(n) => n.parse::<u64>().ok().map(|n| n * 1024),
        None => s.parse().ok(),
    }
}

/// The proposal over the settings `base`, or None: it changes nothing that
/// may be changed, or could not start.
pub fn over(f: &Facts, l: &Limits, start: &Engine, base: &Engine, set: &Map<String, Value>) -> Option<Engine> {
    let mut e = base.clone();
    for (name, v) in set {
        let name = name.trim().to_lowercase();
        let known = FREE.contains(&name.as_str()) || l.allow.contains(&name);
        if !known || l.keep.contains(&name) {
            continue;
        }
        let word = v.as_str().map(|s| s.trim().to_lowercase());
        let auto = v.is_null() || word.as_deref().is_some_and(|w| w.is_empty() || w.starts_with("auto"));
        let n = number(v);
        // A value that means nothing leaves the setting as it is.
        if !auto && n.is_none() && word.is_none() && !v.is_array() {
            continue;
        }
        let count = |old: Option<usize>| if auto { None } else { n.map(|n| n as usize).or(old) };
        match name.as_str() {
            "context" => e.context = count(e.context).map(|n| n.min(f.model_context)),
            "slots" => e.slots = count(e.slots),
            "threads" => e.threads = count(e.threads).map(|n| n.min(f.threads)),
            "draft_depth" => e.draft_depth = count(e.draft_depth).filter(|n| f.choices.draft_depth.contains(n)),
            // A ceiling only takes speed away: the person sets one, a proposal lifts it.
            "memory_mb" if auto => e.memory_mb = None,
            "device" if auto => e.device = None,
            "device" => {
                let d = match word.as_deref().or(n.filter(|n| *n == 0).map(|_| "0")) {
                    Some("cpu" | "processor" | "0") => "0",
                    Some("vulkan" | "metal" | "dx12" | "wgpu") => "wgpu",
                    Some("cuda" | "nvidia") => "cuda",
                    _ => continue,
                };
                e.device = Some(d.into());
            }
            "cards" if auto => e.cards = None,
            "cards" => {
                let list: Vec<usize> = match v {
                    Value::Array(a) => a.iter().filter_map(|x| number(x).map(|n| n as usize)).collect(),
                    _ => word.as_deref().map(|w| w.split(',').filter_map(|x| x.trim().parse().ok()).collect()).or(n.map(|n| vec![n as usize])).unwrap_or_default(),
                };
                let list: Vec<String> = f.choices.cards.iter().map(|c| c.index).filter(|i| list.contains(i)).map(|i| i.to_string()).collect();
                if !list.is_empty() {
                    e.cards = Some(list.join(","));
                }
            }
            "drafts" if auto => e.drafts = None,
            "drafts" => match word.filter(|w| f.choices.drafts.contains(w)) {
                Some(w) => e.drafts = Some(w),
                None => continue,
            },
            "vision" => e.vision = word.filter(|w| w == "off" && !f.choices.vision.is_empty()),
            "attention" => e.attention = word.filter(|w| w == "all" && f.choices.attention.contains(w)),
            _ => {}
        }
    }
    match e.device.as_deref().unwrap_or(f.device()) {
        "0" => (e.memory_mb, e.cards) = (None, None),
        "wgpu" => e.cards = None,
        _ if e.cards.is_some() => e.device = Some("cuda".into()),
        _ => {}
    }
    if e.draft_depth.is_some() && plain(f, start, &Engine { draft_depth: None, ..e.clone() }).drafts.as_deref() != Some("mtp") {
        e.draft_depth = None;
    }
    // More context or answers at once than asked for are never faster.
    let now = plain(f, start, base);
    if e.context.is_some_and(|n| n > l.context.max(now.context.unwrap_or(f.context))) {
        e.context = base.context;
    }
    if e.slots.is_some_and(|n| n > l.people.max(now.slots.unwrap_or(f.slots))) {
        e.slots = base.slots;
    }
    let e = lift(f, l, start, &e);
    let p = plain(f, start, &e);
    (kind(f, l, start, &e) != kind(f, l, start, base) && check(&e, &f.choices, f.model_context).is_ok() && !hopeless(f, &p)).then_some(e)
}

/// The limits a model read out of the person's words. A number counts only
/// when the person wrote it: a small model likes to make them up.
pub fn heard(f: &Facts, wishes: &str, answer: &str) -> Option<Limits> {
    let at = answer.find('{')?;
    let Some(Ok(Value::Object(o))) = serde_json::Deserializer::from_str(&answer[at..]).into_iter::<Value>().next() else { return None };
    let written = numbers(wishes);
    let said = |n: u64| written.iter().any(|w| [*w, w * 1000, w * 1024].contains(&n));
    let context = o.get("context").and_then(number).filter(|n| said(*n) && (256..=f.model_context as u64).contains(n)).unwrap_or(0) as usize;
    let people = o.get("people").and_then(number).filter(|n| (2..=8).contains(n)).unwrap_or(0) as usize;
    let keep = o.get("keep").and_then(|k| k.as_array()).into_iter().flatten().filter_map(|k| k.as_str()).map(str::to_lowercase);
    // "At least 32000" is a limit, not a wish to leave it alone.
    let keep = keep.filter(|k| FREE.contains(&k.as_str()) && !(k == "context" && context > 0) && !(k == "slots" && people > 0)).collect();
    let memory_mb = o.get("memory_gb").and_then(number).filter(|n| *n > 0 && written.contains(n)).map(|n| n * 1024);
    Some(Limits { context, people, memory_mb, keep, allow: Vec::new() })
}

/// The numbers of a text; "32 000" and "32,000" are one.
fn numbers(text: &str) -> Vec<u64> {
    let c: Vec<char> = text.chars().collect();
    let digit = |i: usize| c.get(i).is_some_and(|c| c.is_ascii_digit());
    let mut out = Vec::new();
    let mut now = String::new();
    for i in 0..=c.len() {
        if digit(i) {
            now.push(c[i]);
        } else if !now.is_empty() {
            let gap = c.get(i).is_some_and(|c| matches!(c, ' ' | ',' | '.' | '\u{a0}'));
            let three = (1..=3).all(|n| digit(i + n)) && !digit(i + 4);
            if !(gap && three) {
                out.extend(now.parse::<u64>().ok());
                now.clear();
            }
        }
    }
    out
}

// ── What the model is told ─────────────────────────────────────────

pub const ROLE: &str = "You tune the inference engine you run on. You answer with JSON only.";

pub fn listen_prompt(f: &Facts, wishes: &str) -> String {
    format!(
        "A person set these wishes for a local language-model server:\n\n\"\"\"\n{wishes}\n\"\"\"\n\n\
         Turn them into limits. Reply with one JSON object and nothing else:\n\
         {{\"context\": the least number of tokens of context the person asks for, or null,\n \
         \"people\": how many people or programs use the server at once, or null,\n \
         \"memory_gb\": the most gigabytes of the graphics card the person lets the model take, or null,\n \
         \"keep\": the settings the person does not want changed, out of [{}]}}\n\n\
         Use null and an empty list for what the person does not mention. The model allows at most {} tokens of context.",
        FREE.map(|n| format!("\"{n}\"")).join(", "),
        f.model_context
    )
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64)
}

/// Settings as the model reads and writes them.
fn brief(e: &Engine) -> String {
    let s = serde_json::to_string(e).unwrap_or_default();
    if s == "{}" { "{} (all automatic)".into() } else { s }
}

fn language(lang: &str) -> &'static str {
    match lang {
        "ru" => "Russian",
        "zh" => "Chinese",
        _ => "English",
    }
}

/// The whole task for the model: the computer, itself, what may be changed,
/// what was measured, the person's wishes.
pub fn prompt(job: &Job) -> String {
    let (f, l, c) = (&job.facts, &job.limits, &job.facts.choices);
    let first = &job.trials[0].engine;
    let mut s = String::from(
        "You run on this engine and suggest settings to try next. The engine starts itself again with each suggestion and measures \
         it, so a wrong guess costs only time. Reason from the hardware and from the measurements below.\n",
    );
    let line = |s: &mut String, t: String| {
        s.push_str("- ");
        s.push_str(&t);
        s.push('\n');
    };

    s += "\n# Goal\n";
    line(&mut s, match job.wish.goal {
        Goal::Chat => "Fast chat: read 500 tokens and write 400 in the least time.".into(),
        Goal::Long => "Long texts and agents: read 12000 tokens and write 400 in the least time.".into(),
        Goal::Many => format!("{} answers at once: the most tokens a second for all of them together.", l.people.max(2)),
    });
    line(&mut s, format!("Must hold: context of at least {} tokens, at least {} answers at once.", l.context, l.people));
    if let Some(mb) = l.memory_mb {
        line(&mut s, format!("At most {} GB of each graphics card may be used.", mb / 1024));
    }
    if !l.keep.is_empty() {
        line(&mut s, format!("Must stay as they are: {}.", l.keep.join(", ")));
    }
    if !job.wish.wishes.trim().is_empty() {
        s += &format!("\n# The person's wishes\n{}\n", job.wish.wishes.trim());
    }

    s += "\n# Computer\n";
    let cpu = if f.cpu.is_empty() { "unknown" } else { &f.cpu };
    line(&mut s, format!("Processor: {cpu}, {} cores, {} threads. System: {}.", f.cores, f.threads, f.system));
    if let Some(mb) = f.ram_mb {
        line(&mut s, format!("Memory: {:.0} GB.", mb as f64 / 1024.0));
    }
    for card in &f.cards {
        let used = if f.active.contains(&card.index) { ", in use" } else { "" };
        line(&mut s, format!("Graphics card {}: {}, {:.0} GB{used}.", card.index, card.name, card.memory_total_mb as f64 / 1024.0));
    }
    if f.cards.is_empty() {
        line(&mut s, if f.card.is_empty() { "No graphics card in use.".into() } else { format!("Graphics: {} ({}), shares the computer's memory or keeps no count.", f.card, f.api) });
    }

    s += "\n# Model\n";
    let kind = if f.size.is_moe { "a mixture of experts" } else { "dense" };
    line(&mut s, format!("{}: {:.1} billion parameters, {} layers, {kind}, weights {} ({}).", f.model, f.params as f64 / 1e9, f.layers, gb(f.size.model_bytes), f.weights));
    if f.size.is_moe {
        line(&mut s, format!(
            "{} of the weights must be on the card; the rest are experts. The ones that do not fit are computed by the processor from the computer's memory, so free card memory means more speed.",
            gb(f.size.dense_base_bytes)
        ));
    }
    if f.size.kv_bytes_per_token > 0 {
        line(&mut s, format!("Each 1000 tokens of context take {:.0} MB for every answer at once.", f.size.kv_bytes_per_token as f64 * 1000.0 / 1e6));
    }

    let now = plain(f, first, &job.trials[job.best()].engine);
    let host = busy_host(f, &now);
    if now.device.as_deref() != Some("0") {
        match room(f, &now, f.size.model_bytes) {
            Some((need, have)) if need > have => line(&mut s, format!("With its context it needs {}, the card has {}: not all of it fits.", gb(need), gb(have))),
            Some((need, have)) => line(&mut s, format!("With its context it needs {} of the card's {}: all of it fits, so freeing memory gains nothing.", gb(need), gb(have))),
            None => {}
        }
    }

    s += "\n# Settings you may change (\"auto\" gives the choice back to the engine)\n";
    let may = |n: &str| !l.keep.iter().any(|k| k == n);
    let list = |v: &[String]| v.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(", ");
    let auto = |given: bool, now: usize| if given { String::new() } else { format!("; the engine chose {now}") };
    if may("context") {
        line(&mut s, format!("\"context\": tokens, from {} to {}{}. A larger one is never faster.", l.context, f.model_context, auto(first.context.is_some(), f.context)));
    }
    if may("device") {
        let what = "\"cuda\" is an NVIDIA card, \"wgpu\" is Vulkan, DX12 or Metal, \"0\" is the processor";
        line(&mut s, format!("\"device\": one of {}; {what}{}.", list(&c.device), if first.device.is_some() { String::new() } else { format!("; the engine chose \"{}\"", f.device()) }));
    }
    if may("cards") && c.cards.len() > 1 {
        line(&mut s, "\"cards\": the cards to use with \"cuda\", such as \"0\" or \"0,1\". One card is faster when the model fits on it.".into());
    }
    if may("memory_mb") && l.memory_mb.is_none() && job.trials[job.best()].engine.memory_mb.is_some() {
        line(&mut s, "\"memory_mb\": a ceiling on each card's memory; \"auto\" uses all of it.".into());
    }
    if may("drafts") && !c.drafts.is_empty() {
        line(&mut s, format!("\"drafts\": one of {}. A small helper guesses the next words and the model checks several at once: faster when the guesses are good, slower when not.", list(&c.drafts)));
    }
    if may("draft_depth") && !c.draft_depth.is_empty() {
        line(&mut s, format!("\"draft_depth\": with drafts \"mtp\", words guessed at a time, one of {:?}; \"auto\" goes by the helper's confidence.", c.draft_depth));
    }
    if may("slots") && !f.size.single_gpu_slot {
        line(&mut s, format!("\"slots\": answers at once, from {}. Each takes its own memory{}.", l.people, auto(first.slots.is_some(), f.slots)));
    }
    if may("threads") && host {
        line(&mut s, format!("\"threads\": processor threads, from 1 to {}. More is not always faster: they share the memory{}.", f.threads, auto(first.threads.is_some(), f.workers)));
    }
    if l.allow.iter().any(|a| a == "vision") && !c.vision.is_empty() {
        line(&mut s, "\"vision\": \"off\" frees the memory of the picture part.".into());
    }
    if l.allow.iter().any(|a| a == "attention") && c.attention.iter().any(|a| a == "all") {
        line(&mut s, "\"attention\": \"all\" keeps the speed even on long texts; the far past becomes approximate.".into());
    }

    s += "\n# Measured\n";
    let best = job.best();
    for (n, t) in job.trials.iter().enumerate() {
        let what = match (&t.measure, t.state) {
            (_, State::Failed) => format!("failed: {}", t.error.as_deref().unwrap_or("it did not start")),
            (Some(m), _) => {
                let mut w = format!("writes {:.1} tokens/s", m.write);
                if let Some(r) = m.read {
                    w += &format!(", reads {r:.0} tokens/s");
                }
                if let Some(x) = m.many {
                    w += &format!(", {x:.1} tokens/s for all answers together");
                }
                if job.changed_answers(t) {
                    w += ", but answers wrong";
                }
                w + if n == best { "  <- best so far" } else { "" }
            }
            _ => "not measured yet".into(),
        };
        line(&mut s, format!("{}: {what}", brief(&t.engine)));
    }

    s += &format!(
        "\n# Your answer\nA JSON array of 1 to 3 suggestions, the most promising first, and nothing else:\n\
         [{{\"set\": {{\"name\": value}}, \"why\": \"{REASON}\"}}]\n\
         \"set\" names only what to change against the best line above. Do not repeat a measured line. Write \"why\" in {}.\n",
        language(&job.wish.lang)
    );
    s
}

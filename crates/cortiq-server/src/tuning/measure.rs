//! One set of settings, measured: the server asks itself the way a client
//! does and takes its own timings.

use super::{Goal, Live, Measure};
use axum::body::Body;
use axum::http::{Request, header};
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tower::Service;

/// Seconds an answer of the writing tasks takes, about.
const WRITE_S: f64 = 8.0;
/// An answer is cut this long after its first word: a very slow variant is known by then.
const LONGEST: Duration = Duration::from_secs(75);
/// The first answer of a start waits for the weights to reach the card, and for the card's programs when they are
/// built for the first time. A model of 200 GB takes minutes.
const FIRST: Duration = Duration::from_secs(20 * 60);
/// The longest wait for what a start still reads after its first answer.
const SETTLE: Duration = Duration::from_secs(5 * 60);
/// Any other answer begins within this.
const NEXT: Duration = Duration::from_secs(180);
/// A text read in less than this is read twice.
const QUICK: Duration = Duration::from_secs(5);
/// A longer text is read when the short one says it takes no more than this.
const READ_S: f64 = 25.0;

/// At most this many tokens of an answer, and how each is picked.
#[derive(Debug, Clone, Copy)]
pub enum Take {
    /// The way people get theirs, with the server's own temperature. Always the likeliest token would flatter the
    /// drafts: it is easier to foresee, and a text that falls into repeating itself is foreseen whole.
    Usual(usize),
    /// The likeliest token each time, where the answer must be right and not varied.
    Exact(usize),
}

/// The writing tasks in the person's language, as their own questions are:
/// a talk, data, and one more word for each of several people.
fn tasks(lang: &str) -> [&'static str; 3] {
    match lang {
        "ru" => [
            "Друг хочет начать бегать, но давно не занимался спортом. Напиши ему дружеский ответ с планом на первые две недели.",
            "Составь массив JSON из 40 объектов о разных странах. У каждого объекта поля name, capital, continent, population_millions \
             и languages, названия на русском. Выведи только JSON.",
            "Друга зовут",
        ],
        "zh" => [
            "朋友想开始跑步，但很久没有锻炼了。请写一封友好的回信，附上前两周的计划。",
            "请写一个包含 40 个对象的 JSON 数组，介绍不同的国家。每个对象有 name、capital、continent、population_millions 和 languages 字段，名称用中文。只输出 JSON。",
            "朋友的名字是",
        ],
        _ => [
            "A friend wants to start running but is out of shape. Write a friendly reply with a plan for the first two weeks.",
            "Write a JSON array of 40 objects about different countries. Each object has the fields name, capital, continent, \
             population_millions and languages. Output the JSON only.",
            "The friend's name is",
        ],
    }
}

const CODE: &str = "7351";
const SEED: u64 = 7;

/// The tail of the text the page shows while an answer is written.
const SHOWN: usize = 700;

#[derive(Debug, Default, Clone)]
pub struct Answer {
    pub text: String,
    pub thought: String,
    pub tokens: usize,
    pub write: Option<f64>,
    pub read: Option<f64>,
    pub first_ms: f64,
    /// Cut by the deadline, not ended by the model.
    pub cut: bool,
}

/// The way to the server's own API.
pub struct Client {
    pub app: axum::Router,
    pub model: String,
    /// The request may switch the reasoning off.
    pub switch: bool,
    /// Requests sent so far.
    pub sent: AtomicU64,
}

impl Client {
    /// One request, cut `longest` after its first word, which comes within
    /// `first`. `live` shows its text on the page as it comes.
    pub async fn send(&self, system: Option<&str>, prompt: &str, take: Take, first: Duration, longest: Duration, live: Option<&Mutex<Live>>) -> Result<Answer, String> {
        let mut messages = vec![json!({"role": "user", "content": prompt})];
        if let Some(s) = system {
            messages.insert(0, json!({"role": "system", "content": s}));
        }
        let mut body = json!({"model": self.model, "messages": messages, "stream": true});
        match take {
            // One seed: variants that count alike write the same text.
            Take::Usual(n) => (body["max_tokens"], body["seed"]) = (json!(n), json!(SEED)),
            Take::Exact(n) => (body["max_tokens"], body["temperature"]) = (json!(n), json!(0.0)),
        }
        if self.switch {
            body["enable_thinking"] = json!(false);
        }
        let req = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-cortiq-client", "Cortiq auto-tune")
            .body(Body::from(body.to_string()))
            .map_err(|e| e.to_string())?;
        self.sent.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let mut end = tokio::time::Instant::now() + first;
        let late = || format!("no answer within {} s", first.as_secs());
        let mut a = Answer::default();
        let mut pieces = 0usize;
        let mut last = started;
        let mut app = self.app.clone();
        let Ok(resp) = tokio::time::timeout_at(end, app.call(req)).await else {
            return Err(late());
        };
        let resp = resp.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), 64 << 10).await.unwrap_or_default();
            let why = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
            return Err(why.unwrap_or_else(|| format!("HTTP {status}")));
        }
        let mut stream = resp.into_body().into_data_stream();
        let mut rest = Vec::new();
        loop {
            let bytes = match tokio::time::timeout_at(end, stream.next()).await {
                Err(_) if pieces == 0 => return Err(late()),
                Err(_) => {
                    a.cut = true;
                    break;
                }
                Ok(None) => break,
                Ok(Some(b)) => b.map_err(|e| e.to_string())?,
            };
            rest.extend_from_slice(&bytes);
            while let Some(n) = rest.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = rest.drain(..=n).collect();
                let Some(data) = line.strip_prefix(b"data:") else { continue };
                let Ok(j) = serde_json::from_slice::<Value>(data) else { continue };
                let c = &j["choices"][0];
                if c["finish_reason"] == "error" {
                    return Err("the model stopped with an error; the server's window has the details".into());
                }
                let (said, thought) = (c["delta"]["content"].as_str().unwrap_or(""), c["delta"]["reasoning_content"].as_str().unwrap_or(""));
                if !said.is_empty() || !thought.is_empty() || c["delta"]["tool_calls"].is_array() {
                    pieces += 1;
                    last = Instant::now();
                    if pieces == 1 {
                        a.first_ms = started.elapsed().as_secs_f64() * 1e3;
                        end = tokio::time::Instant::now() + longest;
                    }
                }
                a.text += said;
                a.thought += thought;
                if let Some(n) = j["usage"]["completion_tokens"].as_u64() {
                    a.tokens = n as usize;
                }
                let rate = |k: &str| j["timings"][k].as_f64().filter(|v| *v > 0.0);
                a.write = rate("predicted_per_second").or(a.write);
                a.read = rate("prompt_per_second").or(a.read);
                if let Some(live) = live {
                    let mut l = live.lock().unwrap_or_else(|e| e.into_inner());
                    l.text = tail(if a.text.is_empty() { &a.thought } else { &a.text });
                    let s = started.elapsed().as_secs_f64() - a.first_ms / 1e3;
                    l.speed = (pieces > 4 && s > 0.3).then(|| pieces as f64 / s);
                }
            }
        }
        if a.tokens == 0 {
            a.tokens = pieces;
        }
        // Cut before its own figures: the clock of the pieces.
        let s = last.duration_since(started).as_secs_f64() - a.first_ms / 1e3;
        if a.write.is_none() && a.tokens > 1 && s > 0.0 {
            a.write = Some((a.tokens - 1) as f64 / s);
        }
        Ok(a)
    }
}

fn tail(s: &str) -> String {
    let n = s.chars().count();
    s.chars().skip(n.saturating_sub(SHOWN)).collect()
}

/// A plain text of about `tokens` tokens with a fact to find in it. `mark`
/// differs in each reading: the server must not answer from its cache.
fn long_text(tokens: usize, mark: &str) -> String {
    const WHO: [&str; 8] = ["The old captain", "A quiet gardener", "The station master", "Her younger brother", "The baker",
        "An engineer from the valley", "The librarian", "A travelling doctor"];
    const DID: [&str; 8] = ["repaired", "painted", "described", "forgot", "measured", "carried", "sold", "found"];
    const WHAT: [&str; 8] = ["a wooden boat", "the garden wall", "a map of the hills", "two brass lamps", "the kitchen clock",
        "a letter from the north", "the railway bridge", "a basket of pears"];
    const WHEN: [&str; 6] = ["before the rain came.", "on the first warm day of spring.", "while the market was still open.",
        "after the evening train had left.", "and told nobody about it.", "because the winter had been long."];
    let mut seed = tokens as u64;
    let mut pick = |n: usize| {
        seed = (seed * 1_103_515_245 + 12_345) % (1 << 31);
        (seed >> 16) as usize % n
    };
    let size = tokens * 49 / 10;
    let mut out = format!("Note {mark}.");
    let mut hidden = false;
    while out.len() < size {
        if !hidden && out.len() * 5 >= size * 3 {
            out += &format!(" The code of the harbour locker is {CODE}.");
            hidden = true;
        }
        out += &format!(" {} {} {} {}", WHO[pick(8)], DID[pick(8)], WHAT[pick(8)], WHEN[pick(6)]);
    }
    out + "\n\nWhat is the code of the harbour locker? Reply with the code only."
}

/// Measure the running settings. `mark` names this run; `people` ask at once
/// where the goal is several of them.
pub async fn measure(c: &Client, goal: Goal, people: usize, room: usize, lang: &str, mark: &str, live: &Mutex<Live>) -> Result<Measure, String> {
    let step = |name: &'static str| {
        let mut l = live.lock().unwrap_or_else(|e| e.into_inner());
        (l.step, l.speed) = (name, None);
        l.text.clear();
    };
    let [talk, data, name] = tasks(lang);
    // The first request of a start also prepares the card: not counted.
    step("warm");
    let mut warm = c.send(None, "Count from 1 to 40, separated by commas.", Take::Exact(96), FIRST, LONGEST, Some(live)).await?;
    // A model larger than the cards goes on reading its rest from the disk beside the first answers, many times slower
    // than it will be: they say nothing of its speed.
    let started = Instant::now();
    while cortiq_engine::nemochonk::settling() && started.elapsed() < SETTLE {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if started.elapsed() > Duration::from_millis(100) {
        warm = c.send(None, "Count from 41 to 80, separated by commas.", Take::Exact(96), NEXT, LONGEST, Some(live)).await?;
    }
    let limit = warm.write.map_or(64.0, |v| (v * WRITE_S).clamp(48.0, 768.0)).min(room as f64 / 4.0) as usize;

    let (mut tokens, mut spent, mut first_ms) = (0usize, 0.0, None);
    for (name, prompt) in [("talk", talk), ("data", data)] {
        step(name);
        let a = c.send(None, prompt, Take::Usual(limit), NEXT, LONGEST, Some(live)).await?;
        first_ms = first_ms.or(Some(a.first_ms));
        // A few tokens take the time of one step: that is not a speed.
        if let Some(v) = a.write.filter(|_| a.tokens >= 16) {
            tokens += a.tokens;
            spent += a.tokens as f64 / v;
        }
    }
    if tokens == 0 {
        return Err("the answers are too short to measure a speed".into());
    }
    let write = tokens as f64 / spent;

    let mut read = None;
    let mut right = None;
    let mut size = 0;
    for want in [1200, if goal == Goal::Long { 8000 } else { 0 }] {
        let fits = want > 0 && want * 13 / 10 + 256 < room;
        if !fits || read.is_some_and(|v| want as f64 / v > READ_S) {
            continue;
        }
        step("read");
        // A model that reasons without being asked needs room to get to the answer.
        let take = Take::Exact(if c.switch { 24 } else { 160 });
        let started = Instant::now();
        let mut a = c.send(None, &long_text(want, &format!("{mark}-{want}")), take, NEXT, LONGEST, Some(live)).await?;
        // The first long text of a start also prepares the card, which is most of a short time.
        if started.elapsed() < QUICK {
            let first = a.read;
            a = c.send(None, &long_text(want, &format!("{mark}-{want}-again")), take, NEXT, LONGEST, Some(live)).await?;
            a.read = a.read.into_iter().chain(first).reduce(f64::max);
        }
        read = a.read.or(read);
        right = Some(a.text.contains(CODE) || a.thought.contains(CODE));
        size = want;
    }

    let mut many = None;
    if goal == Goal::Many && people > 1 {
        step("many");
        let started = Instant::now();
        let asks = (0..people).map(|i| {
            let prompt = format!("{talk} {name} {}.", ["Ann", "Bob", "Eve", "Tom", "Mia", "Leo", "Zoe", "Max"][i % 8]);
            async move { c.send(None, &prompt, Take::Usual(limit), NEXT, LONGEST, (i == 0).then_some(live)).await }
        });
        let all = futures::future::join_all(asks).await.into_iter().collect::<Result<Vec<_>, _>>()?;
        let n: usize = all.iter().map(|a| a.tokens).sum();
        many = Some(n as f64 / started.elapsed().as_secs_f64().max(1e-3));
    }
    Ok(Measure { write, read, read_tokens: size, first_ms: first_ms.unwrap_or(0.0), many, right, runs: 1, ..Measure::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_as_long_as_asked_and_holds_the_fact_once() {
        let t = long_text(1200, "a");
        assert!((5000..7000).contains(&t.len()), "{}", t.len());
        assert_eq!(t.matches(CODE).count(), 1);
        assert_eq!(t[8..], long_text(1200, "b")[8..], "only the mark differs");
    }

    #[test]
    fn the_shown_text_is_its_end() {
        let s = "ж".repeat(SHOWN) + "end";
        assert!(tail(&s).ends_with("end"));
        assert_eq!(tail(&s).chars().count(), SHOWN);
        assert_eq!(tail("ab"), "ab");
    }
}

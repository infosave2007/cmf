//! `sft-prepare --format messages`: what an agent's records need from it.

use cortiq_embryo::sft::{IGNORE, SftShard, prepare_messages};
use cortiq_embryo::tokenizer::{Bpe, SPLIT, count_words, train};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;

struct Out {
    /// (the whole record, its taught tokens) of every split.
    records: Vec<(String, String)>,
    manifest: Value,
}

struct Bench {
    dir: PathBuf,
    bpe: Bpe,
}

fn bench(tag: &str, corpus: &str) -> Bench {
    let dir = std::env::temp_dir().join(format!("cortiq-sft-messages-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut counts = HashMap::new();
    count_words(corpus, &fancy_regex::Regex::new(SPLIT).unwrap(), &mut counts);
    std::fs::write(dir.join("tokenizer.json"), train(&counts, 400, false).to_hf_json()).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    Bench { dir, bpe }
}

impl Bench {
    fn prepare(&self, records: &[Value], seq: usize, cut: bool) -> anyhow::Result<Out> {
        let path = |n: &str| self.dir.join(n);
        // every split must hold something: the same records once per group
        let group = |want: &str| (0..).map(|i| format!("g{i}")).find(|g| cortiq_embryo::sft::group_split(g) == want).unwrap();
        let groups = ["train", "dev", "final"].map(group);
        let mut text = String::new();
        for (k, g) in groups.iter().enumerate() {
            for r in records {
                let mut messages = r.as_array().unwrap().clone();
                // a record is kept once over the whole file
                let last = messages.iter().rposition(|m| m["role"] == "user").unwrap();
                messages[last]["content"] = json!(format!("{}{}", messages[last]["content"].as_str().unwrap(), "!".repeat(k)));
                text.push_str(&(json!({"group": g, "messages": messages}).to_string() + "\n"));
            }
        }
        std::fs::write(path("in.jsonl"), text).unwrap();
        let shards = ["train.sft", "dev.sft", "final.sft"].map(path);
        prepare_messages(&path("in.jsonl"), &path("tokenizer.json"), seq, &shards[0], &shards[1], &shards[2], &path("m.json"), Some("group"), false, cut)?;
        let shard = SftShard::load(&shards[0])?;
        let text = |ids: &[u16]| self.bpe.decode(&ids.iter().map(|&t| t as u32).collect::<Vec<_>>());
        let records = (0..shard.records)
            .map(|i| {
                let (tokens, targets) = shard.record(i);
                let taught: Vec<u16> = targets.iter().copied().filter(|&t| t != IGNORE).collect();
                (text(tokens), text(&taught))
            })
            .collect();
        Ok(Out { records, manifest: serde_json::from_slice(&std::fs::read(path("m.json")).unwrap()).unwrap() })
    }
}

fn turn(role: &str, content: &str) -> Value {
    json!({"role": role, "content": content})
}

const LIST: &str = "Use these functions.\n<tools>\n{\"name\": \"read_file\"}\n</tools>";

/// One question over two lists, and after two results, is two records each;
/// only the record that repeats in full is a duplicate.
#[test]
fn contrast_pairs_are_not_duplicates() {
    let b = bench("pairs", &LIST.repeat(4));
    let other = LIST.replace("read_file", "write_file");
    let (ask, none) = (turn("user", "What is in a.txt?"), turn("assistant", "No function can read it."));
    let after = |result: &str| json!([turn("system", LIST), ask, turn("assistant_context", "call"), turn("tool", result), turn("assistant", "Done.")]);
    let records = [
        json!([turn("system", LIST), ask, none]),
        json!([turn("system", &other), ask, none]),
        json!([turn("system", &other), ask, none]),
        after("one"),
        after("two"),
    ];
    let o = b.prepare(&records, 512, false).unwrap();
    assert_eq!((o.records.len(), &o.manifest["dropped_duplicate_pair"]), (4, &json!(3)));
    let _ = std::fs::remove_dir_all(&b.dir);
}

/// A wrong step stays in the context as the assistant's and is not a target.
#[test]
fn a_context_reply_is_shown_and_not_taught() {
    let b = bench("context", &LIST.repeat(4));
    let record = json!([
        turn("system", LIST), turn("user", "Read a.txt"), turn("assistant_context", "WRONG"), turn("tool", "no such function"), turn("assistant", "RIGHT")
    ]);
    let o = b.prepare(&[record], 512, false).unwrap();
    let [(whole, taught)] = &o.records[..] else { panic!("{} records", o.records.len()) };
    assert!(whole.contains("assistant\nWRONG"), "{whole}");
    assert!(taught.contains("RIGHT") && !taught.contains("WRONG"), "{taught}");
    let e = b.prepare(&[json!([turn("user", "a"), turn("asistant", "b")])], 512, false).map(|_| ()).unwrap_err();
    assert!(e.to_string().contains("unknown role"), "{e}");
    let _ = std::fs::remove_dir_all(&b.dir);
}

/// A window too short for the list drops the record and says what it needs.
#[test]
fn a_cut_list_is_dropped_not_taught() {
    let b = bench("cut", &LIST.repeat(4));
    let long = format!("{LIST}\n{}", "Work with care. ".repeat(40));
    let records = [json!([turn("system", &long), turn("user", "Read a.txt"), turn("assistant", "call")]), json!([turn("user", "Hello"), turn("assistant", "Hi.")])];
    let o = b.prepare(&records, 128, false).unwrap();
    assert_eq!((o.records.len(), &o.manifest["dropped_cut_system"]), (1, &json!(3)));
    assert!(o.records[0].0.contains("Hello"));
    let cut = b.prepare(&records, 128, true).unwrap();
    assert!(cut.records.len() == 2 && !cut.records.iter().any(|r| r.0.contains("<tools>")), "as before: without the list");
    let whole = b.prepare(&records, 2048, false).unwrap();
    assert!(whole.records.iter().any(|r| r.0.contains("<tools>") && r.0.contains("read_file")));
    assert!(whole.manifest.get("dropped_cut_system").is_none());
    let _ = std::fs::remove_dir_all(&b.dir);
}

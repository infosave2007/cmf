//! The memory of a CMF file in a chat: approved cards, tables the file was
//! taught to read, and new lessons. One implementation for every host: `cortiq
//! serve`, the C ABI and applications built on this crate. Nothing here writes
//! free text, runs a tool or touches the network.
use crate::{
    Pipeline,
    field::{Book, Encoded, Field, Schema},
    portable::{self, Card, Memory, Tool},
};
use anyhow::{Context, Result, anyhow};
use cortiq_core::CmfModel;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// An answer that is not generated.
pub struct Reply {
    /// `field_card`, `field_blocked` or `portable_card`, as `cortiq serve`
    /// names it in `x_cortiq_route`.
    pub kind: &'static str,
    /// A sentence for the person.
    pub text: String,
    /// What the table memory decided: `answer`, `reason`, `words`, `reading`.
    pub table: Option<Value>,
}

pub struct ChatMemory {
    /// The memory as the file holds it, to notice that the file has changed.
    stored: Value,
    trunk: Option<String>,
    cards: Memory,
    /// Why the file answers no tables, when it does not: the rest of a memory
    /// that this version cannot read in full still works.
    field: std::result::Result<Field, String>,
    book: Book,
    /// The active project and the word vectors of its topics.
    active: Option<Encoded>,
}

/// One call of [`ChatMemory::request`].
#[derive(Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Info {},
    Project {
        name: Option<String>,
    },
    Ask {
        question: String,
        table: String,
        topic: Option<String>,
    },
    Preview {
        schema: Schema,
        question: String,
        table: String,
    },
    Learn {
        schema: Schema,
        question: String,
        table: String,
        confirm: String,
    },
    Revoke {
        project: String,
        topic: String,
        op: String,
        column: String,
    },
    Remember {
        keys: Vec<String>,
        answer: String,
    },
    Forget {
        key: String,
    },
    Save {
        path: String,
    },
}

impl ChatMemory {
    /// `None` for a file without a memory. Reads the header only: a host that
    /// has not checked the file since it was downloaded calls
    /// [`CmfModel::verify`] first.
    pub fn open(model: &CmfModel) -> Result<Option<Self>> {
        let Some(cards) = Memory::read(&model.header)? else {
            return Ok(None);
        };
        let stored = portable::bundle(model).context("no memory")?.clone();
        let tables = match stored.get("field") {
            None => Err(anyhow!("this file has no table memory")),
            Some(_) => Field::load(&stored).and_then(|f| Ok((f, Book::read(&stored)?))),
        };
        let (field, book) = match tables {
            Ok((field, book)) => (Ok(field), book),
            Err(e) => (Err(e.to_string()), Book::default()),
        };
        Ok(Some(Self {
            trunk: trunk(model),
            cards,
            field,
            book,
            active: None,
            stored,
        }))
    }

    pub fn cards(&self) -> &Memory {
        &self.cards
    }

    pub fn book(&self) -> &Book {
        &self.book
    }

    /// The project whose tables are answered, see [`Self::set_project`].
    pub fn project(&self) -> Option<&str> {
        self.active.as_ref().map(Encoded::project)
    }

    /// Answer the tables of one project, or of none (the start). `p` is a
    /// backbone pipeline of the same file, here and below: its sequence state
    /// is reset, so it must not be the one that holds the conversation. A
    /// project without lessons is allowed, the first lesson opens it.
    pub fn set_project(&mut self, p: &mut Pipeline, project: Option<&str>) -> Result<()> {
        self.active = match project {
            None => None,
            Some(name) => {
                self.tables()?;
                Some(self.book.encode(p, name)?)
            }
        };
        Ok(())
    }

    /// Does the message hold a table with the columns of a taught topic? Then
    /// [`Self::reply`] answers it or says why not; it is never left to the
    /// model.
    pub fn knows(&self, csv: &str) -> bool {
        self.project()
            .is_some_and(|project| self.book.knows_columns(project, csv))
    }

    /// The answer to a person's plain message, when the memory has one: a
    /// pasted table of the active project first, then an approved card.
    pub fn reply(&self, p: &mut Pipeline, message: &str) -> Option<Reply> {
        if let Some((question, csv)) = pasted(message)
            && self.knows(&csv)
        {
            let result = self.ask(p, None, &question, &csv);
            let answered = result.as_ref().is_ok_and(|r| r["blocked"] == false);
            return Some(Reply {
                kind: if answered {
                    "field_card"
                } else {
                    "field_blocked"
                },
                text: sentence(&result, &question),
                table: result.ok(),
            });
        }
        self.card(message)
    }

    /// The approved card for exactly this question. Needs no pipeline.
    pub fn card(&self, message: &str) -> Option<Reply> {
        self.cards.answer(message).map(|text| Reply {
            kind: "portable_card",
            text: text.to_owned(),
            table: None,
        })
    }

    /// A question to one table of the active project; `topic` pins its topic.
    pub fn ask(
        &self,
        p: &mut Pipeline,
        topic: Option<&str>,
        question: &str,
        csv: &str,
    ) -> Result<Value> {
        let (field, active) = self.active()?;
        let index = self.book.open(field, active)?;
        match topic {
            Some(t) => index.recall_in(p, t, question, csv),
            None => index.recall(p, question, csv),
        }
    }

    /// The approved table call a question asks for. The caller holds the table.
    pub fn proposal(&self, p: &mut Pipeline, question: &str) -> Result<Option<Value>> {
        let (field, active) = self.active()?;
        self.book.open(field, active)?.proposal(p, question)
    }

    fn active(&self) -> Result<(&Field, &Encoded)> {
        let active = self.active.as_ref().context("no active project")?;
        Ok((self.tables()?, active))
    }

    /// How a question to a table would be read, before any lesson.
    pub fn preview(
        &self,
        p: &mut Pipeline,
        schema: &Schema,
        question: &str,
        csv: &str,
    ) -> Result<Value> {
        self.tables()?.topic(p, schema)?.preview(p, question, csv)
    }

    /// Store a lesson the person confirmed as `op:column:answer`. It counts at
    /// once; [`Self::save`] puts it into the file. Returns the words the topic
    /// accepts from now on.
    pub fn learn(
        &mut self,
        p: &mut Pipeline,
        schema: &Schema,
        question: &str,
        csv: &str,
        confirm: &str,
    ) -> Result<Vec<String>> {
        let lesson = self
            .tables()?
            .topic(p, schema)?
            .learn(p, question, csv, confirm)?;
        let words = self.book.teach(lesson)?;
        self.refresh(p)?;
        Ok(words)
    }

    /// Forget one method of a topic.
    pub fn revoke(
        &mut self,
        p: &mut Pipeline,
        project: &str,
        topic: &str,
        op: &str,
        column: &str,
    ) -> Result<()> {
        self.book.revoke(project, topic, op, column)?;
        self.refresh(p)
    }

    fn tables(&self) -> Result<&Field> {
        self.field.as_ref().map_err(|why| anyhow!("{why}"))
    }

    /// The topics of the active project may have changed.
    fn refresh(&mut self, p: &mut Pipeline) -> Result<()> {
        if let Some(active) = &self.active
            && !self.book.current(active)
        {
            self.active = Some(self.book.encode(p, active.project())?);
        }
        Ok(())
    }

    /// Answer these exact questions with an approved text from now on.
    pub fn remember(&mut self, keys: Vec<String>, text: String) -> Result<()> {
        let mut cards = self.cards.clone();
        cards.cards.push(Card { keys, text });
        cards.validate()?;
        self.cards = cards;
        Ok(())
    }

    /// Drop the card that answers `question`.
    pub fn forget(&mut self, question: &str) -> Result<()> {
        let i = self.cards.position(question).context("unknown card")?;
        self.cards.cards.remove(i);
        Ok(())
    }

    /// Put the memory into the file it was opened from, or into a copy of it,
    /// see [`portable::store`]. Refused when that file holds another memory:
    /// somebody else has changed it since. Then open the file again and repeat
    /// the edit.
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut next = self.stored.clone();
        next["memory"] = serde_json::to_value(&self.cards)?;
        if self.field.is_ok() {
            next["methods"] = serde_json::to_value(&self.book)?;
        }
        portable::replace(path.as_ref(), self.trunk.as_deref(), &self.stored, &next)?;
        self.stored = next;
        Ok(())
    }

    /// The same calls as JSON, for hosts behind a C ABI. `do` names the call:
    ///
    /// | `do` | other keys | reply |
    /// |---|---|---|
    /// | `info` | | `project`, `projects`, `tables`, `methods`, `cards`, `tools`, `system` |
    /// | `project` | `name` or `null` | `project`, `topics` |
    /// | `ask` | `question`, `table`, `topic` (optional) | the decision: `answer`, `blocked`, `reason`, `words`, `reading` |
    /// | `preview` | `schema`, `question`, `table` | the same, before any lesson; `confirm` is the string `learn` expects |
    /// | `learn` | `schema`, `question`, `table`, `confirm` | `words` the topic accepts from now on |
    /// | `revoke` | `project`, `topic`, `op`, `column` | `{}` |
    /// | `remember` | `keys`, `answer` | `{}` |
    /// | `forget` | `key` | `{}` |
    /// | `save` | `path` | `{}` |
    pub fn request(&mut self, p: &mut Pipeline, request: &Value) -> Result<Value> {
        let done = json!({});
        Ok(match Request::deserialize(request)? {
            Request::Info {} => json!({
                "project": self.project(),
                "projects": self.book.projects(),
                "tables": self.field.is_ok(),
                "methods": self.book,
                "cards": self.cards.cards,
                "tools": self.cards.tools.iter().map(Tool::schema).collect::<Vec<_>>(),
                "system": self.cards.system,
            }),
            Request::Project { name } => {
                self.set_project(p, name.as_deref())?;
                json!({"project": name, "topics": self.active.as_ref().map_or(0, Encoded::topics)})
            }
            Request::Ask {
                question,
                table,
                topic,
            } => self.ask(p, topic.as_deref(), &question, &table)?,
            Request::Preview {
                schema,
                question,
                table,
            } => {
                let mut r = self.preview(p, &schema, &question, &table)?;
                if let Some(answer) = r["answer"].as_str() {
                    let call = &r["calls"][0]["arguments"];
                    let part = |k: &str| call[k].as_str().unwrap_or_default();
                    r["confirm"] = json!(format!("{}:{}:{answer}", part("op"), part("column")));
                }
                r
            }
            Request::Learn {
                schema,
                question,
                table,
                confirm,
            } => json!({"words": self.learn(p, &schema, &question, &table, &confirm)?}),
            Request::Revoke {
                project,
                topic,
                op,
                column,
            } => {
                self.revoke(p, &project, &topic, &op, &column)?;
                done
            }
            Request::Remember { keys, answer } => {
                self.remember(keys, answer)?;
                done
            }
            Request::Forget { key } => {
                self.forget(&key)?;
                done
            }
            Request::Save { path } => {
                self.save(path)?;
                done
            }
        })
    }
}

fn trunk(model: &CmfModel) -> Option<String> {
    model.header.genome.as_ref().map(|g| g.trunk_hash.clone())
}

/// A code fence alone on its line. With anything else glued to it the line is
/// a row or a part of the question, and must not disappear with the fence.
fn fence(line: &str) -> bool {
    let line = line.trim();
    let name = line.trim_start_matches('`');
    let names = [
        "",
        "csv",
        "tsv",
        "text",
        "txt",
        "plaintext",
        "table",
        "data",
        "markdown",
        "md",
    ];
    line.len() - name.len() >= 3 && names.contains(&name.to_ascii_lowercase().as_str())
}

/// A message with one question and one pasted table (commas or tabs, the
/// table first or last, with or without a code fence): the question and the
/// table as the engine reads it. Rows are not checked here: the engine must
/// refuse a damaged table, not leave it to ordinary chat. So a row that does
/// not line up with the header is passed on in a form it refuses, and a cell
/// never moves into another column.
pub fn pasted(message: &str) -> Option<(String, String)> {
    fn cells(line: &str, mark: char) -> Vec<&str> {
        line.split(mark).map(str::trim).collect()
    }
    // The header: the three names stand together, and only empty cells (a
    // spreadsheet selection wider than the table) may stand around them.
    let header = |line: &str, mark: char| {
        let all = cells(line, mark);
        let at = all.iter().position(|n| !n.is_empty())?;
        let names = all.get(at..at + 3)?;
        let named = names.contains(&"id")
            && names.iter().all(|n| !n.is_empty() && !n.contains(' '))
            && all[at + 3..].iter().all(|n| n.is_empty());
        named.then_some((at, all.len()))
    };
    // `None`: a blank line or a code fence, the end of a paragraph.
    let lines: Vec<_> = message
        .lines()
        .map(|l| (!l.trim().is_empty() && !fence(l)).then_some(l))
        .collect();
    let (start, mark, at, width) = lines.iter().enumerate().find_map(|(i, l)| {
        [',', '\t']
            .into_iter()
            .find_map(|m| header((*l)?, m).map(|(at, width)| (i, m, at, width)))
    })?;
    let written = |part: &[Option<&str>]| {
        part.iter()
            .flatten()
            .map(|l| l.trim())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (mut question, mut rows) = (written(&lines[..start]), &lines[start + 1..]);
    if question.is_empty() {
        // Table first: the question is the next paragraph, or the last line.
        let last = rows.iter().rposition(Option::is_some)?;
        let cut = rows[..last]
            .iter()
            .position(Option::is_none)
            .unwrap_or(last);
        let number = |c: &&str| {
            c.starts_with(|c: char| c.is_ascii_digit()) && !c.contains(char::is_alphabetic)
        };
        if cut == last
            && cells(rows[last]?, mark)
                .iter()
                .filter(|&c| number(c))
                .count()
                > 1
        {
            return None; // one more row: a table without a question
        }
        question = written(&rows[cut..]);
        rows = &rows[..cut];
    }
    let row = |line: &str| {
        // In a table with tabs a comma belongs to the cell: "1,200".
        let all: Vec<_> = cells(line, mark)
            .iter()
            .map(|c| c.replace(',', ";"))
            .collect();
        let fits = (at + 3..=width).contains(&all.len())
            && all
                .iter()
                .enumerate()
                .all(|(i, c)| (at..at + 3).contains(&i) || c.is_empty());
        if fits {
            all[at..at + 3].join(",")
        } else {
            all.join(";")
        }
    };
    let table: Vec<_> = lines[start..=start]
        .iter()
        .chain(rows)
        .flatten()
        .map(|l| row(l))
        .collect();
    Some((question, table.join("\n")))
}

/// The engine's reply to a pasted table as a sentence for the person.
pub fn sentence(reply: &Result<Value>, question: &str) -> String {
    let russian = question
        .chars()
        .any(|c| matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё'));
    let pick = |en: &str, ru: &str| if russian { ru } else { en }.to_owned();
    let Ok(r) = reply else {
        return pick(
            "No answer: send one question and one table; every row needs its own name in Latin letters and whole numbers from 0 to 1000000.",
            "Ответа нет: пришлите один вопрос и одну таблицу; в каждой строке нужны своё имя латиницей и целые числа от 0 до 1000000.",
        );
    };
    if let Some(answer) = r["answer"].as_str() {
        return answer.to_owned();
    }
    let list = |key: &str| -> Vec<&str> {
        let items = r[key].as_array().into_iter().flatten();
        items.filter_map(Value::as_str).collect()
    };
    if r["reason"] == "unnamed_quantity" {
        let intro = pick(
            "No answer: the question does not say what to count. This table has: ",
            "Ответа нет: в вопросе не сказано, что считать. В этой таблице есть: ",
        );
        return intro + &list("columns").join(", ") + ".";
    }
    let words = list("words");
    if !words.is_empty() {
        let intro = pick(
            "No answer: these words are new to the topic and cannot be applied as a condition: ",
            "Ответа нет: этих слов тема не знает, а применить их как условие нельзя: ",
        );
        return intro + &words.join(", ");
    }
    match r["reason"].as_str() {
        Some("unsupported_question") => pick(
            "No answer: conditions, averages and comparisons are not supported, the whole table is always used.",
            "Ответа нет: условия, средние и сравнения не поддерживаются, всегда берётся вся таблица.",
        ),
        Some("absent_method") => pick(
            "No answer: this operation has not been taught for the topic.",
            "Ответа нет: этому действию тему ещё не учили.",
        ),
        Some("more_than_the_table") => pick(
            "No answer: the question is about something this table does not hold.",
            "Ответа нет: вопрос о том, чего в этой таблице нет.",
        ),
        Some("question_too_long") => pick(
            "No answer: the question is too long. Ask it in one short sentence.",
            "Ответа нет: вопрос слишком длинный. Задайте его одним коротким предложением.",
        ),
        _ => pick(
            "No answer: the question could not be read with confidence. Try other words.",
            "Ответа нет: вопрос не удалось уверенно прочитать. Спросите другими словами.",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file with one card, and a tensor to keep in place.
    fn file(dir: &Path) -> std::path::PathBuf {
        use cortiq_core::{CmfHeader, TensorDtype, TensorSpec};
        let header: CmfHeader = serde_json::from_value(json!({
            "format": "cmf", "version": cortiq_core::CMF_VERSION,
            "arch": {"arch_name": "tiny-memory", "hidden_size": 4,
                "intermediate_size": 4, "num_layers": 1, "num_attention_heads": 2,
                "num_kv_heads": 1, "head_dim": 2, "vocab_size": 4,
                "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6,
                "max_position_embeddings": 8},
            "quant_type": "F32",
            "provenance": {portable::KEY: {"memory": {"cards": [{"keys": ["Backup day"], "text": "Friday"}],
                "tools": [], "system": "Agent", "checks": []}}}
        }))
        .unwrap();
        let tensor = TensorSpec {
            name: "t".into(),
            dtype: TensorDtype::F32,
            shape: vec![2, 2],
            data: vec![7; 16],
        };
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &[tensor], None, None).unwrap();
        path
    }

    #[test]
    fn a_saved_memory_is_read_back_and_a_changed_file_is_kept() {
        let dir = std::env::temp_dir().join(format!("cmf-chat-memory-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = file(&dir);
        let open = || {
            ChatMemory::open(&CmfModel::open(&path).unwrap())
                .unwrap()
                .unwrap()
        };
        let (mut first, mut second) = (open(), open());
        assert!(first.active().is_err() && first.project().is_none());
        assert!(first.tables().err().unwrap().to_string().contains("table"));
        assert_eq!(first.card("backup DAY?").unwrap().text, "Friday");
        first
            .remember(vec!["Wi-Fi".into()], "On the shelf".into())
            .unwrap();
        assert!(first.remember(vec!["wi-fi?".into()], "x".into()).is_err());
        assert!(open().card("wi-fi").is_none(), "nothing is written yet");
        first.save(&path).unwrap();
        assert_eq!(open().card("wi-fi").unwrap().text, "On the shelf");
        // The second host opened the file before that: its save would lose the card.
        second.remember(vec!["Door".into()], "1".into()).unwrap();
        assert!(second.save(&path).is_err());
        // What is forgotten does not stay readable in the file.
        first.forget("Backup day").unwrap();
        assert!(first.forget("Backup day").is_err());
        first.save(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let has = |s: &str| bytes.windows(s.len()).any(|w| w == s.as_bytes());
        assert!(has("On the shelf") && !has("Friday"));
        assert!(CmfModel::open(&path).unwrap().verify().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hosts that save at the same moment: every card that was reported as
    /// saved is in the file, and a refused host can read the file and try again.
    #[test]
    fn hosts_that_save_together_lose_no_card() {
        const HOSTS: usize = 8;
        let dir = std::env::temp_dir().join(format!("cmf-chat-memory-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = file(&dir);
        let open = || {
            ChatMemory::open(&CmfModel::open(&path).unwrap())
                .unwrap()
                .unwrap()
        };
        for round in 0..6 {
            let start = std::sync::Barrier::new(HOSTS);
            let first = std::thread::scope(|s| {
                let hosts: Vec<_> = (0..HOSTS)
                    .map(|i| {
                        let (start, open, path) = (&start, &open, &path);
                        s.spawn(move || {
                            let key = format!("card {round}-{i}");
                            let mut tries = 0;
                            let mut memory = open();
                            start.wait();
                            loop {
                                memory.remember(vec![key.clone()], "x".into()).unwrap();
                                tries += 1;
                                match memory.save(path) {
                                    Ok(()) => return tries,
                                    Err(e) => {
                                        assert!(e.to_string().contains("has changed"), "{e:#}")
                                    }
                                }
                                memory = open();
                            }
                        })
                    })
                    .collect();
                hosts
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .filter(|&t| t == 1)
                    .count()
            });
            assert_eq!(
                first, 1,
                "one of the hosts that read the same file saves at once"
            );
            let memory = open();
            let lost: Vec<_> = (0..=round)
                .flat_map(|r| (0..HOSTS).map(move |i| format!("card {r}-{i}")))
                .filter(|k| memory.card(k).is_none())
                .collect();
            assert!(lost.is_empty(), "lost after they were saved: {lost:?}");
        }
        assert!(CmfModel::open(&path).unwrap().verify().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_request_names_every_key() {
        let read = |v: Value| Request::deserialize(v);
        assert!(read(json!({"do": "info"})).is_ok());
        assert!(read(json!({"do": "project", "name": null})).is_ok());
        assert!(read(json!({"do": "ask", "question": "?", "table": "id,a,b"})).is_ok());
        for bad in [
            json!({}),
            json!({"do": "run"}),
            json!({"do": "info", "x": 1}),
            json!({"do": "ask", "question": "?"}),
            json!({"do": "ask", "question": "?", "table": "", "tables": ""}),
        ] {
            assert!(read(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_pasted_table_is_recognised() {
        let want = Some((
            "Which?".to_owned(),
            "id,rows,seats\nA,1,2\nB,3,4".to_owned(),
        ));
        for s in [
            "Which?\nid,rows,seats\nA,1,2\nB,3,4",
            "Which?\n\n```csv\nid, rows, seats\nA, 1, 2\nB, 3, 4\n```\n",
            "id\trows\tseats\r\nA\t1\t2\r\nB\t3\t4\r\n\r\nWhich?",
        ] {
            assert_eq!(pasted(s), want, "{s}");
        }
        for s in [
            "",
            "Which?",
            "id,rows,seats\nA,1,2",
            "Pick one, two, three\nA,1,2",
            "Which?\nname,rows,seats\nA,1,2",
            "Which?\nid,rows,seats,x\nA,1,2,3",
        ] {
            assert_eq!(pasted(s), None, "{s}");
        }
        // Damaged rows stay in the table for the engine to refuse.
        let table = |s: &str| pasted(s).unwrap().1;
        assert_eq!(
            table("Which?\nid,rows,seats\nA,1 200,2"),
            "id,rows,seats\nA,1 200,2"
        );
        assert_eq!(
            table("Which?\nid,rows,seats\nA,1\nB,3,4"),
            "id,rows,seats\nA;1\nB,3,4"
        );
        // A comma inside a cell and a blank cell never make up a whole row.
        for (row, want) in [
            ("A\t1,200\t2", "A,1;200,2"),
            ("A\t1,200\t", "A,1;200,"),
            ("A\t21,5", "A;21;5"),
            ("A\t1\t2\t3", "A;1;2;3"),
            ("\t1\t2", ",1,2"),
        ] {
            let want = format!("id,rows,seats\n{want}");
            assert_eq!(table(&format!("Which?\nid\trows\tseats\n{row}")), want);
            assert_eq!(table(&format!("id\trows\tseats\n{row}\nWhich?")), want);
        }
        // A wider selection: the empty columns around the table are dropped.
        assert_eq!(
            table("Which?\n\tid\trows\tseats\t\n\tA\t1\t2\t\n\tB\t3\t4\nC\t5\t6\t7\t"),
            "id,rows,seats\nA,1,2\nB,3,4\nC;5;6;7;"
        );
        // Table first: a damaged row stays in it, commas in the question are fine.
        let both = |s: &str| pasted(s).unwrap();
        for gap in ["\n", "\n\n", "\n```\n"] {
            assert_eq!(
                both(&format!(
                    "id,rows,seats\nA,1,2\nVega{gap}Which, of all, is it?"
                )),
                (
                    "Which, of all, is it?".into(),
                    "id,rows,seats\nA,1,2\nVega".into()
                )
            );
        }
        assert_eq!(
            both("id,rows,seats\nA,1,2\n\nOne more.\nWhich?\n").0,
            "One more. Which?"
        );
    }

    /// Whatever stands where in a message, its rows reach the engine: in the
    /// table, or in the question, where a number is never passed over.
    #[test]
    fn no_line_of_a_message_disappears() {
        let chars = |s: &str| -> Vec<char> {
            let mut c: Vec<_> = s.chars().filter(|c| c.is_alphanumeric()).collect();
            c.sort_unstable();
            c
        };
        let (rows, ask) = (["id,rows,seats", "A,1,2", "B,3,4"], "Which?");
        let table = rows.join("\n");
        let mut messages = Vec::new();
        for odd in [
            "```C,5,6",
            "```C,5",
            "``` C,5,6",
            "````C,5,6",
            "```C 5 6",
            "```C\t5\t6",
            "```7",
            "```C,5,6```",
            "C,5,6```",
            "~~~C,5,6",
            "C,5",
            "C 5 6",
            "5,6",
            "| C | 5 | 6 |",
        ] {
            messages.extend([
                format!("{ask}\n{table}\n{odd}"),
                format!("{ask}\n```csv\n{table}\n{odd}\n```"),
                format!("{ask}\n{}\n{odd}\n{}\n{}", rows[0], rows[1], rows[2]),
                format!("{ask}\n{odd}\n{table}"),
                format!("{table}\n{odd}\n{ask}"),
                format!("{table}\n{odd}\n\n{ask}"),
                format!("{table}\n\n{odd}\n{ask}"),
                format!("```\n{table}\n{odd}\n```\n{ask}"),
                format!("```\n{table}\n```\n{odd}\n{ask}"),
            ]);
        }
        for m in messages {
            let (question, csv) = pasted(&m).unwrap();
            assert_eq!(
                chars(&(question + &csv)),
                chars(&m.replace("```csv\n", "")),
                "{m}"
            );
        }
        // A fence is not a word of the question.
        for m in [
            format!("{ask}\n```csv\n{table}\n```"),
            format!("```text\n{table}\n```\n{ask}"),
            format!("````\n{table}\n````\n\n{ask}"),
        ] {
            assert_eq!(pasted(&m), Some((ask.into(), table.clone())), "{m}");
        }
    }

    #[test]
    fn a_reply_is_a_sentence() {
        let say = |r: Value, q| sentence(&Ok(r), q);
        assert_eq!(say(json!({"answer":"Hill","blocked":false}), "?"), "Hill");
        let refused = json!({"answer":null,"blocked":true,"reason":"unexplained_words","words":["kids","red"]});
        assert!(say(refused.clone(), "Which?").ends_with("condition: kids, red"));
        assert!(say(refused, "Какая?").starts_with("Ответа нет"));
        let long = json!({"answer":null,"blocked":true,"reason":"question_too_long"});
        assert!(say(long.clone(), "Which?").contains("too long"));
        assert!(say(long, "Какая?").contains("слишком длинный"));
        assert!(sentence(&Err(anyhow::anyhow!("x")), "Which?").contains("whole numbers"));
    }
}

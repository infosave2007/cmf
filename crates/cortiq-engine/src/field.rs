//! Project-scoped field inference. Only the backbone and six FCDs see the
//! question. Table values and approval data are not classifier inputs.
use crate::{
    Pipeline, field_guard as guard,
    field_joint::Joint,
    field_plain::Plain,
    field_project::{affinity, contrast, decode, margins, project},
    field_role::{self, RoleSkill, RoleVote},
    field_words::{fits, packet},
    portable_roles::{Pair, asset, operations, roles, votes},
    tools,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{borrow::Cow, collections::HashSet, fmt::Write};

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Labels {
    pub entity: String,
    pub a: String,
    pub b: String,
    pub mul: String,
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Schema {
    pub project: String,
    pub topic: String,
    /// CSV headers of group count and units per group. The third header is id.
    pub a: String,
    pub b: String,
    pub ru: Labels,
    pub en: Labels,
}

fn ident(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

impl Labels {
    fn fields(&self) -> [&str; 4] {
        [&self.entity, &self.a, &self.b, &self.mul]
    }
    fn encode(&self, p: &mut Pipeline) -> Result<[Vec<Vec<f32>>; 4]> {
        let mut out = std::array::from_fn(|_| Vec::new());
        for (slot, label) in out.iter_mut().zip(self.fields()) {
            *slot = decode(&packet(p, label)?)?;
            ensure!(slot.len() <= 12, "label exceeds 12 words");
        }
        Ok(out)
    }
}

impl Schema {
    fn glossary(&self, p: &mut Pipeline) -> Result<Glossary> {
        Ok([self.ru.encode(p)?, self.en.encode(p)?])
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [&self.project, &self.topic, &self.a, &self.b]
                .into_iter()
                .all(|s| ident(s)),
            "invalid scope or column name"
        );
        ensure!(
            [
                self.a.to_lowercase(),
                self.b.to_lowercase(),
                "id".to_owned()
            ]
            .into_iter()
            .collect::<HashSet<_>>()
            .len()
                == 3,
            "ambiguous schema"
        );
        for labels in [&self.ru, &self.en] {
            let mut seen = HashSet::new();
            for s in labels.fields() {
                ensure!(
                    s.len() <= 256
                        && !s.trim().is_empty()
                        && s == s.trim()
                        && !s.contains(['<', '>'])
                        && !s.chars().any(char::is_control)
                        && seen.insert(s.to_lowercase()),
                    "ambiguous or invalid field labels"
                );
            }
        }
        Ok(())
    }
}

type Votes = [Option<&'static str>; 3];
#[derive(Serialize, Debug)]
pub struct Decision {
    pub op: Votes,
    pub role: Votes,
    /// The DTG-MA role skill, when the file carries it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skill: Option<RoleVote>,
}

/// The skill alone decides the quantity from this share on; below it the
/// heads must say the same.
const SURE: f32 = 0.99;
/// From this share of "none of them" on, a question is not answered. Most
/// conditions already stop at an unexplained word, so this only has to catch
/// the clear cases; at 0.5 it also refused plain questions.
const OTHER: f32 = 0.9;

impl Decision {
    fn agreed(&self) -> Option<(&'static str, &'static str)> {
        let agree =
            |v: Votes| v[0].filter(|x| *x != "other" && v[1] == Some(*x) && v[2] == Some(*x));
        let role = match self.skill {
            Some(s) if s.p >= SURE => Some(s.role),
            Some(s) => agree(self.role).filter(|r| *r == s.role),
            None => agree(self.role),
        };
        Some((agree(self.op)?, role?))
    }
    /// The skill reads more in the question than the table can answer.
    fn asks_more(&self) -> bool {
        self.skill.is_some_and(|s| s.other >= OTHER)
    }
}

pub struct Field {
    joint: Joint,
    /// Absent in files made before the word check; they keep the older rules.
    plain: Option<Plain>,
    /// Absent in files made before the role skill; the heads decide alone.
    skill: Option<RoleSkill>,
    center: Vec<f32>,
    op: Pair,
    role: Pair,
}

/// Word vectors of one schema: RU then EN, entity / a / b / mul.
type Glossary = [[Vec<Vec<f32>>; 4]; 2];

pub struct Topic<'a> {
    field: &'a Field,
    schema: &'a Schema,
    labels: Cow<'a, Glossary>,
}

impl Field {
    pub fn load(bundle: &Value) -> Result<Self> {
        let data = bundle
            .get("field")
            .context("no live FCD assets in this CMF")?;
        let joint = Joint::load(
            &asset(
                data,
                "contract17-0.fcd",
                76842,
                "e5e3cef4b5fde16839026b1b48c0d2779b2a37abf92d06243252c1a05c157005",
            )?,
            &asset(
                data,
                "contract18-0.fcd",
                76842,
                "c8b2203463877b9774afdfb7949e3f8bbd2a2302e7a7ac9fa760597d84926395",
            )?,
        )?;
        let center = asset(
            data,
            "center.bin",
            3072,
            "7fe35fb9884b7dee4fb93ac1cf66241e409e96f0f8ff1008142a5a792ac32bb9",
        )?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
        let plain = match data.get("plain.bin") {
            None => None,
            Some(_) => Some(Plain::read(&asset(
                data,
                "plain.bin",
                1174984,
                "cda11d6fe8385221b0195b80f5982ee0b15ac17eb765bfb769d07046f3c12f84",
            )?)?),
        };
        let skill = match data.get("role.dtg") {
            None => None,
            Some(_) => Some(RoleSkill::read(&asset(
                data,
                "role.dtg",
                field_role::BYTES,
                "2a4101ad2ead4bc66340d923e55b2e54a69c9a60c04b8dafb4c121158d8d7ad7",
            )?)?),
        };
        Ok(Self {
            joint,
            plain,
            skill,
            center,
            op: operations(data)?,
            role: roles(&bundle["roles"])?,
        })
    }

    /// Whether this file can tell an extra condition from a plain question.
    pub fn checks_words(&self) -> bool {
        self.plain.is_some()
    }

    /// "If we add up every row" is plain, "if it rains" is not: the word bank
    /// tells them apart, a file without it refuses both.
    fn supports(&self, question: &str) -> bool {
        guard::supported(question) && (self.checks_words() || !guard::conditional(question))
    }

    /// Why a question is not read at all.
    fn unread(&self, p: &Pipeline, question: &str) -> Option<&'static str> {
        if !self.supports(question) {
            Some("unsupported_question")
        } else if !fits(p, question) {
            Some("question_too_long")
        } else {
            None
        }
    }

    pub fn topic<'a>(&'a self, p: &mut Pipeline, schema: &'a Schema) -> Result<Topic<'a>> {
        schema.validate()?;
        Ok(Topic {
            field: self,
            schema,
            labels: Cow::Owned(schema.glossary(p)?),
        })
    }
}

impl Topic<'_> {
    pub fn predict(&self, p: &mut Pipeline, question: &str) -> Result<Decision> {
        let input = packet(p, question)?;
        self.decide(p, question, &input, &decode(&input)?)
    }
    /// The heads on the question's words, then the role skill.
    fn decide(
        &self,
        p: &mut Pipeline,
        question: &str,
        input: &[u8],
        words: &[Vec<f32>],
    ) -> Result<Decision> {
        let mut vote = self.classify(input, words)?;
        if let Some(skill) = &self.field.skill {
            vote.skill = skill.vote(p, self.schema, question)?;
        }
        Ok(vote)
    }
    fn classify(&self, input: &[u8], words: &[Vec<f32>]) -> Result<Decision> {
        let f = self.field;
        let m = margins(&f.joint.score(input)?)?;
        let bytes = |q: Vec<i16>| q.into_iter().flat_map(i16::to_le_bytes).collect::<Vec<_>>();
        let op = contrast(words, &m, &self.labels, &f.center)?;
        let role = project(words, &m, &self.labels, &f.center)?;
        Ok(Decision {
            op: votes(&f.op, &bytes(op), true)?,
            role: votes(&f.role, &bytes(role), false)?,
            skill: None,
        })
    }

    /// The operation and the column a question asks for, or why the table does
    /// not answer it. A preview, a lesson and a recall all read through here, so
    /// that no lesson is stored which its own question would be refused with.
    fn reading(
        &self,
        vote: &Decision,
        question: &str,
    ) -> std::result::Result<(&'static str, &'static str), &'static str> {
        if self.field.skill.is_some() && vote.skill.is_none() {
            return Err("question_too_long");
        }
        if vote.asks_more() {
            return Err("more_than_the_table");
        }
        let (op, role) = vote.agreed().ok_or("no_consensus")?;
        if !guard::compatible(question, self.schema, op, role) {
            return Err("conflicting_quantity");
        }
        Ok((op, role))
    }

    /// Words neither the schema, the confirmed lessons of this topic nor a
    /// plain question explains, and whether only the counted column is missing.
    /// Empty for files without the word bank.
    fn unexplained(&self, question: &str, rows: &[Vec<f32>], book: Option<&Book>) -> Result<New> {
        let Some(plain) = &self.field.plain else {
            return Ok(New::default());
        };
        let lessons = book
            .iter()
            .flat_map(|b| &b.0)
            .filter(|m| m.schema == *self.schema)
            .flat_map(|m| m.words.iter());
        // Stems drop words of one or two letters ("by"): keep those whole.
        let known: HashSet<String> = [&self.schema.ru, &self.schema.en]
            .into_iter()
            .flat_map(Labels::fields)
            .chain(lessons.clone().map(String::as_str))
            .flat_map(guard::tokens)
            .chain(lessons.clone().cloned())
            .collect();
        let whole = guard::whole(self.schema);
        let (mut words, column) = plain.unexplained(
            question,
            rows,
            &self.labels,
            &self.field.center,
            &known,
            &whole,
        )?;
        for w in guard::sizes(question, self.schema) {
            let taught = known.contains(&w) || guard::tokens(&w).iter().all(|s| known.contains(s));
            if !taught && !words.contains(&w) {
                words.push(w);
            }
        }
        let taught = lessons.map(String::as_str).collect();
        let unnamed =
            words.is_empty() && !column && !guard::names_column(question, self.schema, &taught);
        if unnamed {
            words.extend(guard::pivot(question));
        }
        Ok(New { words, unnamed })
    }

    /// Derive a candidate only from a successful local action. The confirmation
    /// string is an independent check, not an instruction to correct the model.
    pub fn learn(
        &self,
        p: &mut Pipeline,
        question: &str,
        csv: &str,
        confirmation: &str,
    ) -> Result<Method> {
        if let Some(why) = self.field.unread(p, question) {
            bail!("{why}; not learned");
        }
        let input = packet(p, question)?;
        let rows = decode(&input)?;
        let vote = self.decide(p, question, &input, &rows)?;
        let (op, role) = self
            .reading(&vote, question)
            .map_err(|why| anyhow!("{why}; not learned"))?;
        let call = execute(self.schema, op, role, csv)?;
        ensure!(
            format!(
                "{op}:{role}:{}",
                call["result"].as_str().context("bad table receipt")?
            ) == confirmation,
            "method or answer not confirmed; not learned"
        );
        Ok(Method {
            schema: self.schema.clone(),
            op: op.into(),
            role: role.into(),
            // The confirmed answer covers these words too ("caught").
            words: self.unexplained(question, &rows, None)?.words,
        })
    }

    pub fn preview(&self, p: &mut Pipeline, question: &str, csv: &str) -> Result<Value> {
        self.run(p, question, csv, None)
    }

    fn run(
        &self,
        p: &mut Pipeline,
        question: &str,
        csv: &str,
        book: Option<&Book>,
    ) -> Result<Value> {
        if let Some(why) = self.field.unread(p, question) {
            return Ok(block(why, None));
        }
        let input = packet(p, question)?;
        let rows = decode(&input)?;
        let vote = self.decide(p, question, &input, &rows)?;
        let new = self.unexplained(question, &rows, book)?;
        self.apply(vote, &new, question, csv, book)
    }

    fn apply(
        &self,
        vote: Decision,
        new: &New,
        question: &str,
        csv: &str,
        book: Option<&Book>,
    ) -> Result<Value> {
        let reading = self.reading(&vote, question);
        if book.is_some() && !new.words.is_empty() {
            // Nothing is computed. A client can show how the question was read
            // and let the user confirm a lesson with these words.
            let mut out = if new.unnamed {
                let mut out = block("unnamed_quantity", Some(vote));
                let russian = question
                    .chars()
                    .any(|c| matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё'));
                let l = if russian {
                    &self.schema.ru
                } else {
                    &self.schema.en
                };
                out["columns"] = json!([l.a, l.b, l.mul]);
                out
            } else {
                block("unexplained_words", Some(vote))
            };
            out["words"] = json!(new.words);
            if let Ok((op, column)) = reading {
                out["reading"] = json!({"op": op, "column": column});
            }
            return Ok(out);
        }
        let (op, role) = match reading {
            Ok(call) => call,
            Err(why) => return Ok(block(why, Some(vote))),
        };
        if let Some(b) = book
            && !b
                .0
                .iter()
                .any(|c| &c.schema == self.schema && c.op == op && c.role == role)
        {
            return Ok(block("absent_method", Some(vote)));
        }
        let call = execute(self.schema, op, role, csv)?;
        let mut out = json!({"route":if book.is_some(){"field_card"}else{"field_preview"},"decision":vote,"answer":call["result"],"calls":[call],"blocked":false,"finish":"stop"});
        // A preview shows what a confirmed lesson would accept as plain.
        if !new.words.is_empty() {
            out["new_words"] = json!(new.words);
        }
        Ok(out)
    }
}

/// What a question holds that the topic cannot account for.
#[derive(Default)]
struct New {
    words: Vec<String>,
    /// No word names a counted column: `words` is the one a lesson would teach.
    unnamed: bool,
}

fn block(reason: &str, vote: Option<Decision>) -> Value {
    json!({"route":"field","decision":vote,"blocked":true,"reason":reason,"answer":null,"calls":[]})
}

/// Normalize a deliberately narrow CSV subset to the built-in table tool.
/// No paths, formulas, quoting, totals, ignored rows or implicit coercion.
fn execute(schema: &Schema, op: &str, role: &str, csv: &str) -> Result<Value> {
    ensure!(csv.len() <= 128 * 1024, "table too large");
    let mut lines = csv.lines();
    let header: Vec<_> = lines.next().context("empty csv")?.split(',').collect();
    ensure!(header.len() == 3, "expected three columns");
    let col = |key: &str| {
        header
            .iter()
            .position(|&s| s == key)
            .context("CSV header does not match topic")
    };
    let (ia, ib, ii) = (col(&schema.a)?, col(&schema.b)?, col("id")?);
    let mut table = String::from("a b mul id\n");
    let mut ids = HashSet::new();
    let number = |s: &str| -> Result<u64> {
        ensure!(
            !s.is_empty() && s.len() <= 7 && s.bytes().all(|x| x.is_ascii_digit()),
            "invalid CSV number"
        );
        let n = s.parse::<u64>()?;
        ensure!(n <= 1_000_000, "CSV value exceeds bound");
        Ok(n)
    };
    for l in lines {
        let row: Vec<_> = l.split(',').collect();
        ensure!(row.len() == 3 && ids.len() < 1024, "invalid CSV shape");
        let id = row[ii];
        ensure!(
            ident(id) && !id.eq_ignore_ascii_case("total") && ids.insert(id),
            "bad or duplicate row id"
        );
        let (a, b) = (number(row[ia])?, number(row[ib])?);
        writeln!(&mut table, "{a} {b} {} {id}", a * b)?;
    }
    ensure!(!ids.is_empty(), "no CSV rows");
    let args = json!({"op":op,"column":role});
    let answer = tools::table(&args, &table).map_err(anyhow::Error::msg)?;
    Ok(json!({"name":"table","arguments":args,"result":answer}))
}

#[derive(Deserialize, Serialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Method {
    schema: Schema,
    op: String,
    role: String,
    /// Words of the confirmed lesson that only this topic accepts as plain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    words: Vec<String>,
}

impl Method {
    pub fn words(&self) -> &[String] {
        &self.words
    }

    fn validate(&self) -> Result<()> {
        self.schema.validate()?;
        ensure!(
            matches!(
                self.op.as_str(),
                "sum" | "min" | "max" | "argmin" | "argmax"
            ) && matches!(self.role.as_str(), "a" | "b" | "mul"),
            "invalid method"
        );
        ensure!(
            self.words.len() <= 64
                && self.words.iter().all(|w| w.len() <= 256
                    && !w.is_empty()
                    && !w.chars().any(|c| c.is_whitespace() || c.is_control())),
            "invalid lesson words"
        );
        Ok(())
    }
}

#[derive(Serialize, Default, PartialEq, Debug)]
pub struct Book(Vec<Method>);
impl Book {
    pub fn read(bundle: &Value) -> Result<Self> {
        let mut book = Self::default();
        if let Some(data) = bundle.get("methods") {
            for m in Vec::<Method>::deserialize(data)? {
                book.add(m)?;
            }
        }
        Ok(book)
    }
    pub fn add(&mut self, m: Method) -> Result<()> {
        m.validate()?;
        ensure!(self.0.len() < 128, "full book");
        for c in &self.0 {
            if c.schema.project == m.schema.project && c.schema.topic == m.schema.topic {
                ensure!(c.schema == m.schema, "conflicting topic schema");
                ensure!(c.op != m.op || c.role != m.role, "method already exists");
            }
        }
        self.0.push(m);
        Ok(())
    }

    /// Store a confirmed lesson. When the topic already has the method, the
    /// lesson adds its new words to it and the earlier ones stay; a lesson with
    /// nothing new is refused. Returns the words accepted now.
    pub fn teach(&mut self, mut m: Method) -> Result<Vec<String>> {
        let same = |c: &Method| c.schema == m.schema && c.op == m.op && c.role == m.role;
        let Some(i) = self.0.iter().position(same) else {
            let words = m.words.clone();
            self.add(m)?;
            return Ok(words);
        };
        // A word of any lesson already counts for the whole topic.
        let topic = || self.0.iter().filter(|c| c.schema == m.schema);
        let mut new = m.words.clone();
        new.retain(|w| !topic().any(|c| c.words.contains(w)));
        ensure!(!new.is_empty(), "method already exists");
        m.words = [&self.0[i].words[..], &new].concat();
        m.validate()?;
        self.0[i] = m;
        Ok(new)
    }

    pub fn revoke(&mut self, project: &str, topic: &str, op: &str, role: &str) -> Result<()> {
        let i = self
            .0
            .iter()
            .position(|c| {
                c.schema.project == project
                    && c.schema.topic == topic
                    && c.op == op
                    && c.role == role
            })
            .context("unknown method")?;
        self.0.remove(i);
        Ok(())
    }

    /// Local host execution. The caller supplies the active book and its own
    /// project, never accept a schema or executable from a proposed tool call.
    pub fn execute_approved(
        &self,
        project: &str,
        topic: &str,
        op: &str,
        column: &str,
        csv: &str,
    ) -> Result<Value> {
        let m = self
            .0
            .iter()
            .find(|m| {
                m.schema.project == project
                    && m.schema.topic == topic
                    && m.op == op
                    && m.role == column
            })
            .context("unapproved table method")?;
        execute(&m.schema, &m.op, &m.role, csv)
    }

    pub fn has_project(&self, project: &str) -> bool {
        self.0.iter().any(|m| m.schema.project == project)
    }

    /// Does a taught topic of the project use the two columns of this table?
    pub fn knows_columns(&self, project: &str, csv: &str) -> bool {
        let schemas = self.0.iter().map(|m| &m.schema);
        !with_columns(schemas.filter(|s| s.project == project), csv).is_empty()
    }

    /// Every project with a lesson, each once.
    pub fn projects(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        self.0
            .iter()
            .map(|m| m.schema.project.as_str())
            .filter(|p| seen.insert(*p))
            .collect()
    }

    /// The topics of one project, each once.
    fn topics(&self, project: &str) -> Vec<&Schema> {
        let mut names = HashSet::new();
        self.0
            .iter()
            .map(|m| &m.schema)
            .filter(|s| s.project == project && names.insert(&s.topic))
            .collect()
    }

    /// The word vectors of every topic in one project. They depend only on
    /// the model and the schemas: a long-running host computes them once and
    /// reopens the index per request with `open`.
    pub fn encode(&self, p: &mut Pipeline, project: &str) -> Result<Encoded> {
        let topics = self
            .topics(project)
            .into_iter()
            .map(|s| Ok((s.clone(), s.glossary(p)?)))
            .collect::<Result<_>>()?;
        Ok(Encoded {
            project: project.into(),
            topics,
        })
    }

    /// Do these word vectors still cover the topics of their project?
    pub(crate) fn current(&self, words: &Encoded) -> bool {
        let encoded = words.topics.iter().map(|(schema, _)| schema);
        self.topics(&words.project).into_iter().eq(encoded)
    }

    /// Reopen an index without running the model. Refuses word vectors that
    /// belong to another book: the project must have the same topics, so that
    /// a topic taught or revoked since then is never missed.
    pub fn open<'a>(&'a self, field: &'a Field, words: &'a Encoded) -> Result<Index<'a>> {
        ensure!(self.current(words), "stale topic index");
        let topics = words
            .topics
            .iter()
            .map(|(schema, labels)| Topic {
                field,
                schema,
                labels: Cow::Borrowed(labels),
            })
            .collect();
        Ok(Index { book: self, topics })
    }

    /// Build once per project and verified model. No table or test question
    /// is used when encoding the candidate glossaries. Dropping the book
    /// (e.g. after revocation) invalidates the index through its lifetime.
    pub fn index<'a>(
        &'a self,
        field: &'a Field,
        p: &mut Pipeline,
        project: &str,
    ) -> Result<Index<'a>> {
        let topics = self
            .topics(project)
            .into_iter()
            .map(|s| field.topic(p, s))
            .collect::<Result<_>>()?;
        Ok(Index { book: self, topics })
    }

    pub fn recall(
        &self,
        field: &Field,
        p: &mut Pipeline,
        project: &str,
        topic: &str,
        question: &str,
        csv: &str,
    ) -> Result<Value> {
        let Some(c) = self
            .0
            .iter()
            .find(|c| c.schema.project == project && c.schema.topic == topic)
        else {
            return Ok(block("absent_topic", None));
        };
        field.topic(p, &c.schema)?.run(p, question, csv, Some(self))
    }
}

/// Topic word vectors of one project, see [`Book::encode`].
pub struct Encoded {
    project: String,
    topics: Vec<(Schema, Glossary)>,
}

impl Encoded {
    pub fn project(&self) -> &str {
        &self.project
    }
    /// How many topics the project has.
    pub fn topics(&self) -> usize {
        self.topics.len()
    }
}

/// An opt-in, read-only topic search over active methods in ONE project.
/// Scores are uncalibrated similarities, not probabilities or permissions.
pub struct Index<'a> {
    book: &'a Book,
    topics: Vec<Topic<'a>>,
}

fn select(scores: &[(f64, f64)]) -> Option<usize> {
    let (i, &(best, anchor)) = scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))?;
    // Reject weak evidence, ties, or a competing topic with a stronger noun.
    if !(best >= 0.60 && anchor >= 0.55)
        || scores
            .iter()
            .enumerate()
            .any(|(j, &(score, noun))| i != j && (best - score < 0.06 || noun > anchor))
    {
        return None;
    }
    Some(i)
}

/// Topics whose two columns the table has. The tool needs these columns, so
/// any other topic could not answer from this table.
fn with_columns<'a>(schemas: impl Iterator<Item = &'a Schema>, csv: &str) -> Vec<usize> {
    let header: Vec<_> = csv.lines().next().unwrap_or("").split(',').collect();
    schemas
        .enumerate()
        .filter(|(_, s)| header.contains(&s.a.as_str()) && header.contains(&s.b.as_str()))
        .map(|(i, _)| i)
        .collect()
}

impl Index<'_> {
    fn schemas(&self) -> impl Iterator<Item = &Schema> {
        self.topics.iter().map(|t| t.schema)
    }

    fn unread(&self, p: &Pipeline, question: &str) -> Option<&'static str> {
        self.topics.first()?.field.unread(p, question)
    }

    /// Decide from the question and, if there is a table, its column names,
    /// before seeing table values.
    fn resolve(
        &self,
        p: &mut Pipeline,
        question: &str,
        csv: Option<&str>,
    ) -> Result<Option<(usize, Decision, New)>> {
        if self.topics.is_empty() {
            return Ok(None);
        }
        let mut fit = csv.map_or(Vec::new(), |csv| with_columns(self.schemas(), csv));
        let by_table = fit.len() == 1;
        if fit.is_empty() {
            fit = (0..self.topics.len()).collect();
        }
        let input = packet(p, question)?;
        let words = decode(&input)?;
        let scores = fit
            .iter()
            .map(|&i| &self.topics[i])
            .map(|t| affinity(&words, &t.labels, &t.field.center))
            .collect::<Result<Vec<_>>>()?;
        let best = if by_table {
            None
        } else {
            select(&scores).map(|k| fit[k])
        };
        let named = match guard::entity(question, self.schemas(), best) {
            guard::Entity::Unique(i) => Some(i),
            guard::Entity::Semantic if by_table => Some(fit[0]),
            guard::Entity::Semantic => best,
            guard::Entity::Ambiguous => None,
        };
        // A question that names another topic than the table's is not answered.
        let Some(k) = named.and_then(|i| fit.iter().position(|&j| i == j)) else {
            return Ok(None);
        };
        if scores[k].0 < 0.30 || scores[k].1 < 0.30 {
            return Ok(None);
        }
        let i = fit[k];
        let t = &self.topics[i];
        Ok(Some((
            i,
            t.decide(p, question, &input, &words)?,
            t.unexplained(question, &words, Some(self.book))?,
        )))
    }

    /// Only registered methods can be proposed. This does not execute them.
    pub fn proposal(&self, p: &mut Pipeline, question: &str) -> Result<Option<Value>> {
        if self.unread(p, question).is_some() {
            return Ok(None);
        }
        let Some((i, vote, new)) = self.resolve(p, question, None)? else {
            return Ok(None);
        };
        let t = &self.topics[i];
        let (Ok((op, column)), true) = (t.reading(&vote, question), new.words.is_empty()) else {
            return Ok(None);
        };
        let schema = t.schema;
        Ok(self
            .book
            .0
            .iter()
            .any(|m| &m.schema == schema && m.op == op && m.role == column)
            .then(
                || json!({"project":schema.project,"topic":schema.topic,"op":op,"column":column}),
            ))
    }

    /// The same as `recall` when the caller names the topic.
    pub fn recall_in(
        &self,
        p: &mut Pipeline,
        topic: &str,
        question: &str,
        csv: &str,
    ) -> Result<Value> {
        match self.topics.iter().find(|t| t.schema.topic == topic) {
            Some(t) => t.run(p, question, csv, Some(self.book)),
            None => Ok(block("absent_topic", None)),
        }
    }

    pub fn recall(&self, p: &mut Pipeline, question: &str, csv: &str) -> Result<Value> {
        if let Some(why) = self.unread(p, question) {
            return Ok(block(why, None));
        }
        let Some((i, vote, new)) = self.resolve(p, question, Some(csv))? else {
            return Ok(block(
                if self.topics.is_empty() {
                    "absent_topic"
                } else {
                    "uncertain_topic"
                },
                None,
            ));
        };
        // Never try a runner-up if the winning topic lacks a method, the
        // question is unsupported or the CSV doesn't match that topic.
        let t = &self.topics[i];
        let mut result = t.apply(vote, &new, question, csv, Some(self.book))?;
        result["inferred_topic"] = json!(t.schema.topic);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Schema {
        let labels = Labels {
            entity: "church".into(),
            a: "pews".into(),
            b: "seats per pew".into(),
            mul: "seats".into(),
        };
        Schema {
            project: "work".into(),
            topic: "building".into(),
            a: "pews".into(),
            b: "capacity".into(),
            en: labels.clone(),
            ru: labels,
        }
    }
    fn method() -> Method {
        Method {
            schema: schema(),
            op: "max".into(),
            role: "a".into(),
            words: vec![],
        }
    }
    #[test]
    fn the_table_header_names_the_topic() {
        let (one, mut two) = (schema(), schema());
        two.b = "organs".into();
        let fit = |csv| with_columns([&one, &two].into_iter(), csv);
        assert_eq!(fit("capacity,id,pews\n1,a,2"), [0]);
        assert_eq!(fit("id,pews,organs"), [1]);
        assert!(fit("id,pews,seats").is_empty() && fit("").is_empty());
        let mut b = Book::default();
        b.add(method()).unwrap();
        assert!(b.knows_columns("work", "id,capacity,pews\nA,1,2"));
        assert!(!b.knows_columns("home", "id,capacity,pews\nA,1,2"));
        assert!(!b.knows_columns("work", "id,capacity,organs\nA,1,2"));
    }
    #[test]
    fn reject_weak_ambiguous_and_conflicting_matches() {
        assert_eq!(select(&[]), None);
        assert_eq!(select(&[(0.3, 0.9)]), None);
        assert_eq!(select(&[(0.9, 0.3)]), None);
        assert_eq!(select(&[(0.9, 0.8), (0.9, 0.8)]), None);
        assert_eq!(select(&[(1., 0.8), (0.96, 0.75)]), None);
        assert_eq!(select(&[(1., 0.8), (0.65, 0.9)]), None);
        assert_eq!(select(&[(0.65, 0.62), (1., 0.8)]), Some(1));
    }
    #[test]
    fn host_checks_the_entire_address() {
        let mut b = Book::default();
        b.add(method()).unwrap();
        let run = |proj, topic, op, col| {
            b.execute_approved(proj, topic, op, col, "id,pews,capacity\nA,17,3")
        };
        assert_eq!(run("work", "building", "max", "a").unwrap()["result"], "17");
        assert!(run("else", "building", "max", "a").is_err());
        assert!(run("work", "other", "max", "a").is_err());
        assert!(run("work", "building", "sum", "a").is_err());
        assert!(run("work", "building", "max", "b").is_err());
    }
    #[test]
    fn changed_columns_and_derived_quantity() {
        let s = schema();
        for csv in [
            "id,pews,capacity\nA,12,3\nB,8,6",
            "capacity,id,pews\n3,A,12\n6,B,8",
        ] {
            for (op, r, out) in [
                ("max", "a", "12"),
                ("max", "b", "6"),
                ("max", "mul", "48"),
                ("argmin", "mul", "A"),
                ("argmax", "mul", "B"),
                ("sum", "mul", "84"),
            ] {
                assert_eq!(execute(&s, op, r, csv).unwrap()["result"], out);
            }
        }
    }
    #[test]
    fn no_silent_row_loss() {
        for csv in [
            "id,pews,capacity",
            "id,pews,pews\nR,1,1",
            "id,capacity,pews\nA,1,3\nA,2,1",
            "id,capacity,pews\ntotal,1,3",
            "id,pews,capacity\nR,1,3\n\nB,2,3",
            "id,pews,capacity\nC,1,=A2",
            "id,pews,capacity\nC,1000001,7",
            "id,pews,capacity\nC,2,7,4",
        ] {
            assert!(execute(&schema(), "max", "a", csv).is_err());
        }
    }
    #[test]
    fn scoped_revoke_and_validation() {
        let mut b = Book::default();
        b.add(method()).unwrap();
        assert!(b.add(method()).is_err());
        let mut n = method();
        n.schema.a = "benches".into();
        n.role = "b".into();
        assert!(b.add(n).is_err());
        let mut n = method();
        n.schema.project = "personal".into();
        b.add(n).unwrap();
        let bundle = json!({"methods":b});
        assert_eq!(Book::read(&bundle).unwrap(), b);
        assert!(b.revoke("unknown", "building", "max", "a").is_err());
        b.revoke("work", "building", "max", "a").unwrap();
        assert_eq!(b.0.len(), 1);
        assert_eq!(b.0[0].schema.project, "personal");
        let mut injected = bundle;
        injected["methods"][0]["cmd"] = json!("echo");
        assert!(Book::read(&injected).is_err());
    }
    #[test]
    fn a_lesson_adds_words_to_a_stored_method() {
        let lesson = |role: &str, words: &[&str]| Method {
            role: role.into(),
            words: words.iter().map(|w| w.to_string()).collect(),
            ..method()
        };
        let mut b = Book::default();
        assert_eq!(b.teach(lesson("a", &["own"])).unwrap(), ["own"]);
        assert_eq!(b.teach(lesson("a", &["own", "hold"])).unwrap(), ["hold"]);
        assert_eq!(
            (b.0.len(), b.0[0].words()),
            (1, lesson("a", &["own", "hold"]).words())
        );
        // Nothing new, also when another method of the topic brought the word.
        assert!(b.teach(lesson("a", &["hold"])).is_err());
        assert!(b.teach(lesson("a", &[])).is_err());
        b.teach(lesson("b", &["fill"])).unwrap();
        assert!(b.teach(lesson("a", &["fill"])).is_err());
        // Bad or too many words leave the stored method as it was.
        let many: Vec<_> = (0..63).map(|i| format!("w{i}")).collect();
        let many: Vec<_> = many.iter().map(String::as_str).collect();
        assert!(b.teach(lesson("a", &many)).is_err());
        assert!(b.teach(lesson("a", &["two words"])).is_err());
        assert_eq!(b.0[0].words(), ["own", "hold"]);
        // A stored file may still not name one method twice.
        assert!(b.add(lesson("a", &["new"])).is_err());
        assert_eq!(Book::read(&json!({"methods": b})).unwrap(), b);
    }
    #[test]
    fn an_index_of_other_topics_is_stale() {
        let words = |topics: &[&Schema]| Encoded {
            project: "work".into(),
            topics: topics
                .iter()
                .map(|&s| (s.clone(), Glossary::default()))
                .collect(),
        };
        let (one, mut two) = (schema(), method());
        two.schema.topic = "hall".into();
        let mut b = Book::default();
        b.add(method()).unwrap();
        let before = words(&[&one]);
        assert!(b.current(&before) && !b.current(&words(&[])));
        // Another method or word of a known topic needs no new index.
        b.teach(Method {
            role: "b".into(),
            words: vec!["own".into()],
            ..method()
        })
        .unwrap();
        assert!(b.current(&before));
        let hall = two.schema.clone();
        b.teach(two).unwrap();
        assert!(!b.current(&before) && b.current(&words(&[&one, &hall])));
        b.revoke("work", "hall", "max", "a").unwrap();
        assert!(b.current(&before) && !b.current(&words(&[&one, &hall])));
        // A topic of another project does not matter.
        let mut home = method();
        home.schema.project = "home".into();
        b.add(home).unwrap();
        assert!(b.current(&before));
    }
    #[test]
    fn disagreement_other_or_tie_never_executes() {
        let mut d = Decision {
            op: [Some("max"); 3],
            role: [Some("a"); 3],
            skill: None,
        };
        assert_eq!(d.agreed(), Some(("max", "a")));
        d.role[2] = Some("b");
        assert!(d.agreed().is_none());
        d.role = [Some("other"); 3];
        assert!(d.agreed().is_none());
        d.role = [Some("a"); 3];
        d.op[1] = None;
        assert!(d.agreed().is_none());
    }

    #[test]
    fn a_sure_skill_decides_and_an_unsure_one_needs_the_heads() {
        let skill = |role, p, other| Some(RoleVote { role, p, other });
        let mut d = Decision {
            op: [Some("max"); 3],
            role: [Some("a"); 3],
            skill: skill("mul", 0.99, 0.01),
        };
        assert_eq!(d.agreed(), Some(("max", "mul")));
        assert!(!d.asks_more());
        d.skill = skill("mul", 0.6, 0.01);
        assert!(d.agreed().is_none());
        d.skill = skill("a", 0.6, 0.01);
        assert_eq!(d.agreed(), Some(("max", "a")));
        // Heads that do not agree with each other cannot back an unsure skill.
        d.role[1] = Some("b");
        assert!(d.agreed().is_none());
        // The operation still comes from the heads alone.
        d.skill = skill("a", 0.99, 0.01);
        d.op[0] = Some("min");
        assert!(d.agreed().is_none());
        d.skill = skill("a", 0.99, 0.7);
        assert!(!d.asks_more());
        d.skill = skill("a", 0.99, 0.95);
        assert!(d.asks_more());
    }
}

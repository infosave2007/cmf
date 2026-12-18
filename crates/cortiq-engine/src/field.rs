//! Project-scoped field inference. Only the backbone and six FCDs see the
//! question. Table values and approval data are not classifier inputs.
use crate::{
    Pipeline,
    field_joint::Joint,
    field_project::{affinity, contrast, decode, margins, project},
    field_words::packet,
    portable_roles::{Pair, asset, operations, roles, votes},
    tools,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, fmt::Write};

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
}
impl Decision {
    fn agreed(&self) -> Option<(&'static str, &'static str)> {
        let agree =
            |v: Votes| v[0].filter(|x| *x != "other" && v[1] == Some(*x) && v[2] == Some(*x));
        Some((agree(self.op)?, agree(self.role)?))
    }
}

pub struct Field {
    joint: Joint,
    center: Vec<f32>,
    op: Pair,
    role: Pair,
}

pub struct Topic<'a> {
    field: &'a Field,
    schema: &'a Schema,
    labels: [[Vec<Vec<f32>>; 4]; 2],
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
        Ok(Self {
            joint,
            center,
            op: operations(data)?,
            role: roles(&bundle["roles"])?,
        })
    }

    pub fn topic<'a>(&'a self, p: &mut Pipeline, schema: &'a Schema) -> Result<Topic<'a>> {
        schema.validate()?;
        Ok(Topic {
            field: self,
            schema,
            labels: [schema.ru.encode(p)?, schema.en.encode(p)?],
        })
    }
}

impl Topic<'_> {
    pub fn predict(&self, p: &mut Pipeline, question: &str) -> Result<Decision> {
        let input = packet(p, question)?;
        self.classify(&input, &decode(&input)?)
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
        })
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
        let vote = self.predict(p, question)?;
        let (op, role) = vote.agreed().context("no FCD consensus; not learned")?;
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
        self.apply(self.predict(p, question)?, csv, book)
    }

    fn apply(&self, vote: Decision, csv: &str, book: Option<&Book>) -> Result<Value> {
        let Some((op, role)) = vote.agreed() else {
            return Ok(block("no_consensus", Some(vote)));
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
        Ok(
            json!({"route":if book.is_some(){"field_card"}else{"field_preview"},"decision":vote,"answer":call["result"],"calls":[call],"blocked":false,"finish":"stop"}),
        )
    }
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
        m.schema.validate()?;
        ensure!(
            self.0.len() < 128
                && matches!(m.op.as_str(), "sum" | "min" | "max" | "argmin" | "argmax")
                && matches!(m.role.as_str(), "a" | "b" | "mul"),
            "invalid method or full book"
        );
        for c in &self.0 {
            if c.schema.project == m.schema.project && c.schema.topic == m.schema.topic {
                ensure!(c.schema == m.schema, "conflicting topic schema");
                ensure!(c.op != m.op || c.role != m.role, "method already exists");
            }
        }
        self.0.push(m);
        Ok(())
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

    /// Build once per project and verified model. No table or test question
    /// is used when encoding the candidate glossaries. Dropping the book
    /// (e.g. after revocation) invalidates the index through its lifetime.
    pub fn index<'a>(
        &'a self,
        field: &'a Field,
        p: &mut Pipeline,
        project: &str,
    ) -> Result<Index<'a>> {
        let mut names = HashSet::new();
        let mut topics = Vec::new();
        for m in &self.0 {
            if m.schema.project == project && names.insert(&m.schema.topic) {
                topics.push(field.topic(p, &m.schema)?);
            }
        }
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

impl Index<'_> {
    pub fn recall(&self, p: &mut Pipeline, question: &str, csv: &str) -> Result<Value> {
        if self.topics.is_empty() {
            return Ok(block("absent_topic", None));
        }
        let input = packet(p, question)?;
        let words = decode(&input)?;
        let scores = self
            .topics
            .iter()
            .map(|t| affinity(&words, &t.labels, &t.field.center))
            .collect::<Result<Vec<_>>>()?;
        let Some(i) = select(&scores) else {
            return Ok(block("uncertain_topic", None));
        };
        // Never try a runner-up if the winning topic lacks a method, the
        // question is unsupported or the CSV doesn't match that topic.
        let t = &self.topics[i];
        let mut result = t.apply(t.classify(&input, &words)?, csv, Some(self.book))?;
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
        }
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
    fn disagreement_other_or_tie_never_executes() {
        let mut d = Decision {
            op: [Some("max"); 3],
            role: [Some("a"); 3],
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
}

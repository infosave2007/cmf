//! Data-only portable cards in a CMF header. No code, paths, regex or implicit
//! side effects. Exact matches only: no guessing from substrings or history.
use anyhow::{Context, Result, ensure};
use cortiq_core::{CmfError, CmfHeader, CmfModel};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Mutex,
};

pub const KEY: &str = "cortiq_portable_v1";

/// The memory of a file as it is stored, when it has one.
pub fn bundle(model: &CmfModel) -> Option<&Value> {
    held(&model.header)
}

/// Put a memory into the file at `path`, in place. The tensors do not move: the
/// new header is written whole behind them and the file is pointed to it last,
/// so a save that is cut short leaves the earlier memory. A pipeline that has
/// the file open goes on working, except on Windows, where a mapped file cannot
/// be shortened: store into a copy there.
pub fn store(path: &Path, next: &Value) -> Result<()> {
    write(path, next, |_| true)
}

/// [`store`] for a host that read the file earlier: only into the file that
/// still holds the memory `old` and the weights `trunk`. The file is compared
/// and written under one lock, so of two hosts that save at the same time the
/// second is refused and no edit is lost. Between processes the lock is
/// `flock`; on Windows only the hosts of one process wait for each other.
pub(crate) fn replace(path: &Path, trunk: Option<&str>, old: &Value, next: &Value) -> Result<()> {
    write(path, next, |h| {
        held(h) == Some(old) && h.genome.as_ref().map(|g| g.trunk_hash.as_str()) == trunk
    })
}

fn held(header: &CmfHeader) -> Option<&Value> {
    header.provenance.as_ref()?.get(KEY)
}

fn write(path: &Path, next: &Value, expected: impl FnOnce(&CmfHeader) -> bool) -> Result<()> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let before = OldHeader::read(path)?;
    let mut changed = false;
    let written = CmfModel::try_update_header_append(path, |h| {
        changed = !expected(h);
        if changed {
            return Err(CmfError::Parse(CHANGED.into()));
        }
        h.provenance.get_or_insert_with(|| json!({}))[KEY] = next.clone();
        Ok(())
    });
    ensure!(!changed, CHANGED);
    written?;
    // The memory is in the file from here on, read back by the append itself.
    one_header(path)
        .and_then(|()| before.blank(path))
        .context("the memory is saved, but an earlier copy of it stays in the file")
}

const CHANGED: &str = "the file has changed since it was opened";

/// The header an edit replaces, when it held a memory. In front of the tensors
/// [`one_header`] does not cut it off, and what the edit removed would stay
/// readable there.
struct OldHeader {
    at: u64,
    bytes: Vec<u8>,
}

impl OldHeader {
    fn read(path: &Path) -> Result<Self> {
        let model = CmfModel::open(path)?;
        let (at, len) = header_at(path)?;
        let mut bytes = Vec::new();
        if bundle(&model).is_some() {
            let mut file = File::open(path)?;
            file.seek(SeekFrom::Start(at))?;
            file.take(len).read_to_end(&mut bytes)?;
        }
        Ok(Self { at, bytes })
    }

    /// Only the very bytes that were read, and only where no header is now.
    fn blank(&self, path: &Path) -> Result<()> {
        if self.bytes.is_empty() || self.at >= header_at(path)?.0 {
            return Ok(());
        }
        let mut file = File::options().read(true).write(true).open(path)?;
        let mut now = vec![0; self.bytes.len()];
        file.seek(SeekFrom::Start(self.at))?;
        file.read_exact(&mut now)?;
        if now == self.bytes {
            now.fill(b' ');
            file.seek(SeekFrom::Start(self.at))?;
            file.write_all(&now)?;
            file.sync_all()?;
        }
        Ok(())
    }
}

/// Where the current header stands: offset and length.
fn header_at(path: &Path) -> Result<(u64, u64)> {
    let mut envelope = [0; 0x20];
    File::open(path)?.read_exact(&mut envelope)?;
    let word = |at: usize| u64::from_le_bytes(envelope[at..at + 8].try_into().unwrap());
    Ok((word(0x10), word(0x18)))
}

/// Leave the current header alone at the end of the file: the file does not
/// grow with every edit, and no earlier appended header stays readable in it.
fn one_header(path: &Path) -> Result<()> {
    let (before, after) = CmfModel::trim_header_tail(path)?;
    if before == after {
        // Too little room in front of the header to move it there in place;
        // after one more copy of the same header there is enough.
        CmfModel::update_header_append(path, |_| {})?;
        CmfModel::trim_header_tail(path)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub keys: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    pub name: String,
    pub argument: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub task: String,
    pub tool: String,
    pub expected: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub cards: Vec<Card>,
    pub tools: Vec<Tool>,
    /// One cmf-im-v1 system turn for the explicitly invoked agent only.
    pub system: String,
    pub checks: Vec<Check>,
}

fn key(s: &str) -> String {
    // Keep punctuation *inside* names: C++ != C, a-b != a b.
    s.trim()
        .trim_end_matches(['?', '!', '.', '？', '！', '。'])
        .trim_end()
        .to_lowercase()
}

fn plain(s: &str, max: usize) -> bool {
    !s.trim().is_empty()
        && s.len() <= max
        && !s.contains("<|")
        && !s.chars().any(|c| c.is_control() && c != '\n')
}

fn identifier(s: &str) -> bool {
    (1..=64).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

impl Memory {
    pub fn read(header: &CmfHeader) -> Result<Option<Self>> {
        let Some(data) = header.provenance.as_ref().and_then(|v| v.get(KEY)) else {
            return Ok(None);
        };
        let memory = data.get("memory").context("an incomplete memory")?;
        let memory = Self::deserialize(memory)?;
        memory.validate()?;
        Ok(Some(memory))
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.cards.len() <= 512 && self.tools.len() <= 64,
            "too many cards"
        );
        ensure!(plain(&self.system, 8192), "invalid agent frame");
        ensure!(self.checks.len() <= 8, "too many checks");
        for c in &self.checks {
            ensure!(
                matches!(c.tool.as_str(), "calc" | "table")
                    && plain(&c.task, 4096)
                    && plain(&c.expected, 128),
                "invalid check"
            );
        }
        let mut keys = HashSet::new();
        for card in &self.cards {
            ensure!(
                (1..=16).contains(&card.keys.len())
                    && plain(&card.text, 4096)
                    && !card.text.contains("<tool_call>"),
                "invalid card"
            );
            for k in &card.keys {
                let normalized = key(k);
                ensure!(
                    plain(k, 256)
                        && !k.contains('\n')
                        && !normalized.is_empty()
                        && !normalized.starts_with('/')
                        && keys.insert(normalized),
                    "invalid or duplicate card key"
                );
            }
        }
        let mut names = HashSet::new();
        for t in &self.tools {
            ensure!(
                identifier(&t.name)
                    && identifier(&t.argument)
                    && plain(&t.description, 512)
                    && names.insert(&t.name)
                    && !matches!(
                        t.name.as_str(),
                        "calc" | "table" | "terminal" | "help" | "lookup"
                    ),
                "invalid or duplicate tool card"
            );
        }
        Ok(())
    }

    pub fn answer(&self, text: &str) -> Option<&str> {
        Some(&self.cards[self.position(text)?].text)
    }

    /// The card that answers `text`.
    pub(crate) fn position(&self, text: &str) -> Option<usize> {
        if text.len() > 300 {
            return None;
        }
        let q = key(text);
        self.cards
            .iter()
            .position(|c| c.keys.iter().any(|k| key(k) == q))
    }

    /// Propose, never execute. The caller must also check the client's schema.
    pub fn proposal(&self, text: &str) -> Option<(&Tool, Value)> {
        let (name, arg) = text.trim().strip_prefix('/')?.split_once(' ')?;
        if !plain(arg, 256) || arg.contains('\n') {
            return None;
        }
        let t = self.tools.iter().find(|t| t.name == name)?;
        Some((t, json!({(t.argument.clone()):arg.trim()})))
    }
}

impl Tool {
    pub fn schema(&self) -> Value {
        json!({"type":"function","function":{"name":self.name,"description":self.description,
           "parameters":{"type":"object","properties":{(self.argument.clone()):{"type":"string"}},
           "required":[self.argument],"additionalProperties":false}}})
    }

    pub fn accepts(&self, tools: &[Value]) -> bool {
        // Single, unambiguous opt-in. Don't bypass constraints (enum, pattern,
        // extra required arguments, etc.) supplied by a client.
        let mut matches = tools.iter().filter(|v| v["function"]["name"] == self.name);
        let Some(v) = matches.next() else {
            return false;
        };
        matches.next().is_none()
            && v["type"] == "function"
            && v["function"]["parameters"] == self.schema()["function"]["parameters"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Memory {
        Memory {
            cards: vec![Card {
                keys: vec!["Бэкап Atlas".into()],
                text: "Friday".into(),
            }],
            tools: vec![Tool {
                name: "weather".into(),
                argument: "city".into(),
                description: "Weather".into(),
            }],
            system: "Agent".into(),
            checks: vec![],
        }
    }
    #[test]
    fn portable_exact() {
        let mut m = sample();
        m.validate().unwrap();
        assert_eq!(m.answer(" бэкап ATLAS? "), Some("Friday"));
        assert_eq!(m.answer("не бэкап Atlas"), None);
        assert_eq!(m.answer("Бэкап Atlas-2"), None);
        m.cards[0].keys.push("Бэкап atlas!".into());
        assert!(m.validate().is_err());
        assert_ne!(key("C++"), key("C"));
    }
    #[test]
    fn portable_tool() {
        let m = sample();
        assert!(m.proposal("try /weather Paris").is_none());
        assert!(m.proposal("/weather Paris\nRome").is_none());
        let (t, args) = m.proposal("/weather New York").unwrap();
        assert_eq!(args, json!({"city":"New York"}));
        assert!(t.accepts(&[t.schema()]));
        assert!(!t.accepts(&[t.schema(), t.schema()]));
        let mut other = t.schema();
        other["function"]["parameters"]["properties"]["city"]["enum"] = json!(["Paris"]);
        assert!(!t.accepts(&[other]));
    }
}

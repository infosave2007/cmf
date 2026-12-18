//! Data-only portable cards in a CMF header. No code, paths, regex or implicit
//! side effects. Exact matches only: no guessing from substrings or history.
use anyhow::{Result, ensure};
use cortiq_core::CmfHeader;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

pub const KEY: &str = "cortiq_portable_v1";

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
        let memory: Self = Self::deserialize(&data["memory"])?;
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
        if text.len() > 300 {
            return None;
        }
        let q = key(text);
        self.cards
            .iter()
            .find(|c| c.keys.iter().any(|k| key(k) == q))
            .map(|c| c.text.as_str())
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

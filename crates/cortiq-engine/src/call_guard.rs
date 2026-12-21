//! Function calls that fit the functions a request offers.
//!
//! A small model gets the shape of a call right long before its names: over a
//! long list it called `capital_of_france`, and wrote `{"query": …}` where the
//! schema requires `queries`. Such a call cannot run, whatever the rest of it
//! says. While the model writes a call in the frame it was trained on,
//!
//! ```text
//! <tool_call>
//! {"name": NAME, "arguments": {KEY: VALUE, …}}
//! </tool_call>
//! ```
//!
//! the guard holds NAME to the offered functions, KEY to the parameters of
//! that function, the first character of VALUE to the parameter's type, its
//! brackets to their pairs, and does not let the arguments close before the
//! required ones are there.
//! Whether to call, which function, and every value stay the model's choice.
//!
//! It only ever looks at the token the sampler chose. One that fits is kept
//! as it is, so a reply whose calls are already right does not change by a
//! bit; one that does not is drawn again from the tokens that do. A call
//! written in another frame is left alone.

use serde_json::Value;
use std::sync::Arc;

const OPEN: &[u8] = b"<tool_call>";
const HEAD: &[u8] = br#"{"name":""#;
const MIDDLE: &[u8] = br#","arguments":{"#;
const TAIL: &[u8] = b"}</tool_call>";

#[derive(Debug)]
struct Key {
    /// The name as JSON writes it between the quotes.
    name: Vec<u8>,
    required: bool,
    /// First characters of a value of its type; empty: any.
    first: &'static [&'static [u8]],
}

#[derive(Debug)]
struct Function {
    name: Vec<u8>,
    keys: Vec<Key>,
    /// The schema allows parameters it does not name.
    open: bool,
}

/// Where in a reply the next byte falls.
#[derive(Debug, Clone, PartialEq)]
enum At {
    /// Outside a call, so many bytes into `<tool_call>`.
    Text(usize),
    /// So many bytes into [`HEAD`].
    Head(usize),
    Name(Vec<u8>),
    /// So many bytes into [`MIDDLE`].
    Middle(usize, usize),
    Args(usize, Vec<bool>, In),
    /// So many bytes into [`TAIL`].
    Tail(usize),
}

/// Where in the arguments of a call.
#[derive(Debug, Clone, PartialEq)]
enum In {
    /// After `{`: a parameter or the end.
    Start,
    /// After a comma: a parameter.
    Next,
    Key(Vec<u8>),
    Colon(Option<usize>),
    Value(Option<usize>),
    /// In a value: the brackets that still have to close, inside a string,
    /// after a backslash.
    Inside(Vec<u8>, bool, bool),
    After,
}

/// Follows one reply ([`Pipeline::set_call_guard`](crate::Pipeline::set_call_guard)).
#[derive(Debug, Clone)]
pub struct CallGuard {
    functions: Arc<Vec<Function>>,
    at: At,
}

fn space(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

/// One byte of a fixed frame; white space passes where JSON allows it.
enum Frame {
    Into(usize),
    Done,
    Other,
}

fn frame(text: &[u8], i: usize, gaps: &[usize], b: u8) -> Frame {
    if text[i] == b {
        if i + 1 == text.len() { Frame::Done } else { Frame::Into(i + 1) }
    } else if space(b) && gaps.contains(&i) {
        Frame::Into(i)
    } else {
        Frame::Other
    }
}

fn escaped(name: &str) -> Vec<u8> {
    let s = Value::from(name).to_string();
    s.as_bytes()[1..s.len() - 1].to_vec()
}

/// The bracket that closes `b`.
fn closing(b: u8) -> u8 {
    if b == b'{' { b'}' } else { b']' }
}

const NUMBER: &[u8] = b"-0123456789";

/// The first characters of a value of `schema`'s type; empty when the type is
/// not one of JSON's, or not given.
fn first(schema: &Value) -> Option<&'static [u8]> {
    Some(match schema.as_str()?.to_ascii_lowercase().as_str() {
        "string" => b"\"",
        "integer" | "number" | "float" => NUMBER,
        "boolean" => b"tf",
        "array" => b"[",
        "object" => b"{",
        "null" => b"n",
        _ => return None,
    })
}

fn firsts(schema: &Value, required: bool) -> &'static [&'static [u8]] {
    let kinds: Option<Vec<&'static [u8]>> = match schema.get("type") {
        Some(Value::Array(a)) => a.iter().map(first).collect(),
        Some(t) => first(t).map(|f| vec![f]),
        None => None,
    };
    // a small closed set of combinations: an optional value may be null
    match kinds.as_deref() {
        Some([k]) => match (k[0], required) {
            (b'"', true) => &[b"\""],
            (b'"', false) => &[b"\"", b"n"],
            (b'-', true) => &[NUMBER],
            (b'-', false) => &[NUMBER, b"n"],
            (b't', true) => &[b"tf"],
            (b't', false) => &[b"tf", b"n"],
            (b'[', true) => &[b"["],
            (b'[', false) => &[b"[", b"n"],
            (b'{', true) => &[b"{"],
            (b'{', false) => &[b"{", b"n"],
            _ => &[],
        },
        _ => &[],
    }
}

impl Function {
    fn new(tool: &Value) -> Option<Self> {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name")?.as_str().filter(|n| !n.is_empty())?;
        let schema = f.get("parameters");
        let required: Vec<&str> = schema
            .and_then(|s| s.get("required"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let properties = schema.and_then(|s| s.get("properties")).and_then(Value::as_object);
        let keys: Vec<Key> = properties
            .into_iter()
            .flatten()
            .map(|(k, v)| {
                let required = required.contains(&k.as_str());
                Key { name: escaped(k), required, first: firsts(v, required) }
            })
            .collect();
        let open = properties.is_none()
            || schema
                .and_then(|s| s.get("additionalProperties"))
                .is_some_and(|v| v.as_bool() != Some(false));
        Some(Self { name: escaped(name), keys, open })
    }

    fn may_close(&self, used: &[bool]) -> bool {
        self.keys.iter().zip(used).all(|(k, used)| *used || !k.required)
    }

    fn has_more(&self, used: &[bool]) -> bool {
        self.open || used.iter().any(|u| !u)
    }

    fn unused<'a>(&'a self, used: &'a [bool]) -> impl Iterator<Item = (usize, &'a Key)> {
        self.keys.iter().enumerate().filter(|(i, _)| !used[*i])
    }

    /// `used` grows only when a parameter is named.
    fn step(&self, used: &mut Vec<bool>, at: In, b: u8) -> Option<Option<In>> {
        let on = |at: In| Some(Some(at));
        match at {
            In::Start | In::Next | In::Colon(_) | In::Value(_) | In::After if space(b) => on(at),
            In::Start if b == b'}' => self.may_close(used).then_some(None),
            In::Start | In::Next => (b == b'"' && self.has_more(used)).then_some(Some(In::Key(Vec::new()))),
            In::Key(name) if b == b'"' => match self.keys.iter().position(|k| k.name == name) {
                Some(i) if !used[i] => {
                    used[i] = true;
                    on(In::Colon(Some(i)))
                }
                None if self.open => on(In::Colon(None)),
                _ => None,
            },
            In::Key(mut name) => {
                name.push(b);
                (self.open || self.unused(used).any(|(_, k)| k.name.starts_with(&name))).then_some(Some(In::Key(name)))
            }
            In::Colon(key) => (b == b':').then_some(Some(In::Value(key))),
            In::Value(key) => {
                let first = key.map_or(&[][..], |i| self.keys[i].first);
                if !first.is_empty() && !first.iter().any(|f| f.contains(&b)) {
                    return None;
                }
                match b {
                    b'"' => on(In::Inside(Vec::new(), true, false)),
                    b'{' | b'[' => on(In::Inside(vec![closing(b)], false, false)),
                    b',' | b'}' | b']' | b':' => None,
                    _ => on(In::Inside(Vec::new(), false, false)),
                }
            }
            In::Inside(open, true, true) => on(In::Inside(open, true, false)),
            In::Inside(open, true, false) => on(match b {
                b'\\' => In::Inside(open, true, true),
                b'"' if open.is_empty() => In::After,
                b'"' => In::Inside(open, false, false),
                _ => In::Inside(open, true, false),
            }),
            In::Inside(open, ..) if open.is_empty() && (space(b) || matches!(b, b',' | b'}')) => self.step(used, In::After, b),
            In::Inside(mut open, ..) => match b {
                b'"' => on(In::Inside(open, true, false)),
                b'{' | b'[' => {
                    open.push(closing(b));
                    on(In::Inside(open, false, false))
                }
                b'}' | b']' => {
                    (open.pop()? == b).then_some(())?;
                    on(if open.is_empty() { In::After } else { In::Inside(open, false, false) })
                }
                _ => on(In::Inside(open, false, false)),
            },
            In::After => match b {
                b',' if self.has_more(used) => on(In::Next),
                b'}' if self.may_close(used) => Some(None),
                _ => None,
            },
        }
    }
}

impl CallGuard {
    /// `None` when the request offers nothing by name.
    pub fn new(tools: &[Value]) -> Option<Self> {
        let functions: Vec<Function> = tools.iter().filter_map(Function::new).collect();
        (!functions.is_empty()).then(|| Self { functions: Arc::new(functions), at: At::Text(0) })
    }

    fn step(&self, at: At, b: u8) -> Option<At> {
        Some(match at {
            At::Text(i) if OPEN[i] == b => {
                if i + 1 == OPEN.len() { At::Head(0) } else { At::Text(i + 1) }
            }
            At::Text(_) => At::Text((OPEN[0] == b) as usize),
            At::Head(i) => match frame(HEAD, i, &[0, 1, 7, 8], b) {
                Frame::Into(i) => At::Head(i),
                Frame::Done => At::Name(Vec::new()),
                // another frame of calls
                Frame::Other => At::Text(0),
            },
            At::Name(name) if b == b'"' => At::Middle(self.functions.iter().position(|f| f.name == name)?, 0),
            At::Name(mut name) => {
                name.push(b);
                self.functions.iter().any(|f| f.name.starts_with(&name)).then_some(At::Name(name))?
            }
            At::Middle(f, i) => match frame(MIDDLE, i, &[0, 1, 12, 13], b) {
                Frame::Into(i) => At::Middle(f, i),
                Frame::Done => At::Args(f, vec![false; self.functions[f].keys.len()], In::Start),
                Frame::Other if i == 0 && b == b'}' && self.functions[f].may_close(&vec![false; self.functions[f].keys.len()]) => At::Tail(1),
                Frame::Other => return None,
            },
            At::Args(f, mut used, at) => match self.functions[f].step(&mut used, at, b)? {
                Some(at) => At::Args(f, used, at),
                None => At::Tail(0),
            },
            At::Tail(i) => match frame(TAIL, i, &[0, 1], b) {
                Frame::Into(i) => At::Tail(i),
                Frame::Done => At::Text(0),
                // another call in the same frame
                Frame::Other if i == 1 && b == b',' => At::Head(0),
                Frame::Other => return None,
            },
        })
    }

    fn after(&self, text: &[u8]) -> Option<At> {
        text.iter().try_fold(self.at.clone(), |at, &b| self.step(at, b))
    }

    /// May the reply go on with `text`?
    pub fn allows(&self, text: &[u8]) -> bool {
        !text.is_empty() && self.after(text).is_some()
    }

    /// Go on with `text`; `false`, and no step taken, when it does not fit.
    pub fn admit(&mut self, text: &[u8]) -> bool {
        match self.after(text) {
            Some(at) => {
                self.at = at;
                true
            }
            None => false,
        }
    }

    /// Leave the rest of this call alone.
    pub fn give_up(&mut self) {
        self.at = At::Text(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn guard() -> CallGuard {
        let f = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
        CallGuard::new(&[
            f("read_file", json!({"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]})),
            f("read_dir", json!({"type": "object", "properties": {"path": {"type": "string"}}})),
            f("tool_search", json!({"type": "object", "properties": {"queries": {"type": "array"}}, "required": ["queries"]})),
            f("now", json!({"type": "object", "properties": {}})),
            f("anything", json!({"type": "object"})),
        ])
        .unwrap()
    }

    /// The whole reply, or how much of it fits.
    fn fits(reply: &str) -> Result<(), &str> {
        let mut g = guard();
        for (i, b) in reply.bytes().enumerate() {
            if !g.admit(&[b]) {
                return Err(&reply[..i]);
            }
        }
        // a token may span any of these places
        for n in [2, 3, 5, 7, 11, reply.len()] {
            let mut g = guard();
            assert!(reply.as_bytes().chunks(n).all(|t| g.allows(t) && g.admit(t)), "{n}: {reply}");
        }
        Ok(())
    }

    fn call(name: &str, arguments: &str) -> String {
        format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n</tool_call>")
    }

    #[test]
    fn a_right_call_passes_as_it_is() {
        for (name, arguments) in [
            ("read_file", r#"{"path": "a \"b\" {c}, [d]"}"#),
            ("read_file", r#"{"limit": -3, "path": "notes.txt"}"#),
            ("read_file", r#"{"path":"x","limit":null}"#),
            ("read_dir", "{}"),
            ("tool_search", r#"{"queries": ["a", {"b": ["}"]}]}"#),
            ("now", "{}"),
            ("anything", r#"{"x": 1, "y": {"z": true}}"#),
        ] {
            assert_eq!(fits(&format!("Sure.\n{0}\n{0}", call(name, arguments))), Ok(()));
        }
        assert_eq!(fits(r#"<tool_call>{"name":"now"}</tool_call>"#), Ok(()));
        let two = r#"<tool_call>{"name": "now", "arguments": {}}, {"name": "read_dir", "arguments": {}}</tool_call>"#;
        assert_eq!(fits(two), Ok(()));
        assert!(fits(&two.replace("read_dir", "dir")).is_err());
    }

    #[test]
    fn a_wrong_one_stops_where_it_goes_wrong() {
        let stops = |name: &str, arguments: &str, at: &str| {
            let c = call(name, arguments);
            let whole = fits(&c).unwrap_err();
            assert!(whole.ends_with(at), "{whole:?} should end with {at:?}");
        };
        stops("capital_of_france", "{}", "{\"name\": \"");
        stops("read", "{}", "\"read");
        stops("read_files", "{}", "\"read_file");
        stops("read_file", "{}", "\"arguments\": {");
        stops("read_file", r#"{"limit": 3}"#, "\"limit\": 3");
        stops("read_file", r#"{"path": "x", "from": 1}"#, "\"x\", \"");
        stops("read_file", r#"{"path": "x", "path": "y"}"#, "\"x\", \"");
        stops("read_file", r#"{"path": 3}"#, "\"path\": ");
        stops("tool_search", r#"{"query": "x"}"#, "{\"quer");
        stops("tool_search", r#"{"queries": "x"}"#, "\"queries\": ");
        stops("tool_search", r#"{"queries": [], "#, "\"queries\": []");
        stops("now", r#"{"x": 1}"#, "\"arguments\": {");
        stops("tool_search", r#"{"queries": [{"query": "a"}}"#, "\"a\"}");
        stops("tool_search", r#"{"queries": [{"query": ["a"}]}"#, "[\"a\"");
        assert!(fits("<tool_call>\n{\"name\": \"now\", \"arguments\": {}\n</tool_call>").is_err());
        assert!(fits("<tool_call>\n{\"name\": \"read_file\"}\n</tool_call>").is_err());
    }

    #[test]
    fn text_and_other_frames_are_left_alone() {
        for t in [
            "The call <tool_call is not one. <tool_ca",
            "<tool_call>\n<function=anything_at_all>\n</tool_call>",
            "<tool_call>\n{\"arguments\": {}, \"name\": \"nothing\"}\n</tool_call>",
            "{\"name\": \"nothing\"}",
        ] {
            assert_eq!(fits(t), Ok(()));
        }
        assert!(CallGuard::new(&[]).is_none());
        let mut g = guard();
        assert!(g.admit(b"<tool_call>{\"name\": \"") && !g.admit(b"x"));
        g.give_up();
        assert!(g.admit(b"x\"}"));
    }
}

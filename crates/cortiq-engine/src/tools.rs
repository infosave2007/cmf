//! Built-in tools: exact functions the engine runs itself when a model calls
//! them in the Hermes function-calling contract of the Embryo cores
//! (`<tool_call>{"name": …, "arguments": …}</tool_call>` in an assistant
//! turn, the result back as `<tool_response>…</tool_response>` in a `tool`
//! turn). A small model fills the call's fields the way it fills a card's
//! placeholders; the counting and the arithmetic, which it does badly, are
//! done here, exactly.
//!
//! - `calc`: an expression over exact rationals (`i128` numerator and
//!   denominator, overflow is an error, never a rounded result): `+ - * / % ^`,
//!   parentheses, `sum min max mean abs round floor ceil`.
//! - `table`: the last command output read as a [`Table`]: `count sum min max
//!   mean get argmax argmin diff` over a column, with a row-name filter
//!   (`rows`) and a cell test (`where`).
//! - `help`: a command's help ([`help_text`]: its man page, else what
//!   `--help`, `-h` or `/?` prints) read as a [`HelpText`]: the usage lines
//!   and the options whose description mentions one of the words the model
//!   chose (`find`). The model picks the words, the engine scans the long
//!   text exactly, as `table` does with `contains`. Without a command it
//!   finds one ([`apropos`]) for a task whose command the model does not
//!   know: `find` is the task's description, and the commands whose help
//!   answers it best come back ([`HelpIndex`]: the name and its one-line
//!   description, the start of the DESCRIPTION and the whole page with its
//!   options, weighed in that order). The index is the one the call gives,
//!   else the file `CMF_HELP_INDEX` names, else this machine's man pages.
//!   `CMF_BUILTIN_HELP=0` leaves the call to the client (a server on
//!   another machine).
//!
//! [`round`] runs the calls of one assistant turn when every one of them is
//! built in and renders the tool turns that follow it; the server loops on it
//! (`/v1/completions` with `builtin_tools`). The descriptions the model is
//! shown are `tools.json` ([`descriptions`]); the trace generators read the
//! same file.

use serde_json::Value;
use std::cmp::Ordering;

/// The model-facing descriptions (`{"name", "description", "parameters"}`).
pub const TOOLS_JSON: &str = include_str!("tools.json");

pub fn descriptions() -> Vec<Value> {
    serde_json::from_str(TOOLS_JSON).expect("tools.json is valid JSON")
}

pub fn is_builtin(name: &str) -> bool {
    matches!(name, "calc" | "table") || (name == "help" && help_is_builtin())
}

/// Runs a built-in tool. `input` is the text `table` reads (see
/// [`last_output`]); `calc` ignores it; `help` reads it as the command's
/// help text, and an empty one is fetched on this machine ([`help_text`]).
pub fn call(name: &str, args: &Value, input: &str) -> Result<String, String> {
    match name {
        "calc" => {
            let e = args
                .get("expression")
                .or_else(|| args.get("expr"))
                .and_then(Value::as_str)
                .ok_or("calc needs an expression")?;
            Ok(calc(e)?.show())
        }
        "table" => table(args, input),
        "help" => {
            let cmd = args.get("command").and_then(Value::as_str).map(str::trim).unwrap_or("");
            if cmd.is_empty() {
                // no command: find one by what the task needs (the index given, else CMF_HELP_INDEX or this machine's)
                if input.trim().is_empty() { apropos(args, HelpIndex::local()?) } else { apropos(args, &given_index(input)) }
            } else if input.trim().is_empty() {
                help(args, &help_text(cmd)?)
            } else {
                help(args, input)
            }
        }
        other => Err(format!("{other} is not a built-in tool")),
    }
}

// ---------------------------------------------------------------- rationals

/// An exact rational: `n / d`, `d > 0`, reduced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q {
    n: i128,
    d: i128,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

const OVERFLOW: &str = "the number is too large for exact arithmetic";

impl Q {
    pub fn int(n: i128) -> Q {
        Q { n, d: 1 }
    }

    pub fn new(n: i128, d: i128) -> Result<Q, String> {
        if d == 0 {
            return Err("division by zero".into());
        }
        let g = gcd(n, d).max(1);
        let (mut n, mut d) = (n / g, d / g);
        if d < 0 {
            n = n.checked_neg().ok_or(OVERFLOW)?;
            d = d.checked_neg().ok_or(OVERFLOW)?;
        }
        Ok(Q { n, d })
    }

    fn add(self, o: Q) -> Result<Q, String> {
        let n = self
            .n
            .checked_mul(o.d)
            .and_then(|a| o.n.checked_mul(self.d).and_then(|b| a.checked_add(b)))
            .ok_or(OVERFLOW)?;
        Q::new(n, self.d.checked_mul(o.d).ok_or(OVERFLOW)?)
    }

    fn neg(self) -> Result<Q, String> {
        Ok(Q { n: self.n.checked_neg().ok_or(OVERFLOW)?, d: self.d })
    }

    fn sub(self, o: Q) -> Result<Q, String> {
        self.add(o.neg()?)
    }

    fn mul(self, o: Q) -> Result<Q, String> {
        let g1 = gcd(self.n, o.d).max(1);
        let g2 = gcd(o.n, self.d).max(1);
        let n = (self.n / g1).checked_mul(o.n / g2).ok_or(OVERFLOW)?;
        let d = (self.d / g2).checked_mul(o.d / g1).ok_or(OVERFLOW)?;
        Q::new(n, d)
    }

    fn div(self, o: Q) -> Result<Q, String> {
        if o.n == 0 {
            return Err("division by zero".into());
        }
        self.mul(Q::new(o.d, o.n)?)
    }

    fn floor(self) -> Q {
        Q::int(self.n.div_euclid(self.d))
    }

    fn ceil(self) -> Q {
        let f = self.n.div_euclid(self.d);
        Q::int(if f * self.d == self.n { f } else { f + 1 })
    }

    fn rem(self, o: Q) -> Result<Q, String> {
        if o.n == 0 {
            return Err("modulo by zero".into());
        }
        self.sub(o.mul(self.div(o)?.floor())?)
    }

    fn pow(self, e: Q) -> Result<Q, String> {
        if e.d != 1 {
            return Err("the exponent must be a whole number".into());
        }
        if e.n.abs() > 256 {
            return Err(OVERFLOW.into());
        }
        let mut r = Q::int(1);
        for _ in 0..e.n.abs() {
            r = r.mul(self)?;
        }
        if e.n < 0 { Q::int(1).div(r) } else { Ok(r) }
    }

    fn abs(self) -> Q {
        Q { n: self.n.abs(), d: self.d }
    }

    /// Half away from zero to `digits` decimals.
    fn round(self, digits: i128) -> Result<Q, String> {
        if !(0..=18).contains(&digits) {
            return Err("round takes 0 to 18 decimals".into());
        }
        let s = 10i128.pow(digits as u32);
        let x = self.mul(Q::int(s))?;
        let half = Q::new(1, 2)?;
        let r = if x.n >= 0 { x.add(half)?.floor() } else { x.neg()?.add(half)?.floor().neg()? };
        r.div(Q::int(s))
    }

    fn to_f64(self) -> f64 {
        self.n as f64 / self.d as f64
    }

    /// An integer as itself, a finite decimal exactly, any other fraction as
    /// `n/d ≈ decimal`.
    pub fn show(self) -> String {
        if self.d == 1 {
            return self.n.to_string();
        }
        let (mut d, mut k2, mut k5) = (self.d, 0u32, 0u32);
        while d % 2 == 0 {
            d /= 2;
            k2 += 1;
        }
        while d % 5 == 0 {
            d /= 5;
            k5 += 1;
        }
        let k = k2.max(k5);
        if d == 1 && k <= 30 {
            if let Some(scaled) = 10i128.checked_pow(k).and_then(|p| self.n.checked_mul(p / self.d)) {
                let neg = scaled < 0;
                let digits = scaled.unsigned_abs().to_string();
                let digits = format!("{digits:0>width$}", width = k as usize + 1);
                let (int, frac) = digits.split_at(digits.len() - k as usize);
                let frac = frac.trim_end_matches('0');
                return format!("{}{int}{}{frac}", if neg { "-" } else { "" }, if frac.is_empty() { "" } else { "." });
            }
        }
        format!("{}/{} ≈ {}", self.n, self.d, trim_f64(self.to_f64()))
    }
}

fn trim_f64(x: f64) -> String {
    let s = format!("{x:.10}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

impl PartialOrd for Q {
    fn partial_cmp(&self, o: &Q) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Q {
    fn cmp(&self, o: &Q) -> Ordering {
        // n1/d1 vs n2/d2 with d > 0: n1*d2 vs n2*d1 (i128 overflow falls back to f64)
        match (self.n.checked_mul(o.d), o.n.checked_mul(self.d)) {
            (Some(a), Some(b)) => a.cmp(&b),
            _ => self.to_f64().partial_cmp(&o.to_f64()).unwrap_or(Ordering::Equal),
        }
    }
}

/// A decimal literal (`12`, `-3.25`, `.5`) as an exact rational.
pub fn parse_number(s: &str) -> Option<Q> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit() || c == '.') || body.matches('.').count() > 1 {
        return None;
    }
    let (int, frac) = body.split_once('.').unwrap_or((body, ""));
    if int.is_empty() && frac.is_empty() {
        return None;
    }
    let digits = format!("{int}{frac}");
    let n: i128 = digits.parse().ok()?;
    let d = 10i128.checked_pow(frac.len() as u32)?;
    let q = Q::new(n, d).ok()?;
    if neg { q.neg().ok() } else { Some(q) }
}

// --------------------------------------------------------------------- calc

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(Q),
    Id(String),
    Op(char),
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let j = (i..cs.len()).find(|&j| !(cs[j].is_ascii_digit() || cs[j] == '.')).unwrap_or(cs.len());
            let lit: String = cs[i..j].iter().collect();
            out.push(Tok::Num(parse_number(&lit).ok_or_else(|| format!("not a number: {lit}"))?));
            i = j;
        } else if c.is_alphabetic() || c == '_' {
            let j = (i..cs.len()).find(|&j| !(cs[j].is_alphanumeric() || cs[j] == '_')).unwrap_or(cs.len());
            out.push(Tok::Id(cs[i..j].iter().collect::<String>().to_lowercase()));
            i = j;
        } else {
            let op = match c {
                '×' => '*',
                '÷' => '/',
                '−' => '-',
                '*' if cs.get(i + 1) == Some(&'*') => {
                    i += 1;
                    '^'
                }
                '+' | '-' | '*' | '/' | '%' | '^' | '(' | ')' | ',' => c,
                _ => return Err(format!("unexpected character {c:?}")),
            };
            out.push(Tok::Op(op));
            i += 1;
        }
    }
    Ok(out)
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }

    fn eat(&mut self, op: char) -> bool {
        if self.peek() == Some(&Tok::Op(op)) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expr(&mut self) -> Result<Q, String> {
        let mut v = self.term()?;
        loop {
            if self.eat('+') {
                v = v.add(self.term()?)?;
            } else if self.eat('-') {
                v = v.sub(self.term()?)?;
            } else {
                return Ok(v);
            }
        }
    }

    fn term(&mut self) -> Result<Q, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat('*') {
                v = v.mul(self.unary()?)?;
            } else if self.eat('/') {
                v = v.div(self.unary()?)?;
            } else if self.eat('%') {
                v = v.rem(self.unary()?)?;
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Result<Q, String> {
        if self.eat('-') {
            return self.unary()?.neg();
        }
        if self.eat('+') {
            return self.unary();
        }
        let base = self.primary()?;
        if self.eat('^') {
            // right-associative, binds tighter than unary minus on its right
            let e = self.unary()?;
            return base.pow(e);
        }
        Ok(base)
    }

    fn primary(&mut self) -> Result<Q, String> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Num(q)) => {
                self.i += 1;
                Ok(q)
            }
            Some(Tok::Op('(')) => {
                self.i += 1;
                let v = self.expr()?;
                if !self.eat(')') {
                    return Err("a ( is not closed".into());
                }
                Ok(v)
            }
            Some(Tok::Id(f)) => {
                self.i += 1;
                if !self.eat('(') {
                    return Err(format!("{f} needs (…)"));
                }
                let mut args = Vec::new();
                if !self.eat(')') {
                    loop {
                        args.push(self.expr()?);
                        if self.eat(')') {
                            break;
                        }
                        if !self.eat(',') {
                            return Err(format!("{f}(…): a , or ) is missing"));
                        }
                    }
                }
                func(&f, &args)
            }
            Some(t) => Err(format!("unexpected {t:?}")),
            None => Err("the expression ends too early".into()),
        }
    }
}

fn func(f: &str, a: &[Q]) -> Result<Q, String> {
    let one = |a: &[Q]| -> Result<Q, String> {
        if a.len() == 1 { Ok(a[0]) } else { Err(format!("{f} takes one value")) }
    };
    let some = |a: &[Q]| -> Result<(), String> {
        if a.is_empty() { Err(format!("{f} needs at least one value")) } else { Ok(()) }
    };
    match f {
        "sum" => a.iter().try_fold(Q::int(0), |s, x| s.add(*x)),
        "min" => {
            some(a)?;
            Ok(*a.iter().min().unwrap())
        }
        "max" => {
            some(a)?;
            Ok(*a.iter().max().unwrap())
        }
        "mean" | "avg" | "average" => {
            some(a)?;
            a.iter().try_fold(Q::int(0), |s, x| s.add(*x))?.div(Q::int(a.len() as i128))
        }
        "abs" => Ok(one(a)?.abs()),
        "floor" => Ok(one(a)?.floor()),
        "ceil" => Ok(one(a)?.ceil()),
        "round" => match a {
            [x] => x.round(0),
            [x, d] if d.d == 1 => x.round(d.n),
            _ => Err("round takes a value and a whole number of decimals".into()),
        },
        other => Err(format!("unknown function {other}")),
    }
}

/// Evaluates an arithmetic expression exactly.
pub fn calc(expr: &str) -> Result<Q, String> {
    let t = lex(expr)?;
    if t.is_empty() {
        return Err("the expression is empty".into());
    }
    let mut p = Parser { t, i: 0 };
    let v = p.expr()?;
    if p.i != p.t.len() {
        return Err(format!("unexpected {:?} after the expression", p.t[p.i]));
    }
    Ok(v)
}

// -------------------------------------------------------------------- table

/// A command output as a table: one row a line, cells split by whitespace,
/// an optional header row; total lines (`1425 total`, `total 48`) are not rows.
#[derive(Debug)]
pub struct Table {
    pub header: Option<Vec<String>>,
    pub rows: Vec<Vec<String>>,
}

/// A cell's number: `8345`, `27G`, `1.5Gi`, `46%`, `3KB` (the unit or `%` dropped).
pub fn cell_number(s: &str) -> Option<Q> {
    let mut t = s.trim().trim_end_matches('%');
    for unit in ["iB", "B", "i"] {
        if let Some(x) = t.strip_suffix(unit) {
            if x.ends_with(|c: char| "KMGTPEkmgtpe".contains(c)) || unit == "B" {
                t = x;
                break;
            }
        }
    }
    let t = t.strip_suffix(|c: char| "KMGTPEkmgtpe".contains(c)).unwrap_or(t);
    parse_number(t)
}

fn is_aggregate(row: &[String]) -> bool {
    row.first().map(|c| c == "total").unwrap_or(false) || row.last().map(|c| c == "total").unwrap_or(false)
}

impl Table {
    /// The table in `text`: of the blank-line separated blocks (a leading
    /// `Output of …:` line and `Question:`/`Task:` lines left out), the
    /// longest one whose lines mostly have two or more cells.
    pub fn parse(text: &str) -> Result<Table, String> {
        let mut best: Vec<Vec<String>> = Vec::new();
        for block in text.split("\n\n") {
            let mut lines: Vec<&str> = block
                .lines()
                .map(str::trim_end)
                .filter(|l| !l.trim().is_empty())
                .filter(|l| {
                    let t = l.trim_start();
                    !(t.starts_with("Question:") || t.starts_with("Task:") || t.starts_with("Answer "))
                })
                .collect();
            if lines.first().map(|l| l.trim_end().ends_with(':')).unwrap_or(false) {
                lines.remove(0);
            }
            let rows: Vec<Vec<String>> =
                lines.iter().map(|l| l.split_whitespace().map(String::from).collect()).collect();
            let wide = rows.iter().filter(|r| r.len() >= 2).count();
            if !rows.is_empty() && 2 * wide >= rows.len() && rows.len() > best.len() {
                best = rows;
            }
        }
        if best.is_empty() {
            return Err("no table in the last output".into());
        }
        let mut rows: Vec<Vec<String>> = best.into_iter().filter(|r| !is_aggregate(r)).collect();
        let header_like = |r: &[String]| r.iter().all(|c| cell_number(c).is_none());
        let mut header = None;
        if rows.len() >= 2 && header_like(&rows[0]) && rows[1..].iter().any(|r| !header_like(r)) {
            let mut h = rows.remove(0);
            // the usual width of a row; trailing header words of a wider header name one column ("Mounted on")
            let mut widths: Vec<usize> = rows.iter().map(Vec::len).collect();
            widths.sort_unstable();
            let w = widths[widths.len() / 2];
            if h.len() > w && w >= 1 {
                let tail = h.split_off(w - 1).join(" ");
                h.push(tail);
            }
            header = Some(h);
        }
        if rows.is_empty() {
            return Err("the table has no rows".into());
        }
        Ok(Table { header, rows })
    }

    /// A column given as its header name or as a number from 1.
    fn col(&self, c: &Value) -> Result<usize, String> {
        let width = self.rows.iter().map(Vec::len).max().unwrap_or(0);
        let by_number = |n: i64| -> Result<usize, String> {
            if n >= 1 && (n as usize) <= width {
                Ok(n as usize - 1)
            } else {
                Err(format!("no column {n}: the rows have {width}"))
            }
        };
        match c {
            Value::Number(n) => by_number(n.as_i64().ok_or("a column number is a whole number")?),
            Value::String(s) => {
                if let Ok(n) = s.trim().parse::<i64>() {
                    return by_number(n);
                }
                let h = self.header.as_ref().ok_or_else(|| format!("no column named {s}: the table has no header"))?;
                h.iter()
                    .position(|x| x.eq_ignore_ascii_case(s.trim()))
                    .ok_or_else(|| format!("no column named {s} (columns: {})", h.join(", ")))
            }
            _ => Err("column: a header name or a number from 1".into()),
        }
    }

    fn name(row: &[String]) -> &str {
        row.last().map(String::as_str).unwrap_or("")
    }

    fn cell<'a>(row: &'a [String], c: usize) -> Result<&'a str, String> {
        row.get(c)
            .map(String::as_str)
            .ok_or_else(|| format!("row {} has no column {}", Table::name(row), c + 1))
    }

    fn number(row: &[String], c: usize) -> Result<Q, String> {
        let s = Table::cell(row, c)?;
        cell_number(s).ok_or_else(|| format!("{s} (row {}) is not a number", Table::name(row)))
    }
}

fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn passes(t: &Table, row: &[String], test: &Value) -> Result<bool, String> {
    let c = t.col(test.get("column").ok_or("where needs a column")?)?;
    let op = test.get("op").and_then(Value::as_str).unwrap_or("=");
    let want = value_text(test.get("value").ok_or("where needs a value")?).trim().to_string();
    let cell = Table::cell(row, c).unwrap_or("");
    let nums = (cell_number(cell), cell_number(&want));
    Ok(match op {
        "=" | "==" => match nums {
            (Some(a), Some(b)) => a == b,
            _ => cell == want,
        },
        "!=" => match nums {
            (Some(a), Some(b)) => a != b,
            _ => cell != want,
        },
        "contains" => cell.contains(&want),
        ">" | "<" | ">=" | "<=" => {
            let (Some(a), Some(b)) = nums else {
                return Err(format!("{op} compares numbers: {cell} and {want}"));
            };
            match op {
                ">" => a > b,
                "<" => a < b,
                ">=" => a >= b,
                _ => a <= b,
            }
        }
        other => return Err(format!("unknown test {other}")),
    })
}

/// The `table` tool over `input` (see [`Table::parse`]).
pub fn table(args: &Value, input: &str) -> Result<String, String> {
    let t = Table::parse(input)?;
    let op = args.get("op").and_then(Value::as_str).ok_or("table needs an op")?;
    // rows by name, in the order asked (diff reads the order)
    let mut rows: Vec<&Vec<String>> = match args.get("rows") {
        None | Some(Value::Null) => t.rows.iter().collect(),
        Some(Value::Array(names)) if !names.is_empty() => {
            let mut out = Vec::new();
            for n in names {
                let n = value_text(n).trim().to_string();
                let r = t
                    .rows
                    .iter()
                    .find(|r| Table::name(r) == n)
                    .ok_or_else(|| format!("no row named {n}"))?;
                out.push(r);
            }
            out
        }
        Some(Value::String(n)) => {
            let n = n.trim();
            vec![t.rows.iter().find(|r| Table::name(r) == n).ok_or_else(|| format!("no row named {n}"))?]
        }
        _ => return Err("rows: a list of row names".into()),
    };
    if let Some(w) = args.get("where").filter(|w| !w.is_null()) {
        let tests: Vec<&Value> = match w {
            Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        let mut kept = Vec::new();
        for r in rows {
            let mut ok = true;
            for test in &tests {
                ok &= passes(&t, r, test)?;
            }
            if ok {
                kept.push(r);
            }
        }
        rows = kept;
    }
    if op == "count" {
        return Ok(rows.len().to_string());
    }
    let c = t.col(args.get("column").ok_or_else(|| format!("{op} needs a column"))?)?;
    if rows.is_empty() {
        return Err("no row passes".into());
    }
    match op {
        "sum" | "min" | "max" | "mean" => {
            let v: Vec<Q> = rows.iter().map(|r| Table::number(r, c)).collect::<Result<_, _>>()?;
            Ok(func(op, &v)?.show())
        }
        "get" => {
            if rows.len() != 1 {
                return Err(format!("{} rows pass; get reads one", rows.len()));
            }
            let s = Table::cell(rows[0], c)?;
            Ok(cell_number(s).map(Q::show).unwrap_or_else(|| s.to_string()))
        }
        "argmax" | "argmin" => {
            let v: Vec<Q> = rows.iter().map(|r| Table::number(r, c)).collect::<Result<_, _>>()?;
            let best = if op == "argmax" { v.iter().max() } else { v.iter().min() }.copied().unwrap();
            let names: Vec<&str> = rows.iter().zip(&v).filter(|(_, x)| **x == best).map(|(r, _)| Table::name(r)).collect();
            Ok(names.join(", "))
        }
        "diff" => {
            if rows.len() != 2 {
                return Err("diff reads two rows: the first minus the second".into());
            }
            Ok(Table::number(rows[0], c)?.sub(Table::number(rows[1], c)?)?.show())
        }
        other => Err(format!("unknown op {other}")),
    }
}

// ------------------------------------------------------------------ help

/// A command's help as [`help`] reads it: the one-line description (a man
/// page's NAME), the usage lines (SYNOPSIS, or `Usage:` and its `or:`
/// lines) and the option entries (an option line with the lines of its
/// description, one entry a string with the spaces collapsed).
#[derive(Debug, Default)]
pub struct HelpText {
    pub what: Option<String>,
    pub usage: Vec<String>,
    pub options: Vec<HelpOption>,
}

/// One option of a help: its names with their arguments (`-C, --directory=DIR`)
/// and its description, spaces collapsed.
#[derive(Debug, Clone, PartialEq)]
pub struct HelpOption {
    pub spec: String,
    pub desc: String,
}

impl HelpOption {
    /// The first sentence of the description, at most `max` characters.
    pub fn first_sentence(&self, max: usize) -> String {
        let d = &self.desc;
        let mut end = d.len();
        for (k, _) in d.match_indices(". ") {
            if d[k + 2..].chars().next().is_some_and(|c| c.is_uppercase() || c == '(') {
                end = k + 1;
                break;
            }
        }
        let s = &d[..end];
        if s.chars().count() > max {
            let cut: String = s.chars().take(max).collect();
            format!("{}…", cut.trim_end())
        } else {
            s.to_string()
        }
    }

    pub fn line(&self, max: usize) -> String {
        if self.desc.is_empty() { self.spec.clone() } else { format!("{}  {}", self.spec, self.first_sentence(max)) }
    }
}

/// The text without terminal formatting: overstrike pairs (`c\bc`, `_\bc`,
/// what `man` writes for bold and underline), ANSI escapes, carriage
/// returns; tabs as spaces to the next multiple of 8.
pub fn plain_help(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{8}' => {
                s.pop();
            }
            '\u{1b}' => {
                // CSI: ESC [ … final byte in @..~
                if chars.peek() == Some(&'[') {
                    chars.next();
                    while let Some(x) = chars.next() {
                        if ('@'..='~').contains(&x) {
                            break;
                        }
                    }
                }
            }
            '\r' => {}
            _ => s.push(c),
        }
    }
    s.lines()
        .map(|l| {
            let mut out = String::new();
            for c in l.chars() {
                if c == '\t' {
                    let n = 8 - out.chars().count() % 8;
                    out.extend(std::iter::repeat(' ').take(n));
                } else {
                    out.push(c);
                }
            }
            out.trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn indent(l: &str) -> usize {
    l.len() - l.trim_start().len()
}

/// A man page section header: a capitalised line at column 0.
fn is_section(l: &str) -> bool {
    !l.starts_with(' ')
        && l.len() <= 40
        && l.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && l.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || " ,/&-".contains(c))
}

/// A man page's header or footer: `TAR(1)  General Commands Manual  TAR(1)`.
fn is_page_header(l: &str) -> bool {
    let page = |w: &str| w.ends_with(')') && w.contains('(') && w.split('(').nth(1).is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()));
    !l.starts_with(' ') && l.split_whitespace().next().is_some_and(page) && l.split_whitespace().last().is_some_and(page)
}

/// An option line: `-x`, `--long`, `-o, --out=FILE`, `/S` (Windows), `+x`.
fn is_option_line(l: &str) -> bool {
    let t = l.trim_start();
    let mut c = t.chars();
    match (c.next(), c.next()) {
        (Some('-'), Some(x)) => x.is_ascii_alphanumeric() || x == '-' || x == '?' || x == '#' || x == '@',
        (Some('/'), Some(x)) => (x.is_ascii_alphabetic() || x == '?') && t[1..].chars().take_while(|c| !c.is_whitespace()).count() <= 12,
        (Some('+'), Some(x)) => x.is_ascii_alphabetic(),
        _ => false,
    }
}

fn collapse(s: &str) -> String {
    // a word man hyphenated at a line end (`pat‐` / `tern`) is one word again
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace("\u{2010} ", "")
}

impl HelpText {
    /// Reads a man page (`man -P cat`), a `--help` / `-h` output or a
    /// `/?` text.
    pub fn parse(text: &str) -> HelpText {
        let text = plain_help(text);
        let lines: Vec<&str> = text.lines().collect();
        let mut h = HelpText::default();
        let mut section = String::new();
        let mut i = 0;
        while i < lines.len() {
            let l = lines[i];
            if l.trim().is_empty() {
                i += 1;
                continue;
            }
            if is_section(l) {
                section = l.trim().to_string();
                i += 1;
                continue;
            }
            if is_page_header(l) {
                i += 1;
                continue;
            }
            if section == "NAME" && h.what.is_none() {
                let mut para = vec![l.trim()];
                i += 1;
                while i < lines.len() && !lines[i].trim().is_empty() && !is_section(lines[i]) {
                    para.push(lines[i].trim());
                    i += 1;
                }
                let w = collapse(&para.join(" "));
                h.what = Some(if w.chars().count() > 120 { format!("{}…", w.chars().take(120).collect::<String>()) } else { w });
                continue;
            }
            if section == "SYNOPSIS" {
                if h.usage.len() < 6 {
                    h.usage.push(collapse(l));
                }
                i += 1;
                continue;
            }
            let low = l.trim_start().to_ascii_lowercase();
            if section.is_empty() && h.usage.is_empty() && low.starts_with("usage") {
                // `Usage: tar [OPTION...] [FILE]...` and its `or:` / indented lines
                h.usage.push(collapse(l.trim_start()[5..].trim_start_matches(':')));
                let base = indent(l);
                i += 1;
                while i < lines.len() && h.usage.len() < 6 {
                    let n = lines[i];
                    let nt = n.trim_start().to_ascii_lowercase();
                    if n.trim().is_empty() || is_option_line(n) || (indent(n) <= base && !nt.starts_with("or:")) {
                        break;
                    }
                    h.usage.push(collapse(n.trim_start().trim_start_matches("or:")));
                    i += 1;
                }
                continue;
            }
            if is_option_line(l) {
                let base = indent(l);
                // `-x, --extract   extract files`: two spaces end the names
                let head = l.trim();
                let (spec, first) = match head.find("  ") {
                    Some(k) => (head[..k].trim(), head[k..].trim()),
                    None => (head, ""),
                };
                let mut entry = if first.is_empty() { vec![] } else { vec![first] };
                i += 1;
                // the description: deeper lines, blank lines inside it
                while i < lines.len() {
                    let n = lines[i];
                    if n.trim().is_empty() {
                        let next = lines[i + 1..].iter().find(|x| !x.trim().is_empty());
                        match next {
                            Some(x) if indent(x) > base && !is_section(x) => {
                                i += 1;
                                continue;
                            }
                            _ => break,
                        }
                    }
                    if indent(n) <= base || is_section(n) {
                        break;
                    }
                    entry.push(n.trim());
                    i += 1;
                }
                h.options.push(HelpOption { spec: collapse(spec), desc: collapse(&entry.join(" ")) });
                continue;
            }
            if section.is_empty() && h.what.is_none() && h.usage.is_empty() && h.options.is_empty() {
                // a `--help` that starts with what the command does
                h.what = Some(collapse(l));
            }
            i += 1;
        }
        h
    }

    /// The option names of a spec: its words that are options (`-C`,
    /// `--directory` of `-C, --directory=DIR`).
    fn names(spec: &str) -> Vec<&str> {
        spec.split(|c: char| c.is_whitespace() || c == ',')
            .filter(|w| is_option_line(w))
            .map(|w| w.split(['=', '[']).next().unwrap_or(w).trim_end_matches([':', '.', ';', '"', ')']))
            .filter(|w| w.len() >= 2)
            .collect()
    }
}

/// Does `term` occur in `text` at the start of a word (`extract` finds
/// `Extracts`, `gz` finds `gzip`, `zip` does not find `gzip`)?
fn word_in(text: &str, t: &str) -> bool {
    let low = text.to_lowercase();
    let mut from = 0;
    while let Some(p) = low[from..].find(t) {
        let at = from + p;
        if low[..at].chars().next_back().is_none_or(|c| !c.is_alphanumeric()) {
            return true;
        }
        from = at + t.len();
    }
    false
}

/// How strongly an option answers `term`: 3 in its names (`ignore` of
/// `--ignore-case`), 2 in the first sentence of its description, 1 further
/// on, 0 not at all. A term that is an option (`-x`, `--list`) must be one of
/// its names.
fn term_score(o: &HelpOption, term: &str) -> usize {
    let t = help_term(term);
    if t.is_empty() {
        return 0;
    }
    if t.starts_with('-') || t.starts_with('/') {
        return if HelpText::names(&o.spec).iter().any(|n| n.to_lowercase() == t) { 3 } else { 0 };
    }
    if word_in(&o.spec, &t) {
        3
    } else if word_in(&o.first_sentence(usize::MAX), &t) {
        2
    } else if word_in(&o.desc, &t) {
        1
    } else {
        0
    }
}

/// A word of `find` as it is looked for: lower case, one plain English
/// ending off when four letters stay (`modified` finds `modification`,
/// `recursive` finds `recursively`, `sorting` finds `sort`); an option name
/// as it is.
fn help_term(term: &str) -> String {
    let t = term.trim().to_lowercase();
    if t.starts_with('-') || t.starts_with('/') {
        return t;
    }
    for end in ["ing", "ion", "ive", "ed", "es", "s"] {
        if let Some(stem) = t.strip_suffix(end) {
            if stem.chars().count() >= 4 {
                return stem.to_string();
            }
        }
    }
    t
}

/// Options shown for one word of `find` (its best ones), most options
/// shown, the characters of a shown description, the usage
/// lines shown and their characters.
const HELP_PER_TERM: usize = 2;
const HELP_OPTIONS: usize = 6;
const HELP_DESC_CHARS: usize = 150;
const HELP_USAGE_LINES: usize = 3;
const HELP_USAGE_CHARS: usize = 100;

/// The `help` tool over a command's help text: its description, its usage
/// lines and the options whose entry mentions one of `find` (most terms
/// first, then in the order of the help); without `find`, or when no option
/// mentions one, the option names.
pub fn help(args: &Value, text: &str) -> Result<String, String> {
    let cmd = args.get("command").and_then(Value::as_str).unwrap_or("").trim();
    let h = HelpText::parse(text);
    if h.usage.is_empty() && h.options.is_empty() {
        return Err(format!("no help text for {}", if cmd.is_empty() { "the command" } else { cmd }));
    }
    let terms: Vec<String> = match args.get("find") {
        Some(Value::Array(a)) => a.iter().map(value_text).collect(),
        Some(Value::String(s)) => s.split([',', ' ']).map(str::to_string).collect(),
        _ => Vec::new(),
    };
    let terms: Vec<String> = terms.into_iter().map(|t| t.trim().to_string()).filter(|t| t.chars().count() >= 2).collect();
    let mut out = String::new();
    if let Some(w) = &h.what {
        out.push_str(w);
        out.push('\n');
    }
    for (k, u) in h.usage.iter().take(HELP_USAGE_LINES).enumerate() {
        out.push_str(if k == 0 { "usage: " } else { "       " });
        if u.chars().count() > HELP_USAGE_CHARS {
            out.push_str(u.chars().take(HELP_USAGE_CHARS).collect::<String>().trim_end());
            out.push('…');
        } else {
            out.push_str(u);
        }
        out.push('\n');
    }
    // every word gets its best options (in its names, then in a first
    // sentence, then further on; the order of the help among equals), and the
    // options that answer several words come first
    let scores: Vec<Vec<usize>> = h.options.iter().map(|o| terms.iter().map(|t| term_score(o, t)).collect()).collect();
    let mut chosen: Vec<usize> = Vec::new();
    for ti in 0..terms.len() {
        let mut c: Vec<usize> = (0..h.options.len()).filter(|&k| scores[k][ti] > 0).collect();
        c.sort_by(|&a, &b| scores[b][ti].cmp(&scores[a][ti]).then(a.cmp(&b)));
        let best = c.first().map(|&k| scores[k][ti]).unwrap_or(0);
        for k in c.into_iter().filter(|&k| scores[k][ti] == best || scores[k][ti] >= 2).take(HELP_PER_TERM) {
            if !chosen.contains(&k) {
                chosen.push(k);
            }
        }
    }
    let answered = |k: usize| scores[k].iter().filter(|x| **x >= 2).count();
    chosen.sort_by(|&a, &b| answered(b).cmp(&answered(a)).then(a.cmp(&b)));
    let mentioning = scores.iter().filter(|s| s.iter().any(|x| *x > 0)).count();
    if !chosen.is_empty() {
        out.push_str(&format!("options with {}:\n", terms.join(", ")));
        for &k in chosen.iter().take(HELP_OPTIONS) {
            out.push_str("  ");
            out.push_str(&h.options[k].line(HELP_DESC_CHARS));
            out.push('\n');
        }
        let more = mentioning - chosen.len().min(HELP_OPTIONS);
        if more > 0 {
            out.push_str(&format!("  ({more} more options mention them)\n"));
        }
    } else if !h.options.is_empty() {
        if !terms.is_empty() {
            out.push_str(&format!("no option mentions {}\n", terms.join(", ")));
        }
        let mut names: Vec<&str> = h.options.iter().flat_map(|o| HelpText::names(&o.spec)).collect();
        names.dedup();
        let n = names.len();
        names.truncate(40);
        out.push_str(&format!("options: {}{}\n", names.join(" "), if n > 40 { format!(" … ({n} in all)") } else { String::new() }));
    }
    Ok(out.trim_end().to_string())
}

/// A command name the help may be asked for: one word, no path, no shell.
fn command_name_ok(cmd: &str) -> bool {
    !cmd.is_empty()
        && cmd.len() <= 64
        && cmd.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        && cmd.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
}

/// Seconds a help command may run.
const HELP_TIMEOUT_S: u64 = 3;
/// Seconds the listing of the whole command index may take (`man -k .`
/// builds its database first on some machines).
const INDEX_TIMEOUT_S: u64 = 60;
/// Bytes of a help command's output read.
const HELP_MAX_BYTES: usize = 1 << 20;

/// Runs `argv` with no stdin and no shell for at most [`HELP_TIMEOUT_S`],
/// stdout and stderr together; `None` when it cannot start or times out.
fn help_run(argv: &[&str], env: &[(&str, &str)]) -> Option<String> {
    help_run_for(argv, env, HELP_TIMEOUT_S)
}

/// [`help_run`] with a time limit of `secs`.
fn help_run_for(argv: &[&str], env: &[(&str, &str)], secs: u64) -> Option<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut c = Command::new(argv[0]);
    c.args(&argv[1..]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        c.env(k, v);
    }
    let mut child = c.spawn().ok()?;
    let (mut so, mut se) = (child.stdout.take()?, child.stderr.take()?);
    let t_out = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = so.by_ref().take(HELP_MAX_BYTES as u64).read_to_end(&mut b);
        b
    });
    let t_err = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = se.by_ref().take(HELP_MAX_BYTES as u64).read_to_end(&mut b);
        b
    });
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed().as_secs() < secs => std::thread::sleep(std::time::Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut b = t_out.join().ok()?;
    b.extend(t_err.join().ok()?);
    Some(String::from_utf8_lossy(&b).into_owned())
}

/// The help of `cmd` on this machine: its man page (nothing runs but `man`),
/// else what `cmd --help`, `cmd -h` (`cmd /?` on Windows) print.
pub fn help_text(cmd: &str) -> Result<String, String> {
    if !command_name_ok(cmd) {
        return Err(format!("{cmd:?} is not a command name"));
    }
    let usable = |t: &str| {
        let h = HelpText::parse(t);
        !h.usage.is_empty() || h.options.len() >= 2
    };
    let env = [("MANPAGER", "cat"), ("PAGER", "cat"), ("MANWIDTH", "80"), ("LANG", "C"), ("LC_ALL", "C")];
    if !cfg!(windows) {
        if let Some(t) = help_run(&["man", "-P", "cat", cmd], &env) {
            if usable(&t) {
                return Ok(t);
            }
        }
    }
    let flags: &[&str] = if cfg!(windows) { &["/?", "--help", "-h"] } else { &["--help", "-h"] };
    for f in flags {
        if let Some(t) = help_run(&[cmd, f], &env) {
            if usable(&t) {
                return Ok(t);
            }
        }
    }
    Err(format!("no help found for {cmd}"))
}

/// Commands a search shows ([`apropos`]).
const APROPOS_SHOWN: usize = 8;
/// The fields a search weighs (BM25F): a command's name with its one-line
/// description (a man page's NAME line, what `man -k` lists), the first
/// [`DESCRIPTION_WORDS`] words of its DESCRIPTION, its whole help text (the
/// options' descriptions are there). Their weights and length
/// normalisations, and BM25's saturation: a word of the name counts twenty
/// times one of the text, and a long page does not win by its length. Chosen
/// on 777 tldr examples of commands outside set R-help (the command in the
/// first three for 60 % of them; the NAME line alone 35 %).
const FIELD_WEIGHT: [f64; 3] = [3.0, 1.0, 0.15];
const FIELD_NORM: [f64; 3] = [0.3, 0.5, 0.75];
const BM25_K1: f64 = 1.2;
/// Words of the DESCRIPTION section weighed as a field of their own.
const DESCRIPTION_WORDS: usize = 60;
/// A man page shorter than this is not one: the `--help` text is read.
const MAN_MIN_CHARS: usize = 400;

/// Hyphenated line breaks joined (`snap‐` at a line's end, `shots` on the
/// next: `snapshots`), what `man` breaks at the right margin.
fn join_breaks(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        if (c == '\u{2010}' || c == '-') && it.peek() == Some(&'\n') {
            it.next();
            while it.peek().is_some_and(|x| *x == ' ' || *x == '\t') {
                it.next();
            }
            continue;
        }
        s.push(c);
    }
    s
}

/// The words a search counts: lower-case runs of letters, digits and `+`
/// (`c++`, `x86`), each cut as [`help_term`] cuts a word of `find`
/// (`snapshots` and `snapshot` count as one).
fn search_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() || (c == '+' && !cur.is_empty()) {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(help_term(&cur));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(help_term(&cur));
    }
    out
}

/// The lines of the man page section `head` (`NAME`, `DESCRIPTION`): from
/// the line after its heading to the next heading (a line that starts in
/// the first column).
fn man_section<'a>(page: &'a str, head: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut inside = false;
    for l in page.lines() {
        if inside {
            if !l.is_empty() && !l.starts_with(char::is_whitespace) {
                break;
            }
            out.push(l);
        } else if l.trim_end() == head {
            inside = true;
        }
    }
    out
}

/// A man page's one-line description of `name`: its NAME paragraph's entry
/// that lists `name` (`bzip2, bunzip2 - …`), else the first; `None` without
/// a NAME section.
fn name_line(page: &str, name: &str) -> Option<String> {
    let para: Vec<&str> =
        man_section(page, "NAME").into_iter().skip_while(|l| l.trim().is_empty()).take_while(|l| !l.trim().is_empty()).collect();
    let mut entries: Vec<String> = Vec::new();
    for l in join_breaks(&para.join("\n")).lines() {
        if l.contains(" - ") {
            entries.push(l.trim().to_string());
        } else if let Some(e) = entries.last_mut() {
            e.push(' ');
            e.push_str(l.trim());
        }
    }
    let lists = |e: &&String| e.split(" - ").next().unwrap_or("").split(|c: char| c == ',' || c.is_whitespace()).any(|n| n == name);
    let pick = entries.iter().find(lists).or(entries.first())?;
    let desc = pick.split_once(" - ")?.1.split_whitespace().collect::<Vec<_>>().join(" ");
    (!desc.is_empty()).then_some(desc)
}

/// The first [`DESCRIPTION_WORDS`] words of a man page's DESCRIPTION.
fn description_head(page: &str) -> String {
    join_breaks(&man_section(page, "DESCRIPTION").join("\n")).split_whitespace().take(DESCRIPTION_WORDS).collect::<Vec<_>>().join(" ")
}

/// Is a `man -k` section one of commands (user `1`, games `6`, admin `8`,
/// `1ssl` …; none given)?
fn command_section(s: &str) -> bool {
    s.is_empty() || s.starts_with(['1', '6', '8'])
}

/// One command of a [`HelpIndex`]: its name, its section (`1`, `8`, `1ssl`;
/// empty when unknown), the one-line description a search shows, and how
/// often each word ([`search_words`]) is in each field, with the fields'
/// lengths.
struct IndexEntry {
    name: String,
    section: String,
    line: String,
    tf: [std::collections::HashMap<String, u32>; 3],
    len: [f64; 3],
}

impl IndexEntry {
    /// `page`: the man page (plain text), `help`: what `--help` prints;
    /// either may be empty.
    fn new(name: &str, section: &str, line: &str, page: &str, help: &str) -> IndexEntry {
        let body = if page.chars().count() >= MAN_MIN_CHARS || help.is_empty() { page } else { help };
        let fields = [
            search_words(&format!("{} {line}", name.replace('-', " "))),
            search_words(&description_head(page)),
            search_words(&join_breaks(body)),
        ];
        let mut tf: [std::collections::HashMap<String, u32>; 3] = Default::default();
        let mut len = [0.0; 3];
        for (f, words) in fields.into_iter().enumerate() {
            len[f] = words.len() as f64;
            for w in words {
                *tf[f].entry(w).or_insert(0) += 1;
            }
        }
        IndexEntry { name: name.to_string(), section: section.to_string(), line: line.to_string(), tf, len }
    }
}

/// What a help search without a command ranks ([`apropos`]): commands with
/// the words of their help, and in how many commands each word is.
pub struct HelpIndex {
    entries: Vec<IndexEntry>,
    df: std::collections::HashMap<String, u32>,
    avg: [f64; 3],
}

impl HelpIndex {
    fn new(entries: Vec<IndexEntry>) -> HelpIndex {
        let mut df: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        let mut avg = [0.0; 3];
        for e in &entries {
            let mut words: std::collections::HashSet<&String> = std::collections::HashSet::new();
            for f in 0..3 {
                avg[f] += e.len[f];
                words.extend(e.tf[f].keys());
            }
            for w in words {
                *df.entry(w.clone()).or_insert(0) += 1;
            }
        }
        let n = entries.len().max(1) as f64;
        HelpIndex { entries, df, avg: avg.map(|a| a / n) }
    }

    /// An index from text: a help corpus (one JSON object a line, `{"name",
    /// "man", "help"}`: a man page and what `--help` prints; a command whose
    /// man page has no NAME line is left out), else lines as `man -k` prints
    /// them (the names and one-line descriptions only; the command sections).
    pub fn parse(text: &str) -> HelpIndex {
        let corpus = text.lines().find(|l| !l.trim().is_empty()).is_some_and(|l| l.trim_start().starts_with('{'));
        if !corpus {
            return HelpIndex::new(
                text.lines()
                    .filter_map(index_line)
                    .filter(|(_, s, _)| command_section(s))
                    .map(|(n, s, d)| IndexEntry::new(&n, &s, &d, "", ""))
                    .collect(),
            );
        }
        let mut rows: std::collections::BTreeMap<String, (String, String)> = std::collections::BTreeMap::new();
        for l in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(l) else { continue };
            let Some(name) = v.get("name").and_then(Value::as_str).filter(|n| command_name_ok(n)) else { continue };
            let text_of = |k: &str| v.get(k).and_then(Value::as_str).map(plain_help).unwrap_or_default();
            rows.insert(name.to_string(), (text_of("man"), text_of("help")));
        }
        HelpIndex::new(
            rows.iter()
                .filter_map(|(name, (page, help))| name_line(page, name).map(|line| IndexEntry::new(name, "", &line, page, help)))
                .collect(),
        )
    }

    /// This machine's index: the commands `apropos -l .` (`man -k .`) lists
    /// in the command sections, each with its man page (read once, in
    /// parallel; nothing runs but `man`).
    fn machine(listing: &str) -> HelpIndex {
        let mut seen = std::collections::HashSet::new();
        let rows: Vec<(String, String, String)> =
            listing.lines().filter_map(index_line).filter(|(n, s, _)| command_section(s) && seen.insert((n.clone(), s.clone()))).collect();
        let env = [("MANPAGER", "cat"), ("PAGER", "cat"), ("MANWIDTH", "80"), ("LANG", "C"), ("LC_ALL", "C")];
        let next = std::sync::atomic::AtomicUsize::new(0);
        let pages: Vec<std::sync::Mutex<String>> = rows.iter().map(|_| std::sync::Mutex::new(String::new())).collect();
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, section, _)) = rows.get(k) else { break };
                        let argv: Vec<&str> =
                            if section.is_empty() { vec!["man", "-P", "cat", name] } else { vec!["man", "-P", "cat", section, name] };
                        if let Some(t) = help_run(&argv, &env) {
                            *pages[k].lock().unwrap() = plain_help(&t);
                        }
                    }
                });
            }
        });
        HelpIndex::new(
            rows.iter().zip(pages).map(|((n, s, d), p)| IndexEntry::new(n, s, d, &p.into_inner().unwrap(), "")).collect(),
        )
    }

    /// The index a search reads when the call gives none: the file
    /// `CMF_HELP_INDEX` names (a help corpus or a `man -k` listing, see
    /// [`HelpIndex::parse`]), else this machine's (built once a process).
    pub fn local() -> Result<&'static HelpIndex, String> {
        // a built index is kept for the process; a failed build (no listing yet, an unreadable file) is tried
        // again by the next call
        static INDEX: std::sync::OnceLock<HelpIndex> = std::sync::OnceLock::new();
        static BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());
        if let Some(ix) = INDEX.get() {
            return Ok(ix);
        }
        let _one = BUILD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ix) = INDEX.get() {
            return Ok(ix);
        }
        let ix = match std::env::var("CMF_HELP_INDEX") {
            Ok(p) if !p.is_empty() => {
                HelpIndex::parse(&std::fs::read_to_string(&p).map_err(|e| format!("CMF_HELP_INDEX {p}: {e}"))?)
            }
            _ => HelpIndex::machine(&whatis_index()?),
        };
        Ok(INDEX.get_or_init(|| ix))
    }

    /// The commands whose help has words of `terms`, the best first (BM25F
    /// over [`FIELD_WEIGHT`]'s fields; a word in few commands weighs more),
    /// then user and admin commands before the rest, then the index's order.
    fn search(&self, terms: &[String]) -> Vec<usize> {
        let n = self.entries.len() as f64;
        let idf: Vec<f64> = terms
            .iter()
            .map(|t| match self.df.get(t) {
                Some(&df) => (1.0 + (n - df as f64 + 0.5) / (df as f64 + 0.5)).ln(),
                None => 0.0,
            })
            .collect();
        let mut hits: Vec<(f64, usize, usize)> = Vec::new();
        for (k, e) in self.entries.iter().enumerate() {
            let mut score = 0.0;
            for (t, w) in terms.iter().zip(&idf) {
                let mut tf = 0.0;
                for f in 0..3 {
                    if let Some(&c) = e.tf[f].get(t) {
                        tf += FIELD_WEIGHT[f] * c as f64 / (1.0 - FIELD_NORM[f] + FIELD_NORM[f] * e.len[f] / self.avg[f].max(1e-9));
                    }
                }
                if tf > 0.0 {
                    score += w * tf * (BM25_K1 + 1.0) / (tf + BM25_K1);
                }
            }
            if score > 0.0 {
                hits.push((score, if command_section(&e.section) { 0 } else { 1 }, k));
            }
        }
        hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        hits.into_iter().map(|h| h.2).collect()
    }
}

/// The parsed index of the last text a call gave (a `--batch` run passes
/// the same corpus with every call).
fn given_index(text: &str) -> std::sync::Arc<HelpIndex> {
    use std::hash::{Hash, Hasher};
    static LAST: std::sync::Mutex<Option<(u64, std::sync::Arc<HelpIndex>)>> = std::sync::Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    let key = h.finish();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((k, ix)) = last.as_ref() {
        if *k == key {
            return ix.clone();
        }
    }
    let ix = std::sync::Arc::new(HelpIndex::parse(text));
    *last = Some((key, ix.clone()));
    ix
}

/// One line of a command index as `man -k` prints it: `name (section) -
/// description`, or `name - description`; several names before the
/// section (`gzip, gunzip (1) - …`) give the first. `None` for any other line.
pub fn index_line(l: &str) -> Option<(String, String, String)> {
    let (head, desc) = l.split_once(" - ")?;
    let desc = collapse(desc.trim());
    let head = head.trim();
    let (names, section) = match (head.rfind('('), head.ends_with(')')) {
        (Some(o), true) => (head[..o].trim(), head[o + 1..head.len() - 1].trim().to_string()),
        _ => (head, String::new()),
    };
    let name = names.split([',', ' ']).find(|n| !n.is_empty())?.to_string();
    if desc.is_empty() || !command_name_ok(&name) {
        return None;
    }
    Some((name, section, desc))
}

/// The `help` tool without a command: the commands of `index` whose help
/// best answers `find` — the task's description in its own words, or a few
/// words of it — the best first ([`HelpIndex::search`]: the name and its
/// one-line description weigh most, then the start of the DESCRIPTION, then
/// the whole text with the options). A name listed in several sections is
/// shown once, with its best line.
pub fn apropos(args: &Value, index: &HelpIndex) -> Result<String, String> {
    let find = match args.get("find") {
        Some(Value::Array(a)) => a.iter().map(value_text).collect::<Vec<_>>().join(", "),
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };
    let find = find.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut terms: Vec<String> = Vec::new();
    for t in search_words(&find) {
        if t.chars().count() >= 2 && !terms.contains(&t) {
            terms.push(t);
        }
    }
    if terms.is_empty() {
        return Err("help needs a command, or the words of what is needed in find to look one up".into());
    }
    let mut seen = std::collections::HashSet::new();
    let mut lines: Vec<String> = Vec::new();
    let mut more = 0;
    for k in index.search(&terms) {
        let e = &index.entries[k];
        if !seen.insert(e.name.as_str()) {
            continue;
        }
        if lines.len() < APROPOS_SHOWN {
            // a NAME line can run long (a whole paragraph on some pages): its first characters, as for options
            let line = if e.line.chars().count() > HELP_DESC_CHARS {
                format!("{}…", e.line.chars().take(HELP_DESC_CHARS).collect::<String>().trim_end())
            } else {
                e.line.clone()
            };
            lines.push(format!("{} - {line}", e.name));
        } else {
            more += 1;
        }
    }
    if lines.is_empty() {
        return Ok(format!("no command matches {find}"));
    }
    let mut out = format!("commands for {find}:\n");
    for l in &lines {
        out.push_str("  ");
        out.push_str(l);
        out.push('\n');
    }
    if more > 0 {
        out.push_str(&format!("  ({more} more commands match)\n"));
    }
    Ok(out.trim_end().to_string())
}

/// This machine's command index: what `apropos -l .` lists (untrimmed
/// lines), else `man -k .` ([`HelpIndex::local`] keeps what it builds).
pub fn whatis_index() -> Result<String, String> {
    if cfg!(windows) {
        return Err("no command index on this machine".into());
    }
    let env = [("MANPAGER", "cat"), ("PAGER", "cat"), ("LANG", "C"), ("LC_ALL", "C")];
    let enough = |t: &String| t.lines().filter_map(index_line).nth(1).is_some();
    help_run_for(&["apropos", "-l", "."], &env, INDEX_TIMEOUT_S)
        .filter(enough)
        .or_else(|| help_run_for(&["man", "-k", "."], &env, INDEX_TIMEOUT_S).filter(enough))
        .ok_or_else(|| "no command index on this machine (man -k)".to_string())
}

/// Is the `help` tool run by the engine? `CMF_BUILTIN_HELP=0` leaves it to
/// the client (a server on another machine than the commands run on).
fn help_is_builtin() -> bool {
    std::env::var("CMF_BUILTIN_HELP").map(|v| v != "0").unwrap_or(true)
}

// ------------------------------------------------------------- the contract

/// The text `table` reads at the end of `prompt` (a cmf-im-v1 transcript):
/// the last tool response after the last user turn, else that user turn;
/// a prompt without turns is read whole.
pub fn last_output(prompt: &str) -> String {
    const USER: &str = "<|im_start|>user\n";
    const TOOL: &str = "<|im_start|>tool\n";
    const END: &str = "<|im_end|>";
    let Some(u) = prompt.rfind(USER) else {
        return prompt.to_string();
    };
    let after = &prompt[u..];
    if let Some(t) = after.rfind(TOOL) {
        let body = &after[t + TOOL.len()..];
        let body = body.split(END).next().unwrap_or(body);
        let body = body.trim();
        let body = body.strip_prefix("<tool_response>").unwrap_or(body);
        let body = body.strip_suffix("</tool_response>").unwrap_or(body);
        return body.trim().to_string();
    }
    let body = &after[USER.len()..];
    body.split(END).next().unwrap_or(body).trim().to_string()
}

/// The texts `table` may read at the end of `prompt`, newest first: the tool
/// responses after the last user turn, then that user turn (a prompt without
/// turns is one text). A second `table` call after a result reads the table
/// again, not the previous result.
pub fn outputs(prompt: &str) -> Vec<String> {
    const USER: &str = "<|im_start|>user\n";
    const TOOL: &str = "<|im_start|>tool\n";
    const END: &str = "<|im_end|>";
    let Some(u) = prompt.rfind(USER) else {
        return vec![prompt.to_string()];
    };
    let after = &prompt[u..];
    let mut out: Vec<String> = after
        .split(TOOL)
        .skip(1)
        .map(|t| {
            let body = t.split(END).next().unwrap_or(t).trim();
            let body = body.strip_prefix("<tool_response>").unwrap_or(body);
            body.strip_suffix("</tool_response>").unwrap_or(body).trim().to_string()
        })
        .collect();
    out.reverse();
    let body = &after[USER.len()..];
    out.push(body.split(END).next().unwrap_or(body).trim().to_string());
    out
}

/// `table` over the newest of `texts` that holds a table (the error of the
/// newest when none does); `help` over the command's own help; any other
/// tool over the newest text.
fn call_on(name: &str, args: &Value, texts: &[String]) -> Result<String, String> {
    if name == "help" {
        // the command's help on this machine, not the conversation
        return call(name, args, "");
    }
    if name == "table" {
        // a tool's own error line is not an output to read
        if let Some(t) = texts.iter().find(|t| !t.starts_with("error:") && Table::parse(t).is_ok()) {
            return call(name, args, t);
        }
    }
    call(name, args, texts.first().map(String::as_str).unwrap_or(""))
}

/// The `<tool_call>` blocks of an assistant turn: (name, arguments), `None`
/// for a block that is not a call object.
pub fn turn_calls(text: &str) -> Vec<Option<(String, Value)>> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(s) = rest.find("<tool_call>") {
        let after = &rest[s + "<tool_call>".len()..];
        let Some(e) = after.find("</tool_call>") else {
            out.push(None);
            break;
        };
        let body = after[..e].trim();
        out.push(serde_json::from_str::<Value>(body).ok().and_then(|v| {
            let name = v.get("name")?.as_str()?.to_string();
            let args = match v.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
                Some(a) => a.clone(),
                None => Value::Object(Default::default()),
            };
            Some((name, args))
        }));
        rest = &after[e + "</tool_call>".len()..];
    }
    out
}

/// One built-in round: the calls run and the tool turns that answer them.
#[derive(Debug)]
pub struct Round {
    /// (name, arguments, result) of every call, in order.
    pub calls: Vec<(String, Value, String)>,
    /// `<|im_start|>tool\n<tool_response>\n…\n</tool_response><|im_end|>\n` per call.
    pub tool_turns: String,
}

/// Runs the calls of the assistant turn `generated` (continuing `prompt`)
/// when it has calls and every one is built in; `None` otherwise (no call,
/// a malformed block, or a call the client serves). A failing call answers
/// `error: …`, which the model reads like any tool result.
pub fn round(prompt: &str, generated: &str) -> Option<Round> {
    let calls = turn_calls(generated);
    if calls.is_empty() || calls.iter().any(|c| !matches!(c, Some((n, _)) if is_builtin(n))) {
        return None;
    }
    let texts = outputs(prompt);
    let mut done = Vec::new();
    let mut tool_turns = String::new();
    for (name, args) in calls.into_iter().flatten() {
        let r = call_on(&name, &args, &texts).unwrap_or_else(|e| format!("error: {e}"));
        tool_turns.push_str("<|im_start|>tool\n<tool_response>\n");
        tool_turns.push_str(&r);
        tool_turns.push_str("\n</tool_response><|im_end|>\n");
        done.push((name, args, r));
    }
    Some(Round { calls: done, tool_turns })
}

/// The prompt that continues after a built-in round: the assistant turn
/// closed, the tool turns, a new assistant turn opened.
pub fn continue_prompt(prompt: &str, generated: &str, r: &Round) -> String {
    format!("{prompt}{}<|im_end|>\n{}<|im_start|>assistant\n", generated.trim_end(), r.tool_turns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn c(e: &str) -> String {
        calc(e).map(Q::show).unwrap_or_else(|x| format!("ERR {x}"))
    }

    #[test]
    fn calc_is_exact() {
        assert_eq!(c("7243 + 2719"), "9962");
        assert_eq!(c("75066 - 22301"), "52765");
        assert_eq!(c("(3 + 4) * 12 / 5"), "16.8");
        assert_eq!(c("1/3"), "1/3 ≈ 0.3333333333");
        assert_eq!(c("1/3 * 3"), "1");
        assert_eq!(c("0.1 + 0.2"), "0.3");
        assert_eq!(c("2^10"), "1024");
        assert_eq!(c("2**-2"), "0.25");
        assert_eq!(c("-2^2"), "-4");
        assert_eq!(c("7 % 3"), "1");
        assert_eq!(c("-7 % 3"), "2");
        assert_eq!(c("sum(1, 2, 3.5)"), "6.5");
        assert_eq!(c("mean(542, 391, 272, 220)"), "356.25");
        assert_eq!(c("max(3, 9, 4) - min(3, 9, 4)"), "6");
        assert_eq!(c("round(2.345, 2)"), "2.35");
        assert_eq!(c("round(-2.5)"), "-3");
        assert_eq!(c("12 × 3 ÷ 4"), "9");
        assert_eq!(c("170141183460469231731687303715884105727 + 1"), format!("ERR {OVERFLOW}"));
        assert_eq!(c("1/0"), "ERR division by zero");
        assert_eq!(c("2 +"), "ERR the expression ends too early");
        assert_eq!(c("foo(1)"), "ERR unknown function foo");
    }

    const LS: &str = "Output of `ls -l /var/log/app`:\n-rw-r--r-- 1 user user  8345 Jan 15 10:00 error.log\n\
-rw-r--r-- 1 user user   602 Jan 15 10:00 debug.log\n-rw-r--r-- 1 user user  7369 Jan 15 10:00 cron.log\n\
-rw-r--r-- 1 user user  4072 Jan 15 10:00 mail.log\n-rw-r--r-- 1 user user  7243 Jan 15 10:00 db.log\n\
-rw-r--r-- 1 user user  2719 Jan 15 10:00 boot.log\n\nQuestion: How many of these files are larger than 2692 bytes?\nAnswer with a number.";
    const WC: &str = "Output of `wc -l *.log`:\n  542 db.log\n  391 debug.log\n  272 mail.log\n  220 boot.log\n 1425 total\n\n\
Question: Which file has the most lines?\nAnswer with the file name.";
    const DF: &str = "Output of `df -h`:\nFilesystem      Size  Used Avail Use% Mounted on\n/dev/sda1        50G   23G   27G  46% /var\n\
/dev/sdb1       200G   32G  168G  16% /data\n/dev/sdc1       250G   87G  163G  34% /\n/dev/sdd1       100G   12G   88G  12% /backup\n\n\
Question: How many GB are available on /data?\nAnswer with a number.";
    const DU: &str = "Output of `du -sk /opt/app /srv/www /var/log`:\n75066\t/opt/app\n22301\t/srv/www\n60284\t/var/log\n\n\
Question: How many KB larger is /opt/app than /srv/www?\nAnswer with a number.";
    const PS: &str = "Output of `ps -eo user,pid,comm`:\nUSER       PID COMMAND\nroot       3973 nginx\nwww-data   2346 python3\n\
boris      5364 nginx\npostgres   4772 bash\nanna       6633 nginx\nroot       8017 redis-server\nroot        303 node\n\
postgres   5471 nginx\nwww-data   6020 node\n\nQuestion: How many of these processes belong to the user postgres?\nAnswer with a number.";

    fn t(args: Value, input: &str) -> String {
        table(&args, input).unwrap_or_else(|e| format!("ERR {e}"))
    }

    #[test]
    fn table_answers_the_eight_families_of_set_r() {
        assert_eq!(t(json!({"op": "count", "where": {"column": 5, "op": ">", "value": 2692}}), LS), "5");
        assert_eq!(t(json!({"op": "sum", "column": 5, "rows": ["db.log", "boot.log"]}), LS), "9962");
        assert_eq!(t(json!({"op": "sum", "column": 1, "rows": ["boot.log", "debug.log"]}), WC), "611");
        assert_eq!(t(json!({"op": "argmax", "column": 1}), WC), "db.log");
        assert_eq!(t(json!({"op": "get", "column": "Avail", "rows": ["/data"]}), DF), "168");
        assert_eq!(t(json!({"op": "sum", "column": "Used", "rows": ["/", "/var"]}), DF), "110");
        assert_eq!(t(json!({"op": "diff", "column": 1, "rows": ["/opt/app", "/srv/www"]}), DU), "52765");
        assert_eq!(t(json!({"op": "count", "where": {"column": "USER", "op": "=", "value": "postgres"}}), PS), "2");
    }

    #[test]
    fn table_reads_headers_totals_and_reports_mistakes() {
        let df = Table::parse(DF).unwrap();
        assert_eq!(df.header.as_ref().unwrap().last().unwrap(), "Mounted on");
        assert_eq!(Table::parse(WC).unwrap().rows.len(), 4, "the total line is not a row");
        assert_eq!(t(json!({"op": "mean", "column": 1}), WC), "356.25");
        assert_eq!(t(json!({"op": "count", "where": [{"column": "USER", "value": "root"}, {"column": 3, "op": "=", "value": "nginx"}]}), PS), "1");
        assert_eq!(t(json!({"op": "get", "column": "Use%", "rows": ["/"]}), DF), "34");
        assert_eq!(t(json!({"op": "get", "column": "Size", "rows": ["/home"]}), DF), "ERR no row named /home");
        assert_eq!(t(json!({"op": "sum", "column": "Free", "rows": ["/"]}), DF).starts_with("ERR no column named Free"), true);
        assert_eq!(t(json!({"op": "get", "column": 1}), PS), "ERR 9 rows pass; get reads one");
        assert_eq!(t(json!({"op": "sum", "column": 1}), PS), "ERR root (row nginx) is not a number");
        // a stray space in what the model writes does not change the answer
        assert_eq!(t(json!({"op": "count", "where": {"column": "USER", "op": "=", "value": " anna"}}), PS), "1");
        assert_eq!(t(json!({"op": "get", "column": "Avail", "rows": [" /data "]}), DF), "168");
    }

    const GNU_TAR: &str = "Usage: tar [OPTION...] [FILE]...
GNU 'tar' saves many files together into a single tape or disk archive, and can
restore individual files from the archive.

Examples:
  tar -cf archive.tar foo bar  # Create archive.tar from files foo and bar.
  tar -xf archive.tar          # Extract all files from archive.tar.

 Main operation mode:

  -A, --catenate, --concatenate   append tar files to an archive
  -c, --create               create a new archive
  -t, --list                 list the contents of an archive
  -x, --extract, --get       extract files from an archive

 Device selection and switching:

  -f, --file=ARCHIVE         use archive file or device ARCHIVE
 Compression options:

  -a, --auto-compress        use archive suffix to determine the compression
                             program
  -j, --bzip2                filter the archive through bzip2
  -z, --gzip, --gunzip, --ungzip   filter the archive through gzip
  -C, --directory=DIR        change to directory DIR
";

    #[test]
    fn help_reads_a_gnu_help_and_finds_the_options_asked_for() {
        let h = HelpText::parse(GNU_TAR);
        assert_eq!(h.usage, vec!["tar [OPTION...] [FILE]..."]);
        assert_eq!(h.options.len(), 9, "{:#?}", h.options);
        assert_eq!(h.options[5], HelpOption { spec: "-a, --auto-compress".into(), desc: "use archive suffix to determine the compression program".into() }, "a wrapped description stays with its option");
        let r = help(&json!({"command": "tar", "find": ["extract", "gzip", "directory"]}), GNU_TAR).unwrap();
        assert!(r.contains("usage: tar [OPTION...] [FILE]..."), "{r}");
        assert!(r.contains("-x, --extract, --get  extract files from an archive"), "{r}");
        assert!(r.contains("-z, --gzip, --gunzip, --ungzip  filter the archive through gzip"), "{r}");
        assert!(r.contains("-C, --directory=DIR  change to directory DIR"), "{r}");
        assert!(!r.contains("--bzip2"), "an option that mentions none of the words is left out: {r}");
        // a word finds the start of a word only: zip is not gzip
        let z = help(&json!({"command": "tar", "find": ["zip"]}), GNU_TAR).unwrap();
        assert!(z.contains("no option mentions zip") && z.contains("options: -A --catenate"), "{z}");
        // an option name finds its entry
        let x = help(&json!({"command": "tar", "find": ["-C"]}), GNU_TAR).unwrap();
        assert!(x.contains("-C, --directory=DIR"), "{x}");
        assert!(help(&json!({"command": "x"}), "nothing here\njust words").is_err());
    }

    const INDEX: &str = "gzip (1)             - compress or expand files
gunzip (1)           - compress or expand files
zip (1)              - package and compress (archive) files
tar (1)              - an archiving utility
printf (3)           - formatted output conversion
printf (1)           - format and print data
find (1)             - search for files in a directory hierarchy
grep (1)             - print lines that match patterns
wc (1)               - print newline, word, and byte counts for each file
not an index line
";

    #[test]
    fn help_without_a_command_looks_one_up_by_its_description() {
        assert_eq!(index_line("gzip, gunzip (1)   - compress or expand files"), Some(("gzip".into(), "1".into(), "compress or expand files".into())));
        assert_eq!(index_line("tar - an archiving utility"), Some(("tar".into(), String::new(), "an archiving utility".into())));
        assert_eq!(index_line("not an index line"), None);
        let ix = HelpIndex::parse(INDEX);
        let r = apropos(&json!({"find": ["compress", "files"]}), &ix).unwrap();
        let lines: Vec<&str> = r.lines().collect();
        assert_eq!(lines[0], "commands for compress, files:", "{r}");
        assert_eq!(lines[1], "  gzip - compress or expand files", "both words, the shorter line, index order: {r}");
        assert_eq!(lines[2], "  gunzip - compress or expand files", "{r}");
        assert_eq!(lines[3], "  zip - package and compress (archive) files", "{r}");
        // the rare word decides: `count` is only in wc's line
        let w = apropos(&json!({"find": "count the words of a file"}), &ix).unwrap();
        assert_eq!(w.lines().nth(1), Some("  wc - print newline, word, and byte counts for each file"), "{w}");
        // a man -k listing gives the command sections only: printf (3) is a function
        let p = apropos(&json!({"find": ["printf"]}), &ix).unwrap();
        assert_eq!(p.matches("printf - ").count(), 1, "{p}");
        assert!(p.contains("printf - format and print data"), "{p}");
        // nothing found is said, not an error
        assert_eq!(apropos(&json!({"find": ["teleport"]}), &ix).unwrap(), "no command matches teleport");
        assert!(apropos(&json!({}), &ix).is_err(), "no words, no command: an error the model reads");
        // the tool: no command means a search over the given index
        let c = call("help", &json!({"find": ["search", "directory"]}), INDEX).unwrap();
        assert!(c.contains("find - search for files in a directory hierarchy"), "{c}");
        let c2 = call("help", &json!({"command": "", "find": ["patterns"]}), INDEX).unwrap();
        assert!(c2.contains("grep - print lines that match patterns"), "{c2}");
    }

    /// A help corpus line: `{"name", "man", "help"}`.
    fn corpus_line(name: &str, man: &str, help: &str) -> String {
        json!({"name": name, "man": man, "help": help}).to_string()
    }

    fn page(name: &str, what: &str, description: &str, options: &str) -> String {
        format!(
            "{up}(1)            General Commands Manual            {up}(1)\n\nNAME\n       {name} - {what}\n\nSYNOPSIS\n       {name} [OPTION]... FILE...\n\nDESCRIPTION\n       {description}\n\nOPTIONS\n{options}\n",
            up = name.to_uppercase()
        )
    }

    #[test]
    fn help_search_reads_the_whole_page_of_a_corpus() {
        let corpus = [
            corpus_line(
                "btrfs-send",
                &page(
                    "btrfs-send",
                    "generate  a stream of changes between two subvolume snap\u{2010}\n       shots",
                    "This command will generate a stream of instructions that describe changes between two subvolume snapshots.",
                    "       -f <outfile>\n              output is normally written to standard output so it can be piped to receive;\n              use this option to write it to a file instead.\n",
                ),
                "",
            ),
            corpus_line(
                "cmp",
                &page(
                    "cmp",
                    "compare two files byte by byte",
                    "Compare two files byte by byte. The optional SKIP1 and SKIP2 specify the number of bytes to skip.",
                    "       -s, --quiet, --silent\n              suppress all normal output\n       -l, --verbose\n              output byte numbers and differing byte values\n",
                ),
                "",
            ),
            corpus_line(
                "diff",
                &page("diff", "compare files line by line", "Compare FILES line by line.", "       -q, --brief\n              report only when files differ\n"),
                "",
            ),
            corpus_line(
                "curl",
                &page(
                    "curl",
                    "transfer a URL",
                    "curl is a tool for transferring data from or to a server using URLs.",
                    "       -L, --location\n              If the server reports that the requested page has moved to a\n              different location (3XX response code), redo the request on\n              the new place: follow redirects.\n",
                ),
                "",
            ),
            corpus_line("nopage", "", "Usage: nopage [options]\n  -x  do it\n"),
        ]
        .join("\n");
        let ix = HelpIndex::parse(&corpus);
        assert_eq!(ix.entries.len(), 4, "a command with no NAME line is left out");
        let names = |find: &str| -> Vec<String> {
            apropos(&json!({"find": find}), &ix).unwrap().lines().skip(1).map(|l| l.trim().split(" - ").next().unwrap().to_string()).collect()
        };
        // a man page's hyphenated NAME line is one line again, and shown whole
        let s = apropos(&json!({"find": "send a subvolume snapshot to a file instead of stdout"}), &ix).unwrap();
        assert!(s.starts_with("commands for send a subvolume snapshot to a file instead of stdout:\n"), "{s}");
        assert!(s.contains("  btrfs-send - generate a stream of changes between two subvolume snapshots"), "{s}");
        assert_eq!(names("send a subvolume snapshot to a file instead of stdout")[0], "btrfs-send");
        // words only an option's description has find the command: follow redirects is curl's -L (in an index this
        // small `and` is a rare word, in a real one it is in every page, so the queries here leave such words out)
        assert_eq!(names("follow redirects")[0], "curl");
        assert_eq!(names("request a page, follow its redirects")[0], "curl");
        // the NAME line weighs most: `byte by byte` is cmp's, `line by line` diff's
        assert_eq!(names("compare two files byte by byte")[0], "cmp");
        assert_eq!(names("compare files line by line")[0], "diff");
        assert_eq!(names("compare files but print nothing, only the exit status: suppress the output")[0], "cmp");
        // the tool reads the corpus given as its input
        let c = call("help", &json!({"find": "follow redirects"}), &corpus).unwrap();
        assert!(c.lines().nth(1).is_some_and(|l| l.starts_with("  curl - transfer a URL")), "{c}");
    }

    #[test]
    fn search_words_and_hyphenated_breaks() {
        assert_eq!(join_breaks("snap\u{2010}\n       shots and com-\n  mands\nend"), "snapshots and commands\nend");
        assert_eq!(search_words("Snapshots of C++ files, x86-64!"), vec!["snapshot", "of", "c++", "file", "x86", "64"]);
        assert_eq!(name_line(&page("gzip", "compress or expand files", "", ""), "gzip").as_deref(), Some("compress or expand files"));
        let two = "NAME\n       bzip2, bunzip2 - a block-sorting file compressor\n       bzcat - decompresses files to stdout\n\nSYNOPSIS\n";
        assert_eq!(name_line(two, "bzcat").as_deref(), Some("decompresses files to stdout"));
        assert_eq!(name_line(two, "bunzip2").as_deref(), Some("a block-sorting file compressor"));
        assert_eq!(name_line(two, "other").as_deref(), Some("a block-sorting file compressor"), "else the first");
        assert!(command_section("1") && command_section("8") && command_section("1ssl") && command_section(""));
        assert!(!command_section("3") && !command_section("5"));
    }

    #[test]
    fn help_reads_a_man_page_with_bold_and_underline() {
        // `man -P cat` with no terminal: bold is c\bc, underline _\bc
        let b = |w: &str| w.chars().map(|c| format!("{c}\u{8}{c}")).collect::<String>();
        let u = |w: &str| w.chars().map(|c| format!("_\u{8}{c}")).collect::<String>();
        let page = format!(
            "TAR(1)          General Commands Manual          TAR(1)\n\n{}\n     {} - manipulate tape archives\n\n{}\n     {} {{{}}} [{}] [{}]\n\n{}\n     {}      Create a new archive containing the specified items.\n     {}      Extract to disk from the archive.  If a file with the same name\n             appears more than once in the archive, each copy will be\n             extracted.\n\n     {} {}\n             Change directories after opening the archive.\n",
            b("NAME"), b("tar"), b("SYNOPSIS"), b("tar"), b("-c"), u("options"), u("files"), b("DESCRIPTION"), b("-c"), b("-x"), b("-C"), u("directory")
        );
        let h = HelpText::parse(&page);
        assert_eq!(h.what.as_deref(), Some("tar - manipulate tape archives"));
        assert_eq!(h.usage, vec!["tar {-c} [options] [files]"]);
        assert_eq!(h.options.len(), 3, "{:#?}", h.options);
        assert!(h.options[1].desc.ends_with("each copy will be extracted."), "{:#?}", h.options);
        assert_eq!(h.options[2].spec, "-C directory");
        let r = help(&json!({"command": "tar", "find": ["extract", "directories"]}), &page).unwrap();
        assert!(r.starts_with("tar - manipulate tape archives\nusage: tar {-c} [options] [files]\noptions with extract, directories:"), "{r}");
        assert!(r.contains("-x  Extract to disk from the archive.\n") && r.contains("-C directory  Change directories"), "{r}");
    }

    #[test]
    fn help_runs_nothing_but_a_command_name() {
        for bad in ["", "rm -rf /", "a;b", "../x", "/bin/ls", "$(id)", "x|y", "-n"] {
            assert!(help_text(bad).unwrap_err().contains("not a command name"), "{bad:?}");
        }
        assert!(command_name_ok("tar") && command_name_ok("7z") && command_name_ok("git-lfs") && command_name_ok("python3.12"));
        assert_eq!(call("help", &json!({"command": "tar", "find": ["gzip"]}), GNU_TAR).unwrap().lines().last().unwrap().trim_start().starts_with("-z"), true);
    }

    #[test]
    fn a_round_runs_built_in_calls_and_leaves_others_to_the_client() {
        let prompt = format!("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n{PS}<|im_end|>\n<|im_start|>assistant\n");
        let turn = "<think>\nA table: count the rows of postgres.\n</think>\n<tool_call>\n{\"name\": \"table\", \"arguments\": \
{\"op\": \"count\", \"where\": {\"column\": \"USER\", \"op\": \"=\", \"value\": \"postgres\"}}}\n</tool_call>";
        let r = round(&prompt, turn).expect("a built-in turn");
        assert_eq!(r.calls[0].2, "2");
        let next = continue_prompt(&prompt, turn, &r);
        assert!(next.ends_with("</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
        // the tool's answer is now the last output
        assert_eq!(last_output(&next), "2");
        assert!(round(&prompt, "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"query\": \"x\"}}\n</tool_call>").is_none());
        assert!(round(&prompt, "The answer is 2.").is_none());
        // a second table call after the result reads the table again, not the result
        let again = round(&next, turn).expect("a built-in turn");
        assert_eq!(again.calls[0].2, "2");
        // nor the error of a failed call
        let miss = "<tool_call>\n{\"name\": \"table\", \"arguments\": {\"op\": \"get\", \"column\": 2, \"rows\": [\"x\"]}}\n</tool_call>";
        let failed = round(&prompt, miss).unwrap();
        assert_eq!(failed.calls[0].2, "error: no row named x");
        let after = continue_prompt(&prompt, miss, &failed);
        assert_eq!(round(&after, turn).unwrap().calls[0].2, "2");
        let bad = round(&prompt, "<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expression\": \"1/0\"}}\n</tool_call>").unwrap();
        assert_eq!(bad.calls[0].2, "error: division by zero");
        assert_eq!(descriptions().len(), 3);
    }
}

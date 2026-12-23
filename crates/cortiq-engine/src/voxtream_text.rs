//! VoXtream3 text front end: text -> one 7-stream row per phoneme,
//! `[root, stress, length, punct, end of word, tone, mark]`.
//!
//! English follows the reference exactly: its normalizer (numbers, clock
//! times, currency, abbreviations, symbols), espeak-ng `en-us` on the pieces
//! between punctuation, the punctuation glued back and hung on the last
//! phoneme of its word. The other espeak-ng languages take the reference's
//! multilingual normalizer and read whole clauses, cut back into words where
//! espeak-ng's word count disagrees (`project_words`). Not ported: Russian
//! number spelling with case agreement and RUAccent (Russian takes the stress
//! where espeak-ng puts it, the reference's own fallback), and the languages
//! with a front end of their own (ar, cmn, he, ja, mn, mt, my, th, yue).
//!
//! espeak-ng is opened at run time: `CMF_ESPEAK_LIB` (library path) and
//! `CMF_ESPEAK_DATA` (its `espeak-ng-data` folder), else the system library.

use crate::voxtream::prov;
use cortiq_core::CmfModel;
use fancy_regex::{Captures, Regex};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};
use unicode_normalization::UnicodeNormalization;

pub const STREAMS: usize = 7;
const ROOT_UNK: u32 = 3;
const STRESS_MARKS: &str = "ˈˌˊ";
const ESPEAK_STRESS: &str = "ˈˌ";
const RU_STRESS: char = 'ˊ';
const TONE_LETTERS: &str = "˥˦˧˨˩";
const GLOTTAL: char = 'ˀ';
const TIE: char = '\u{361}';
const LENGTH: char = 'ː';
const PUNCT: &str = ".,?!";

fn re(p: &str) -> Regex {
    Regex::new(p).unwrap_or_else(|e| panic!("voxtream_text regex {p:?}: {e}"))
}

fn sub(r: &Regex, text: &str, rep: &str) -> String {
    r.replace_all(text, rep).into_owned()
}

fn sub_fn(r: &Regex, text: &str, f: impl Fn(&Captures) -> String) -> String {
    r.replace_all(text, |c: &Captures| f(c)).into_owned()
}

// ───────────────────────────── espeak-ng ─────────────────────────────

#[repr(C)]
struct VoiceSpec {
    name: *const c_char,
    languages: *const c_char,
    identifier: *const c_char,
    gender: u8,
    age: u8,
    variant: u8,
    xx1: u8,
    score: c_int,
    spare: *mut c_void,
}

type InitFn = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type VoiceByNameFn = unsafe extern "C" fn(*const c_char) -> c_int;
type VoiceByPropsFn = unsafe extern "C" fn(*mut VoiceSpec) -> c_int;
type TextToPhonemesFn = unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

struct Espeak {
    _lib: libloading::Library,
    by_name: VoiceByNameFn,
    by_props: VoiceByPropsFn,
    to_phonemes: TextToPhonemesFn,
    voice: Option<String>,
    cache: HashMap<(String, String), String>,
}

// The library is used under the mutex only.
unsafe impl Send for Espeak {}

fn lib_candidates() -> Vec<String> {
    if let Ok(p) = std::env::var("CMF_ESPEAK_LIB") {
        return vec![p];
    }
    let mut v: Vec<&str> = Vec::new();
    if cfg!(target_os = "macos") {
        v.extend(["/opt/homebrew/lib/libespeak-ng.dylib", "/usr/local/lib/libespeak-ng.dylib", "libespeak-ng.1.dylib", "libespeak-ng.dylib"]);
    } else if cfg!(windows) {
        v.extend(["libespeak-ng.dll", "C:\\Program Files\\eSpeak NG\\libespeak-ng.dll", "C:\\Program Files (x86)\\eSpeak NG\\libespeak-ng.dll"]);
    } else {
        v.extend(["libespeak-ng.so.1", "libespeak-ng.so", "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1", "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1", "/usr/local/lib/libespeak-ng.so.1"]);
    }
    v.into_iter().map(String::from).collect()
}

impl Espeak {
    fn open() -> Result<Espeak, String> {
        // Why the library that was named does not open; the usual places are simply empty.
        let mut why = String::new();
        for path in lib_candidates() {
            // SAFETY: loading a C library; its initializers are espeak-ng's own.
            match unsafe { libloading::Library::new(&path) } {
                Ok(lib) => return Self::init(lib),
                Err(e) if std::env::var_os("CMF_ESPEAK_LIB").is_some() => why = format!(": {path}: {e}"),
                Err(_) => {}
            }
        }
        let install = if cfg!(target_os = "macos") {
            "brew install espeak-ng"
        } else if cfg!(windows) {
            "winget install eSpeak-NG.eSpeak-NG"
        } else {
            "sudo apt install espeak-ng"
        };
        Err(format!(
            "voxtream: espeak-ng not found. Install it with `{install}`, or set CMF_ESPEAK_LIB to libespeak-ng and CMF_ESPEAK_DATA to its espeak-ng-data{why}"
        ))
    }

    fn init(lib: libloading::Library) -> Result<Espeak, String> {
        // SAFETY: the signatures are those of speak_lib.h.
        unsafe {
            let init: InitFn = *lib.get(b"espeak_Initialize\0").map_err(|e| e.to_string())?;
            let by_name: VoiceByNameFn = *lib.get(b"espeak_SetVoiceByName\0").map_err(|e| e.to_string())?;
            let by_props: VoiceByPropsFn = *lib.get(b"espeak_SetVoiceByProperties\0").map_err(|e| e.to_string())?;
            let to_phonemes: TextToPhonemesFn = *lib.get(b"espeak_TextToPhonemes\0").map_err(|e| e.to_string())?;
            let data = std::env::var("CMF_ESPEAK_DATA").ok().map(|d| CString::new(d).unwrap_or_default());
            // 2 = AUDIO_OUTPUT_SYNCHRONOUS: nothing is played
            let rate = init(2, 0, data.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()), 0);
            if rate <= 0 {
                return Err("voxtream: espeak_Initialize failed (espeak-ng-data not found? set CMF_ESPEAK_DATA)".into());
            }
            Ok(Espeak { _lib: lib, by_name, by_props, to_phonemes, voice: None, cache: HashMap::new() })
        }
    }

    fn set_voice(&mut self, voice: &str) -> Result<(), String> {
        if self.voice.as_deref() == Some(voice) {
            return Ok(());
        }
        let c = CString::new(voice).map_err(|e| e.to_string())?;
        // SAFETY: valid C strings; the spec outlives the call.
        let ok = unsafe {
            (self.by_name)(c.as_ptr()) == 0 || {
                let mut spec = VoiceSpec {
                    name: std::ptr::null(),
                    languages: c.as_ptr(),
                    identifier: std::ptr::null(),
                    gender: 0,
                    age: 0,
                    variant: 0,
                    xx1: 0,
                    score: 0,
                    spare: std::ptr::null_mut(),
                };
                (self.by_props)(&mut spec) == 0
            }
        };
        if !ok {
            self.voice = None;
            return Err(format!("voxtream: espeak-ng has no voice {voice:?}"));
        }
        self.voice = Some(voice.to_string());
        Ok(())
    }

    /// IPA of `text`, "_" between phonemes, a space between words, the
    /// clauses joined by a space (the reference's `text_to_phonemes`).
    fn phonemes(&mut self, text: &str, voice: &str) -> Result<String, String> {
        let key = (voice.to_string(), text.to_string());
        if let Some(hit) = self.cache.get(&key) {
            return Ok(hit.clone());
        }
        self.set_voice(voice)?;
        let c = CString::new(text.replace('\0', " ")).map_err(|e| e.to_string())?;
        let mut ptr: *const c_void = c.as_ptr() as *const c_void;
        let mode = 0x02 | ((b'_' as c_int) << 8);
        let mut clauses = Vec::new();
        while !ptr.is_null() {
            // SAFETY: ptr walks the NUL-terminated buffer `c`; espeak sets it to NULL at the end.
            let out = unsafe { (self.to_phonemes)(&mut ptr, 1, mode) };
            if !out.is_null() {
                clauses.push(unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned());
            }
        }
        let s = clauses.join(" ");
        if self.cache.len() > 100_000 {
            self.cache.clear();
        }
        self.cache.insert(key, s.clone());
        Ok(s)
    }
}

fn espeak() -> &'static Mutex<Result<Espeak, String>> {
    static E: OnceLock<Mutex<Result<Espeak, String>>> = OnceLock::new();
    E.get_or_init(|| Mutex::new(Espeak::open()))
}

fn read(text: &str, voice: &str) -> Result<String, String> {
    let mut g = espeak().lock().map_err(|_| "voxtream: espeak lock poisoned".to_string())?;
    match g.as_mut() {
        Ok(e) => e.phonemes(text, voice),
        Err(e) => Err(e.clone()),
    }
}

// ───────────────────────────── vocabulary ─────────────────────────────

pub struct Vocab {
    roots: HashMap<String, u32>,
    stress: HashMap<char, u32>,
    tones: HashMap<String, u32>,
    marks: Vec<String>,
    punct: HashMap<char, u32>,
}

const MARKS: &[(char, &str)] = &[
    ('ʲ', "palatalized"),
    ('ʰ', "aspirated"),
    ('ʷ', "labialized"),
    ('ˤ', "pharyngealized"),
    ('ʼ', "ejective"),
    ('ˀ', "glottalized"),
    ('\u{303}', "nasalized"),
    ('\u{329}', "syllabic"),
    ('\u{30d}', "syllabic"),
    ('\u{32f}', "non-syllabic"),
    ('\u{325}', "voiceless"),
    ('\u{30a}', "voiceless"),
    ('\u{32a}', "dental"),
    ('\u{33b}', "laminal"),
    ('\u{33a}', "apical"),
    ('\u{31d}', "raised"),
    ('\u{348}', "tense"),
    ('\u{306}', "extra-short"),
];

fn mark_name(c: char) -> Option<&'static str> {
    MARKS.iter().find(|(m, _)| *m == c).map(|(_, n)| *n)
}

fn halved(root: &[char]) -> Vec<char> {
    let mut r = root.to_vec();
    while r.len() >= 2 && r.len() % 2 == 0 {
        let h = r.len() / 2;
        if r[..h] != r[h..] {
            break;
        }
        r.truncate(h);
    }
    r
}

impl Vocab {
    pub fn from_model(model: &CmfModel) -> Result<Vocab, String> {
        Ok(Self::from_json(prov(model)?.get("phoneme_vocab").ok_or("voxtream: no phoneme_vocab")?))
    }

    pub fn from_json(v: &serde_json::Value) -> Vocab {
        let list = |k: &str| -> Vec<String> {
            v.get(k).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default()
        };
        let roots = list("roots").into_iter().enumerate().map(|(i, r)| (r, 5 + i as u32)).collect();
        let tones = list("tones").into_iter().enumerate().map(|(i, r)| (r, 1 + i as u32)).collect();
        let marks = list("marks");
        let cmap = |k: &str, dflt: &[(char, u32)]| -> HashMap<char, u32> {
            match v.get(k).and_then(|x| x.as_object()) {
                Some(o) => o.iter().filter_map(|(s, n)| Some((s.chars().next()?, n.as_u64()? as u32))).collect(),
                None => dflt.iter().copied().collect(),
            }
        };
        let stress = cmap("stress", &[('ˈ', 1), ('ˌ', 2), ('ˊ', 3)]);
        let punct = cmap("punct", &[('.', 1), (',', 2), ('?', 3), ('!', 4)]);
        Vocab { roots, stress, tones, marks, punct }
    }

    /// The row of one phoneme (`PhonemeVocab.row`, extended split).
    pub fn row(&self, phone: &str) -> [u32; STREAMS] {
        let mut row = [0u32; STREAMS];
        row[0] = ROOT_UNK;
        // letters()
        let ph = phone.trim().trim_matches(|c| c == '.' || c == ',');
        let stress = ph.chars().find(|c| STRESS_MARKS.contains(*c));
        let tone: String = if ph.chars().any(|c| TONE_LETTERS.contains(c)) {
            ph.chars().filter(|c| TONE_LETTERS.contains(*c) || *c == GLOTTAL).collect()
        } else {
            String::new()
        };
        let mut names: Vec<&str> = ph.chars().filter(|c| !tone.contains(*c)).filter_map(mark_name).collect();
        names.sort_unstable();
        names.dedup();
        let marks = names.join("+");
        let mut root: String = ph
            .chars()
            .filter(|c| !STRESS_MARKS.contains(*c) && !tone.contains(*c) && mark_name(*c).is_none() && *c != TIE)
            .map(|c| match c {
                'ε' => 'ɛ',
                'g' => 'ɡ',
                c => c,
            })
            .collect();
        while root.contains("ːː") {
            root = root.replace("ːː", "ː");
        }
        // split()
        let (root, length, tone, marks) = if root.trim_matches(LENGTH).is_empty() {
            (phone.trim().chars().filter(|c| !STRESS_MARKS.contains(*c)).collect::<String>(), false, String::new(), String::new())
        } else {
            let mut chars: Vec<char> = root.chars().collect();
            let mut length = false;
            if chars.last() == Some(&LENGTH) {
                chars.pop();
                length = true;
            }
            let half = halved(&chars);
            if half.len() != chars.len() {
                chars = half;
                length = true;
            }
            (chars.into_iter().collect(), length, tone, marks)
        };
        let Some(&id) = self.roots.get(&root) else { return row };
        row[0] = id;
        row[1] = stress.and_then(|s| self.stress.get(&s).copied()).unwrap_or(0);
        row[2] = length as u32;
        row[5] = self.tones.get(&tone).copied().unwrap_or(0);
        row[6] = self.mark_token(&marks);
        row
    }

    fn mark_token(&self, marks: &str) -> u32 {
        if marks.is_empty() {
            return 0;
        }
        if let Some(i) = self.marks.iter().position(|m| m == marks) {
            return 1 + i as u32;
        }
        let alone: Vec<&str> = marks.split('+').collect();
        self.marks.iter().position(|m| alone.contains(&m.as_str())).map_or(0, |i| 1 + i as u32)
    }

    /// The strongest punctuation of a run: ? > ! > . > ,
    fn punct_token(&self, symbols: &str) -> u32 {
        let rank = |c: char| match c {
            '?' => 4,
            '!' => 3,
            '.' => 2,
            ',' => 1,
            _ => 0,
        };
        let mut best = (0u32, 0);
        for c in symbols.chars() {
            let r = rank(c);
            if r > best.1 {
                best = (self.punct.get(&c).copied().unwrap_or(0), r);
            }
        }
        best.0
    }
}

// ───────────────────────────── English numbers (inflect 7.5) ─────────────────────────────

const UNIT: [&str; 10] = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const TEEN: [&str; 10] = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const TEN: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const MILL: [&str; 12] = [" ", " thousand", " million", " billion", " trillion", " quadrillion", " quintillion", " sextillion", " septillion", " octillion", " nonillion", " decillion"];

fn tenfn(t: usize, u: usize, mi: usize) -> String {
    if t != 1 {
        format!("{}{}{}{}", TEN[t], if t > 0 && u > 0 { "-" } else { "" }, UNIT[u], MILL[mi])
    } else {
        format!("{}{}", TEEN[u], MILL[mi])
    }
}

fn hundfn(h: usize, t: usize, u: usize, mi: usize, andword: &str) -> String {
    if h > 0 {
        let and = if t > 0 || u > 0 { format!(" {andword} ") } else { String::new() };
        format!("{} hundred{}{}{}, ", UNIT[h], and, tenfn(t, u, 0), MILL[mi])
    } else if t > 0 || u > 0 {
        format!("{}{}, ", tenfn(t, u, 0), MILL[mi])
    } else {
        String::new()
    }
}

struct NumRe {
    ws_comma: Regex,
    comma_word: Regex,
    ws: Regex,
    ord_suff: Regex,
}

fn num_re() -> &'static NumRe {
    static R: OnceLock<NumRe> = OnceLock::new();
    R.get_or_init(|| NumRe {
        ws_comma: re(r"\s+,"),
        comma_word: re(r", (\S+)\s+\z"),
        ws: re(r"\s+"),
        ord_suff: re(r"(ty|one|two|three|five|eight|nine|twelve)\z"),
    })
}

/// `inflect.number_to_words(num, andword=, zero=, group=)` for an integer
/// string with an optional sign and ordinal suffix ("21st").
fn number_to_words(num: &str, andword: &str, zero: &str, group: u8) -> String {
    let r = num_re();
    let sign = match num.trim_start().chars().next() {
        Some('-') => "minus",
        Some('+') => "plus",
        _ => "",
    };
    let mut num = num.to_string();
    let myord = num.len() >= 2 && ["st", "nd", "rd", "th"].contains(&&num[num.len() - 2..]);
    if myord {
        num.truncate(num.len() - 2);
    }
    let digits: Vec<usize> = num.chars().filter_map(|c| c.to_digit(10).map(|d| d as usize)).collect();
    let digits = if digits.is_empty() { vec![0] } else { digits };
    let mut chunk = if group == 2 {
        let mut s = String::new();
        let mut i = 0;
        while i + 1 < digits.len() {
            let (t, u) = (digits[i], digits[i + 1]);
            s += &if t > 0 {
                format!("{}, ", tenfn(t, u, 0))
            } else if u > 0 {
                format!(" {zero} {}, ", UNIT[u])
            } else {
                format!(" {zero} {zero}, ")
            };
            i += 2;
        }
        if i < digits.len() {
            s += &if digits[i] > 0 { format!("{}, ", UNIT[digits[i]]) } else { format!(" {zero}, ") };
        }
        s
    } else if digits.iter().all(|&d| d == 0) {
        zero.to_string()
    } else {
        let d: Vec<usize> = digits.iter().copied().skip_while(|&x| x == 0).collect();
        if d == [1] {
            "one".to_string()
        } else {
            let full = d.len() / 3;
            if full >= MILL.len() || (d.len() % 3 > 0 && full >= MILL.len()) {
                return num; // beyond decillions: left as digits
            }
            let mut tail = String::new();
            for g in 0..full {
                let i = d.len() - 3 * (g + 1);
                tail = hundfn(d[i], d[i + 1], d[i + 2], g, andword) + &tail;
            }
            let head = match d.len() % 3 {
                2 => format!("{}, ", tenfn(d[0], d[1], full)),
                1 => format!("{}{}, ", UNIT[d[0]], MILL[full]),
                _ => String::new(),
            };
            head + &tail
        }
    };
    if chunk.ends_with(", ") {
        chunk.truncate(chunk.len() - 2);
    }
    chunk = sub(&r.ws_comma, &chunk, ",");
    if group == 0 {
        chunk = sub(&r.comma_word, &chunk, &format!(" {andword} ${{1}}"));
    }
    chunk = sub(&r.ws, &chunk, " ").trim().to_string();
    let mut parts: Vec<String> = chunk.split(", ").map(String::from).collect();
    if myord {
        if let Some(last) = parts.last_mut() {
            let new = r
                .ord_suff
                .replace(last, |c: &Captures| {
                    match &c[1] {
                        "ty" => "tieth",
                        "one" => "first",
                        "two" => "second",
                        "three" => "third",
                        "five" => "fifth",
                        "eight" => "eighth",
                        "nine" => "ninth",
                        _ => "twelfth",
                    }
                    .to_string()
                })
                .into_owned();
            *last = if new == *last { new + "th" } else { new };
        }
    }
    let out = parts.join(", ");
    if sign.is_empty() {
        out
    } else {
        format!("{sign} {out}")
    }
}

/// `str(int(s))` for a signed integer string: no leading zeros, "-0" -> "0".
fn int_str(s: &str) -> String {
    let (neg, digits) = match s.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, s),
    };
    let d = digits.trim_start_matches('0');
    match (neg, d.is_empty()) {
        (_, true) => "0".into(),
        (true, false) => format!("-{d}"),
        (false, false) => d.into(),
    }
}

fn expand_number(m: &str) -> String {
    let s = int_str(m);
    let n: Option<i64> = if s.len() <= 6 { s.parse().ok() } else { None };
    if let Some(n) = n {
        if 1000 < n && n < 3000 {
            if n == 2000 {
                return "two thousand".into();
            }
            if 2000 < n && n < 2010 {
                return format!("two thousand {}", number_to_words(&(n % 100).to_string(), "and", "zero", 0));
            }
            if n % 100 == 0 {
                return format!("{} hundred", number_to_words(&(n / 100).to_string(), "and", "zero", 0));
            }
            return number_to_words(&s, "", "oh", 2).replace(", ", " ");
        }
    }
    number_to_words(&s, "", "zero", 0)
}

// ───────────────────────────── English normalizer ─────────────────────────────

struct EnRe {
    emoji: Regex,
    vs: Regex,
    remove: Regex,
    punct_rules: Vec<(Regex, &'static str)>,
    closing_dash: Regex,
    pause_rules: Vec<(Regex, &'static str)>,
    opening_pause: Regex,
    initial: Regex,
    apostrophe: Regex,
    inner_dot: Regex,
    time: Regex,
    hour: Regex,
    digit_letter: Regex,
    comma_number: Regex,
    currency: Regex,
    decimal: Regex,
    bare_decimal: Regex,
    ordinal: Regex,
    number: Regex,
    abbreviations: Vec<(Regex, &'static str)>,
    caps_word: Regex,
    ws: Regex,
}

const AM_PM: &str = r"([aApP])\.?\s?[mM](?!\w)(?:\.(?=\s+[a-z0-9]))?";
const CLOCK: &str = r"\d{1,2}(?::\d{2})?";

fn en_re() -> &'static EnRe {
    static R: OnceLock<EnRe> = OnceLock::new();
    R.get_or_init(|| {
        let abbr = [
            ("mrs", "misess"),
            ("mr", "mister"),
            ("dr", "doctor"),
            ("st", "saint"),
            ("jr", "junior"),
            ("maj", "major"),
            ("gen", "general"),
            ("drs", "doctors"),
            ("rev", "reverend"),
            ("lt", "lieutenant"),
            ("hon", "honorable"),
            ("sgt", "sergeant"),
            ("capt", "captain"),
            ("esq", "esquire"),
            ("ltd", "limited"),
            ("col", "colonel"),
            ("ft", "fort"),
            ("i.e.", "that is"),
            ("e.g.", "for example"),
            ("hrs", "hours"),
            ("mins", "minutes"),
            ("ms", "milliseconds"),
        ];
        EnRe {
            emoji: re(r"\p{Emoji_Presentation}"),
            vs: re("[\u{FE0F}\u{200D}]"),
            remove: re(r#"["“”„«»《》⟨⟩()\[\]{}<>*#•†‡‖§·・`¡¿|~]"#),
            punct_rules: vec![
                (re(r"\.{2,}"), ", "),
                (re(r"(?<!\d):(?!\d)"), ","),
                (re(r";"), ","),
                (re(r"\s*-{2,}\s*"), " - "),
                (re(&format!(r"(?<![\d:])({CLOCK}(?:\s*{AM_PM}\.?)?)\s*-\s*(?={CLOCK}\s*{AM_PM})")), "${1} to "),
                (re(r"(?<![\d:])(\d{1,2}:\d{2})\s*-\s*(?=\d{1,2}:\d{2}(?!\d))"), "${1} to "),
                (re(r"\s*-\s*(?=[.!?](?!\d))"), ""),
            ],
            closing_dash: re(r"\s*-+\s*$"),
            pause_rules: vec![
                (re(r"(?<!\w)-(?!\.?\d)|(?<!\w)-(?=\d{1,2}(?::\d|\s*[aApP]\.?[mM](?!\w)))|-(?!\w|\.\d)"), ", "),
                (re(r"([!?])[!?]+"), "${1}"),
                (re(r"\s+([,!?]|\.(?!\d))"), "${1}"),
                (re(r"([.,!?])(?:\s*(?:,|\.(?!\d)))+"), "${1}"),
            ],
            opening_pause: re(r"^\s*,\s*"),
            initial: re(r"(?:(?<=\s)|^)([A-Z])\.\s*"),
            apostrophe: re(r"(?<![A-Za-z])[']|['](?![A-Za-z])"),
            inner_dot: re(r"([A-Za-z]{2,})\.([A-Za-z]{2,})"),
            time: re(&format!(r"\b((0?[0-9])|(1[0-1])|(1[2-9])|(2[0-3])):([0-5][0-9])(?:\s*{AM_PM})?(?!\w)")),
            hour: re(&format!(r"(?<![\d:.])\b(1[0-2]|0?[1-9])\s*{AM_PM}")),
            digit_letter: re(r"(?<=\d)(?!(?:st|nd|rd|th)\b)(?=[A-Za-z])"),
            comma_number: re(r"([0-9][0-9\,]+[0-9])"),
            currency: re(r"(£|\$|¥)([0-9\,\.]*[0-9]+)"),
            decimal: re(r"([0-9]+\.[0-9]+)"),
            bare_decimal: re(r"(?:(?<!\w)-)?(?<![\w.])\.([0-9]+)"),
            ordinal: re(r"[0-9]+(st|nd|rd|th)\b"),
            number: re(r"(?:(?<!\w)-)?[0-9]+"),
            abbreviations: abbr
                .iter()
                .map(|(k, v)| {
                    let key = k.trim_end_matches('.');
                    (re(&format!(r"(?i)\b{}\.?(?=\W|$)", fancy_regex::escape(key))), *v)
                })
                .collect(),
            caps_word: re(r"\b[A-Za-z][A-Za-z0-9]*\b"),
            ws: re(r"\s+"),
        }
    })
}

fn en_char_fold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '。' => out.push('.'),
            '？' => out.push('?'),
            '！' => out.push('!'),
            '、' | '，' | '،' => out.push(','),
            '：' => out.push(':'),
            '；' => out.push(';'),
            '…' => out.push_str("..."),
            '‥' => out.push_str(".."),
            '‘' | '’' | '‚' | '‛' => out.push('\''),
            '—' | '–' | '―' | '‒' | '‑' | '−' | '־' => out.push('-'),
            '′' | '″' | '\\' | '_' => out.push(' '),
            'ー' => {}
            c => out.push(c),
        }
    }
    out
}

fn currency(sym: &str, value: &str) -> String {
    let (one, many, cent, cents): (Option<&str>, &str, Option<&str>, &str) = match sym {
        "$" => (Some("dollar"), "dollars", Some("cent"), "cents"),
        "£" => (Some("pound sterling"), "pounds sterling", Some("penny"), "pence"),
        _ => (None, "yen", None, "sen"),
    };
    let clean = value.replace(',', "");
    let parts: Vec<&str> = clean.split('.').collect();
    if parts.len() > 2 {
        return format!("{value} {many}");
    }
    let mut text = Vec::new();
    let integer = int_str(if parts[0].is_empty() { "0" } else { parts[0] });
    if integer != "0" {
        let unit = if integer == "1" { one.unwrap_or(many) } else { many };
        text.push(format!("{integer} {unit}"));
    }
    if parts.len() > 1 && !parts[1].is_empty() {
        let fraction = int_str(parts[1]);
        if fraction != "0" {
            // inflection.get(fraction / 100): only exactly 1 is the singular
            let unit = if fraction == "1" { cent.unwrap_or(cents) } else { cents };
            text.push(format!("{fraction} {unit}"));
        }
    }
    if text.is_empty() {
        return format!("zero {many}");
    }
    text.join(" ")
}

/// `english_normalizer(text, strip_edges=True)`.
pub fn english_normalizer(text: &str) -> String {
    let r = en_re();
    // remove_emojis
    let mut t = sub(&r.emoji, text, "");
    t = sub(&r.vs, &t, "");
    // punct_norm / clean_punct
    t = en_char_fold(&t);
    t = sub(&r.remove, &t, "");
    for (p, rep) in &r.punct_rules {
        t = sub(p, &t, rep);
    }
    t = sub(&r.closing_dash, &t, "");
    for (p, rep) in &r.pause_rules {
        t = sub(p, &t, rep);
    }
    t = sub(&r.opening_pause, &t, "");
    t = sub(&r.initial, &t, "${1} ");
    t = sub(&r.apostrophe, &t, "");
    t = sub(&r.inner_dot, &t, "${1} ${2}");
    // expand_time_english
    t = sub_fn(&r.time, &t, |c| {
        let mut hour: i64 = c[1].parse().unwrap_or(0);
        let mut past_noon = hour >= 12;
        if hour > 12 {
            hour -= 12;
        } else if hour == 0 {
            hour = 12;
            past_noon = true;
        }
        let mut out = vec![number_to_words(&hour.to_string(), "and", "zero", 0)];
        let minute: i64 = c[6].parse().unwrap_or(0);
        if minute > 0 {
            if minute < 10 {
                out.push("oh".into());
            }
            out.push(number_to_words(&minute.to_string(), "and", "zero", 0));
        }
        match c.get(7) {
            Some(ap) => out.push(format!("{} m", ap.as_str().to_lowercase())),
            None => out.push(if past_noon { "p m" } else { "a m" }.into()),
        }
        out.join(" ")
    });
    t = sub_fn(&r.hour, &t, |c| format!("{} {} m", number_to_words(&int_str(&c[1]), "and", "zero", 0), c[2].to_lowercase()));
    t = t.replace(':', ", ");
    // normalize_numbers
    t = sub(&r.digit_letter, &t, " ");
    t = sub_fn(&r.comma_number, &t, |c| c[1].replace(',', ""));
    t = sub_fn(&r.currency, &t, |c| currency(&c[1], &c[2]));
    t = sub_fn(&r.decimal, &t, |c| c[1].replace('.', " point "));
    t = sub_fn(&r.bare_decimal, &t, |c| format!("{}point {}", if c[0].starts_with('-') { "minus " } else { "" }, &c[1]));
    t = sub_fn(&r.ordinal, &t, |c| number_to_words(&c[0], "and", "zero", 0));
    t = sub_fn(&r.number, &t, |c| expand_number(&c[0]));
    for (p, rep) in &r.abbreviations {
        t = sub(p, &t, rep);
    }
    t = sub_fn(&r.caps_word, &t, |c| {
        let w = &c[0];
        let has_alpha = w.chars().any(|ch| ch.is_alphabetic());
        let upper = w.chars().any(|ch| ch.is_uppercase()) && !w.chars().any(|ch| ch.is_lowercase());
        if (has_alpha && upper) || w.chars().count() <= 1 {
            return w.to_string();
        }
        let mut it = w.chars();
        let first = it.next().unwrap();
        std::iter::once(first).chain(it.flat_map(|ch| ch.to_lowercase())).collect()
    });
    t = t.replace('&', " and ").replace('%', " percent ").replace('+', " plus ").replace('=', " equals ");
    t = t.replace('$', " dollar ").replace('/', " slash ").replace('@', " at ");
    sub(&r.ws, &t, " ").trim().to_string()
}

// ───────────────────────────── English phonemes ─────────────────────────────

#[derive(Clone, Copy, PartialEq)]
enum Pos {
    Begin,
    End,
    Middle,
}

fn en_phonemize(text: &str) -> Result<String, String> {
    static PUNC: OnceLock<Regex> = OnceLock::new();
    static FLAG: OnceLock<Regex> = OnceLock::new();
    let punc = PUNC.get_or_init(|| re(r#"(\s*[;:,.!?¡¿—…"«»“”]+\s*)+"#));
    let flag = FLAG.get_or_init(|| re(r"\(.+?\)"));
    let text = text.trim();
    let found: Vec<String> = punc.find_iter(text).filter_map(|m| m.ok()).map(|m| m.as_str().to_string()).collect();
    let (chunks, puncs): (Vec<String>, Vec<(String, Pos)>) = if found.is_empty() {
        (vec![text.to_string()], vec![])
    } else if found.len() == 1 && found[0] == text {
        (vec![], vec![(text.to_string(), Pos::Begin)])
    } else {
        let last = found.len() - 1;
        let puncs: Vec<(String, Pos)> = found
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let pos = if i == 0 && text.starts_with(m.as_str()) {
                    Pos::Begin
                } else if i == last && text.ends_with(m.as_str()) {
                    Pos::End
                } else {
                    Pos::Middle
                };
                (m.clone(), pos)
            })
            .collect();
        let mut chunks = Vec::new();
        let mut rest = text.to_string();
        for (i, (p, _)) in puncs.iter().enumerate() {
            let (prefix, suffix) = match rest.find(p.as_str()) {
                Some(at) => (rest[..at].to_string(), rest[at + p.len()..].to_string()),
                None => (rest.clone(), String::new()),
            };
            rest = suffix;
            if !prefix.is_empty() {
                chunks.push(prefix);
            }
            if i == last && !rest.is_empty() {
                chunks.push(rest.clone());
            }
        }
        (chunks, puncs)
    };
    let mut ph = std::collections::VecDeque::new();
    for c in &chunks {
        let raw = read(c, "en-us")?;
        let mut s = String::new();
        for line in raw.split('\n') {
            s += sub(flag, line.trim(), "").trim();
        }
        ph.push_back(s.replace('_', "|"));
    }
    // Punctuation.restore
    let mut out: Vec<String> = Vec::new();
    for (k, (p, pos)) in puncs.iter().enumerate() {
        if ph.is_empty() {
            out.push(puncs[k..].iter().map(|x| x.0.as_str()).collect());
            ph.clear();
            break;
        }
        match pos {
            Pos::Begin => ph[0] = format!("{p}{}", ph[0]),
            Pos::End => {
                let a = ph.pop_front().unwrap();
                out.push(a + p);
            }
            Pos::Middle => {
                if ph.len() == 1 {
                    ph[0] += p;
                } else {
                    let a = ph.pop_front().unwrap();
                    let b = ph.pop_front().unwrap();
                    ph.push_front(a + p + &b);
                }
            }
        }
    }
    out.extend(ph);
    Ok(out.into_iter().next().unwrap_or_default())
}

type Words = Vec<(Vec<String>, String)>;

fn english_words(text: &str) -> Result<Words, String> {
    let norm = english_normalizer(text);
    let phonemes = en_phonemize(&norm)?;
    let mut words = Vec::new();
    for word in phonemes.split_whitespace() {
        let mut phones: Vec<String> = word.split('|').filter(|p| !p.is_empty()).map(String::from).collect();
        if phones.is_empty() {
            continue;
        }
        let mut last = phones.pop().unwrap();
        let mut symbols = String::new();
        while let Some(c) = last.chars().last().filter(|c| PUNCT.contains(*c)) {
            symbols.insert(0, c);
            last.pop();
        }
        if !last.is_empty() {
            phones.push(last);
        }
        words.push((phones, symbols));
    }
    Ok(words)
}

// ───────────────────────────── other espeak languages ─────────────────────────────

struct MlRe {
    control: Regex,
    emoji: Regex,
    rules: Vec<(Regex, &'static str)>,
    initial: Regex,
    inner_dot: Regex,
    closing_dash: Regex,
    pause_rules: Vec<(Regex, &'static str)>,
    loose_apostrophe: Regex,
    word: Regex,
    ws: Regex,
    grouped: Regex,
    opening_pause: Regex,
    stray_joiner: Regex,
    ca_dot: Regex,
    flag: Regex,
    plain_word: Regex,
}

fn ml_re() -> &'static MlRe {
    static R: OnceLock<MlRe> = OnceLock::new();
    R.get_or_init(|| MlRe {
        control: re(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]"),
        emoji: re(r"[\p{Extended_Pictographic}\p{Emoji_Presentation}]"),
        rules: vec![
            (re(r"\.{2,}"), ", "),
            (re(r"(?<=\d):(?=\d)"), " "),
            (re(r":"), ","),
            (re(r";"), ","),
            (re(r"\s*-{2,}\s*"), " - "),
            (re(r"(?<=\d)\s*-\s*(?=\d)"), " "),
            (re(r"\s*-\s*(?=[.!?](?!\d))"), ""),
        ],
        initial: re(r"(?:(?<=\s)|^)(\p{Lu})\.\s*(?=\p{L})"),
        inner_dot: re(r"(\p{L}{2,})\.(?=\p{Ll}{2,})"),
        closing_dash: re(r"\s*-+\s*$"),
        pause_rules: vec![
            (re(r"(?<!\w)-(?!\d)|-(?!\w)"), ", "),
            (re(r"([!?])[!?]+"), "${1}"),
            (re(r"\s+([,!?]|\.(?!\d))"), "${1}"),
            (re(r"([.,!?])(?:\s*(?:,(?!\d)|\.(?!\d)))+"), "${1}"),
            (re(r"([,.])(?=[^\s\d.,!?'\-])"), "${1} "),
            (re(r"([!?])(?=[^\s.,!?'\-])"), "${1} "),
            (re(r"(?<=[^\s\d])([,.])(?=\d)"), "${1} "),
        ],
        loose_apostrophe: re(r"(?<!\p{L})'|'(?!\p{L})"),
        word: re(r"(?<![\p{Lu}\p{Ll}\p{N}])[\p{Lu}\p{Ll}][\p{Lu}\p{Ll}\p{N}]*"),
        ws: re(r"\s+"),
        grouped: re(r"(?<![\d.,])(\d{1,3})((?: \d{3})+)(?![\d])"),
        opening_pause: re(r"^(?:\s*(?:[,!?]|\.(?!\d)))+\s*"),
        stray_joiner: re(r"(?<!\p{L}|\p{M})[\x{200c}\x{200d}]+|[\x{200c}\x{200d}]+(?!\p{L})"),
        ca_dot: re(r"(?<=[lL])[·\x{387}](?=[lL])"),
        flag: re(r"(?i)\(([a-z]{2,3}(?:-[a-z0-9-]+)?)\)"),
        plain_word: re(r"^[^\W\d_]+(?:['\-][^\W\d_]+)*$"),
    })
}

const JOINER_LANGS: &[&str] = &["ar", "fa", "ur", "sd", "ps", "ug", "ckb", "hi", "mr", "ne", "bn", "as", "gu", "pa", "or", "ta", "te", "kn", "ml", "si", "kok"];

fn ml_char(c: char) -> Option<&'static str> {
    const FULL_STOPS: &str = "。．｡۔।॥։።။។៕܁\u{9f7}";
    const COMMAS: &str = "、，､﹑،՝፣፥፤፦၊෴";
    const QUESTIONS: &str = "？؟፧⁇‽";
    const EXCLAMATIONS: &str = "！‼";
    const DASHES: &str = "—–―‒‑−﹣－־─";
    const APOSTROPHES: &str = "‘’‚‛ʼʻʹ＇`´";
    const DROPPED: &str = "\"“”„‟«»‹›「」『』《》〈〉⟨⟩【】〔〕〖〗（）［］｛｝()[]{}<>*#•†‡‖§¶©®™|~^_\\/@¡¿〜～・‧";
    const INVISIBLE: &str = "\u{ad}\u{200b}\u{2060}\u{feff}\u{200e}\u{200f}\u{202a}\u{202b}\u{202c}\u{202d}\u{202e}\u{2066}\u{2067}\u{2068}\u{2069}\u{fe0f}\u{640}";
    const SPACES: &str = "\u{a0}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{202f}\u{205f}\u{3000}\u{1361}";
    match c {
        '：' => return Some(":"),
        '；' | '؛' => return Some(";"),
        '…' | '⋯' => return Some("..."),
        '‥' => return Some(".."),
        '⁈' => return Some("?"),
        '⁉' => return Some("!"),
        '·' | '\u{387}' => return Some(" "),
        _ => {}
    }
    if FULL_STOPS.contains(c) {
        Some(".")
    } else if COMMAS.contains(c) {
        Some(",")
    } else if QUESTIONS.contains(c) {
        Some("?")
    } else if EXCLAMATIONS.contains(c) {
        Some("!")
    } else if DASHES.contains(c) {
        Some("-")
    } else if APOSTROPHES.contains(c) {
        Some("'")
    } else if DROPPED.contains(c) || SPACES.contains(c) {
        Some(" ")
    } else if INVISIBLE.contains(c) {
        Some("")
    } else {
        None
    }
}

/// The value of a Unicode decimal digit: its place in its run of digits.
fn digit_value(c: char) -> Option<u32> {
    use unicode_categories::UnicodeCategories;
    if !c.is_number_decimal_digit() {
        return None;
    }
    let mut start = c as u32;
    while let Some(p) = char::from_u32(start.wrapping_sub(1)) {
        if !p.is_number_decimal_digit() {
            break;
        }
        start -= 1;
    }
    Some((c as u32 - start) % 10)
}

/// `multilingual.normalize_text(text, lang, strip_edges=True)` without the
/// Russian abbreviations and number words.
pub fn normalize_text(text: &str, lang: &str) -> String {
    let r = ml_re();
    let mut t: String = sub(&r.control, text, " ").nfc().collect();
    for (from, to) in [("\u{9a1}\u{9bc}", "\u{9dc}"), ("\u{9a2}\u{9bc}", "\u{9dd}"), ("\u{9af}\u{9bc}", "\u{9df}")] {
        t = t.replace(from, to);
    }
    t = sub(&r.emoji, &t, "");
    t = t
        .chars()
        .map(|c| {
            let cp = c as u32;
            if (0xFF01..=0xFF5E).contains(&cp) || (0xFFE0..=0xFFE6).contains(&cp) {
                c.to_string().nfkc().collect::<String>()
            } else if !c.is_ascii_digit() {
                digit_value(c).map_or_else(|| c.to_string(), |d| d.to_string())
            } else {
                c.to_string()
            }
        })
        .collect();
    if lang == "el" {
        t = t.replace(';', "?").replace(['\u{387}', '·'], ",");
    } else if lang == "ca" {
        t = sub(&r.ca_dot, &t, "\0");
    }
    let mut m = String::with_capacity(t.len());
    for c in t.chars() {
        match ml_char(c) {
            Some(s) => m.push_str(s),
            None => m.push(c),
        }
    }
    t = m;
    if !JOINER_LANGS.contains(&lang) {
        t = t.replace(['\u{200c}', '\u{200d}'], "");
    } else {
        t = sub(&r.stray_joiner, &t, "");
    }
    if lang == "ca" {
        t = t.replace('\0', "·");
    }
    for (p, rep) in &r.rules {
        t = sub(p, &t, rep);
    }
    t = sub(&r.initial, &t, "${1} ");
    t = sub(&r.inner_dot, &t, "${1} ");
    t = sub(&r.closing_dash, &t, "");
    for (p, rep) in &r.pause_rules {
        t = sub(p, &t, rep);
    }
    t = sub(&r.loose_apostrophe, &t, "");
    if lang != "ja" {
        t = sub_fn(&r.word, &t, |c| {
            let w = &c[0];
            let mut it = w.chars();
            let first = it.next().unwrap();
            let rest: String = it.collect();
            let upper = w.chars().any(|ch| ch.is_uppercase()) && !w.chars().any(|ch| ch.is_lowercase());
            if upper || rest == rest.to_lowercase() {
                w.to_string()
            } else {
                format!("{first}{}", rest.to_lowercase())
            }
        });
    }
    t = sub(&r.ws, &t, " ").trim().to_string();
    t = sub_fn(&r.grouped, &t, |c| c[0].replace(' ', ""));
    sub(&r.opening_pause, &t, "")
}

const ORDINAL_DOT: &[&str] = &["de", "hu", "lv", "da", "nb", "nl"];

/// `split_words`: the words, the forms handed to espeak-ng, and the
/// punctuation as (mark, number of words before it).
fn split_words(norm: &str, lang: &str) -> (Vec<String>, Vec<String>, Vec<(char, usize)>) {
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    let mut words: Vec<String> = Vec::new();
    let mut forms = Vec::new();
    let mut punct: Vec<(char, usize)> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let core0 = token.trim_end_matches(|c| PUNCT.contains(c));
        let mut marks = token[core0.len()..].to_string();
        let core = core0.trim_start_matches(|c| PUNCT.contains(c));
        if core.is_empty() {
            if let Some(m) = marks.chars().next() {
                if !words.is_empty() && punct.last().map(|p| p.1) != Some(words.len()) {
                    punct.push((m, words.len()));
                }
            }
            continue;
        }
        let mut form = core.to_string();
        if marks == "." && i + 1 < tokens.len() {
            let soft = if core.chars().all(|c| c.is_ascii_digit()) {
                ORDINAL_DOT.contains(&lang)
            } else {
                core.chars().last().is_some_and(|c| c.is_alphabetic()) && tokens[i + 1].chars().next().is_some_and(|c| c.is_lowercase())
            };
            if soft {
                form = format!("{core}.");
                marks.clear();
            }
        }
        words.push(core.to_string());
        forms.push(form);
        if let Some(m) = marks.chars().next() {
            punct.push((m, words.len()));
        }
    }
    (words, forms, punct)
}

const VOWELS: &str = "aeiouyɑɐɒæəɘɚɛɜɝɞɨɪɔøœɶʉʊʌɯɤʏ";

/// `clean_phone`: one espeak-ng phoneme in IPA; "" for a token that is none.
fn clean_phone(phone: &str, lang: &str) -> String {
    let mut stress = String::new();
    let mut p = phone;
    while let Some(c) = p.chars().next().filter(|c| ESPEAK_STRESS.contains(*c)) {
        stress = c.to_string();
        p = &p[c.len_utf8()..];
    }
    let mnemonic = match p {
        "S" => Some("ʃ"),
        "Z" => Some("ʒ"),
        "N" => Some("ŋ"),
        "X" => Some("χ"),
        "A" => Some("ɑ"),
        "tS" => Some("tʃ"),
        "dZ" => Some("dʒ"),
        "oe" => Some("ø"),
        "r." => Some("ɽ"),
        "u\"" => Some("ʉ"),
        "u\"ː" => Some("ʉː"),
        "ʦ" => Some("ts"),
        _ => None,
    };
    if let Some(m) = mnemonic {
        return stress + m;
    }
    if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) {
        return String::new();
    }
    let mut p = p.to_string();
    if lang == "vi" {
        p = p.replace('-', "");
        if p.chars().count() > 1 {
            let last = p.chars().last().unwrap();
            let tone = match last {
                '1' | '7' => Some(""),
                '2' => Some("˨˩"),
                '3' | 'ɜ' => Some("˧˥"),
                '4' => Some("˧˩˧"),
                '5' => Some("˧ˀ˥"),
                '6' => Some("˨˩ˀ"),
                _ => None,
            };
            if let Some(tn) = tone {
                p.pop();
                p += tn;
            }
        }
    } else if lang == "ko" && p.ends_with('-') {
        p = if p.starts_with('q') { "k".to_string() } else { p[..p.len() - 1].to_string() } + "\u{348}";
    }
    if p.ends_with('-') {
        p.pop();
    }
    if p.contains('`') {
        let first_vowel = p.chars().next().is_some_and(|c| VOWELS.contains(c));
        p = p.replace('`', if first_vowel { "" } else { "ʼ" });
    }
    for (m, ipa) in [("#", "\u{325}"), ("^", "ʲ"), ("[", "\u{32a}"), (":", "ː"), ("?", "ʔ"), ("+", "˦")] {
        p = p.replace(m, ipa);
    }
    if p.is_empty() {
        return String::new();
    }
    stress + &respell(&p, lang)
}

fn respell(p: &str, lang: &str) -> String {
    if lang == "da" && p.starts_with('ʔ') && p.chars().count() > 1 {
        return format!("{}ˀ", &p['ʔ'.len_utf8()..]);
    }
    if lang == "ko" {
        return match p {
            "kh" => "kʰ".into(),
            "ph" => "pʰ".into(),
            _ => p.into(),
        };
    }
    if lang == "om" {
        let base = p.trim_end_matches(LENGTH);
        let to = match base {
            "Φ" => Some("pʼ"),
            "ð" => Some("ɗ"),
            _ => None,
        };
        if let Some(to) = to {
            return format!("{to}{}", &p[base.len()..]);
        }
    }
    p.into()
}

fn groups(text: &str, voice: &str, lang: &str) -> Result<Vec<Vec<String>>, String> {
    let raw = read(text, voice)?;
    let raw = sub(&ml_re().flag, &raw, "");
    Ok(raw
        .split_whitespace()
        .map(|g| g.split('_').map(|p| clean_phone(p, lang)).filter(|p| !p.is_empty() && !ESPEAK_STRESS.contains(p.as_str())).collect::<Vec<_>>())
        .filter(|g| !g.is_empty())
        .collect())
}

fn base(p: &str) -> &str {
    p.trim_start_matches(|c| ESPEAK_STRESS.contains(c)).trim_end_matches(LENGTH)
}

/// `project_words`: cut a clause reading into words by an edit-distance
/// alignment against the words read one at a time.
fn project_words(clause: &[String], alone: &[Vec<String>]) -> Vec<Vec<String>> {
    let owners: Vec<usize> = alone.iter().enumerate().flat_map(|(w, p)| std::iter::repeat(w).take(p.len())).collect();
    let rf: Vec<&str> = alone.iter().flatten().map(|p| base(p)).collect();
    let hy: Vec<&str> = clause.iter().map(|p| base(p)).collect();
    let (n, m) = (hy.len(), rf.len());
    let mut out = vec![Vec::new(); alone.len()];
    if n == 0 || m == 0 {
        return out;
    }
    let mut cost = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in cost.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=m {
        cost[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let s = cost[i - 1][j - 1] + (hy[i - 1] != rf[j - 1]) as usize;
            cost[i][j] = s.min(cost[i - 1][j] + 1).min(cost[i][j - 1] + 1);
        }
    }
    let mut word_of = vec![-1i64; n];
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let here = cost[i][j];
        if here == cost[i - 1][j - 1] + (hy[i - 1] != rf[j - 1]) as usize {
            word_of[i - 1] = owners[j - 1] as i64;
            i -= 1;
            j -= 1;
        } else if here == cost[i - 1][j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    let mut last = -1;
    for w in word_of.iter_mut() {
        if *w < 0 {
            *w = last;
        }
        last = *w;
    }
    let nxt = word_of.iter().copied().find(|&w| w >= 0).unwrap_or(0);
    for k in 0..n {
        if word_of[k] < 0 {
            word_of[k] = nxt;
        }
        if k > 0 && word_of[k] < word_of[k - 1] {
            word_of[k] = word_of[k - 1];
        }
        out[word_of[k] as usize].push(clause[k].clone());
    }
    out
}

fn clause(forms: &[String], voice: &str, lang: &str) -> Result<Vec<Vec<String>>, String> {
    let r = ml_re();
    let g = groups(&forms.join(" "), voice, lang)?;
    if g.len() == forms.len() && forms.iter().all(|f| r.plain_word.is_match(f).unwrap_or(false)) {
        return Ok(g);
    }
    let alone: Vec<Vec<Vec<String>>> = forms.iter().map(|f| groups(f, voice, lang)).collect::<Result<_, _>>()?;
    if g.len() == forms.len() && alone.iter().all(|a| a.len() == 1) {
        return Ok(g);
    }
    let flat: Vec<String> = g.into_iter().flatten().collect();
    let alone: Vec<Vec<String>> = alone.into_iter().map(|a| a.into_iter().flatten().collect()).collect();
    Ok(project_words(&flat, &alone))
}

/// Russian stress at espeak-ng's place (`place_stress` without a form).
fn russian_stress(phones: &[String]) -> Vec<String> {
    let unmarked = |p: &str| p.trim_start_matches(|c| STRESS_MARKS.contains(c)).to_string();
    let kept = if phones.iter().any(|p| p.starts_with('ˈ') || p.starts_with(RU_STRESS)) { 'ˈ' } else { 'ˌ' };
    phones
        .iter()
        .map(|p| {
            let first = p.chars().next();
            if first == Some(kept) || first == Some(RU_STRESS) {
                format!("{RU_STRESS}{}", unmarked(p))
            } else {
                unmarked(p)
            }
        })
        .collect()
}

fn voice_of(lang: &str) -> Result<&str, String> {
    Ok(match lang {
        "en" => "en-us",
        "es" => "es-419",
        "fr" => "fr-fr",
        "pt" => "pt-br",
        "ar" | "cmn" | "he" | "ja" | "mn" | "mt" | "my" | "th" | "yue" => {
            return Err(format!("voxtream: the {lang} front end (not espeak-ng) is not ported yet"));
        }
        l => l,
    })
}

fn espeak_words(text: &str, lang: &str) -> Result<Words, String> {
    let voice = voice_of(lang)?;
    let norm = normalize_text(text, lang);
    let (words, forms, punct) = split_words(&norm, lang);
    let cuts: std::collections::BTreeSet<usize> = punct.iter().map(|p| p.1).filter(|&p| p > 0 && p < words.len()).collect();
    let mut bounds = vec![0];
    bounds.extend(cuts);
    bounds.push(words.len());
    let mut phones: Vec<Vec<String>> = Vec::new();
    for w in bounds.windows(2) {
        if w[1] > w[0] {
            phones.extend(clause(&forms[w[0]..w[1]], voice, lang)?);
        }
    }
    // finish(): words without phonemes drop out, their punctuation moves back
    let keep: Vec<bool> = phones.iter().map(|p| !p.is_empty()).collect();
    let mut before = vec![0usize];
    for &k in &keep {
        before.push(before.last().unwrap() + k as usize);
    }
    let mut moved: Vec<(char, usize)> = Vec::new();
    for (mark, pos) in punct {
        let pos = before[pos.min(keep.len())];
        if pos > 0 && moved.last().map(|m| m.1) != Some(pos) {
            moved.push((mark, pos));
        }
    }
    let mut out: Words = phones.into_iter().filter(|p| !p.is_empty()).map(|p| (p, String::new())).collect();
    for (mark, pos) in moved {
        if (1..=out.len()).contains(&pos) {
            out[pos - 1].1.push(mark);
        }
    }
    if lang == "ru" {
        for w in out.iter_mut() {
            w.0 = russian_stress(&w.0);
        }
    }
    Ok(out)
}

/// One row per phoneme of `text` read in `lang` (a code of the model's
/// language list), punctuation and end of word on the last row of a word.
pub fn text_rows(text: &str, lang: &str, model: &CmfModel) -> Result<Vec<[u32; STREAMS]>, String> {
    rows_with(text, lang, &Vocab::from_model(model)?)
}

pub fn rows_with(text: &str, lang: &str, vocab: &Vocab) -> Result<Vec<[u32; STREAMS]>, String> {
    let lang = lang.to_ascii_lowercase().replace('_', "-");
    let code = lang.split('-').next().unwrap_or("en");
    let words = if code == "en" { english_words(text)? } else { espeak_words(text, code)? };
    let mut rows: Vec<[u32; STREAMS]> = Vec::new();
    let mut carry = String::new();
    for (phones, symbols) in words {
        if phones.is_empty() {
            carry += &symbols;
            continue;
        }
        for p in &phones {
            rows.push(vocab.row(p));
        }
        let last = rows.last_mut().unwrap();
        last[3] = vocab.punct_token(&symbols);
        last[4] = 1;
    }
    if !carry.is_empty() {
        if let Some(last) = rows.last_mut() {
            last[3] = vocab.punct_token(&carry);
            last[4] = 1;
        }
    }
    if rows.is_empty() {
        return Err("voxtream: the text has no phonemes".into());
    }
    Ok(rows)
}

/// The phoneme strings of `text` (for inspection: `CMF_VX_PHONES=1`).
pub fn text_phonemes(text: &str, lang: &str) -> Result<Vec<(Vec<String>, String)>, String> {
    let lang = lang.to_ascii_lowercase();
    let code = lang.split(['-', '_']).next().unwrap_or("en");
    if code == "en" {
        english_words(text)
    } else {
        espeak_words(text, code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_like_inflect() {
        assert_eq!(expand_number("12345"), "twelve thousand, three hundred forty-five");
        assert_eq!(expand_number("1984"), "nineteen eighty-four");
        assert_eq!(expand_number("1905"), "nineteen oh five");
        assert_eq!(expand_number("2005"), "two thousand five");
        assert_eq!(expand_number("2024"), "twenty twenty-four");
        assert_eq!(expand_number("1900"), "nineteen hundred");
        assert_eq!(expand_number("-4"), "minus four");
        assert_eq!(expand_number("0"), "zero");
        assert_eq!(expand_number("100"), "one hundred");
        assert_eq!(expand_number("3005"), "three thousand five");
        assert_eq!(expand_number("1000000"), "one million");
        assert_eq!(expand_number("1200000"), "one million, two hundred thousand");
        assert_eq!(number_to_words("21st", "and", "zero", 0), "twenty-first");
        assert_eq!(number_to_words("101st", "and", "zero", 0), "one hundred and first");
        assert_eq!(number_to_words("1005", "and", "zero", 0), "one thousand and five");
        assert_eq!(number_to_words("12th", "and", "zero", 0), "twelfth");
        assert_eq!(number_to_words("40th", "and", "zero", 0), "fortieth");
    }

    /// `CMF_ESPEAK_LIB=... CMF_ESPEAK_DATA=... CMF_VX_VOCAB=phoneme_vocab.json
    /// cargo test --release --lib voxtream_text -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_rows() {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("CMF_VX_VOCAB").unwrap()).unwrap()).unwrap();
        let vocab = Vocab::from_json(&v);
        for (lang, text) in [
            ("en", "Hello, this is a test of the VoXtream model running natively in cortiq."),
            ("ru", "Привет! Это проверка синтеза речи на русском языке."),
        ] {
            println!("{lang} {:?}", text_phonemes(text, lang).unwrap());
            println!("{lang} ROWS {:?}", rows_with(text, lang, &vocab).unwrap());
        }
    }

    #[test]
    fn english_normalizer_cases() {
        assert_eq!(english_normalizer("Hello, this is a test of the VoXtream model."), "Hello, this is a test of the Voxtream model.");
        assert_eq!(english_normalizer("It costs $3.50 at 4pm!!"), "It costs three dollars fifty cents at four p m!");
        assert_eq!(english_normalizer("Meet at 3:30 - ok?"), "Meet at three thirty a m, ok?");
        assert_eq!(english_normalizer("Dr. Smith & co. 50%"), "doctor Smith and co. fifty percent");
    }
}

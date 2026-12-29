//! The generator files the chat can use: which kind a file is, what a person
//! may ask of it, and the `cortiq` command that does it.

use cortiq_core::CmfModel;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// What comes out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Picture,
    Model3d,
    Upscale,
    Speech,
    Music,
    Video,
    /// A recording in words.
    Transcript,
}

/// The command behind a file.
#[derive(Debug, Clone, PartialEq)]
enum Command {
    Sculpt,
    Upscale,
    TalkingPicture,
    /// MiniMax-H3 video; the flag its pictures go in, if it takes any.
    H3Video(Option<&'static str>),
    Ltx,
    Music,
    Imagine,
    /// `reference`: a recording to speak like needs its transcript too.
    Tts { reference_text: bool },
    /// `times`: the model knows when each word was said.
    Transcribe { times: bool },
    /// LFM3-Audio: a chat model that speaks when it is told to.
    Speak,
}

/// A value a person may set. Without it the model's own is used, unless
/// `default` says which one the command gets.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Field {
    pub key: &'static str,
    #[serde(rename = "type")]
    pub form: Form,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Shown beside the message; the others are behind "More".
    pub main: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    Choice,
    Number,
    Text,
}

impl Field {
    fn choice(key: &'static str, options: &[&str], default: Option<&str>) -> Self {
        Self::choices(key, options.iter().map(|s| s.to_string()).collect(), default.map(str::to_string))
    }

    fn choices(key: &'static str, options: Vec<String>, default: Option<String>) -> Self {
        Self { key, form: Form::Choice, options, default, min: None, max: None, step: None, main: true }
    }

    fn number(key: &'static str, min: f64, max: f64, step: f64) -> Self {
        Self { key, form: Form::Number, options: Vec::new(), default: None, min: Some(min), max: Some(max), step: Some(step), main: false }
    }

    fn text(key: &'static str) -> Self {
        Self { key, form: Form::Text, options: Vec::new(), default: None, min: None, max: None, step: None, main: false }
    }

    fn main(mut self) -> Self {
        self.main = true;
        self
    }

    fn aside(mut self) -> Self {
        self.main = false;
        self
    }

    /// The value of a request in the words of the command line.
    fn read(&self, given: Option<&Value>) -> Result<Option<String>, String> {
        let text = match given {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.trim().to_string()).filter(|s| !s.is_empty()),
            Some(Value::Number(n)) => Some(n.to_string()),
            Some(_) => return Err(format!("{}: a text or a number", self.key)),
        };
        let Some(text) = text.or_else(|| self.default.clone()) else { return Ok(None) };
        match self.form {
            // A size of one's own is fine too: the command says what it cannot do.
            Form::Choice if self.key == "size" => {
                size(&text).ok_or_else(|| format!("size: WIDTHxHEIGHT in steps of 32 from 128 to 4096, not {text}"))?;
            }
            Form::Choice if self.options.contains(&text) => {}
            Form::Choice => return Err(format!("{}: one of {:?}", self.key, self.options)),
            Form::Number => {
                let v: f64 = text.parse().map_err(|_| format!("{}: a number, not {text}", self.key))?;
                let (lo, hi) = (self.min.unwrap_or(f64::MIN), self.max.unwrap_or(f64::MAX));
                if !(lo..=hi).contains(&v) {
                    return Err(format!("{}: from {lo} to {hi}", self.key));
                }
                if self.step.is_some_and(|s| s.fract() == 0.0) && v.fract() != 0.0 {
                    return Err(format!("{}: a whole number", self.key));
                }
            }
            Form::Text => plain(self.key, &text)?,
        }
        Ok(Some(text))
    }
}

/// `1024x768` → (1024, 768).
fn size(s: &str) -> Option<(usize, usize)> {
    let (w, h) = s.split_once('x')?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    let ok = |n: usize| (128..=4096).contains(&n) && n.is_multiple_of(32);
    (ok(w) && ok(h)).then_some((w, h))
}

/// The longest text a command line takes everywhere.
const TEXT: usize = 24_000;

fn plain(what: &str, s: &str) -> Result<(), String> {
    if s.contains('\0') {
        return Err(format!("{what}: a zero byte in the text"));
    }
    if s.len() > TEXT {
        return Err(format!("{what}: at most {TEXT} bytes"));
    }
    Ok(())
}

/// Pictures or a recording that go in.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Input {
    /// `image` or `audio`.
    pub key: &'static str,
    pub min: usize,
    pub max: usize,
    /// The picture's object must stand on a transparent background.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cutout: bool,
}

/// Whether words go with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Words {
    Needed,
    Optional,
    None,
}

/// What a generator file does.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Recipe {
    pub kind: Kind,
    pub words: Words,
    pub inputs: Vec<Input>,
    pub fields: Vec<Field>,
    #[serde(skip)]
    command: Command,
}

/// A request, checked: the files are on the disk.
#[derive(Debug, Clone, Default)]
pub struct Order {
    pub prompt: String,
    pub options: Map<String, Value>,
    pub images: Vec<PathBuf>,
    pub audio: Option<PathBuf>,
}

const SIZES: [&str; 7] = ["512x512", "768x768", "1024x1024", "1152x864", "864x1152", "1344x768", "768x1344"];
const CLIPS: [&str; 7] = ["512x288", "288x512", "512x512", "768x448", "448x768", "1344x768", "768x1344"];
const LTX: [&str; 7] = ["384x256", "256x384", "512x512", "768x512", "512x768", "1216x704", "704x1216"];
/// LFM3-Audio speaks these; it is asked by the name.
const LFM3_SPEAKS: [(&str, &str); 18] = [
    ("en", "American English"), ("en-GB", "British English"), ("es", "Spanish"), ("fr", "French"), ("de", "German"), ("it", "Italian"),
    ("pt", "Portuguese"), ("nl", "Dutch"), ("pl", "Polish"), ("tr", "Turkish"), ("ar", "Arabic"), ("he", "Hebrew"), ("zh", "Chinese"),
    ("ja", "Japanese"), ("ko", "Korean"), ("el", "Greek"), ("sv", "Swedish"), ("da", "Danish"),
];
/// The languages offered of the hundreds the voices speak.
const TONGUES: [&str; 24] = [
    "en", "ru", "zh", "es", "fr", "de", "it", "pt", "ja", "ko", "ar", "hi", "tr", "uk", "pl", "nl", "cs", "sv", "fi", "el", "ro", "hu", "vi", "id",
];

fn seed() -> Field {
    Field::number("seed", 0.0, 4_294_967_295.0, 1.0)
}

fn image(min: usize, max: usize) -> Input {
    Input { key: "image", min, max, cutout: false }
}

impl Recipe {
    fn new(kind: Kind, words: Words, command: Command) -> Self {
        Self { kind, words, inputs: Vec::new(), fields: Vec::new(), command }
    }

    fn takes(mut self, input: Input) -> Self {
        self.inputs.push(input);
        self
    }

    fn with(mut self, fields: impl IntoIterator<Item = Field>) -> Self {
        self.fields.extend(fields);
        self
    }
}

/// The file is of no use as a chat model: `cortiq serve` opens the page
/// without one.
pub fn only_makes(m: &CmfModel) -> bool {
    !cortiq_engine::lfm3_audio::has_audio(m) && !recipes(m).is_empty()
}

/// What a file makes; empty for a language model and everything else the
/// chat has no use for.
pub fn recipes(m: &CmfModel) -> Vec<Recipe> {
    use cortiq_engine as e;
    let arch = m.header.arch.arch_name.as_str();
    let has = |prefix: &str| m.tensors.iter().any(|t| t.name.starts_with(prefix));
    let picture = |sizes: &[&str], own: Option<&str>| {
        Recipe::new(Kind::Picture, Words::Needed, Command::Imagine)
            .with([Field::choice("size", sizes, own), Field::number("steps", 1.0, 200.0, 1.0), seed()])
    };
    let hears = |times| Recipe::new(Kind::Transcript, Words::None, Command::Transcribe { times }).takes(Input { key: "audio", min: 1, max: 1, cutout: false });
    let count = || Field::choice("count", &["1", "2", "3", "4"], Some("1"));
    let negative = || Field::text("negative");
    if e::flito::is_flito(m) {
        return vec![
            Recipe::new(Kind::Model3d, Words::None, Command::Sculpt).takes(Input { cutout: true, ..image(1, 1) }).with([seed()]),
        ];
    }
    if e::ksr::is_ksr(m) {
        return vec![Recipe::new(Kind::Upscale, Words::None, Command::Upscale).takes(image(1, 1)).with([
            Field::choice("scale", &["1", "2", "4"], Some("2")),
            Field { default: Some("4".into()), ..Field::number("creativity", 0.0, 8.0, 1.0) }.main(),
        ])];
    }
    if e::seedvr2::is_seedvr2(m) {
        // (4 is the factor it was distilled at)
        return vec![Recipe::new(Kind::Upscale, Words::None, Command::Upscale).takes(image(1, 1)).with([Field::choice("scale", &["2", "4"], Some("4")), seed()])];
    }
    if e::omnivoice::is_omnivoice(m) {
        return vec![
            Recipe::new(Kind::Speech, Words::Needed, Command::Tts { reference_text: true })
                .takes(Input { key: "audio", min: 0, max: 1, cutout: false })
                .with([
                    Field::choice("language", &TONGUES, None),
                    Field::text("instruct").main(),
                    Field::text("ref_text"),
                    Field::number("speed", 0.5, 2.0, 0.1),
                    Field::number("steps", 4.0, 64.0, 1.0),
                    seed(),
                ]),
        ];
    }
    if e::voxtream::is_voxtream(m) {
        let known: Vec<String> = m
            .header
            .provenance
            .as_ref()
            .and_then(|p| p["voxtream"]["languages"].as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let offered: Vec<String> = TONGUES.iter().map(|s| s.to_string()).filter(|s| known.is_empty() || known.contains(s)).collect();
        return vec![
            Recipe::new(Kind::Speech, Words::Needed, Command::Tts { reference_text: false })
                .takes(Input { key: "audio", min: 1, max: 1, cutout: false })
                .with([Field::choices("language", offered, Some("en".into())), Field::number("speed", 2.0, 6.0, 0.5), seed()]),
        ];
    }
    if e::drama3::is_drama3(m) {
        // The language is read from the text; a voice comes with its transcript.
        return vec![
            Recipe::new(Kind::Speech, Words::Needed, Command::Tts { reference_text: true })
                .takes(Input { key: "audio", min: 0, max: 1, cutout: false })
                .with([Field::text("ref_text"), seed()]),
        ];
    }
    if e::qwen3_tts::is_qwen3_tts(m) {
        let Ok(cfg) = e::qwen3_tts::Qwen3TtsConfig::from_model(m) else { return Vec::new() };
        let voices = cfg.speaker_names().into_iter().map(str::to_string).collect::<Vec<_>>();
        // The speaker the command takes when none is named.
        let voice = voices.iter().find(|v| *v == "serena").or(voices.first()).cloned();
        let tongues = ["en", "ru", "zh", "es", "fr", "de", "it", "pt", "ja", "ko"];
        return vec![
            Recipe::new(Kind::Speech, Words::Needed, Command::Tts { reference_text: false })
                .with([Field::choice("language", &tongues, Some("en")), Field::choices("voice", voices, voice), seed()]),
        ];
    }
    if e::lfm3_audio::has_audio(m) {
        // A chat model with ears, and some with a voice: both are of use beside another model too.
        let mut out = vec![hears(false).with([Field::choice("language", &TONGUES, Some("en"))])];
        if e::lfm3_speech::can_speak(m) {
            out.push(Recipe::new(Kind::Speech, Words::Needed, Command::Speak).with([
                Field::choice("language", &LFM3_SPEAKS.map(|(code, _)| code), Some("en")),
                Field::choice("voice", &["female", "male"], Some("female")),
                seed(),
            ]));
        }
        return out;
    }
    match arch {
        // The library may be built without its runtime; the command says so then.
        "gradium-phonon-tts" => vec![
            Recipe::new(Kind::Speech, Words::Needed, Command::Tts { reference_text: false })
                .with([Field::choice("language", &["en", "fr", "de", "es", "pt"], Some("en")), seed()]),
        ],
        "whisper" => vec![hears(false).with([Field::choice("language", &TONGUES, Some("en")), Field::choice("task", &["transcribe", "translate"], Some("transcribe"))])],
        a if a == e::nemotron_asr::ARCH_NAME => vec![hears(has("ctc_timestamp.head."))],
        a if a == e::gigaam::ARCH_NAME => vec![hears(true)],
        a if a == e::tinyasr::ARCH_NAME => {
            // left empty, the file finds the language of every phrase, when it can
            let own = e::tinyasr::tells_languages(m).then(String::new);
            vec![hears(true).with([Field::choices("language", e::tinyasr::languages_in(m), own)])]
        }
        a if a == e::s2v::ARCH_NAME => vec![
            Recipe::new(Kind::Video, Words::Optional, Command::TalkingPicture)
                .takes(image(1, 1))
                .takes(Input { key: "audio", min: 1, max: 1, cutout: false })
                .with([Field::number("steps", 1.0, 64.0, 1.0), seed()]),
        ],
        "ltx-2.5-av" => vec![Recipe::new(Kind::Video, Words::Needed, Command::Ltx).takes(image(0, 1)).with([
            Field::choice("size", &LTX, Some("768x512")),
            Field::choice("seconds", &["2", "3", "4", "5", "8", "10"], Some("2")),
            Field::number("steps", 1.0, 64.0, 1.0),
            seed(),
        ])],
        "minimax-h3-av" => {
            let mut out = Vec::new();
            if has("dit.") {
                // A MeanFlow student was taught reference pictures, the others the clip's first frame.
                let flag = has("vis.").then_some(if has("dit.r_time_embedder") { "--ref" } else { "--first-frame" });
                let mut r = Recipe::new(Kind::Video, Words::Needed, Command::H3Video(flag)).with([
                    Field::choice("size", &CLIPS, Some("512x288")),
                    Field::choice("seconds", &["2", "3", "4", "5", "8", "10"], Some("2")),
                    Field::number("steps", 1.0, 64.0, 1.0),
                    seed(),
                ]);
                if let Some(flag) = flag {
                    r = r.takes(image(0, if flag == "--ref" { 3 } else { 1 }));
                }
                out.push(r);
            }
            if has("mdit.") {
                out.push(Recipe::new(Kind::Music, Words::Needed, Command::Music).with([
                    Field::text("lyrics").main(),
                    Field::choice("seconds", &["10", "20", "30", "60", "120", "180"], Some("10")),
                    Field::number("steps", 1.0, 64.0, 1.0),
                    seed(),
                ]));
            }
            out
        }
        a if a == e::zimagegen::ARCH_NAME => vec![picture(&SIZES, Some("1024x1024")).with([count(), negative()])],
        a if a == e::moss_imagegen::ARCH_NAME => vec![picture(&SIZES, Some("1024x1024")).with([count(), negative()])],
        a if a == e::qwen_image21::ARCH_NAME => vec![picture(&SIZES, None).takes(image(0, 3)).with([count()])],
        a if a == e::ideogramgen::ARCH_NAME => vec![picture(&SIZES, None).takes(image(0, 3)).with([count()])],
        a if a == e::h3imagegen::ARCH_NAME => vec![picture(&SIZES, None).takes(image(0, 3)).with([count()])],
        "qwen_image_bundle" => vec![picture(&SIZES, None).takes(image(1, 3)).with([negative()])],
        "lumina2-image" => vec![picture(&SIZES, Some("768x768"))],
        _ => Vec::new(),
    }
    .into_iter()
    .map(|mut r| {
        // The values a person changes most stand first.
        r.fields = r.fields.into_iter().map(|f| if f.key == "steps" || f.key == "seed" { f.aside() } else { f }).collect();
        r
    })
    .collect()
}

/// The command for an order, and the names of what it writes in `out`.
pub struct Work {
    pub args: Vec<OsString>,
    /// The values the command got, for the result's caption.
    pub values: Map<String, Value>,
}

impl Recipe {
    /// Check an order and turn it into a command that writes into `out`.
    pub fn work(&self, model: &Path, order: &Order, out: &Path) -> Result<Work, String> {
        let prompt = order.prompt.trim();
        plain("prompt", prompt)?;
        if self.words == Words::Needed && prompt.is_empty() {
            return Err("prompt: say what to make".into());
        }
        for (key, given) in [("image", order.images.len()), ("audio", usize::from(order.audio.is_some()))] {
            let (min, max) = self.inputs.iter().find(|i| i.key == key).map_or((0, 0), |i| (i.min, i.max));
            if given < min || given > max {
                return Err(match (min, max) {
                    (_, 0) => format!("{key}: this model takes none"),
                    (a, b) if a == b => format!("{key}: this model needs {a}"),
                    (a, b) => format!("{key}: from {a} to {b} for this model"),
                });
            }
        }
        if let Some(k) = order.options.keys().find(|k| !self.fields.iter().any(|f| f.key == k.as_str())) {
            return Err(format!("{k}: this model has no such setting"));
        }
        let mut values = Map::new();
        for f in &self.fields {
            if let Some(v) = f.read(order.options.get(f.key))? {
                values.insert(f.key.into(), json!(v));
            }
        }
        if self.fields.iter().any(|f| f.key == "seed") && !values.contains_key("seed") {
            // Another result each time; the caption keeps the number for a repeat.
            values.insert("seed".into(), json!((uuid::Uuid::new_v4().as_u128() as u32 >> 1).to_string()));
        }
        if matches!(self.command, Command::Tts { reference_text: true }) && order.audio.is_some() && !values.contains_key("ref_text") {
            return Err("ref_text: write what the recording says".into());
        }
        let args = self.args(model, prompt, &values, order, out);
        Ok(Work { args, values })
    }

    fn args(&self, model: &Path, prompt: &str, values: &Map<String, Value>, order: &Order, out: &Path) -> Vec<OsString> {
        let mut a = Args(Vec::new());
        let v = |k: &str| values.get(k).and_then(Value::as_str);
        // MiniMax-H3-Image reads a prompt that begins with `@` from a file.
        let prompt = if prompt.starts_with('@') { format!(" {prompt}") } else { prompt.to_string() };
        let sides = v("size").and_then(size);
        let model = model.as_os_str();
        let file = |n: &str| out.join(n);
        match &self.command {
            Command::Sculpt => {
                a.word("sculpt").pair("--model", model).pair("--input", &order.images[0]).pair("--output", file("object.ply"));
                a.pair("--render", file("view.png")).pair("--views", "1").pair("--size", "640").some("--seed", v("seed"));
            }
            Command::Upscale => {
                a.word("upscale").pair("--model", model).pair("--input", &order.images[0]).pair("--output", file("picture.png"));
                a.some("--scale", v("scale")).some("--creativity", v("creativity")).some("--seed", v("seed"));
            }
            Command::TalkingPicture => {
                a.word("s2v").pair("--model", model).pair("--image", &order.images[0]).pair("--out", file("clip.avi"));
                a.some("--audio", order.audio.as_ref()).some("--steps", v("steps")).some("--seed", v("seed"));
                a.some("--prompt", Some(&prompt).filter(|p| !p.is_empty()));
            }
            Command::H3Video(flag) => {
                a.word("animate").pair("--prompt", &prompt).pair("--out", file("clip.avi")).size(sides);
                // 24 fps on the model's own grid of 17k + 5 frames
                a.some("--frames", v("seconds").and_then(|s| s.parse::<usize>().ok()).map(|s| (s * 24).to_string()));
                a.some("--steps", v("steps")).some("--seed", v("seed"));
                for p in order.images.iter().filter(|_| flag.is_some()) {
                    a.pair(flag.unwrap_or_default(), p);
                }
                a.word("--").word(model);
            }
            Command::Ltx => {
                a.word("ltx-video").pair("--model", model).pair("--prompt", &prompt).pair("--out", file("clip.avi")).size(sides);
                // 24 fps, 8k + 1 frames
                a.some("--frames", v("seconds").and_then(|s| s.parse::<usize>().ok()).map(|s| (s * 24 + 1).to_string()));
                a.some("--steps", v("steps")).some("--seed", v("seed")).some("--image", order.images.first());
            }
            Command::Music => {
                a.word("music").pair("--prompt", &prompt).pair("--out", file("song.wav"));
                // The model was trained on songs with their parts named; words without a mark are its verse.
                a.some("--lyrics", v("lyrics").map(|l| if l.trim_start().starts_with('[') { l.to_string() } else { format!("[verse]\n{l}") }));
                a.some("--seconds", v("seconds")).some("--steps", v("steps")).some("--seed", v("seed")).word("--").word(model);
            }
            Command::Imagine => {
                a.word("imagine").pair("--prompt", &prompt).pair("--out", file("picture.png")).size(sides);
                a.some("--steps", v("steps")).some("--seed", v("seed")).some("--negative-prompt", v("negative"));
                a.some("--num-images", v("count").filter(|n| *n != "1"));
                for p in &order.images {
                    a.pair("--image", p);
                }
                a.word("--").word(model);
            }
            Command::Transcribe { times } => {
                a.word("transcribe").pair("--out", file("transcript.txt")).some("--out", times.then(|| file("transcript.srt")));
                a.some("--language", v("language")).some("--task", v("task")).word("--").word(model);
                a.word(order.audio.as_deref().unwrap_or(Path::new("")));
            }
            Command::Speak => {
                let tongue = LFM3_SPEAKS.iter().find(|(code, _)| Some(*code) == v("language")).unwrap_or(&LFM3_SPEAKS[0]).1;
                a.word("run").pair("--system", format!("Perform TTS in {tongue} using a {} voice.", v("voice").unwrap_or("female")));
                a.pair("--prompt", &prompt).pair("--speech-out", file("speech.wav")).pair("--max-tokens", "4096");
                a.some("--seed", v("seed")).word("--").word(model);
            }
            Command::Tts { .. } => {
                a.word("tts").pair("--out", file("speech.wav")).some("--lang", v("language")).some("--voice", v("voice"));
                a.some("--instruct", v("instruct")).some("--ref-audio", order.audio.as_ref()).some("--ref-text", v("ref_text"));
                a.some("--speed", v("speed")).some("--steps", v("steps")).some("--seed", v("seed")).word("--").word(model).word(&prompt);
            }
        }
        a.0
    }
}

/// A command line in the making. Values are joined to their names, so that
/// one that begins with a dash is not taken for a name.
struct Args(Vec<OsString>);

impl Args {
    fn word(&mut self, w: impl AsRef<std::ffi::OsStr>) -> &mut Self {
        self.0.push(w.as_ref().to_os_string());
        self
    }

    fn pair(&mut self, name: &str, value: impl AsRef<std::ffi::OsStr>) -> &mut Self {
        let mut w = OsString::from(name);
        w.push("=");
        w.push(value);
        self.0.push(w);
        self
    }

    fn some(&mut self, name: &str, value: Option<impl AsRef<std::ffi::OsStr>>) -> &mut Self {
        if let Some(v) = value {
            self.pair(name, v);
        }
        self
    }

    fn size(&mut self, sides: Option<(usize, usize)>) -> &mut Self {
        if let Some((w, h)) = sides {
            self.pair("--width", w.to_string()).pair("--height", h.to_string());
        }
        self
    }
}

/// One recipe of every command, for the tests of the command line.
#[doc(hidden)]
pub fn samples() -> Vec<(&'static str, Recipe, Order)> {
    let picture = PathBuf::from("/tmp/a picture.png");
    let order = |images: usize, audio: bool, options: Value| Order {
        prompt: "--a cat = \"1\"".into(),
        options: options.as_object().cloned().unwrap_or_default(),
        images: vec![picture.clone(); images],
        audio: audio.then(|| PathBuf::from("/tmp/voice.wav")),
    };
    let r = |kind, command| Recipe::new(kind, Words::Optional, command);
    let sized = || Field::choice("size", &SIZES, None);
    let steps = || Field::number("steps", 1.0, 64.0, 1.0);
    let seconds = || Field::choice("seconds", &["2", "5"], Some("2"));
    vec![
        ("sculpt", r(Kind::Model3d, Command::Sculpt).takes(image(1, 1)).with([seed()]), order(1, false, json!({}))),
        (
            "upscale",
            r(Kind::Upscale, Command::Upscale).takes(image(1, 1)).with([Field::choice("scale", &["2", "4"], Some("2")), Field::number("creativity", 0.0, 8.0, 1.0)]),
            order(1, false, json!({"scale": "4", "creativity": 3})),
        ),
        ("upscale", r(Kind::Upscale, Command::Upscale).takes(image(1, 1)).with([Field::choice("scale", &["2", "4"], Some("4")), seed()]), order(1, false, json!({"scale": "4", "seed": 7}))),
        (
            "s2v",
            r(Kind::Video, Command::TalkingPicture).takes(image(1, 1)).takes(Input { key: "audio", min: 1, max: 1, cutout: false }).with([steps(), seed()]),
            order(1, true, json!({"steps": 8})),
        ),
        (
            "animate",
            r(Kind::Video, Command::H3Video(Some("--ref"))).takes(image(0, 3)).with([sized(), seconds(), steps(), seed()]),
            order(2, false, json!({"size": "512x288", "seconds": "5", "steps": 4, "seed": 7})),
        ),
        (
            "animate",
            r(Kind::Video, Command::H3Video(Some("--first-frame"))).takes(image(0, 1)).with([sized(), seconds()]),
            order(1, false, json!({"size": "512x288"})),
        ),
        ("ltx-video", r(Kind::Video, Command::Ltx).takes(image(0, 1)).with([sized(), seconds(), steps(), seed()]), order(1, false, json!({"size": "768x512"}))),
        (
            "music",
            r(Kind::Music, Command::Music).with([Field::text("lyrics"), seconds(), steps(), seed()]),
            order(0, false, json!({"lyrics": "[verse]\n-la la", "steps": 8})),
        ),
        (
            "imagine",
            r(Kind::Picture, Command::Imagine).takes(image(0, 3)).with([sized(), steps(), seed(), Field::text("negative"), Field::choice("count", &["1", "2"], Some("1"))]),
            order(2, false, json!({"size": "1024x1024", "steps": 8, "negative": "-blur", "count": "2"})),
        ),
        (
            "run",
            r(Kind::Speech, Command::Speak).with([Field::choice("language", &["en", "en-GB"], None), Field::choice("voice", &["female", "male"], None), seed()]),
            order(0, false, json!({"language": "en-GB", "voice": "male"})),
        ),
        (
            "transcribe",
            r(Kind::Transcript, Command::Transcribe { times: true })
                .takes(Input { key: "audio", min: 1, max: 1, cutout: false })
                .with([Field::choice("language", &TONGUES, None), Field::choice("task", &["transcribe", "translate"], None)]),
            order(0, true, json!({"language": "ru", "task": "translate"})),
        ),
        (
            "tts",
            r(Kind::Speech, Command::Tts { reference_text: true }).takes(Input { key: "audio", min: 0, max: 1, cutout: false }).with([
                Field::choice("language", &TONGUES, None),
                Field::text("instruct"),
                Field::text("ref_text"),
                Field::number("speed", 0.5, 2.0, 0.1),
                steps(),
                seed(),
                Field::choice("voice", &["serena"], None),
            ]),
            order(0, true, json!({"language": "ru", "ref_text": "-hello", "speed": 1.2, "instruct": "male", "voice": "serena"})),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(args: &[OsString]) -> Vec<String> {
        args.iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn a_text_of_a_person_never_becomes_a_flag() {
        for (name, recipe, order) in samples() {
            let w = recipe.work(Path::new("/m/-odd.cmf"), &order, Path::new("/out")).unwrap();
            let args = text(&w.args);
            assert_eq!(args[0], name);
            let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
            for a in &args[1..end] {
                assert!(a.starts_with("--") && a.contains('='), "{name}: {a}");
            }
        }
    }

    #[test]
    fn wrong_orders_say_what_is_wrong() {
        let (_, upscale, order) = samples().remove(1);
        let fail = |r: &Recipe, o: &Order| r.work(Path::new("m.cmf"), o, Path::new("out")).err().unwrap();
        assert!(fail(&upscale, &Order { images: Vec::new(), ..order.clone() }).starts_with("image: this model needs 1"));
        let with = |k: &str, v: Value| Order { options: [(k.to_string(), v)].into_iter().collect(), ..order.clone() };
        assert!(fail(&upscale, &with("scale", json!("3"))).starts_with("scale: one of"));
        assert!(fail(&upscale, &with("creativity", json!(9))).starts_with("creativity: from 0 to 8"));
        assert!(fail(&upscale, &with("creativity", json!(1.5))).starts_with("creativity: a whole number"));
        assert!(fail(&upscale, &with("--check", json!("x"))).contains("no such setting"));
        let mut paint = samples().remove(7).1;
        paint.words = Words::Needed;
        let none = Order::default();
        assert!(fail(&paint, &none).starts_with("prompt"));
        for bad in ["100x100", "1024", "8192x8192", "1024x1000"] {
            let o = Order { prompt: "x".into(), options: [("size".to_string(), json!(bad))].into_iter().collect(), ..Default::default() };
            assert!(fail(&paint, &o).starts_with("size"), "{bad}");
        }
    }

    #[test]
    fn a_seed_is_picked_when_none_is_given_and_kept_when_one_is() {
        let (_, r, order) = samples().remove(0);
        let run = |o: &Order| r.work(Path::new("m.cmf"), o, Path::new("out")).unwrap().values["seed"].clone();
        assert_ne!(run(&order), run(&order));
        let o = Order { options: [("seed".to_string(), json!(7))].into_iter().collect(), ..order };
        assert_eq!(run(&o), json!("7"));
    }

    #[test]
    fn plain_words_of_a_song_are_its_verse() {
        let (_, r, order) = samples().into_iter().find(|x| x.0 == "music").unwrap();
        let sung = |l: &str| {
            let o = Order { options: [("lyrics".to_string(), json!(l))].into_iter().collect(), ..order.clone() };
            text(&r.work(Path::new("m.cmf"), &o, Path::new("out")).unwrap().args).into_iter().find(|a| a.starts_with("--lyrics="))
        };
        assert_eq!(sung("La la\nla").as_deref(), Some("--lyrics=[verse]\nLa la\nla"));
        assert_eq!(sung("[chorus]\nLa").as_deref(), Some("--lyrics=[chorus]\nLa"));
        assert_eq!(sung(""), None);
    }

    /// `@path` is a file's text to one of the commands.
    #[test]
    fn a_prompt_names_no_file() {
        let (_, r, mut order) = samples().remove(7);
        order.prompt = "@/etc/hosts".into();
        let w = r.work(Path::new("m.cmf"), &order, Path::new("out")).unwrap();
        assert!(text(&w.args).contains(&"--prompt= @/etc/hosts".to_string()));
    }
}

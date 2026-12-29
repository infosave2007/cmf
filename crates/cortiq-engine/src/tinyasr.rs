//! TinyASR (Telegram, GPL-3.0 weights) — speech to text in 75 languages:
//! 38 language packs, each a 30-million-parameter streaming-free encoder with
//! a transducer that says which unit comes next and how many frames to skip.
//!
//! One CMF file holds any number of packs. They were fine-tuned from common
//! ancestors, so a pack is stored against its closest relatives
//! ([`pack`]) and unpacked when its language is first heard. A recording is
//! cut by voice activity ([`vad`]), every phrase is routed to its language
//! ([`lid`]), and phrases of one language share a batch.

mod decode;
mod fbank;
mod grid;
pub mod lid;
pub(crate) mod net;
pub mod pack;
#[cfg(any(feature = "gpu", target_os = "macos"))]
pub(crate) mod plan;
pub mod vad;

use crate::pool::Pool;
use cortiq_core::CmfModel;
use decode::{Decoded, Decoder};
use net::{N_MEL, Program, front_frames};
use pack::Weights;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

pub use crate::gigaam::{decode_audio, read_audio};

/// `header.arch.arch_name` of a converted file.
pub const ARCH_NAME: &str = "tinyasr";
/// Samples per second the model takes.
pub const SR: usize = 16_000;
/// Longest stretch one pass takes, in samples.
pub const MAX_SEGMENT: usize = 30 * SR;
/// Samples of a phrase its language is told from.
pub const HEARD: usize = 10 * SR;
/// Seconds of one output frame.
const SHIFT: f64 = 0.04;

/// Is this file a TinyASR one?
pub fn is_tinyasr(model: &CmfModel) -> bool {
    model.header.arch.arch_name == ARCH_NAME
}

/// Can the file tell its languages apart?
pub fn tells_languages(model: &CmfModel) -> bool {
    model.tensor("lid").is_some()
}

/// The languages a file writes, from its header alone.
pub fn languages_in(model: &CmfModel) -> Vec<String> {
    let list = model.header.provenance.as_ref().and_then(|p| p.get("tinyasr")?.get("languages")?.as_array());
    let mut out: Vec<String> = list.into_iter().flatten().filter_map(|l| l.get("tag")?.as_str()).map(|s| s.to_string()).collect();
    out.dedup();
    out
}

/// The writing rules of a pack, `lang.<index>.<rule>`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Text(BTreeMap<String, String>);

impl Text {
    pub(crate) fn get(&self, lang: usize, rule: &str) -> Option<&str> {
        self.0.get(&format!("lang.{lang}.{rule}")).map(|s| s.as_str())
    }
}

struct Info {
    name: String,
    cfg: net::Cfg,
    text: Text,
    /// packs this one is stored against
    parents: Vec<usize>,
}

/// A language the file can write.
#[derive(Clone, Debug, PartialEq)]
pub struct Language {
    /// `ru`, `uz-Cyrl`, `zh-Hant` …
    pub tag: String,
    pub pack: usize,
    index: usize,
}

/// A pack ready to run.
pub(crate) struct Live {
    pub program: Program,
    pieces: Vec<String>,
    decoders: Mutex<BTreeMap<usize, Arc<Decoder>>>,
}

/// Transcription settings.
#[derive(Clone, Debug)]
pub struct Options {
    /// what is spoken; empty: found out phrase by phrase
    pub language: String,
    /// languages to choose from when it is not given; empty: all of the file
    pub candidates: Vec<String>,
    /// hypotheses kept while searching (1: the single best unit every time)
    pub beam: usize,
    /// word start and end times
    pub words: bool,
    /// cut the recording by voice activity even when it fits one segment
    pub force_vad: bool,
    /// encoder frames in one batch of segments at most; 0 = what suits the device
    pub batch_frames: usize,
    pub vad: vad::Settings,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            language: String::new(),
            candidates: Vec::new(),
            beam: 4,
            words: false,
            force_vad: false,
            batch_frames: std::env::var("CMF_TINYASR_BATCH_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            vad: vad::Settings::default(),
        }
    }
}

impl Options {
    /// `ru` names the language, `ru,en,kk` a choice of them, `auto` or nothing leaves it open.
    pub fn choose(&mut self, languages: &str) {
        let list: Vec<String> = languages.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && s != "auto").collect();
        (self.language, self.candidates) = match list.len() {
            1 => (list[0].clone(), Vec::new()),
            _ => (String::new(), list),
        };
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// One stretch of speech and what was said in it.
#[derive(Clone, Debug)]
pub struct Segment {
    /// seconds from the start of the recording
    pub start: f64,
    pub end: f64,
    pub language: String,
    pub text: String,
    /// present when [`Options::words`] was set
    pub words: Vec<Word>,
    /// mean log-probability of its units
    pub logprob: f32,
}

/// What [`Transcriber::transcribe`] returns.
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub text: String,
    pub segments: Vec<Segment>,
    /// languages by seconds of speech, the most spoken first
    pub languages: Vec<(String, f64)>,
    pub audio_s: f64,
    pub speech_s: f64,
    /// seconds of work by stage
    pub vad_s: f64,
    pub language_s: f64,
    pub unpack_s: f64,
    pub features_s: f64,
    pub encoder_s: f64,
    pub decode_s: f64,
}

impl Output {
    /// Seconds of work: everything after the audio was read and the packs were unpacked.
    pub fn total_s(&self) -> f64 {
        self.vad_s + self.language_s + self.features_s + self.encoder_s + self.decode_s
    }
}

impl Output {
    /// The segments in the shape subtitles are written from.
    pub fn transcript(&self) -> crate::gigaam::Transcript {
        let word = |w: &Word| crate::gigaam::Word { text: w.text.clone(), start: w.start, end: w.end };
        crate::gigaam::Transcript {
            text: self.text.clone(),
            segments: self.segments.iter().map(|s| crate::gigaam::Segment { start: s.start, end: s.end, text: s.text.clone(), words: s.words.iter().map(word).collect() }).collect(),
        }
    }
}

/// A loaded TinyASR file.
pub struct Transcriber {
    model: Arc<CmfModel>,
    /// tensor names shared by all the packs
    names: Vec<String>,
    packs: Vec<Info>,
    languages: Vec<Language>,
    fbank: fbank::Fbank,
    vad: Option<vad::Vad>,
    lid: Option<lid::Lid>,
    /// weights somebody still uses
    known: Mutex<Vec<Weak<Weights>>>,
    /// packs ready to run, the last used at the end
    live: Mutex<Vec<(usize, Arc<Live>)>>,
    keep: usize,
}

/// The language detector of a file: its network as a pack, the languages of
/// its head, and the router's `[languages][1 + directions][dim]`.
fn load_lid(m: &CmfModel, names: &[String]) -> Result<lid::Lid, String> {
    let e = m.tensor("lid").ok_or("TinyASR file: no lid")?;
    let w = pack::decode_pack(m.entry_bytes(e), &[], names, None)?;
    let mut router = Vec::new();
    if let Some(e) = m.tensor("lid.router") {
        let codes = lines(m, "lid.router.languages")?;
        let [n, planes, dim] = e.shape[..] else { return Err("TinyASR file: a damaged router".into()) };
        let v = crate::gigaam::tensor_f32(m, "lid.router")?;
        if codes.len() != n || planes == 0 || v.len() != n * planes * dim {
            return Err("TinyASR file: a damaged router".into());
        }
        let missed = crate::gigaam::tensor_f32(m, "lid.router.missed")?;
        if missed.len() != n {
            return Err("TinyASR file: a damaged router".into());
        }
        let planes = v.chunks_exact(planes * dim).zip(missed);
        router = codes.into_iter().zip(planes).map(|(code, (v, missed))| lid::Topology { code, mean: v[..dim].to_vec(), basis: v[dim..].to_vec(), missed }).collect();
    }
    lid::Lid::new(w, lines(m, "lid.languages")?, router)
}

/// The language detector's name for a language of the packs.
pub fn spoken(tag: &str) -> &str {
    match tag {
        "ku-Kurmanji" => "kmr",
        "ku-Sorani" => "ckb",
        _ => tag.split('-').next().unwrap_or(tag),
    }
}

fn lines(m: &CmfModel, name: &str) -> Result<Vec<String>, String> {
    let e = m.tensor(name).ok_or_else(|| format!("TinyASR file: no {name}"))?;
    let s = std::str::from_utf8(m.entry_bytes(e)).map_err(|_| format!("{name}: not text"))?;
    Ok(s.split('\n').map(|s| s.to_string()).collect())
}

impl Transcriber {
    pub fn load(model: &Arc<CmfModel>) -> Result<Self, String> {
        if !is_tinyasr(model) {
            return Err(format!("not a TinyASR file (arch '{}')", model.header.arch.arch_name));
        }
        let meta = model.header.provenance.as_ref().and_then(|p| p.get("tinyasr")).ok_or("TinyASR file without its settings (header provenance.tinyasr)")?;
        let version = meta.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
        if version != 1 {
            return Err(format!("this TinyASR file has layout {version}; this build reads layout 1 — update cortiq"));
        }
        let mut packs = Vec::new();
        for (i, p) in meta.get("packs").and_then(|p| p.as_array()).ok_or("TinyASR file: no packs")?.iter().enumerate() {
            let parents: Vec<usize> = p.get("parents").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
            if parents.iter().any(|p| *p >= i) || parents.len() > 2 {
                return Err("TinyASR file: a pack stored against a later one".into());
            }
            packs.push(Info {
                name: p.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                cfg: p.get("cfg").and_then(|v| v.as_object()).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect()).unwrap_or_default(),
                text: Text(p.get("text").and_then(|v| v.as_object()).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()).unwrap_or_default()),
                parents,
            });
        }
        let mut languages = Vec::new();
        for l in meta.get("languages").and_then(|p| p.as_array()).into_iter().flatten() {
            let num = |k: &str| l.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
            match (l.get("tag").and_then(|v| v.as_str()), num("pack"), num("index")) {
                (Some(tag), Some(pack), Some(index)) if pack < packs.len() => languages.push(Language { tag: tag.to_string(), pack, index }),
                _ => return Err("TinyASR file: a damaged list of languages".into()),
            }
        }
        if languages.is_empty() {
            return Err("TinyASR file: no languages".into());
        }
        let names = lines(model, "names")?;
        Ok(Self {
            lid: if model.tensor("lid").is_some() { Some(load_lid(model, &names)?) } else { None },
            names,
            known: Mutex::new(vec![Weak::new(); packs.len()]),
            packs,
            languages,
            fbank: fbank::Fbank::new(),
            vad: if model.tensor("vad.decoder.rnn.weight_ih").is_some() { Some(vad::Vad::load(model)?) } else { None },
            live: Mutex::new(Vec::new()),
            keep: std::env::var("CMF_TINYASR_PACKS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(1),
            model: model.clone(),
        })
    }

    pub fn languages(&self) -> &[Language] {
        &self.languages
    }

    /// Can this file tell languages apart?
    pub fn has_lid(&self) -> bool {
        self.lid.is_some()
    }

    /// What a choice of languages comes to: the ones named, or one writing of each the file knows.
    fn choice(&self, candidates: &[String]) -> Result<Vec<usize>, String> {
        let mut out: Vec<usize> = Vec::new();
        if candidates.is_empty() {
            // Uzbek is written in Latin letters unless asked otherwise
            let first = ["uz-Latn"].iter().filter_map(|t| self.languages.iter().position(|l| l.tag == *t));
            for i in first.chain(0..self.languages.len()) {
                if !out.iter().any(|o| spoken(&self.languages[*o].tag) == spoken(&self.languages[i].tag)) {
                    out.push(i);
                }
            }
            return Ok(out);
        }
        for c in candidates {
            let i = self.language(c).ok_or_else(|| self.unknown(c))?;
            if !out.contains(&i) {
                out.push(i);
            }
        }
        Ok(out)
    }

    fn unknown(&self, tag: &str) -> String {
        format!("the file does not know the language '{tag}'; it has: {}", self.languages.iter().map(|l| l.tag.as_str()).collect::<Vec<_>>().join(", "))
    }

    /// The languages of a recording's phrases, out of `candidates` (empty: all of them).
    fn languages_of(&self, phrases: &[&[f32]], candidates: &[String], pool: Option<&Pool>) -> Result<Vec<usize>, String> {
        let choice = self.choice(candidates)?;
        if choice.len() == 1 {
            return Ok(vec![choice[0]; phrases.len()]);
        }
        let lid = self.lid.as_ref().ok_or("this file cannot tell languages apart: name the language")?;
        let heads: Vec<&[f32]> = phrases.iter().map(|p| &p[..p.len().min(HEARD)]).collect();
        let codes: Vec<&str> = choice.iter().map(|i| spoken(&self.languages[*i].tag)).collect();
        let scores: Vec<Vec<f32>> = lid.hear(&heads, pool).iter().map(|h| lid.scores(h, &codes)).collect();
        Ok(lid::path(&scores, lid::CHANGE).into_iter().map(|i| choice[i]).collect())
    }

    pub fn lid(&self) -> Option<&lid::Lid> {
        self.lid.as_ref()
    }

    pub fn has_vad(&self) -> bool {
        self.vad.is_some()
    }

    /// The language a tag asks for: the tag itself, or the first language of
    /// the same family (`en-US` → `en`, `zh` → `zh-Hans`). `uz:en` is the
    /// English of the pack `uz`.
    pub fn language(&self, tag: &str) -> Option<usize> {
        if let Some((pack, tag)) = tag.split_once(':') {
            return self.languages.iter().position(|l| self.packs[l.pack].name == pack && l.tag == tag);
        }
        let want = tag.trim().replace('_', "-").to_lowercase();
        let family = |t: &str| t.split('-').next().unwrap_or("").to_lowercase();
        self.languages
            .iter()
            .position(|l| l.tag.to_lowercase() == want)
            .or_else(|| self.languages.iter().position(|l| family(&l.tag) == want.split('-').next().unwrap_or("") && !want.is_empty()))
    }

    /// The weights of a pack; its relatives are unpacked first and forgotten afterwards.
    fn weights(&self, pack: usize, pool: Option<&Pool>) -> Result<Arc<Weights>, String> {
        if let Some(w) = self.known.lock().unwrap()[pack].upgrade() {
            return Ok(w);
        }
        let info = &self.packs[pack];
        let parents = info.parents.iter().map(|p| self.weights(*p, pool)).collect::<Result<Vec<_>, _>>()?;
        let name = format!("pack.{}", info.name);
        let e = self.model.tensor(&name).ok_or_else(|| format!("TinyASR file: no {name}"))?;
        let w = Arc::new(pack::decode_pack(self.model.entry_bytes(e), &parents, &self.names, pool)?);
        self.known.lock().unwrap()[pack] = Arc::downgrade(&w);
        Ok(w)
    }

    /// A pack ready to run.
    pub(crate) fn live(&self, pack: usize, pool: Option<&Pool>) -> Result<Arc<Live>, String> {
        let mut live = self.live.lock().unwrap();
        if let Some(i) = live.iter().position(|(p, _)| *p == pack) {
            let l = live.remove(i);
            live.push(l);
            return Ok(live.last().unwrap().1.clone());
        }
        let w = self.weights(pack, pool)?;
        let info = &self.packs[pack];
        let l = Arc::new(Live {
            program: Program::new(w, &info.cfg, front_frames(fbank::Fbank::frames(MAX_SEGMENT)))?,
            pieces: lines(&self.model, &format!("pieces.{}", info.name))?,
            decoders: Mutex::new(BTreeMap::new()),
        });
        while live.len() >= self.keep {
            live.remove(0);
        }
        live.push((pack, l.clone()));
        Ok(l)
    }

    fn decoder(&self, live: &Live, lang: &Language) -> Result<Arc<Decoder>, String> {
        let mut d = live.decoders.lock().unwrap();
        if let Some(d) = d.get(&lang.index) {
            return Ok(d.clone());
        }
        let info = &self.packs[lang.pack];
        let new = Arc::new(Decoder::new(&live.program.weights, &info.cfg, &info.text, &live.pieces, lang.index)?);
        d.insert(lang.index, new.clone());
        Ok(new)
    }

    /// Encoder rows of clips of at most 30 s in the languages `langs` of one
    /// pack, back to back, with the number of rows of each.
    pub(crate) fn encode(&self, live: &Live, clips: &[&[f32]], langs: &[usize], out: &mut Output, pool: Option<&Pool>) -> (Vec<f32>, Vec<usize>) {
        let p = &live.program;
        let t0 = Instant::now();
        let mels: Vec<Vec<f32>> = clips.iter().map(|c| self.fbank.features(c, pool)).collect();
        out.features_s += t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let segs: Vec<usize> = mels.iter().map(|m| front_frames(m.len() / N_MEL)).collect();
        let (m, l): (Vec<&[f32]>, Vec<usize>) = mels.iter().zip(langs).zip(&segs).filter(|(_, n)| **n > 0).map(|((m, l), _)| (m.as_slice(), *l)).unzip();
        let mut y = Vec::new();
        if !m.is_empty() {
            let sizes: Vec<usize> = m.iter().map(|m| front_frames(m.len() / N_MEL)).collect();
            y = divided(&sizes, |n| crate::gpu::tinyasr_encode(p, &m[..n], &l[..n]), |a, b| host(p, &m[a..b], &l[a..b], pool));
        }
        out.encoder_s += t1.elapsed().as_secs_f64();
        (y, segs.iter().map(|n| n.div_ceil(p.regs[p.output].ds)).collect())
    }

    /// Transcribe mono 16 kHz samples.
    pub fn transcribe(&self, samples: &[f32], opts: &Options, pool: Option<&Pool>) -> Result<Output, String> {
        let mut out = Output { audio_s: samples.len() as f64 / SR as f64, ..Default::default() };
        let named = match opts.language.as_str() {
            "" | "auto" => None,
            l => Some(self.language(l).ok_or_else(|| self.unknown(l))?),
        };
        let t0 = Instant::now();
        // a clip in a language that was named goes in whole
        let whole = samples.len() <= MAX_SEGMENT && (self.vad.is_none() || named.is_some() && !opts.force_vad);
        let bounds: Vec<(f64, f64)> = if whole {
            vec![(0.0, out.audio_s)]
        } else {
            let vad = self.vad.as_ref().ok_or("this recording is longer than 30 s and the file has no voice activity model to cut it")?;
            let p = vad.probabilities(samples, pool);
            let spans = vad::split_long(vad::stretches(&p, &opts.vad), &p, &opts.vad);
            vad::segments(&spans, out.audio_s, &opts.vad, |_, _| true).into_iter().map(|(a, b, _)| (a, b)).collect()
        };
        out.vad_s = t0.elapsed().as_secs_f64();
        let cut = |a: f64, b: f64| {
            let at = |s: f64| ((s * SR as f64).round() as usize).min(samples.len());
            &samples[at(a)..at(b)]
        };
        let t0 = Instant::now();
        let langs = match named {
            Some(l) => vec![l; bounds.len()],
            None => self.languages_of(&bounds.iter().map(|(a, b)| cut(*a, *b)).collect::<Vec<_>>(), &opts.candidates, pool)?,
        };
        out.language_s = t0.elapsed().as_secs_f64();
        // (from, to, language), in the order of the recording
        let jobs: Vec<(f64, f64, usize)> = bounds.into_iter().zip(langs).map(|((a, b), l)| (a, b, l)).collect();
        let mut done: Vec<Option<Segment>> = jobs.iter().map(|_| None).collect();
        let mut packs: Vec<usize> = Vec::new();
        for j in &jobs {
            let p = self.languages[j.2].pack;
            if !packs.contains(&p) {
                packs.push(p);
            }
        }
        let batch = match opts.batch_frames {
            // a card of its own gains from more at once, shared memory does not
            0 if cfg!(not(target_os = "macos")) && crate::gpu::enabled_here() => 20_000,
            0 => 6000,
            n => n,
        };
        for pack in packs {
            let mine: Vec<usize> = (0..jobs.len()).filter(|i| self.languages[jobs[*i].2].pack == pack).collect();
            let t = Instant::now();
            let live = self.live(pack, pool)?;
            out.unpack_s += t.elapsed().as_secs_f64();
            let clip = |i: usize| cut(jobs[i].0, jobs[i].1);
            let mut from = 0;
            while from < mine.len() {
                let (mut to, mut frames) = (from, 0);
                while to < mine.len() && (to == from || frames + clip(mine[to]).len() / (2 * fbank::HOP) <= batch) {
                    frames += clip(mine[to]).len() / (2 * fbank::HOP);
                    to += 1;
                }
                let part = &mine[from..to];
                let clips: Vec<&[f32]> = part.iter().map(|i| clip(*i)).collect();
                let langs: Vec<usize> = part.iter().map(|i| self.languages[jobs[*i].2].index).collect();
                let (rows, segs) = self.encode(&live, &clips, &langs, &mut out, pool);
                let t = Instant::now();
                let decoders = part.iter().map(|i| self.decoder(&live, &self.languages[jobs[*i].2])).collect::<Result<Vec<_>, _>>()?;
                let mut starts = vec![0usize];
                segs.iter().for_each(|n| starts.push(starts.last().unwrap() + n));
                let found: Vec<Mutex<Decoded>> = part.iter().map(|_| Mutex::default()).collect();
                let search = |a: usize, b: usize| {
                    for i in a..b {
                        let d = &decoders[i];
                        let w = d.width();
                        let enc = d.project(&rows[starts[i] * w..starts[i + 1] * w], None);
                        *found[i].lock().unwrap() = d.search(&enc, opts.beam);
                    }
                };
                match pool {
                    Some(p) if part.len() > 1 => p.run_rows_grain(part.len(), 1, &search),
                    _ => search(0, part.len()),
                }
                for (i, d) in part.iter().zip(found) {
                    let (a, b, l) = jobs[*i];
                    let d = d.into_inner().unwrap();
                    let l = &self.languages[l];
                    let (text, words) = write(&d, &live.pieces, &self.packs[pack].text, l, a);
                    out.speech_s += b - a;
                    done[*i] = Some(Segment {
                        start: a,
                        end: b,
                        language: l.tag.clone(),
                        text,
                        words: if opts.words { words } else { Vec::new() },
                        logprob: d.score / d.units.len().max(1) as f32,
                    });
                }
                out.decode_s += t.elapsed().as_secs_f64();
                from = to;
            }
        }
        out.segments = done.into_iter().flatten().filter(|s| !s.text.is_empty()).collect();
        for s in &out.segments {
            if !out.text.is_empty() && !unspaced(&s.language) {
                out.text.push(' ');
            }
            out.text.push_str(&s.text);
            match out.languages.iter_mut().find(|l| l.0 == s.language) {
                Some(l) => l.1 += s.end - s.start,
                None => out.languages.push((s.language.clone(), s.end - s.start)),
            }
        }
        out.languages.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }

    /// Parity tooling: features, front end and encoder rows of one clip.
    pub fn trace(&self, samples: &[f32], language: &str, pool: Option<&Pool>) -> Result<Vec<(String, Vec<f32>, usize)>, String> {
        let l = &self.languages[self.language(language).ok_or("no such language")?];
        let live = self.live(l.pack, pool)?;
        let mel = self.fbank.features(samples, pool);
        let front = live.program.front_host(&mel, pool);
        let (y, _) = self.encode(&live, &[samples], &[l.index], &mut Output::default(), pool);
        let p = &live.program;
        Ok(vec![("feats".into(), mel, N_MEL), ("embed".into(), front, p.dim), ("enc".into(), y, p.regs[p.output].cols)])
    }
}

/// Encoder rows of segments of log-mel frames on the processor.
fn host(p: &Program, mels: &[&[f32]], langs: &[usize], pool: Option<&Pool>) -> Vec<f32> {
    let mut x = Vec::new();
    for (mel, &k) in mels.iter().zip(langs) {
        let mut rows = p.front_host(mel, pool);
        if let Some(l) = p.lang.get(k * p.dim..(k + 1) * p.dim) {
            rows.chunks_exact_mut(p.dim).for_each(|r| crate::gigaam::ops::axpy(r, 1.0, l));
        }
        x.extend(rows);
    }
    let segs: Vec<usize> = mels.iter().map(|m| front_frames(m.len() / N_MEL)).collect();
    p.run_host(x, &segs, pool)
}

/// The rows of a batch of segments of `sizes`: `device` takes the first ones
/// (their number), `host` those left to the processor, or all of them when
/// there is no device.
fn divided(sizes: &[usize], device: impl Fn(usize) -> Option<Vec<f32>> + Sync, host: impl Fn(usize, usize) -> Vec<f32>) -> Vec<f32> {
    let n = sizes.len();
    let own = (host_share() * sizes.iter().sum::<usize>() as f32) as usize;
    let (mut cut, mut rest) = (n, 0);
    while cut > 1 && rest + sizes[cut - 1] / 2 <= own {
        cut -= 1;
        rest += sizes[cut];
    }
    if cut == n {
        return device(n).unwrap_or_else(|| host(0, n));
    }
    let (theirs, mine) = std::thread::scope(|s| {
        let theirs = s.spawn(|| device(cut));
        let mine = host(cut, n);
        (theirs.join().expect("the device's thread"), mine)
    });
    let mut y = theirs.unwrap_or_else(|| host(0, cut));
    y.extend(mine);
    y
}

/// The part of a batch the processor encodes while the device does the rest.
/// On an M4 its matrix unit has nearly half the speed of the GPU, and the two
/// hardly slow each other down; elsewhere the device works alone. A fixed
/// part, so that a recording always gives the same text.
/// `CMF_TINYASR_HOST_SHARE` sets it (0 … 1).
fn host_share() -> f32 {
    static SHARE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SHARE.get_or_init(|| {
        if let Some(v) = std::env::var("CMF_TINYASR_HOST_SHARE").ok().and_then(|v| v.parse::<f32>().ok()) {
            return v.clamp(0.0, 1.0);
        }
        #[cfg(target_os = "macos")]
        if crate::gpu_metal::device_name().as_deref() == Some("Apple M4") {
            return 0.28;
        }
        0.0
    })
}

/// Languages written without spaces between words.
fn unspaced(tag: &str) -> bool {
    matches!(tag.split('-').next().unwrap_or(""), "zh" | "yue" | "ja" | "th" | "lo" | "my" | "km")
}

/// Units ids below this are shared marks: 13 and 14 the quotes, 12 the end of an utterance.
const FIRST_WRITTEN: u32 = 3;

/// The text of a segment and its words.
fn write(d: &Decoded, pieces: &[String], text: &Text, lang: &Language, start: f64) -> (String, Vec<Word>) {
    let quotes: Vec<char> = text.get(lang.index, "quotes").unwrap_or("").chars().collect();
    let by_piece = unspaced(&lang.tag);
    let (mut s, mut words) = (String::new(), Vec::<Word>::new());
    for u in &d.units {
        if u.id < FIRST_WRITTEN || u.id == 12 {
            continue;
        }
        let piece = match (u.id, quotes.as_slice()) {
            (13, [open, _]) => open.to_string(),
            (14, [_, close]) => close.to_string(),
            _ => pieces[u.id as usize].replace('▁', " "),
        };
        let (a, b) = (start + u.at as f64 * SHIFT, start + (u.at + u.len.max(1)) as f64 * SHIFT);
        for (i, part) in piece.split(' ').enumerate() {
            let fresh = i > 0 || s.is_empty() || by_piece && part.chars().any(|c| c.is_alphanumeric());
            if i > 0 && !s.is_empty() && !s.ends_with(' ') {
                s.push(' ');
            }
            s.push_str(part);
            if part.is_empty() {
                // the word begins with the next piece
                if i > 0 {
                    words.push(Word { text: String::new(), start: a, end: b });
                }
                continue;
            }
            match words.last_mut() {
                Some(w) if w.text.is_empty() => *w = Word { text: part.to_string(), start: a, end: b },
                Some(w) if !fresh => {
                    w.text.push_str(part);
                    w.end = b;
                }
                _ => words.push(Word { text: part.to_string(), start: a, end: b }),
            }
        }
    }
    words.retain(|w| !w.text.is_empty());
    (s.trim().to_string(), words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use decode::Unit;

    #[test]
    fn units_become_words_with_times() {
        let pieces: Vec<String> = ["<blk>", "<s>", "<unk>", "▁", ",", ".", "?", "!", ":", "…", "—", "-", "\"", "«", "»", "▁при", "вет", "мир"].iter().map(|s| s.to_string()).collect();
        let u = |id: u32, at: u32| Unit { id, at, len: 1, logp: 0.0 };
        let d = Decoded { units: vec![u(15, 10), u(16, 12), u(4, 13), u(3, 20), u(13, 21), u(17, 22), u(14, 24), u(5, 25), u(12, 26)], score: 0.0 };
        let l = Language { tag: "ru".into(), pack: 0, index: 0 };
        let (s, w) = write(&d, &pieces, &Text::default(), &l, 1.0);
        assert_eq!(s, "привет, «мир».");
        assert_eq!(w.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["привет,", "«мир»."]);
        assert!((w[0].start - 1.4).abs() < 1e-9 && (w[1].end - 2.04).abs() < 1e-9);
    }
}

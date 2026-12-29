use anyhow::{Context, Result};
use cortiq_engine::gigaam::{Segment, Transcript};
use cortiq_engine::nemotron_asr::words::WordTime;
use std::path::{Path, PathBuf};

/// The files of a transcript.
#[derive(clap::Args)]
pub struct Files {
    /// Write the transcript to a file instead of printing it: .txt is the
    /// text, .srt and .vtt are subtitles (GigaAM, and Nemotron with its word
    /// timestamps). May be given several times
    #[arg(long = "out", value_name = "FILE")]
    out: Vec<PathBuf>,
}

impl Files {
    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    fn timed(&self) -> bool {
        self.out.iter().any(|p| kind(p) != "txt")
    }

    /// Before the model runs: names nothing can be written to are of no use.
    pub fn check(&self, recordings: usize, times: bool) -> Result<()> {
        anyhow::ensure!(self.is_empty() || recordings == 1, "--out takes the transcript of one recording");
        for p in &self.out {
            anyhow::ensure!(matches!(kind(p).as_str(), "txt" | "srt" | "vtt"), "{}: use .txt, .srt or .vtt", p.display());
        }
        anyhow::ensure!(times || !self.timed(), "this model gives no times: write .txt");
        Ok(())
    }

    pub fn write(&self, t: &Transcript) -> Result<()> {
        for p in &self.out {
            let text = match kind(p).as_str() {
                "txt" => format!("{}\n", t.text.trim()),
                k => cortiq_server::transcriptions::subtitles(t, k == "vtt"),
            };
            std::fs::write(p, text).with_context(|| p.display().to_string())?;
        }
        Ok(())
    }
}

fn kind(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// Words in cues to read: up to two lines, cut at a pause, at the end of a
/// sentence and where another person speaks.
fn cues(words: &[WordTime]) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut speaker = None;
    for w in words {
        let next = out.last().is_none_or(|c| {
            let ended = c.text.ends_with(['.', '!', '?', '。', '！', '？']) && c.text.chars().count() > 30;
            ended || w.start - c.end > 0.8 || w.speaker != speaker || c.text.chars().count() + w.word.chars().count() > 80
        });
        speaker = w.speaker;
        match out.last_mut() {
            Some(c) if !next => {
                c.text.push(' ');
                c.text.push_str(&w.word);
                c.end = w.end;
            }
            _ => out.push(Segment { start: w.start, end: w.end, text: w.word.clone(), words: Vec::new() }),
        }
    }
    out
}

pub fn run(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    audio: &str,
    language: &str,
    task: &str,
    max_new_tokens: usize,
) -> Result<String> {
    crate::serve_settings::tell_the_stage("transcribing");
    cortiq_engine::whisper::transcribe(
        model,
        std::path::Path::new(audio),
        language,
        task,
        max_new_tokens,
    )
    .map_err(anyhow::Error::msg)
    .with_context(|| format!("transcribing {audio}"))
}

/// The languages LFM3-Audio is asked for by name.
const LANGUAGES: [(&str, &str); 24] = [
    ("en", "English"), ("ru", "Russian"), ("zh", "Chinese"), ("es", "Spanish"), ("fr", "French"), ("de", "German"), ("it", "Italian"),
    ("pt", "Portuguese"), ("ja", "Japanese"), ("ko", "Korean"), ("ar", "Arabic"), ("hi", "Hindi"), ("tr", "Turkish"), ("uk", "Ukrainian"),
    ("pl", "Polish"), ("nl", "Dutch"), ("cs", "Czech"), ("sv", "Swedish"), ("fi", "Finnish"), ("el", "Greek"), ("ro", "Romanian"),
    ("hu", "Hungarian"), ("vi", "Vietnamese"), ("id", "Indonesian"),
];

/// LFM3-Audio and LFM3-Omni: a chat model told to write down what it hears.
pub fn run_lfm3(model: &std::sync::Arc<cortiq_core::CmfModel>, audio: &str, language: &str, max_new_tokens: usize) -> Result<String> {
    use cortiq_engine::{Pipeline, SamplerConfig, lfm3_audio};
    crate::serve_settings::tell_the_stage("loading");
    let name = LANGUAGES.iter().find(|(code, _)| *code == language).map_or(language, |(_, name)| name);
    let mut pipe = Pipeline::from_model(model, SamplerConfig { temperature: 0.0, ..SamplerConfig::default() })?;
    pipe.sampler_config.suppress_tokens.extend(lfm3_audio::text_only_suppress(&pipe.tokenizer));
    let messages = [
        serde_json::json!({"role": "system", "content": format!("Perform ASR in {name}.")}),
        serde_json::json!({"role": "user", "content": [{"type": "audio", "audio": audio}]}),
    ];
    let ready = lfm3_audio::prepare(model, &pipe, &messages, None, None).map_err(anyhow::Error::msg).with_context(|| format!("reading {audio}"))?;
    let room = pipe.kv_cache.max_seq_len.saturating_sub(ready.token_ids.len());
    anyhow::ensure!(room > 0, "{audio}: the recording does not fit the model's context (CMF_MAX_SEQ raises it)");
    crate::serve_settings::tell_the_stage("transcribing");
    let out = match &ready.rows {
        Some(rows) => pipe.generate_from_embeds(&ready.token_ids, rows, max_new_tokens.min(room), None, None),
        None => pipe.generate_from_ids(&ready.token_ids, max_new_tokens.min(room), None, None),
    };
    Ok(out.map_err(anyhow::Error::msg)?.text.trim().to_string())
}

/// Nemotron 3.5 Transcribe: stream the transcript of every file to stdout
/// (one load for all of them; with several files each line is prefixed by
/// the file name).
pub fn run_nemotron(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    audio: &[String],
    prompt: Option<&str>,
    max_new_tokens: usize,
    stats: bool,
    timestamps: bool,
    files: &Files,
) -> Result<()> {
    use std::io::Write;
    let t0 = std::time::Instant::now();
    crate::serve_settings::tell_the_stage("loading");
    let tr = cortiq_engine::nemotron_asr::Transcriber::load(model).map_err(anyhow::Error::msg)?;
    let load_s = t0.elapsed().as_secs_f64();
    if stats {
        eprintln!("load {load_s:.1}s");
    }
    let pool = cortiq_engine::pool::Pool::from_env();
    let many = audio.len() > 1;
    anyhow::ensure!(
        !timestamps || tr.words.is_some(),
        "this file has no word timestamp head (repack it with cortiq 0.8.45 or later)"
    );
    files.check(audio.len(), tr.words.is_some())?;
    for path in audio {
        let samples = cortiq_engine::nemotron_asr::read_audio(std::path::Path::new(path))
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("reading {path}"))?;
        anyhow::ensure!(!samples.is_empty(), "{path}: no samples");
        // Parity tooling: CMF_NEMO_PARITY_DIR=<dir> CMF_NEMO_FORCE_IDS=<file of
        // whitespace-separated reference ids> dumps the intermediate tensors and
        // the teacher-forced logits instead of transcribing.
        if let Ok(dir) = std::env::var("CMF_NEMO_PARITY_DIR") {
            let ids: Vec<u32> = match std::env::var("CMF_NEMO_FORCE_IDS") {
                Ok(p) => std::fs::read_to_string(&p)?
                    .split_whitespace()
                    .map(|s| s.parse::<u32>())
                    .collect::<std::result::Result<_, _>>()?,
                Err(_) => Vec::new(),
            };
            tr.dump_parity(&samples, prompt, &ids, std::path::Path::new(&dir), pool.as_deref())
                .map_err(anyhow::Error::msg)?;
            eprintln!("parity dump written to {dir}");
            continue;
        }
        if !files.is_empty() {
            crate::serve_settings::tell_the_stage("transcribing");
            let out = tr
                .transcribe(&samples, prompt, max_new_tokens, files.timed(), pool.as_deref(), |_| {})
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("transcribing {path}"))?;
            let words = out.words.transpose().map_err(|e| anyhow::anyhow!("word timestamps: {e}"))?;
            crate::serve_settings::tell_the_stage("saving");
            files.write(&Transcript { text: out.text, segments: cues(&words.unwrap_or_default()) })?;
            continue;
        }
        let mut stdout = std::io::stdout();
        if many {
            let name = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
            let _ = write!(stdout, "{name}: ");
        }
        let mut first = true;
        let out = tr
            .transcribe(&samples, prompt, max_new_tokens, timestamps, pool.as_deref(), |piece| {
                let piece = if first { piece.trim_start() } else { piece };
                first = false;
                let _ = stdout.write_all(piece.as_bytes());
                let _ = stdout.flush();
            })
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("transcribing {path}"))?;
        println!();
        match &out.words {
            Some(Ok(words)) => {
                for w in words {
                    match w.speaker {
                        Some(s) if out.text.contains("<spk:") => {
                            println!("  {:9.3} {:9.3}  spk:{s}  {}", w.start, w.end, w.word)
                        }
                        _ => println!("  {:9.3} {:9.3}  {}", w.start, w.end, w.word),
                    }
                }
            }
            Some(Err(e)) => eprintln!("{path}: word timestamps failed: {e}"),
            None => {}
        }
        if stats {
            let n_gen = out.ids.len();
            eprintln!(
                "{path}: audio {:.2}s | audio encoder {:.2}s | prefill {} tokens ({} audio) {:.2}s = {:.0} tok/s | decode {} tokens {:.2}s = {:.1} tok/s{} | real-time factor {:.3}",
                out.audio_s,
                out.encode_s,
                out.prompt_tokens,
                out.audio_tokens,
                out.prefill_s,
                out.prompt_tokens as f64 / out.prefill_s.max(1e-9),
                n_gen,
                out.decode_s,
                n_gen as f64 / out.decode_s.max(1e-9),
                if out.words.is_some() { format!(" | word timestamps {:.2}s", out.words_s) } else { String::new() },
                (out.encode_s + out.prefill_s + out.decode_s + out.words_s) / out.audio_s.max(1e-9),
            );
        }
    }
    Ok(())
}

/// GigaAM-v4: transcribe every file (one load for all of them; with several
/// files each line is prefixed by the file name).
#[allow(clippy::too_many_arguments)]
pub fn run_gigaam(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    audio: &[String],
    head: &str,
    stats: bool,
    timestamps: bool,
    json: bool,
    vad: bool,
    files: &Files,
) -> Result<()> {
    use cortiq_engine::gigaam::{self, Heads};
    files.check(audio.len(), true)?;
    let heads = match head {
        "e2e" | "text" => Heads::E2e,
        "raw" => Heads::Raw,
        "both" => Heads::Both,
        other => anyhow::bail!("--head {other}: use e2e (formatted text), raw (lower-case words) or both"),
    };
    let t0 = std::time::Instant::now();
    crate::serve_settings::tell_the_stage("loading");
    let tr = gigaam::Transcriber::load(model).map_err(anyhow::Error::msg)?;
    if stats {
        eprintln!("load {:.2}s ({}, device {})", t0.elapsed().as_secs_f64(), tr.revision, cortiq_engine::gpu::backend_name());
    }
    let pool = cortiq_engine::pool::Pool::from_env();
    let opts = gigaam::Options { heads, words: timestamps, force_vad: vad, ..Default::default() };
    let many = audio.len() > 1;
    for path in audio {
        let t1 = std::time::Instant::now();
        let samples = gigaam::read_audio(std::path::Path::new(path)).map_err(anyhow::Error::msg)?;
        let read_s = t1.elapsed().as_secs_f64();
        // Parity tooling: CMF_GIGAAM_TRACE_DIR=<dir> writes the intermediate
        // tensors of a clip of at most 30 s as .npy instead of transcribing.
        if let Ok(dir) = std::env::var("CMF_GIGAAM_TRACE_DIR") {
            std::fs::create_dir_all(&dir)?;
            for (name, data, width) in tr.trace(&samples, pool.as_deref()).map_err(anyhow::Error::msg)? {
                write_npy(&std::path::Path::new(&dir).join(format!("{name}.npy")), &data, width)?;
            }
            eprintln!("trace written to {dir}");
            continue;
        }
        crate::serve_settings::tell_the_stage("transcribing");
        let out = tr.transcribe(&samples, &opts, pool.as_deref()).map_err(anyhow::Error::msg).with_context(|| format!("transcribing {path}"))?;
        if !files.is_empty() {
            crate::serve_settings::tell_the_stage("saving");
            files.write(out.e2e.as_ref().or(out.raw.as_ref()).unwrap_or(&Transcript::default()))?;
        } else if json {
            let part = |t: &Option<gigaam::Transcript>| {
                t.as_ref().map(|t| {
                    serde_json::json!({
                        "text": t.text,
                        "segments": t.segments.iter().map(|s| serde_json::json!({
                            "start": s.start, "end": s.end, "text": s.text,
                            "words": s.words.iter().map(|w| serde_json::json!({"word": w.text, "start": w.start, "end": w.end})).collect::<Vec<_>>(),
                        })).collect::<Vec<_>>(),
                    })
                })
            };
            println!(
                "{}",
                serde_json::json!({
                    "file": path, "duration": out.audio_s, "e2e": part(&out.e2e), "raw": part(&out.raw),
                    "seconds": {"vad": out.vad_s, "features": out.features_s, "encoder": out.encoder_s, "decode": out.decode_s, "total": out.total_s()},
                })
            );
        } else {
            let name = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
            for (label, t) in [("", &out.e2e), ("raw: ", &out.raw)] {
                let Some(t) = t else { continue };
                let label = if heads == Heads::Both { label } else { "" };
                if many {
                    println!("{name}: {label}{}", t.text);
                } else {
                    println!("{label}{}", t.text);
                }
                if timestamps {
                    for w in t.segments.iter().flat_map(|s| &s.words) {
                        println!("  {:9.3} {:9.3}  {}", w.start, w.end, w.text);
                    }
                }
            }
        }
        if stats {
            let total = out.total_s();
            eprintln!(
                "{path}: audio {:.2}s (speech {:.2}s, {} segments) | read {:.3}s | vad {:.3}s | features {:.3}s | encoder {:.3}s | decode {:.3}s | total {:.3}s = {:.1}x real time (RTF {:.4})",
                out.audio_s,
                out.speech_s,
                out.e2e.as_ref().or(out.raw.as_ref()).map_or(0, |t| t.segments.len()),
                read_s,
                out.vad_s,
                out.features_s,
                out.encoder_s,
                out.decode_s,
                total,
                out.audio_s / total.max(1e-9),
                total / out.audio_s.max(1e-9),
            );
        }
    }
    Ok(())
}

/// How to run a TinyASR file.
pub struct Tiny {
    /// one language, several to choose from, or nothing
    pub language: String,
    pub beam: u8,
    pub stats: bool,
    pub timestamps: bool,
    pub json: bool,
    pub vad: bool,
}

/// TinyASR: transcribe every file, one load for all of them.
pub fn run_tinyasr(model: &std::sync::Arc<cortiq_core::CmfModel>, audio: &[String], how: &Tiny, files: &Files) -> Result<()> {
    use cortiq_engine::tinyasr;
    files.check(audio.len(), true)?;
    let t0 = std::time::Instant::now();
    crate::serve_settings::tell_the_stage("loading");
    let tr = tinyasr::Transcriber::load(model).map_err(anyhow::Error::msg)?;
    if how.stats {
        eprintln!("load {:.3}s ({} languages, device {})", t0.elapsed().as_secs_f64(), tr.languages().len(), cortiq_engine::gpu::backend_name());
    }
    let pool = cortiq_engine::pool::Pool::from_env();
    let mut opts = tinyasr::Options { beam: how.beam as usize, words: how.timestamps, force_vad: how.vad, ..Default::default() };
    opts.choose(&how.language);
    let many = audio.len() > 1;
    for path in audio {
        let t1 = std::time::Instant::now();
        let samples = tinyasr::read_audio(Path::new(path)).map_err(anyhow::Error::msg)?;
        let read_s = t1.elapsed().as_secs_f64();
        // Parity tooling: CMF_TINYASR_TRACE_DIR=<dir> writes the intermediate
        // tensors of a clip of at most 30 s as .npy instead of transcribing.
        if let Ok(dir) = std::env::var("CMF_TINYASR_TRACE_DIR") {
            std::fs::create_dir_all(&dir)?;
            for (name, data, width) in tr.trace(&samples, &how.language, pool.as_deref()).map_err(anyhow::Error::msg)? {
                write_npy(&Path::new(&dir).join(format!("{name}.npy")), &data, width)?;
            }
            eprintln!("trace written to {dir}");
            continue;
        }
        crate::serve_settings::tell_the_stage("transcribing");
        let out = tr.transcribe(&samples, &opts, pool.as_deref()).map_err(anyhow::Error::msg).with_context(|| format!("transcribing {path}"))?;
        let several = out.languages.len() > 1;
        if !files.is_empty() {
            crate::serve_settings::tell_the_stage("saving");
            files.write(&out.transcript())?;
        } else if how.json {
            println!(
                "{}",
                serde_json::json!({
                    "file": path, "duration": out.audio_s, "text": out.text,
                    "languages": out.languages.iter().map(|(l, s)| serde_json::json!({"language": l, "seconds": s})).collect::<Vec<_>>(),
                    "segments": out.segments.iter().map(|s| serde_json::json!({
                        "start": s.start, "end": s.end, "language": s.language, "text": s.text,
                        "words": s.words.iter().map(|w| serde_json::json!({"word": w.text, "start": w.start, "end": w.end})).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                    "seconds": {"unpack": out.unpack_s, "vad": out.vad_s, "language": out.language_s, "features": out.features_s, "encoder": out.encoder_s, "decode": out.decode_s, "total": out.total_s()},
                })
            );
        } else {
            let name = if many { format!("{}: ", Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path)) } else { String::new() };
            if several {
                // a line for every change of language
                for run in out.segments.chunk_by(|a, b| a.language == b.language) {
                    println!("{name}[{}] {}", run[0].language, run.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "));
                }
            } else {
                println!("{name}{}", out.text);
            }
            if how.timestamps {
                for w in out.segments.iter().flat_map(|s| &s.words) {
                    println!("  {:9.3} {:9.3}  {}", w.start, w.end, w.text);
                }
            }
        }
        if how.stats {
            let total = out.total_s();
            eprintln!(
                "{path}: audio {:.2}s (speech {:.2}s, {} segments, {}) | read {:.3}s | unpack {:.3}s | vad {:.3}s | language {:.3}s | features {:.3}s | encoder {:.3}s | decode {:.3}s | total {:.3}s = {:.1}x real time",
                out.audio_s,
                out.speech_s,
                out.segments.len(),
                out.languages.iter().map(|l| l.0.as_str()).collect::<Vec<_>>().join("+"),
                read_s,
                out.unpack_s,
                out.vad_s,
                out.language_s,
                out.features_s,
                out.encoder_s,
                out.decode_s,
                total,
                out.audio_s / total.max(1e-9),
            );
        }
    }
    Ok(())
}

/// A `[rows, width]` float32 array as a NumPy `.npy` file.
fn write_npy(path: &std::path::Path, data: &[f32], width: usize) -> Result<()> {
    use std::io::Write;
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", data.len() / width.max(1), width);
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_cut_into_cues_where_a_reader_stops() {
        let w = |word: &str, start: f64, speaker| WordTime { word: word.into(), start, end: start + 0.3, speaker: Some(speaker) };
        let words = [
            w("The", 0.0, 0),
            w("first", 0.4, 0),
            w("sentence", 0.8, 0),
            w("is", 1.2, 0),
            w("long", 1.6, 0),
            w("enough.", 2.0, 0),
            w("Next", 2.4, 0),
            w("after", 4.0, 0),
            w("Another", 4.4, 1),
        ];
        let got: Vec<_> = cues(&words).into_iter().map(|c| (c.start, c.text)).collect();
        let want = [(0.0, "The first sentence is long enough."), (2.4, "Next"), (4.0, "after"), (4.4, "Another")];
        assert_eq!(got, want.map(|(t, s)| (t, s.to_string())));
        assert!(cues(&[]).is_empty());
    }

    #[test]
    fn a_transcript_goes_to_files_the_model_can_fill() {
        let dir = tempfile::tempdir().unwrap();
        let files = |names: &[&str]| Files { out: names.iter().map(|n| dir.path().join(n)).collect() };
        assert!(files(&["a.srt"]).check(1, false).is_err());
        assert!(files(&["a.txt"]).check(2, true).is_err());
        assert!(files(&["a.doc"]).check(1, true).is_err());
        let f = files(&["a.txt", "a.srt"]);
        f.check(1, true).unwrap();
        f.write(&Transcript { text: " Hi there. ".into(), segments: vec![Segment { start: 0.5, end: 1.0, text: "Hi there.".into(), words: Vec::new() }] }).unwrap();
        let read = |n: &str| std::fs::read_to_string(dir.path().join(n)).unwrap();
        assert_eq!(read("a.txt"), "Hi there.\n");
        assert!(read("a.srt").contains("00:00:00,500 --> 00:00:01,000"));
    }
}

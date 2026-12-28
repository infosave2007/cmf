//! `cortiq tts` on a Drama 3 file.

use anyhow::{Context, ensure};
use cortiq_core::CmfModel;
use cortiq_engine::drama3::{Drama3, Frame, Options, Row, Voice, is_drama3};
use cortiq_engine::fish_dac::{CODEBOOKS, Decoder, Encoder, FRAME_SAMPLES, SAMPLE_RATE};
use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::pool::Pool;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn msg<T>(r: Result<T, String>) -> anyhow::Result<T> {
    r.map_err(anyhow::Error::msg)
}

/// What the command was asked for.
pub struct Say<'a> {
    pub text: &'a str,
    pub ref_audio: Option<&'a str>,
    pub ref_text: Option<&'a str>,
    pub temperature: Option<f32>,
    pub seed: u64,
    pub out: &'a str,
}

pub fn say(model: Arc<CmfModel>, ask: &Say) -> anyhow::Result<()> {
    debug_assert!(is_drama3(&model));
    let pool = Pool::from_env();
    if let Ok(dir) = std::env::var("CMF_D3_CODEC") {
        return codec_check(&model, Path::new(&dir), pool);
    }
    let stage = crate::serve_settings::tell_the_stage;
    let t = Instant::now();
    stage("loading");
    let voices = match (ask.ref_audio, ask.ref_text) {
        (Some(path), Some(text)) => {
            let wav = crate::wav_mono(path, SAMPLE_RATE)?;
            ensure!(!wav.is_empty(), "{path} holds no sound");
            vec![Voice { text: text.to_string(), frames: msg(Encoder::from_model(&model, pool.clone()))?.encode(&wav) }]
        }
        (Some(_), None) => anyhow::bail!("--ref-audio needs --ref-text (its transcript)"),
        (None, Some(_)) => anyhow::bail!("--ref-text needs --ref-audio (the recording it is the transcript of)"),
        (None, None) => Vec::new(),
    };
    let voice_s = t.elapsed().as_secs_f64();
    let mut trunk = Pipeline::from_model(&model, cortiq_engine::SamplerConfig::default())?;
    let mut d3 = msg(Drama3::from_model(&model, pool.clone()))?;
    if let Ok(dir) = std::env::var("CMF_D3_SCORE") {
        return score(&mut d3, &mut trunk, Path::new(&dir));
    }
    let load_s = t.elapsed().as_secs_f64() - voice_s;
    let mut o = Options { seed: ask.seed, ..Options::default() };
    if let Some(t) = ask.temperature {
        ensure!(t.is_finite() && t >= 0.0, "--temperature must not be negative");
        o.temperature = t;
    }
    stage("generating");
    let t = Instant::now();
    // the decoder's weights are read meanwhile
    let decoder = std::thread::spawn({
        let model = model.clone();
        move || Decoder::from_model(&model, pool)
    });
    let speech = msg(d3.speak(&mut trunk, ask.text, &voices, &o, &mut |_| true))?;
    let gen_s = t.elapsed().as_secs_f64();
    ensure!(!speech.frames.is_empty(), "the model ended the speech at once; another --seed may help");
    stage("decoding");
    let t = Instant::now();
    let decoder = msg(decoder.join().unwrap_or_else(|_| Err("the decoder's weights could not be read".into())))?;
    let mut wav = Vec::with_capacity(speech.frames.len() * FRAME_SAMPLES);
    let mut at = 0;
    for (_, n) in speech.chunks.iter().filter(|c| c.1 > 0) {
        wav.extend(decoder.decode(&speech.frames[at..at + n]));
        at += n;
    }
    let dec_s = t.elapsed().as_secs_f64();
    stage("saving");
    cortiq_engine::lfm3_speech::write_wav(Path::new(ask.out), &wav, SAMPLE_RATE).with_context(|| ask.out.to_string())?;
    let (n, secs) = (speech.frames.len(), wav.len() as f64 / SAMPLE_RATE as f64);
    println!("✓ wrote {} ({secs:.2}s, {SAMPLE_RATE} Hz, {n} frames, {} chunk{})", ask.out, speech.chunks.len(), if speech.chunks.len() == 1 { "" } else { "s" });
    if speech.cut {
        eprintln!("a chunk reached {} frames before the end of speech and was cut there", o.max_frames);
    }
    let drawn = gen_s - speech.prefill_s;
    eprintln!(
        "[loaded in {load_s:.1} s{} · {} prompt rows in {:.2} s · {:.1} frames/s (trunk {:.1} ms, tower {:.1} ms a frame) · decoded in {dec_s:.1} s · {:.2}× real time]",
        if voices.is_empty() { String::new() } else { format!(", the voice in {voice_s:.1} s") },
        speech.prompt_rows,
        speech.prefill_s,
        n as f64 / drawn.max(1e-9),
        speech.trunk_s * 1e3 / n as f64,
        speech.tower_s * 1e3 / n as f64,
        secs / (gen_s + dec_s).max(1e-9)
    );
    Ok(())
}

fn i32_rows(path: &Path) -> anyhow::Result<Vec<i32>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn write_f32<'a>(path: &Path, v: impl Iterator<Item = &'a f32>) -> anyhow::Result<()> {
    std::fs::write(path, v.flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).with_context(|| path.display().to_string())
}

fn frame(codes: &[i32]) -> Frame {
    std::array::from_fn(|i| codes[i].max(0) as u32)
}

/// Every `DIR/<id>.rows` (int32 `[n][11]`: the main token, then the codes) run
/// teacher-forced; `<id>.hidden`, `.main` and `.books` (f32) beside it.
fn score(d3: &mut Drama3, trunk: &mut Pipeline, dir: &Path) -> anyhow::Result<()> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|f| f.ok().map(|f| f.path())).filter(|p| p.extension().is_some_and(|e| e == "rows")).collect();
    files.sort();
    for f in files {
        let rows: Vec<Row> = i32_rows(&f)?.chunks_exact(CODEBOOKS + 1).map(|r| d3.row(r[0] as u32, frame(&r[1..]))).collect();
        let t = Instant::now();
        let s = msg(d3.score(trunk, &rows))?;
        println!("{} {} rows {:.2} s", f.display(), rows.len(), t.elapsed().as_secs_f64());
        write_f32(&f.with_extension("hidden"), s.hidden.iter())?;
        write_f32(&f.with_extension("main"), s.main.iter())?;
        write_f32(&f.with_extension("books"), s.books.iter().flatten())?;
    }
    Ok(())
}

/// `DIR/codes.i32` (`[T][10]`) decoded to `dec.f32` (its latents in
/// `up.f32`), `DIR/wav.f32` encoded to `enc.i32` (its latents in `pre.f32`).
fn codec_check(model: &Arc<CmfModel>, dir: &Path, pool: Option<Arc<Pool>>) -> anyhow::Result<()> {
    let frames: Vec<Frame> = i32_rows(&dir.join("codes.i32"))?.chunks_exact(CODEBOOKS).map(frame).collect();
    let (dec, enc) = (msg(Decoder::from_model(model, pool.clone()))?, msg(Encoder::from_model(model, pool))?);
    write_f32(&dir.join("up.f32"), dec.latents(&frames).iter())?;
    let t = Instant::now();
    let wav = dec.decode(&frames);
    println!("decoded {} frames in {:.2} s", frames.len(), t.elapsed().as_secs_f64());
    write_f32(&dir.join("dec.f32"), wav.iter())?;
    let b = std::fs::read(dir.join("wav.f32"))?;
    let wav: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    write_f32(&dir.join("pre.f32"), enc.latents(&wav).iter())?;
    let t = Instant::now();
    let codes = enc.encode(&wav);
    println!("encoded {} samples in {:.2} s", wav.len(), t.elapsed().as_secs_f64());
    std::fs::write(dir.join("enc.i32"), codes.iter().flatten().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}

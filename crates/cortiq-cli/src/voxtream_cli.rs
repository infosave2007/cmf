//! `cortiq tts` on a VoXtream3 package (`cortiq voxtream-pack`).

use anyhow::{Context, anyhow};
use cortiq_core::CmfModel;
use cortiq_engine::voxtream::{self as vx, Forced, Prompt, Timing, Voxtream};
use std::path::Path;
use std::sync::Arc;

/// Mono audio of a WAV file at its own rate (channels averaged).
fn read_wav(path: &str) -> anyhow::Result<(Vec<f32>, u32)> {
    let w = cortiq_engine::mimo_audio::decode_wav(&std::fs::read(path).with_context(|| path.to_string())?).map_err(anyhow::Error::msg)?;
    let n = w.frames();
    let ch = w.channels.len().max(1);
    Ok(((0..n).map(|i| w.channels.iter().map(|c| c[i]).sum::<f32>() / ch as f32).collect(), w.sample_rate))
}

fn f32_file(path: &Path) -> anyhow::Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn write_f32(path: &Path, v: &[f32]) -> anyhow::Result<()> {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).with_context(|| path.display().to_string())
}

fn json<T: serde::de::DeserializeOwned>(path: &Path) -> anyhow::Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(path).with_context(|| path.display().to_string())?)?)
}

/// A saved voice: the prompt's Mimi codes and speaker embedding.
#[derive(serde::Serialize, serde::Deserialize)]
struct VoiceFile {
    format: String,
    codes: Vec<Vec<u32>>,
    speaker: Vec<f32>,
}

const VOICE_FORMAT: &str = "voxtream3-voice-v1";

#[allow(clippy::too_many_arguments)]
pub fn say(model: Arc<CmfModel>, text: &str, lang: Option<&str>, ref_audio: Option<&str>, voice_file: Option<&str>, out: &str, seed: u64, speed: Option<f32>) -> anyhow::Result<()> {
    let pool = cortiq_engine::pool::Pool::from_env();
    let t0 = std::time::Instant::now();
    let v = Voxtream::from_model(&model, pool).map_err(anyhow::Error::msg)?;
    let t_load = t0.elapsed().as_secs_f64();
    if let Ok(dir) = std::env::var("CMF_VX_REF") {
        return parity(&v, Path::new(&dir));
    }
    let lang = lang.unwrap_or("en");
    let lang_id = v.model.cfg.language_id(lang).map_err(anyhow::Error::msg)?;
    let mut timing = Timing::default();
    let tp = std::time::Instant::now();
    let prompt = match (ref_audio, voice_file) {
        (Some(path), saved) => {
            let (wav, sr) = read_wav(path)?;
            let prompt = v.prompt(&wav, sr).map_err(anyhow::Error::msg)?;
            if let Some(vf) = saved {
                let file = VoiceFile { format: VOICE_FORMAT.into(), codes: prompt.codes.clone(), speaker: prompt.speaker.clone() };
                std::fs::write(vf, serde_json::to_vec(&file)?).with_context(|| vf.to_string())?;
                eprintln!("saved the voice to {vf}");
            }
            prompt
        }
        (None, Some(vf)) => {
            let file: VoiceFile = json(Path::new(vf))?;
            if file.format != VOICE_FORMAT || file.codes.len() != 32 || file.speaker.len() != 192 {
                anyhow::bail!("{vf} is not a VoXtream3 voice file (save one with --ref-audio <wav> --voice-file {vf})");
            }
            Prompt { codes: file.codes, speaker: file.speaker }
        }
        (None, None) => anyhow::bail!("VoXtream3 clones a voice: give --ref-audio (1–20 s of speech, WAV), or a --voice-file saved with it"),
    };
    timing.prompt = tp.elapsed().as_secs_f64();
    let tt = std::time::Instant::now();
    let rows = cortiq_engine::voxtream_text::text_rows(text, lang, &model).map_err(anyhow::Error::msg)?;
    timing.phonemes = tt.elapsed().as_secs_f64();
    let audio = v.speak(&prompt, &rows, lang_id, seed, speed, &mut timing).map_err(anyhow::Error::msg)?;
    cortiq_engine::lfm3_speech::write_wav(Path::new(out), &audio, vx::SAMPLE_RATE)?;
    let secs = audio.len() as f64 / vx::SAMPLE_RATE as f64;
    let busy = timing.frames + timing.decode;
    println!("✓ wrote {out} ({secs:.2} s, {} Hz)", vx::SAMPLE_RATE);
    eprintln!(
        "[load {t_load:.1} s · prompt {:.2} s · phonemes {:.2} s · {} frames ({} draws): model {:.2} s + decoder {:.2} s · {:.2}× real time]",
        timing.prompt,
        timing.phonemes,
        timing.frames_n,
        timing.draws,
        timing.frames,
        timing.decode,
        secs / busy.max(1e-9)
    );
    Ok(())
}

/// Replay a PyTorch reference run (`CMF_VX_REF=dir`): its prompt codes,
/// speaker embedding, phoneme rows and sampled choices go in; this engine's
/// frames, latents, audio, prompt codes and speaker embedding come out.
fn parity(v: &Voxtream, dir: &Path) -> anyhow::Result<()> {
    let pool = v.pool.as_deref();
    let codes: Vec<Vec<u32>> = json(&dir.join("codes.json"))?;
    let spk: Vec<f32> = json(&dir.join("spk.json"))?;
    let text_rows: Vec<[u32; 7]> = json(&dir.join("phone.json"))?;
    let t_prompt = codes.first().map_or(0, |c| c.len());
    let mut rows = vec![[vx::ROW_BOS, 0, 0, 0, 0, 0, 0]];
    rows.extend(std::iter::repeat_n([vx::ROW_PROMPT, 0, 0, 0, 0, 0, 0], t_prompt));
    rows.extend(text_rows);
    rows.push([vx::ROW_EOS, 0, 0, 0, 0, 0, 0]);
    let forced: serde_json::Value = json(&dir.join("forced.json"))?;
    let lang = forced["lang"].as_str().unwrap_or("en");
    let lang_id = v.model.cfg.language_id(lang).map_err(anyhow::Error::msg)?;
    let states: Vec<usize> = serde_json::from_value(forced["states"].clone())?;
    let sem: Vec<u32> = serde_json::from_value(forced["sem"].clone())?;
    // CMF_VX_TEACHER=1: the reference's acoustic codes and latents feed
    // every next frame, so each frame is a one-step prediction.
    let (acoustic, latents) = if std::env::var("CMF_VX_TEACHER").is_ok_and(|v| v == "1") {
        let a: Vec<[u32; 3]> = serde_json::from_value(forced["acoustic"].clone())?;
        let lat = f32_file(&dir.join("latents.f32"))?;
        (a, lat.chunks(256).map(|c| c.to_vec()).collect())
    } else {
        (Vec::new(), Vec::new())
    };
    let f = Forced { states, sem, acoustic, latents };
    // Encoders.
    if dir.join("wav24.f32").exists() {
        let t = std::time::Instant::now();
        let c = v.mimi.encode(&f32_file(&dir.join("wav24.f32"))?, pool);
        eprintln!("mimi encode {:.2} s", t.elapsed().as_secs_f64());
        std::fs::write(dir.join("rust_codes.json"), serde_json::to_vec(&c)?)?;
    }
    if dir.join("wav16.f32").exists() {
        let t = std::time::Instant::now();
        let e = v.spk.embed(&f32_file(&dir.join("wav16.f32"))?, pool);
        eprintln!("speaker encoder {:.2} s", t.elapsed().as_secs_f64());
        std::fs::write(dir.join("rust_spk.json"), serde_json::to_vec(&e)?)?;
    }
    // The model under the reference's choices.
    let prompt = Prompt { codes, speaker: spk };
    let mut frames = Vec::new();
    let mut latents = Vec::new();
    let mut rng = cortiq_engine::sampler::SplitMix64::new(42);
    let t = std::time::Instant::now();
    v.model
        .generate(&prompt, &rows, lang_id, &mut rng, None, Some(&f), pool, &mut |_, fr| {
            frames.push(fr.tokens);
            latents.extend_from_slice(&fr.latent);
            vx::Step { audible: frames.len() > 1, stop: false }
        })
        .map_err(anyhow::Error::msg)?;
    eprintln!("{} frames in {:.2} s", frames.len(), t.elapsed().as_secs_f64());
    std::fs::write(dir.join("rust_frames.json"), serde_json::to_vec(&frames)?)?;
    write_f32(&dir.join("rust_latents.f32"), &latents)?;
    // Decode the reference's frames (its semantic codes and latents).
    if dir.join("latents.f32").exists() {
        let lat = f32_file(&dir.join("latents.f32"))?;
        let n = lat.len() / 256;
        let mut dec = v.mimi.decoder(1);
        let mut audio = Vec::new();
        let t = std::time::Instant::now();
        for k in 1..n.min(f.sem.len()) {
            audio.extend(v.mimi.decode(&mut dec, &[(f.sem[k - 1], lat[k * 256..(k + 1) * 256].to_vec())], pool));
        }
        eprintln!("decoded {} frames in {:.2} s", n.saturating_sub(1), t.elapsed().as_secs_f64());
        write_f32(&dir.join("rust_audio.f32"), &audio)?;
    }
    println!("parity outputs written to {}", dir.display());
    Ok(())
}

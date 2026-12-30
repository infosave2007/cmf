//! A single local MiniCPM-o turn. Only the validated messages reach prepare();
//! neither this boundary nor the media decoders need a filename or a URL fetch.
use super::{CortiqTokenCb, Ctx, peer_configured, set_error, token_callback};
use cortiq_engine::{Pipeline, media, mimo_audio, minicpmo, sampler::SplitMix64};
use serde_json::Value;
use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering::Relaxed;

/// A complete, borrowed 24 kHz mono waveform. Supplying the callback requests speech.
pub type CortiqPcmCb = Option<extern "C" fn(samples: *const f32, count: u32, user: *mut c_void)>;

const MAX_JSON: usize = 4 << 20;

fn fields(value: &Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|obj| obj.len() == keys.len() && keys.iter().all(|key| obj.contains_key(*key)))
}

fn check_audio(audio: &Value) -> Result<(), String> {
    // load_image_bytes also accepts paths and URLs. Its raw-data branch is
    // the only one reachable here, even for malformed or nested records.
    if !fields(audio, &["format", "data"])
        || audio["format"] != "wav"
        || !audio["data"].as_str().is_some_and(|s| s.len() <= 1 << 20)
    {
        return Err("expected inline WAV input_audio".into());
    }
    let bytes = media::load_image_bytes(audio).map_err(|_| "invalid base64 audio")?;
    let wav = mimo_audio::decode_wav(&bytes)?;
    if wav.sample_rate != 16_000
        || wav.channels.len() != 1
        || !(1_600..=240_000).contains(&wav.frames())
        || !wav.channels[0]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1.)
    {
        return Err("expected 0.1–15 s of normalized 16 kHz mono WAV".into());
    }
    Ok(())
}

fn messages(bytes: &[u8]) -> Result<Vec<Value>, String> {
    if bytes.len() > MAX_JSON {
        return Err("messages exceed 4 MiB".into());
    }
    let msgs: Vec<Value> = serde_json::from_slice(bytes).map_err(|_| "invalid messages JSON")?;
    if !(1..=32).contains(&msgs.len()) || msgs.last().unwrap()["role"] != "user" {
        return Err("expected 1–32 messages ending in a user turn".into());
    }
    let mut text_left = 8192usize;
    let mut text = |s: &str| -> Result<(), String> {
        if s.trim().is_empty() || s.contains('\0') || s.len() > text_left {
            return Err("expected nonempty text, at most 8192 UTF-8 bytes in total".into());
        }
        text_left -= s.len();
        Ok(())
    };
    let (mut image, mut audio) = (false, false);
    for (i, msg) in msgs.iter().enumerate() {
        if !fields(msg, &["role", "content"]) {
            return Err("expected role and content".into());
        }
        match msg["role"].as_str() {
            Some("system") if i == 0 => {}
            Some("user" | "assistant") => {}
            _ => return Err("expected optional initial system, user or assistant".into()),
        }
        if let Some(s) = msg["content"].as_str() {
            text(s)?;
            continue;
        }
        let parts = msg["content"].as_array().ok_or("invalid content")?;
        if msg["role"] != "user" || !(1..=8).contains(&parts.len()) {
            return Err("expected 1–8 parts on a user turn".into());
        }
        for part in parts {
            match part["type"].as_str() {
                Some("text") if fields(part, &["type", "text"]) => {
                    text(part["text"].as_str().ok_or("invalid text")?)?;
                }
                Some("image_url")
                    if !image
                        && fields(part, &["type", "image_url"])
                        && fields(&part["image_url"], &["url"]) =>
                {
                    let url = part["image_url"]["url"].as_str().ok_or("invalid image")?;
                    minicpmo::check_inline_image(url)?;
                    image = true;
                }
                Some("input_audio") if !audio && fields(part, &["type", "input_audio"]) => {
                    check_audio(&part["input_audio"])?;
                    audio = true;
                }
                _ => return Err("expected text, at most one inline image and one WAV".into()),
            }
        }
    }
    Ok(msgs)
}

fn turn(
    pipe: &mut Pipeline,
    messages: &[Value],
    thinking: Option<bool>,
    max_tokens: usize,
    cb: CortiqTokenCb,
    pcm: CortiqPcmCb,
    user: *mut c_void,
) -> Result<usize, String> {
    let prompt = minicpmo::prepare(pipe, messages, None, thinking, false, None, pcm.is_some())?;
    if pipe.cancel.load(Relaxed) {
        return Err("cancelled".into());
    }
    let ids = &prompt.token_ids;
    let rows = prompt.rows.as_deref().ok_or("missing media embeddings")?;
    let mut on_token = token_callback(cb, user);
    pipe.prompt_mrope = prompt.mrope;
    if let Some(play) = pcm {
        let seed = pipe
            .sampler_config
            .seed
            .unwrap_or_else(|| SplitMix64::from_entropy().next_u64());
        let (text, samples, n) = minicpmo::speak(pipe, ids, rows, max_tokens, None, seed)?;
        if pipe.cancel.load(Relaxed) {
            return Err("cancelled".into());
        }
        let count = u32::try_from(samples.len()).map_err(|_| "speech too long")?;
        if on_token.as_mut().is_none_or(|send| send(&text)) && !pipe.cancel.load(Relaxed) {
            play(samples.as_ptr(), count, user);
        }
        Ok(n)
    } else {
        Ok(pipe
            .generate_from_embeds(ids, rows, max_tokens, None, on_token)?
            .tokens_generated)
    }
}

/// MiniCPM-o inline chat. Same synchronous lifetime and return value as cortiq_chat.
#[unsafe(no_mangle)]
pub extern "C" fn cortiq_chat_media(
    handle: *mut c_void,
    messages_json: *const c_char,
    max_tokens: u32,
    cb: CortiqTokenCb,
    pcm: CortiqPcmCb,
    user: *mut c_void,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<usize, String> {
        if handle.is_null() || messages_json.is_null() {
            return Err("handle or messages is NULL".into());
        }
        if !(1..=512).contains(&max_tokens) {
            return Err("max_tokens must be 1–512".into());
        }
        if peer_configured() {
            return Err("media requires a local model, not a peer".into());
        }
        let ctx = unsafe { &*(handle as *const Ctx) };
        if !minicpmo::is_omni(&ctx.model) {
            return Err("expected MiniCPM-o 5.5 with media encoders".into());
        }
        let mut pipe = ctx.pipeline.lock().map_err(|_| "pipeline mutex poisoned")?;
        *ctx.last_route.lock().map_err(|_| "route mutex poisoned")? = "{}".into();
        let thinking = ctx
            .enable_thinking
            .lock()
            .map_err(|_| "options mutex poisoned")?
            .or(Some(false));
        let input = unsafe { CStr::from_ptr(messages_json) }.to_bytes();
        let result = messages(input).and_then(|msgs| {
            turn(
                &mut pipe,
                &msgs,
                thinking,
                max_tokens as usize,
                cb,
                pcm,
                user,
            )
        });
        // In particular, prepare or speak can fail before the decoder gets
        // a chance to consume the cancellation or clear its prompt canvas.
        pipe.prompt_mrope = None;
        pipe.cancel.store(false, Relaxed);
        result
    }));
    match result.unwrap_or_else(|_| Err("panic during media chat".into())) {
        Ok(n) => n as i32,
        Err(e) => {
            set_error(&format!("media: {e}"));
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::ptr::null_mut;

    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

    fn parts(content: Value) -> bool {
        let json = json!([{"role":"user","content":content}]);
        messages(json.to_string().as_bytes()).is_ok()
    }

    #[test]
    fn accepts_history_and_inline_media() {
        // PCM16 mono, 16 kHz, 1601 samples of silence.
        let wav = "UklGRqYMAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YYIMAAAA".to_string()
            + &"AAAA".repeat(1067);
        let msgs = json!([
            {"role":"system","content":"Briefly."},
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi"},
            {"role":"user","content":[
                {"type":"image_url","image_url":{"url":PNG}},
                {"type":"input_audio","input_audio":{"format":"wav","data":wav}},
                {"type":"text","text":"Что здесь?"}
            ]}
        ]);
        assert_eq!(
            messages(msgs.to_string().as_bytes()).unwrap(),
            msgs.as_array().unwrap().as_slice()
        );
    }

    #[test]
    fn no_indirect_or_ambiguous_sources() {
        for source in [
            json!({"url":"https://example.invalid/image.jpg"}),
            json!({"url":"file:///tmp/image.jpg"}),
            json!({"url":"/tmp/image.jpg"}),
            json!({"url":PNG,"data":"AAAA"}),
            json!({"url":PNG,"source":{"data":"AAAA"}}),
            json!({"url":"data:image/jpeg;base64,AA=="}),
        ] {
            assert!(!parts(json!([{"type":"image_url","image_url":source}])));
        }
        assert!(!parts(json!([{"type":"video","path":"any"}])));
        assert!(!parts(
            json!([{"type":"input_audio","input_audio":{"format":"wav","url":"any"}}])
        ));
        assert!(!parts(
            json!([{"type":"input_audio","input_audio":{"format":"wav","data":"YWJj"}}])
        ));
        assert!(!parts(json!([{"type":"text","text":"hi","source":{}}])));
    }

    #[test]
    fn bounds_and_null_arguments() {
        assert_eq!(
            cortiq_chat_media(null_mut(), c"[]".as_ptr(), 4, None, None, null_mut()),
            -1
        );
        assert!(
            unsafe { CStr::from_ptr(super::super::cortiq_last_error()) }
                .to_bytes()
                .ends_with(b"NULL")
        );
        assert!(messages(&vec![b' '; MAX_JSON + 1]).is_err());
        assert!(messages(b"[]").is_err());
        assert!(messages(b"[\xff]").is_err());
        assert!(!parts(json!("x".repeat(8193))));
        assert!(parts(json!("x".repeat(8192))));
        let image = json!({"type":"image_url","image_url":{"url":PNG}});
        assert!(!parts(json!([image, image])));
        // Valid WAV but slightly longer than 15 seconds.
        let wav = "UklGRihTBwBXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQRTBwAA".to_string()
            + &"AAAA".repeat(160001);
        assert!(check_audio(&json!({"format":"wav","data":wav})).is_err());
    }
}

//! MiniCPM-o 5.5 simplex chat. The original template defines the order and
//! surrounding whitespace. Only the <unk> rows *inside* a validated media
//! span are replaced. Text, including literal unknown tokens, stays untouched.
//! Canvas geometry follows OpenBMB's mrope_canvas.py (Apache-2.0).
use crate::{
    Pipeline, minicpmo_audio as audio, minicpmo_vision as vision, sensenova::PreparedSnPrompt,
};
use cortiq_core::CmfModel;
use serde_json::{Value, json};

pub fn is_omni(model: &CmfModel) -> bool {
    model
        .header
        .provenance
        .as_ref()
        .and_then(|v| v.pointer("/minicpmo/version"))
        .and_then(Value::as_str)
        == Some("5.5")
        && model
            .tensor("vpm.embeddings.patch_embedding.weight")
            .is_some()
        && model.tensor("apm.conv1.weight").is_some()
}

pub fn has_media(messages: &[Value]) -> bool {
    messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .any(|v| v["type"] != "text" && v["type"] != "input_text")
}

enum Input {
    Image(Value),
    Audio(usize, Value),
    Pcm(usize, Vec<f32>),
    AudioSpan(usize),
    VideoFrame,
    Video(Vec<crate::media::RgbFrame>),
}

/// Check the mobile image envelope before constructing a prompt. Use only
/// inline data, and probe the dimensions before allocating decoded pixels.
pub fn check_inline_image(url: &str) -> Result<(), String> {
    use base64::Engine;
    let (prefix, data) = url.split_once(',').ok_or("expected an inline image")?;
    let format = match prefix {
        "data:image/jpeg;base64" => image::ImageFormat::Jpeg,
        "data:image/png;base64" => image::ImageFormat::Png,
        _ => return Err("expected an inline JPEG or PNG".into()),
    };
    if data.len() > 4 << 20 {
        return Err("image exceeds 4 MiB encoded".into());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|_| "invalid image base64")?;
    if image::guess_format(&bytes).ok() != Some(format) {
        return Err("image format does not match its data URL".into());
    }
    check_dimensions(&bytes, format)
}

pub(crate) fn check_dimensions(bytes: &[u8], format: image::ImageFormat) -> Result<(), String> {
    let (w, h) = image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(|e| e.to_string())?;
    if !(1..=1024).contains(&w) || !(1..=1024).contains(&h) {
        return Err("MiniCPM-o: expected an image up to 1024×1024".into());
    }
    Ok(())
}

// Do not give remote clients file or network access via a URL or a nested
// audio record. The local CLI also accepts paths and Y4M / frame directories.
fn source(v: &Value, local: bool) -> Result<Value, String> {
    let src = if v["data"].is_string() {
        json!({"data":v["data"]})
    } else if v["source"]["data"].is_string() {
        json!({"data":v["source"]["data"]})
    } else {
        let s = v
            .as_str()
            .or(v["url"].as_str())
            .or(v["path"].as_str())
            .ok_or("MiniCPM-o: missing media source")?;
        if !local
            && !s
                .split_once(',')
                .is_some_and(|(head, _)| head.starts_with("data:") && head.ends_with(";base64"))
        {
            return Err(
                "MiniCPM-o server accepts inline media only (data: URL or base64 data)".into(),
            );
        }
        json!({"url":s})
    };
    Ok(src)
}

fn inputs(messages: &mut [Value], local: bool, fps: Option<f64>) -> Result<Vec<Input>, String> {
    let mut inputs = vec![];
    for (i, msg) in messages.iter_mut().enumerate() {
        let turn = if msg["role"] == "system" { 0 } else { i + 1 };
        let Some(parts) = msg["content"].as_array_mut() else {
            continue;
        };
        let mut out = vec![];
        for part in std::mem::take(parts) {
            let get = |keys: &[&str]| keys.iter().find_map(|&key| part.get(key)).unwrap_or(&part);
            match part["type"].as_str() {
                Some("text" | "input_text") if part["text"].is_string() => out.push(part),
                Some("image" | "image_url" | "input_image") => {
                    inputs.push(Input::Image(source(get(&["image_url","image"]),local)?));
                    out.push(json!({"type":"image"}));
                }
                Some("audio" | "audio_url" | "input_audio") => {
                    inputs.push(Input::Audio(turn,source(get(&["input_audio","audio_url","audio"]),local)?));
                    out.push(json!({"type":"audio"}));
                }
                Some("video" | "video_url") if local => {
                    let s = source(get(&["video","video_url"]),true)?;
                    let path = s["url"].as_str().ok_or("MiniCPM-o video needs a local path")?;
                    if fps.is_some_and(|f| !f.is_finite() || f<=0.) { return Err("MiniCPM-o: invalid frame rate".into()); }
                    let video = crate::minicpmo_video::decode(std::path::Path::new(path),fps)?;
                    if video.frames.is_empty() || video.frames.len()!=video.pcm.len() {return Err("MiniCPM-o: invalid video".into());}
                    inputs.push(Input::Video(video.frames));
                    for track in video.pcm {
                        inputs.push(Input::VideoFrame);
                        out.push(json!({"type":"image"}));
                        if let Some(pcm)=track {
                            inputs.push(Input::Pcm(turn,pcm));
                            out.push(json!({"type":"audio"}));
                        }
                    }
                }
                _ => return Err("MiniCPM-o: expected text, image_url or input_audio; send video as ordered frames".into()),
            }
            if inputs.len() > 256 {
                return Err("MiniCPM-o: too many media parts".into());
            }
        }
        *parts = out;
    }
    Ok(inputs)
}

// Never pass an HTTP client's bytes to an external demuxer. The HTTP API
// supports inline WAV, whereas local CLI files can use optional FFmpeg.
fn inline_wav(src: &Value, remaining: usize) -> Result<Vec<f32>, String> {
    let bytes = crate::media::load_image_bytes(src).map_err(|e| e.replace("image", "audio"))?;
    let wav = crate::mimo_audio::decode_wav(&bytes)?;
    if !(8000..=384000).contains(&wav.sample_rate) || wav.channels.len() > 8 {
        return Err("MiniCPM-o: expected 8–384 kHz WAV with at most eight channels".into());
    }
    let samples = (wav.frames() as u64 * 16000).div_ceil(wav.sample_rate as u64);
    if samples > 3600 * 16000 || audio::token_count(samples as usize) > remaining {
        return Err("MiniCPM-o: audio exceeds duration or context limit".into());
    }
    Ok(crate::egemma2_audio::to_mono_16k(&wav))
}

// Merge clips from one message before Whisper, keeping one span per clip.
// The source consumes APM rows as a single stream; fractional pooling
// windows may leave a trailing row without a placeholder.
fn audio_turns(inputs: &mut [Input], limit: usize, local: bool) -> Result<Vec<Vec<f32>>, String> {
    let mut turns: Vec<Vec<f32>> = Vec::new();
    let mut last = None;
    let mut total = 0;
    for input in inputs {
        let (turn, mut pcm) = match input {
            Input::Audio(turn, src) if local => {
                (*turn, crate::egemma2_audio::load_audio_source(src)?)
            }
            Input::Audio(turn, src) => (*turn, inline_wav(src, limit - total)?),
            Input::Pcm(turn, samples) => (*turn, std::mem::take(samples)),
            _ => continue,
        };
        let n = audio::token_count(pcm.len());
        total += n;
        if n == 0 || total >= limit {
            return Err("MiniCPM-o: audio too short or exceeds available context".into());
        }
        *input = Input::AudioSpan(pcm.len());
        if last == Some(turn) {
            turns.last_mut().unwrap().append(&mut pcm);
        } else {
            turns.push(pcm);
        }
        last = Some(turn);
    }
    Ok(turns)
}

pub(crate) struct Canvas {
    pub(crate) start: usize, // index of <image>, not the image id
    pub(crate) thumb: (usize, usize),
    pub(crate) tiles: Option<(usize, usize, usize, usize)>, // cols, rows, height, width
}

fn positions(n: usize, images: &[Canvas]) -> Result<Vec<[i64; 3]>, String> {
    let (mut out, pos) = append_positions(0, n, images)?;
    // A single translation works for an offline prompt only. Live sessions
    // keep both physical KV length and the original logical canvas cursor.
    for p in &mut out {
        for v in p {
            *v += n as i64 - pos;
        }
    }
    Ok(out)
}

pub(crate) fn append_positions(
    mut pos: i64,
    n: usize,
    images: &[Canvas],
) -> Result<(Vec<[i64; 3]>, i64), String> {
    let mut out = Vec::with_capacity(n);
    let lin = |i: usize, len: usize, target: usize| {
        // torch.linspace uses f32 and works from both ends. The last
        // bit affects half-way coordinates on very wide canvases.
        if len <= 1 {
            return 0;
        }
        let end = (target - 1) as f32;
        let step = end / (len - 1) as f32;
        let x = if i < len / 2 {
            step * i as f32
        } else {
            end - step * (len - 1 - i) as f32
        };
        x.round_ties_even() as i64
    };
    for im in images {
        if im.start < out.len() || im.start >= n {
            return Err("invalid MiniCPM-o image bounds".into());
        }
        while out.len() < im.start {
            out.push([pos; 3]);
            pos += 1;
        }
        let (h, w) = im.thumb;
        let (ch, cw) = im
            .tiles
            .map_or((h, w), |(cols, rows, sh, sw)| (rows * sh, cols * sw));
        if h == 0 || w == 0 || ch == 0 || cw == 0 {
            return Err("empty MiniCPM-o image grid".into());
        }
        let lo = (pos - 1).max(0);
        out.push([pos, lo, lo]);
        for y in 0..h {
            for x in 0..w {
                out.push([pos, pos + lin(y, h, ch), pos + lin(x, w, cw)]);
            }
        }
        out.push([pos, pos + ch as i64, pos + cw as i64]);
        if let Some((cols, rows, sh, sw)) = im.tiles {
            for r in 0..rows {
                for c in 0..cols {
                    let b = |y: usize, x: usize| {
                        [pos, pos + (r * sh + y) as i64, pos + (c * sw + x) as i64]
                    };
                    out.push(b(0, 0));
                    for y in 0..sh {
                        for x in 0..sw {
                            out.push(b(y, x));
                        }
                    }
                    out.push(b(sh - 1, sw - 1));
                }
                if r + 1 < rows {
                    out.push([pos, pos + ((r + 1) * sh - 1) as i64, pos + cw as i64]);
                }
            }
        }
        pos += ch.max(cw) as i64 + 1;
    }
    if out.len() > n {
        return Err("MiniCPM-o canvas exceeds prompt".into());
    }
    while out.len() < n {
        out.push([pos; 3]);
        pos += 1;
    }
    Ok((out, pos))
}

const IMAGE: &str = "(<image>./</image>)";
const AUDIO: &str = "<audio>./</audio>";

pub fn prepare(
    pipeline: &Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    local: bool,
    fps: Option<f64>,
    speech: bool,
) -> Result<PreparedSnPrompt, String> {
    let model = pipeline
        .model
        .as_ref()
        .filter(|m| is_omni(m))
        .ok_or("MiniCPM-o: missing encoders")?;
    let tok = &pipeline.tokenizer;
    let mut messages = messages.to_vec();
    let mut sources = inputs(&mut messages, local, fps)?;
    if speech {
        if !can_speak(model) {
            return Err("MiniCPM-o: this CMF does not include the Token2wav voice pack".into());
        }
        if thinking == Some(true) {
            return Err("MiniCPM-o speech requires direct answer mode".into());
        }
        let mut system = vec![
            json!({"type":"text", "text":"Clone the voice in the provided audio prompt."}),
            json!({"type":"audio"}),
            json!({"type":"text", "text":"As an assistant, you will speak using this voice style."}),
        ];
        if messages.first().is_some_and(|m| m["role"] == "system") {
            match messages[0]["content"].take() {
                Value::String(s) => system.push(json!({"type":"text","text":s})),
                Value::Array(parts) => system.extend(parts),
                _ => return Err("MiniCPM-o: invalid system prompt".into()),
            }
            messages[0]["content"] = Value::Array(system);
        } else {
            messages.insert(0, json!({"role":"system","content":system}));
        }
        sources.insert(0, Input::Pcm(0, voice(model, "pcm")?));
    }
    let clips = audio_turns(&mut sources, pipeline.kv_cache.max_seq_len, local)?;
    let mut rendered = tok
        .render_chat_json(
            &messages,
            tools,
            if speech { Some(false) } else { thinking },
        )
        .ok_or("MiniCPM-o: invalid chat template input")?;
    // OpenBMB sets use_tts_template for every audio input, even if
    // the caller wants only the transcript. Thinking has its own suffix.
    if !clips.is_empty() && thinking != Some(true) {
        if !rendered.ends_with("</think>\n\n") {
            return Err("MiniCPM-o: expected direct-answer chat template".into());
        }
        rendered.push_str("<|tts_bos|>");
    }
    let mut text = rendered.as_str();
    let mut prompt = String::new();
    let mut groups = vec![];
    let mut image_index = 0;
    let h = pipeline.hidden_size;
    let mut num_media = 0usize;
    let max_samples = clips.iter().map(Vec::len).max().unwrap_or(0);
    let mut audio_rows = Vec::new();
    for pcm in clips {
        audio_rows.extend(audio::encode_in_batch(model, &pcm, max_samples)?);
    }
    let mut audio_rows = audio_rows.into_iter();
    let mut frames = Vec::new().into_iter();
    for input in sources {
        if let Input::Video(batch) = input {
            if frames.len() != 0 {
                return Err("MiniCPM-o: video frame count mismatch".into());
            }
            if vision::frame_token_count(&batch)?
                >= pipeline.kv_cache.max_seq_len.saturating_sub(num_media)
            {
                return Err("MiniCPM-o video exceeds available context".into());
            }
            frames = vision::encode_frames(model, &batch)?.into_iter();
            continue;
        }
        let marker = if matches!(input, Input::AudioSpan(_)) {
            AUDIO
        } else {
            IMAGE
        };
        let (head, tail) = text
            .split_once(marker)
            .ok_or("MiniCPM-o: missing media placeholder")?;
        if head.contains(IMAGE) || head.contains(AUDIO) {
            return Err("MiniCPM-o: unexpected marker in text".into());
        }
        prompt.push_str(head);
        text = tail;
        let (grids, tiles, rows) = match input {
            Input::AudioSpan(samples) => {
                prompt.push_str(&audio::placeholder(samples)?);
                let count = audio::token_count(samples) * h;
                if audio_rows.len() < count {
                    return Err("MiniCPM-o: too few audio rows".into());
                }
                (vec![], None, audio_rows.by_ref().take(count).collect())
            }
            src => {
                let img = match src {
                    Input::Image(src) => {
                        let bytes = crate::media::load_image_bytes(&src)?;
                        let pixels = image::load_from_memory(&bytes)
                            .map_err(|e| format!("MiniCPM-o: {e}"))?;
                        vision::encode(model, &pixels)?
                    }
                    Input::VideoFrame => frames.next().ok_or("MiniCPM-o: missing video frame")?,
                    _ => unreachable!(),
                };
                prompt.push_str(&img.placeholder(image_index));
                image_index += 1;
                (img.grids, img.slice_grid, img.rows)
            }
        };
        if rows.is_empty() || rows.len() % h != 0 {
            return Err("MiniCPM-o: invalid projected rows".into());
        }
        num_media += rows.len() / h;
        if num_media >= pipeline.kv_cache.max_seq_len {
            return Err("MiniCPM-o media exceeds available context".into());
        }
        groups.push((grids, tiles, rows));
    }
    if frames.len() != 0 {
        return Err("MiniCPM-o: unused video frame".into());
    }
    if text.contains(IMAGE) || text.contains(AUDIO) {
        return Err("MiniCPM-o: media marker without input".into());
    }
    prompt.push_str(text);
    let ids = tok.with_bos(tok.encode(&prompt));
    if ids.len() >= pipeline.kv_cache.max_seq_len {
        return Err(format!(
            "MiniCPM-o: {} prompt tokens exceed available context ({})",
            ids.len(),
            pipeline.kv_cache.max_seq_len
        ));
    }
    let id = |s: &str| {
        tok.token_to_id(s)
            .ok_or_else(|| format!("MiniCPM-o tokenizer missing {s}"))
    };
    let (image, slice, audio, unk) = (
        id("<image>")?,
        id("<slice>")?,
        id("<|audio_start|>")?,
        id("<unk>")?,
    );
    let mut rows = Vec::with_capacity(ids.len() * h);
    let mut canvases = vec![];
    let mut groups = groups.into_iter();
    let mut at = 0;
    while at < ids.len() {
        let t = ids[at];
        if t != image && t != audio {
            if t == slice {
                return Err("MiniCPM-o: unbound slice".into());
            }
            rows.extend(pipeline.embed_id(t));
            at += 1;
            continue;
        }
        let (mut grids, tiles, media) = groups.next().ok_or("MiniCPM-o: extra media marker")?;
        if (t == audio) != grids.is_empty() {
            return Err("MiniCPM-o: wrong media order".into());
        }
        if t == audio {
            grids.push((1, media.len() / h));
        } else {
            let tiles = if let Some((c, r)) = tiles {
                if c == 0
                    || r == 0
                    || grids.len() != 1 + c * r
                    || grids[1..].iter().any(|&g| g != grids[1])
                {
                    return Err("MiniCPM-o: invalid tile geometry".into());
                }
                Some((c, r, grids[1].0, grids[1].1))
            } else {
                None
            };
            canvases.push(Canvas {
                start: at,
                thumb: grids[0],
                tiles,
            });
        }
        let mut off = 0;
        for (i, (height, width)) in grids.into_iter().enumerate() {
            if i > 1 && tiles.is_some_and(|(cols, _)| (i - 1) % cols == 0) {
                if ids.get(at..at + 1) != Some(tok.encode("\n").as_slice()) {
                    return Err("MiniCPM-o: missing row break".into());
                }
                rows.extend(pipeline.embed_id(ids[at]));
                at += 1;
            }
            let end = at + 1 + height * width;
            let close = id(if i > 0 {
                "</slice>"
            } else if t == audio {
                "<|audio_end|>"
            } else {
                "</image>"
            })?;
            if ids.get(at) != Some(&(if i == 0 { t } else { slice }))
                || ids.get(end) != Some(&close)
                || ids[at + 1..end].iter().any(|&id| id != unk)
            {
                return Err("MiniCPM-o: media bounds differ from projected rows".into());
            }
            rows.extend(pipeline.embed_id(ids[at]));
            let next = off + height * width * h;
            rows.extend_from_slice(media.get(off..next).ok_or("MiniCPM-o: short projection")?);
            rows.extend(pipeline.embed_id(close));
            at = end + 1;
            off = next;
        }
        if off != media.len() {
            return Err("MiniCPM-o: unused projected rows".into());
        }
    }
    if groups.next().is_some() {
        return Err("MiniCPM-o: unused media".into());
    }
    let mrope = if canvases.is_empty() {
        None
    } else {
        Some(positions(ids.len(), &canvases)?)
    };
    Ok(PreparedSnPrompt {
        token_ids: ids,
        rows: Some(rows),
        mrope,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_uses_the_last_start_marker_and_matching_hidden_rows() {
        let ids = [17, 9, 12, 9, 31, 32];
        let states: Vec<_> = (0..ids.len()).flat_map(|i| vec![i as f32; 2048]).collect();
        let (words, hidden) = speech_region(&ids, &states, 9).unwrap();
        assert_eq!(words, [31, 32]);
        assert_eq!(hidden, &states[4 * 2048..]);
        assert_eq!(
            speech_region(&ids, &states, 99),
            Some((&ids[..], &states[..]))
        );
        assert!(speech_region(&ids, &states, 32).is_none());
        assert!(speech_region(&ids, &states[1..], 9).is_none());
    }

    #[test]
    fn mobile_image_bounds_before_decode() {
        use base64::Engine;
        for (mime, format) in [("jpeg", image::ImageFormat::Jpeg), ("png", image::ImageFormat::Png)] {
            for w in [1024, 1025] {
                let mut out = std::io::Cursor::new(vec![]);
                image::DynamicImage::new_rgb8(w, 8).write_to(&mut out, format).unwrap();
                let b64 = base64::engine::general_purpose::STANDARD.encode(out.into_inner());
                assert_eq!(check_inline_image(&format!("data:image/{mime};base64,{b64}")).is_ok(), w == 1024);
                let wrong = if mime == "jpeg" { "png" } else { "jpeg" };
                assert!(check_inline_image(&format!("data:image/{wrong};base64,{b64}")).is_err());
            }
        }
        assert!(check_inline_image("file:///photo.jpg").is_err());
        assert!(check_inline_image("data:image/png;base64,AA==").is_err());
    }

    #[test]
    fn overview_and_slices_use_one_canvas() {
        // Two text tokens, a 2x2 overview, two 1x3 tiles, row separator,
        // then two ordinary tokens. Advance 4 on all axes, not 17.
        let v = positions(
            21,
            &[Canvas {
                start: 2,
                thumb: (2, 2),
                tiles: Some((1, 2, 1, 3)),
            }],
        )
        .unwrap();
        let base = 15;
        assert_eq!(v[2], [base, base - 1, base - 1]);
        assert_eq!(v[6], [base, base + 1, base + 2]);
        assert_eq!(v[7], [base, base + 2, base + 3]);
        assert_eq!(v[13], [base, base, base + 3]);
        assert_eq!(v[14], [base, base + 1, base]);
        assert_eq!(v[19], [19; 3]);
        assert_eq!(v[20], [20; 3]);
    }

    #[test]
    fn canvas_interpolates_overview_like_torch_linspace() {
        let image = Canvas {
            start: 1,
            thumb: (3, 23),
            tiles: Some((4, 1, 6, 12)),
        };
        let p = positions(370, &[image]).unwrap();
        assert_eq!(p[13][2] - p[13][0], 23);
    }

    #[test]
    fn clips_share_whisper_context_within_one_turn_only() {
        let mut inputs = [
            Input::Pcm(0, vec![0.; 16000]),
            Input::VideoFrame,
            Input::Pcm(1, vec![1.; 16000]),
            Input::VideoFrame,
            Input::Pcm(1, vec![2.; 16000]),
        ];
        let turns = audio_turns(&mut inputs, 31, true).unwrap();
        assert_eq!(
            turns.iter().map(Vec::len).collect::<Vec<_>>(),
            [16000, 32000]
        );
        assert_eq!(&turns[1][15999..16001], &[1., 2.]);
        assert!(matches!(inputs[2], Input::AudioSpan(16000)));
    }

    #[test]
    fn server_rejects_files_and_network_before_encoding() {
        for src in [
            json!("file:///image"),
            json!({"url":"http://localhost"}),
            json!({"path":"a.wav"}),
            json!("data:invalid"),
            json!("data:image/png,no-encoding"),
        ] {
            assert!(source(&src, false).is_err());
        }
        let mut msgs = vec![json!({"role":"user","content":[
            {"type":"input_audio","input_audio":{"data":"AQ==","format":"wav"}},
            {"type":"text","text":"What?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]})];
        let mut v = inputs(&mut msgs, false, None).unwrap();
        assert!(
            audio_turns(&mut v, 1024, false)
                .unwrap_err()
                .contains("RIFF/WAVE")
        );
        assert!(matches!(
            v.as_slice(),
            [Input::Audio(1, _), Input::Image(_)]
        ));
        assert_eq!(msgs[0]["content"][1]["text"], "What?");
    }
}

pub fn can_speak(model: &CmfModel) -> bool {
    is_omni(model)
        && model
            .header
            .provenance
            .as_ref()
            .and_then(|p| p.pointer("/minicpmo/token2wav_included"))
            .and_then(Value::as_bool)
            == Some(true)
}

pub(crate) fn voice(model: &CmfModel, name: &str) -> Result<Vec<f32>, String> {
    let t = crate::dit::cmf_f32(model, &format!("token2wav.voice.{name}"))?;
    if t.is_empty() || t.iter().any(|x| !x.is_finite()) {
        return Err(format!("invalid voice {name}"));
    }
    Ok(t)
}

pub(crate) fn reference_codes(model: &CmfModel) -> Result<Vec<u32>, String> {
    voice(model, "codes")?
        .into_iter()
        .map(|x| {
            if (0.0..6561.).contains(&x) && x.fract() == 0.0 {
                Ok(x as u32)
            } else {
                Err("invalid S3 prompt code".to_owned())
            }
        })
        .collect()
}

/// Non-streaming Token2wav with the reference voice stored in the CMF.
pub fn waveform(
    model: &std::sync::Arc<CmfModel>,
    codes: &[u32],
    seed: u64,
) -> Result<Vec<f32>, String> {
    let reference = reference_codes(model)?;
    let mel = voice(model, "mel")?;
    if mel.len() != reference.len() * 2 * 80 {
        return Err("MiniCPM-o: mismatched prompt mel".into());
    }
    let (mu, spk) =
        crate::minicpmo_conformer::encode(model, &reference, codes, &voice(model, "speaker")?)?;
    let features = crate::minicpmo_flow::decode(model, &mu, &spk, &mel, seed)?;
    let pcm = crate::minicpmo_hift::decode(model, &features, seed.wrapping_add(1))?;
    if pcm.len() != codes.len() * 960 || !pcm.iter().all(|x| x.is_finite()) {
        return Err("MiniCPM-o: unexpected waveform length or invalid samples".into());
    }
    Ok(pcm)
}

// OpenBMB cap_simplex selects the last TTS BOS across prompt + generation.
// The prompt's BOS has no captured state. A generated BOS does, so trim
// both slices at the same position, without decoding or retokenizing text.
fn speech_region<'a>(
    words: &'a [u32],
    hidden: &'a [f32],
    bos: u32,
) -> Option<(&'a [u32], &'a [f32])> {
    if hidden.len() != words.len().checked_mul(2048)? {
        return None;
    }
    let start = words.iter().rposition(|&id| id == bos).map_or(0, |i| i + 1);
    (start < words.len()).then(|| (&words[start..], &hidden[start * 2048..]))
}

/// Generate a direct answer once. The same forward supplies its semantic
/// condition; no second pass through the language decoder.
pub fn speak(
    pipeline: &mut Pipeline,
    ids: &[u32],
    rows: &[f32],
    max_tokens: usize,
    mask: Option<&cortiq_core::mask::TaskMask>,
    seed: u64,
) -> Result<(String, Vec<f32>, usize), String> {
    let model = pipeline
        .model
        .clone()
        .filter(|m| can_speak(m))
        .ok_or("MiniCPM-o: missing voice pack")?;
    let Some(bos) = pipeline
        .tokenizer
        .token_to_id("<|tts_bos|>")
        .filter(|id| ids.last() == Some(id))
    else {
        return Err("MiniCPM-o: missing speech start marker".into());
    };
    pipeline.speech_states = Some(Vec::new());
    let result = pipeline.generate_from_embeds(ids, rows, max_tokens.min(4095), mask, None);
    let hidden = pipeline.speech_states.take().unwrap_or_default();
    let answer = result?;
    let text = answer.token_ids.as_slice();
    let Some((last, words)) = text.split_last() else {
        return Err("MiniCPM-o: empty spoken answer".into());
    };
    let Some((words, hidden)) =
        speech_region(words, &hidden, bos).filter(|_| pipeline.tokenizer.is_eos(*last))
    else {
        return Err(
            "MiniCPM-o: incomplete speech turn; request a shorter answer or increase --max-tokens"
                .into(),
        );
    };
    let codes =
        crate::minicpmo_tts::generate(&model, words, hidden, (4095 - words.len()).min(2048), seed)?;
    let pcm = waveform(&model, &codes, seed.wrapping_add(1))?;
    Ok((
        pipeline.tokenizer.decode(words),
        pcm,
        answer.tokens_generated,
    ))
}

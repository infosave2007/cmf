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
    Audio(Value),
    Voice,
    Video(Vec<crate::media::RgbFrame>),
    Encoded(vision::EncodedImage),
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
        if !local && !s.starts_with("data:") {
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
    for msg in messages {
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
                    inputs.push(Input::Audio(source(get(&["input_audio","audio_url","audio"]),local)?));
                    out.push(json!({"type":"audio"}));
                }
                Some("video" | "video_url") if local => {
                    let s = source(get(&["video","video_url"]),true)?;
                    let path = s["url"].as_str().ok_or("MiniCPM-o video needs a local path")?;
                    if fps.is_some_and(|f| !f.is_finite() || f<=0.) { return Err("MiniCPM-o: invalid frame rate".into()); }
                    let video = crate::egemma2_vision::decode_video(std::path::Path::new(path), fps, &Default::default())?;
                    if video.frames.is_empty() {return Err("MiniCPM-o: empty video".into());}
                    out.extend(video.frames.iter().map(|_|json!({"type":"image"})));
                    inputs.push(Input::Video(video.frames));
                }
                _ => return Err("MiniCPM-o: expected text, image_url or input_audio; send video as ordered frames".into()),
            }
            if inputs.len() > 128 {
                return Err("MiniCPM-o: too many media parts".into());
            }
        }
        *parts = out;
    }
    Ok(inputs)
}

struct Canvas {
    start: usize, // index of <image>, not the image id
    thumb: (usize, usize),
    tiles: Option<(usize, usize, usize, usize)>, // cols, rows, height, width
}

fn positions(n: usize, images: &[Canvas]) -> Result<Vec<[i64; 3]>, String> {
    let mut out = Vec::with_capacity(n);
    let mut pos = 0i64;
    let lin = |i: usize, len: usize, target: usize| {
        (i as f64 * (target - 1) as f64 / len.saturating_sub(1).max(1) as f64).round_ties_even()
            as i64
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
    // Match the ordinary decode position. A shared translation preserves
    // every rotary difference, including those between text and images.
    for p in &mut out {
        for v in p {
            *v += n as i64 - pos;
        }
    }
    Ok(out)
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
        sources.insert(0, Input::Voice);
    }
    let mut rendered = tok
        .render_chat_json(
            &messages,
            tools,
            if speech { Some(false) } else { thinking },
        )
        .ok_or("MiniCPM-o: invalid chat template input")?;
    if speech {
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
    let mut queue = std::collections::VecDeque::from(sources);
    while let Some(input) = queue.pop_front() {
        if let Input::Video(frames) = input {
            for frame in vision::encode_frames(model, &frames)?.into_iter().rev() {
                queue.push_front(Input::Encoded(frame));
            }
            continue;
        }
        let marker = if matches!(input, Input::Audio(_) | Input::Voice) {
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
            Input::Audio(_) | Input::Voice => {
                let pcm = if let Input::Audio(src) = input {
                    crate::egemma2_audio::load_audio_source(&src)?
                } else {
                    voice(model, "pcm")?
                };
                if num_media + audio::token_count(pcm.len()) >= pipeline.kv_cache.max_seq_len {
                    return Err("MiniCPM-o audio exceeds available context".into());
                }
                prompt.push_str(&audio::placeholder(pcm.len())?);
                (vec![], None, audio::encode(model, &pcm)?)
            }
            src => {
                let img = match src {
                    Input::Image(src) => {
                        let bytes = crate::media::load_image_bytes(&src)?;
                        let pixels = image::load_from_memory(&bytes)
                            .map_err(|e| format!("MiniCPM-o: {e}"))?;
                        vision::encode(model, &pixels)?
                    }
                    Input::Encoded(img) => img,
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
    fn server_rejects_files_and_network_before_encoding() {
        for src in [
            json!("file:///image"),
            json!({"url":"http://localhost"}),
            json!({"path":"a.wav"}),
        ] {
            assert!(source(&src, false).is_err());
        }
        let mut msgs = vec![json!({"role":"user","content":[
            {"type":"input_audio","input_audio":{"data":"AQ==","format":"wav"}},
            {"type":"text","text":"What?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]})];
        let v = inputs(&mut msgs, false, None).unwrap();
        assert!(matches!(v.as_slice(), [Input::Audio(_), Input::Image(_)]));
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

fn voice(model: &CmfModel, name: &str) -> Result<Vec<f32>, String> {
    let t = crate::dit::cmf_f32(model, &format!("token2wav.voice.{name}"))?;
    if t.is_empty() || t.iter().any(|x| !x.is_finite()) {
        return Err(format!("invalid voice {name}"));
    }
    Ok(t)
}

fn reference_codes(model: &CmfModel) -> Result<Vec<u32>, String> {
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
    if ids.is_empty() || ids.last().copied() != pipeline.tokenizer.token_to_id("<|tts_bos|>") {
        return Err("MiniCPM-o: missing speech start marker".into());
    }
    pipeline.speech_states = Some(Vec::new());
    let result = pipeline.generate_from_embeds(ids, rows, max_tokens.min(4095), mask, None);
    let hidden = pipeline.speech_states.take().unwrap_or_default();
    pipeline.prompt_mrope = None;
    let answer = result?;
    let text = answer.token_ids.as_slice();
    let Some((last, words)) = text.split_last() else {
        return Err("MiniCPM-o: empty spoken answer".into());
    };
    if !pipeline.tokenizer.is_eos(*last) || words.is_empty() || hidden.len() != words.len() * 2048 {
        return Err(
            "MiniCPM-o: incomplete speech turn; request a shorter answer or increase --max-tokens"
                .into(),
        );
    }
    let codes = crate::minicpmo_tts::generate(
        &model,
        words,
        &hidden,
        (4095 - words.len()).min(2048),
        seed,
    )?;
    let pcm = waveform(&model, &codes, seed.wrapping_add(1))?;
    Ok((
        pipeline.tokenizer.decode(words),
        pcm,
        answer.tokens_generated,
    ))
}

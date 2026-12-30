//! Local MiniCPM-o simplex video input (OpenBMB minicpmo.utils,
//! get_video_frame_audio_segments, stack_frames=1). The audio between two
//! sampled frames belongs to the first frame; don't drop speech between
//! sparse samples in a long video.

use crate::media::RgbFrame;
use serde_json::Value;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

const MAX_FRAMES: usize = 64;
const SR: usize = 16_000;
const MAX_AUDIO: usize = 3600 * SR;
const MAX_RGB: usize = 768 << 20;
const FORMATS: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,ogg,flv,asf,mxf";

pub struct Video {
    pub frames: Vec<RgbFrame>,
    /// One entry per frame, mono 16 kHz. No track means all None.
    pub pcm: Vec<Option<Vec<f32>>>,
}

// np.linspace(0, n-1, 64, dtype=int), without allocating n entries.
fn uniform(n: usize) -> Vec<usize> {
    if n <= MAX_FRAMES {
        return (0..n).collect();
    }
    let step = (n - 1) as f64 / (MAX_FRAMES - 1) as f64;
    (0..MAX_FRAMES - 1)
        .map(|i| (i as f64 * step) as usize)
        .chain([n - 1])
        .collect()
}

fn push(frames: &mut Vec<RgbFrame>, frame: RgbFrame) -> Result<(), String> {
    let used = frames.iter().map(|f| f.data.len()).sum::<usize>();
    if frames.len() >= MAX_FRAMES || frame.data.len() > MAX_RGB - used {
        return Err("MiniCPM-o: too many video pixels; reduce the clip resolution".into());
    }
    frames.push(frame);
    Ok(())
}

/// Only regular local files and frame directories are accepted. Resolve the
/// path first (including names starting with '-'); never give FFmpeg a URL.
pub fn decode(path: &Path, fps: Option<f64>) -> Result<Video, String> {
    if fps.is_some_and(|v| !v.is_finite() || v <= 0.) {
        return Err("MiniCPM-o: invalid frame rate".into());
    }
    let name = path.as_os_str().as_encoded_bytes();
    if name.starts_with(b"//") || name.starts_with(b"\\\\") || name.windows(3).any(|s| s == b"://")
    {
        return Err("MiniCPM-o: video needs a local path, not a URL or network share".into());
    }
    let path = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !path.is_dir() && !path.is_file() {
        return Err("MiniCPM-o: expected a local video file or frame directory".into());
    }
    let y4m = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("y4m"));
    if !path.is_dir() && !y4m {
        return container(&path);
    }
    let source = crate::mimo_vision::VideoSource::open(
        &path,
        if path.is_dir() {
            Some(fps.unwrap_or(1.))
        } else {
            fps
        },
    )?;
    let count = source.frame_count();
    let duration = count as f64 / source.fps();
    if count == 0 || !duration.is_finite() || duration > 86_400. {
        return Err("MiniCPM-o: empty or overlong video".into());
    }
    let mut frames = Vec::new();
    // A directory without a rate is an already sampled list of frames.
    let dense = duration > MAX_FRAMES as f64 && (y4m || fps.is_some());
    let hz = if dense { 10. } else { 1. };
    let n = if dense {
        duration * hz
    } else {
        duration.ceil()
    };
    for tick in uniform(n as usize) {
        let index = ((tick as f64 / hz * source.fps()) as usize).min(count - 1);
        push(&mut frames, source.read_frame(index)?)?;
    }
    Ok(Video {
        pcm: vec![None; frames.len()],
        frames,
    })
}

// Both programs read the same file with the same restricted demuxers. No
// network protocols, playlists, shell interpolation, or temporary files.
fn run(program: &str, path: &Path, args: &[&str], limit: usize) -> Result<Vec<u8>, String> {
    let mut child = Command::new(program)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FORMATS,
            "-i",
        ])
        .arg(path)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("MiniCPM-o video needs {program} on PATH: {e}"))?;
    let mut bytes = Vec::new();
    let read = child
        .stdout
        .take()
        .unwrap()
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes);
    if read.is_err() || bytes.len() > limit {
        let _ = child.kill();
    }
    let status = child.wait().map_err(|e| format!("{program}: {e}"))?;
    read.map_err(|e| format!("{program} video pipe: {e}"))?;
    if bytes.len() > limit {
        return Err(format!(
            "MiniCPM-o: {program} output exceeds the video input limit"
        ));
    }
    if !status.success() {
        return Err(format!("{program} {}: {status}", path.display()));
    }
    Ok(bytes)
}

fn duration(record: &Value) -> Option<f64> {
    record["duration"]
        .as_str()?
        .parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d > 0.)
}

fn container(path: &Path) -> Result<Video, String> {
    let info: Value = serde_json::from_slice(&run(
        "ffprobe",
        path,
        &[
            "-show_entries",
            "stream=codec_type,width,height,duration:format=duration",
            "-of",
            "json",
        ],
        1 << 20,
    )?)
    .map_err(|e| format!("ffprobe: {e}"))?;
    let streams = info["streams"].as_array().ok_or("ffprobe: no streams")?;
    let video = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .ok_or("ffprobe: no video stream")?;
    let audio = streams.iter().any(|s| s["codec_type"] == "audio");
    let seconds = duration(&info["format"])
        .or_else(|| duration(video))
        .ok_or("ffprobe: invalid duration")?;
    if seconds > 86_400. || (audio && seconds * SR as f64 > MAX_AUDIO as f64) {
        return Err("MiniCPM-o: video exceeds 1 h with audio or 24 h without".into());
    }
    let pixels = video["width"]
        .as_u64()
        .and_then(|w| w.checked_mul(video["height"].as_u64()?));
    if !matches!(pixels, Some(1..=64_000_000)) {
        return Err("MiniCPM-o: invalid video dimensions".into());
    }
    let hz = if seconds > MAX_FRAMES as f64 { 10 } else { 1 };
    let visual_len = duration(video).unwrap_or(seconds).min(seconds);
    let mut ticks = uniform(((visual_len * hz as f64).round() as usize).max(1));
    // FFmpeg's fps filter samples by timestamp (also for VFR footage).
    // Select before JPEG encoding: at most 64 images cross the pipe.
    let mut filter = if visual_len < 0.5 {
        "null".into()
    } else {
        format!("fps={hz}")
    };
    if hz == 10 {
        let expr = ticks
            .iter()
            .map(|i| format!("eq(n,{i})"))
            .collect::<Vec<_>>()
            .join("+");
        filter.push_str(&format!(",select='{expr}'"));
    }
    let mut frames = Vec::new();
    {
        let jpeg = run(
            "ffmpeg",
            path,
            &[
                "-map",
                "0:v:0",
                "-vf",
                &filter,
                "-vsync",
                "0",
                "-frames:v",
                &ticks.len().to_string(),
                "-map_metadata",
                "-1",
                "-c:v",
                "mjpeg",
                "-f",
                "image2pipe",
                "pipe:1",
            ],
            192 << 20,
        )?;
        // The pipe contains FFmpeg's own baseline JPEGs, without input
        // metadata. Entropy-coded 0xff bytes are escaped, unlike the EOI.
        let mut rest = jpeg.as_slice();
        while !rest.is_empty() {
            let end = rest
                .windows(2)
                .position(|p| p == [0xff, 0xd9])
                .ok_or("ffmpeg: truncated JPEG")?
                + 2;
            let image = image::load_from_memory_with_format(&rest[..end], image::ImageFormat::Jpeg)
                .map_err(|e| format!("ffmpeg JPEG: {e}"))?
                .into_rgb8();
            push(
                &mut frames,
                RgbFrame::new(
                    image.width() as usize,
                    image.height() as usize,
                    image.into_raw(),
                )?,
            )?;
            rest = &rest[end..];
        }
    }
    if frames.is_empty() || frames.len() > ticks.len() {
        return Err("MiniCPM-o: no usable video frames".into());
    }
    ticks.truncate(frames.len());
    let pcm = if audio {
        // Same mono PCM16 conversion as the upstream temporary WAV, but
        // streamed directly. The cap applies even if duration metadata lies.
        let bytes = run(
            "ffmpeg",
            path,
            &[
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-t",
                &format!("{seconds:.6}"),
                "-f",
                "s16le",
                "pipe:1",
            ],
            2 * MAX_AUDIO,
        )?;
        split_pcm(&bytes, &ticks, hz, seconds)?
    } else {
        vec![None; frames.len()]
    };
    Ok(Video { frames, pcm })
}

fn split_pcm(
    bytes: &[u8],
    ticks: &[usize],
    hz: usize,
    seconds: f64,
) -> Result<Vec<Option<Vec<f32>>>, String> {
    if bytes.len() % 2 != 0 {
        return Err("ffmpeg: incomplete audio sample".into());
    }
    let total = (bytes.len() / 2).min((seconds * SR as f64) as usize);
    let start = |tick: usize| (tick * (SR / hz)).min(total);
    let mut pcm = Vec::with_capacity(ticks.len());
    for (i, &tick) in ticks.iter().enumerate() {
        let a = start(tick);
        let b = ticks.get(i + 1).map_or(total, |&t| start(t));
        if a == b {
            pcm.push(None);
            continue;
        }
        let mut samples: Vec<f32> = bytes[2 * a..2 * b]
            .chunks_exact(2)
            .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.)
            .collect();
        if samples.len() < SR / 10 {
            samples.resize(SR / 10, 0.);
        }
        pcm.push(Some(samples));
    }
    Ok(pcm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_keeps_both_ends_without_allocating_by_duration() {
        assert_eq!(uniform(3), [0, 1, 2]);
        let ticks = uniform(700);
        assert_eq!(ticks.len(), 64);
        assert_eq!((ticks[0], ticks[1], ticks[63]), (0, 11, 699));
        assert_eq!(uniform(usize::MAX).len(), MAX_FRAMES);
    }

    #[test]
    fn sparse_frames_preserve_intervening_audio_and_pad_short_tail() {
        let mut data = vec![0; 2 * (3 * SR + 1)];
        data[2 * SR..2 * SR + 2].copy_from_slice(&i16::MIN.to_le_bytes());
        let pcm = split_pcm(&data, &[0, 15, 30], 10, 3.01).unwrap();
        assert_eq!(pcm[0].as_ref().unwrap()[SR], -1.);
        assert_eq!(pcm[0].as_ref().unwrap().len(), 24_000);
        assert_eq!(pcm[1].as_ref().unwrap().len(), 24_000);
        assert_eq!(pcm[2].as_ref().unwrap().len(), 1_600);
        let parts = split_pcm(&data[..2 * SR], &[0, 1], 1, 2.).unwrap();
        assert!(parts[1].is_none());
        assert!(split_pcm(&[0], &[0], 1, 1.).is_err());
    }

    #[test]
    fn no_remote_ingress_or_invalid_frame_rate() {
        assert!(decode(Path::new("https://example.invalid/video"), None).is_err());
        assert!(decode(Path::new("."), Some(f64::NAN)).is_err());
    }
}

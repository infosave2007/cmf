//! MiniCPM-o live socket. Capture, LLM and audio synthesis never wait on
//! playback. Every queued output belongs to one interrupt generation.
mod camera;
use crate::{AppState, SlotGuard};
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use cortiq_engine::{
    gpu,
    pipeline::duplex::{self, Duplex, Unit, WaveformStream},
    sampler::SplitMix64,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::mpsc,
    time::{Instant, timeout},
};

pub(crate) fn available(st: &AppState) -> bool {
    st.routing.is_none() && st.remote.is_none() && duplex::supported(st.runtime.model())
        && duplex::backend_supported()
}

fn origin_allowed(headers: &HeaderMap) -> bool {
    // CORS doesn't protect WebSocket connections. Never let a third-party
    // site use a local session. Native clients need not supply Origin.
    let Some(origin) = headers.get("origin") else {
        return true;
    };
    let Some(host) = headers.get("host").and_then(|h| h.to_str().ok()) else {
        return false;
    };
    let Some(url) = origin.to_str().ok().and_then(|v| v.parse::<Uri>().ok()) else {
        return false;
    };
    matches!(url.scheme_str(), Some("http" | "https"))
        && url
            .authority()
            .is_some_and(|a| a.as_str().eq_ignore_ascii_case(host))
        && url.path() == "/"
        && url.query().is_none()
        && !headers
            .get("sec-fetch-site")
            .is_some_and(|v| v != "same-origin")
}

pub(crate) async fn upgrade(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !origin_allowed(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if !available(&st) {
        return (
            StatusCode::BAD_REQUEST,
            "Live conversation needs a local MiniCPM-o 5.5 CMF with the causal voice pack",
        )
            .into_response();
    }
    ws.max_frame_size(512 * 1024)
        .max_message_size(512 * 1024)
        .on_upgrade(move |socket| session(st, socket))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Control {
    Frame { data: String },
    CameraOff,
    Interrupt,
}

struct Input {
    seq: u64,
    epoch: u64,
    pcm: Vec<f32>,
    frame: Option<camera::Frame>,
    samples_before_interrupt: usize,
}
enum Event {
    Ready,
    Data(u64, Message),
    Error(String),
}

#[derive(Default)]
struct Capture {
    seq: u64,
    pcm: Vec<f32>,
    samples_before_interrupt: usize,
}
impl Capture {
    fn push(&mut self, bytes: &[u8], epoch: u64) -> Result<Option<Input>, String> {
        if bytes.len() < 2 || bytes.len() % 2 != 0 || bytes.len() > 32000 {
            return Err("Expected up to 1 s of PCM16 mono 16 kHz per frame".into());
        }
        self.pcm.extend(
            bytes
                .chunks_exact(2)
                .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.),
        );
        if self.pcm.len() < 16000 {
            return Ok(None);
        }
        self.seq += 1;
        Ok(Some(Input {
            seq: self.seq,
            epoch,
            pcm: self.pcm.drain(..16000).collect(),
            frame: None,
            samples_before_interrupt: std::mem::take(&mut self.samples_before_interrupt),
        }))
    }
}

fn encode(pcm: &[f32]) -> Message {
    let bytes: Vec<u8> = pcm
        .iter()
        .flat_map(|x| ((x * 32768.).round() as i16).to_le_bytes())
        .collect();
    Message::Binary(bytes.into())
}

#[derive(Default)]
struct Gate {
    epoch: AtomicU64,
    closed: AtomicBool,
    camera: camera::Camera,
}
impl Gate {
    fn current(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }
    fn closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
    fn cancel(&self, epoch: u64) -> bool {
        self.closed() || epoch != self.current()
    }
    fn interrupt(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.camera.clear(false);
    }
}
struct SessionGuard(Arc<Gate>);
impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Release);
    }
}

fn run(
    mut slot: SlotGuard,
    mut input: mpsc::Receiver<Input>,
    out: &mpsc::Sender<Event>,
    gate: &Gate,
) -> Result<(), String> {
    if gate.closed() {
        return Ok(());
    }
    let device = slot.device;
    gpu::set_current_device(device);
    let seed = SplitMix64::from_entropy().next_u64();
    slot.pipe.cancel.store(false, Ordering::Relaxed);
    let mut session = Duplex::new(&mut slot.pipe, seed)?;
    let model = session.model();
    let (tx, mut rx) = mpsc::channel::<(u64, u64, Unit)>(3);
    let (audio_tx, mut audio_rx) = mpsc::channel::<(u64, u64, Vec<u32>, bool)>(2);
    let code_model = model.clone();
    // A scoped thread cannot outlive the slot. On hangup all bounded
    // channels close; no detached task keeps the decoder or the mic.
    std::thread::scope(|scope| {
        let vision_model = model.clone();
        scope.spawn(move || gate.camera.worker(vision_model, device, out));
        let _stop = camera::Stop(&gate.camera);
        let coder = scope.spawn(move || {
            let mut generate = move || -> Result<(), String> {
                let mut tts =
                    cortiq_engine::minicpmo_tts::DuplexTts::new(&code_model, seed.wrapping_add(1))?;
                let mut last = gate.current();
                while let Some((epoch, seq, unit)) = rx.blocking_recv() {
                    if gate.closed() {
                        break;
                    }
                    if gate.cancel(epoch) {
                        continue;
                    }
                    if epoch != last {
                        tts.interrupt();
                        last = epoch;
                    }
                    let start = std::time::Instant::now();
                    let codes =
                        tts.push_interruptible(&unit.ids, &unit.hidden, unit.end_of_turn, || {
                            gate.cancel(epoch)
                        });
                    if gate.cancel(epoch) {
                        continue;
                    }
                    let codes = codes?;
                    tracing::debug!(
                        elapsed_ms = start.elapsed().as_millis(),
                        codes = codes.len(),
                        "duplex speech tokens"
                    );
                    if audio_tx
                        .blocking_send((epoch, seq, codes, unit.end_of_turn))
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(())
            };
            if let Err(error) = generate() {
                let _ = out.blocking_send(Event::Error(error));
            }
        });
        let speaker = scope.spawn(move || {
            let mut synthesize = move || -> Result<(), String> {
                gpu::set_current_device(device);
                let mut voice = WaveformStream::new(&model, seed, || gate.closed())?;
                out.blocking_send(Event::Ready)
                    .map_err(|_| "Socket closed")?;
                let mut last = gate.current();
                while let Some((epoch, seq, codes, end_of_turn)) = audio_rx.blocking_recv() {
                    if gate.closed() {
                        break;
                    }
                    if gate.cancel(epoch) {
                        continue;
                    }
                    if epoch != last {
                        voice.interrupt();
                        last = epoch;
                    }
                    let start = std::time::Instant::now();
                    let pcm = voice.push(&codes, end_of_turn, || gate.cancel(epoch));
                    if gate.cancel(epoch) {
                        continue;
                    }
                    gate.camera.finish_audio(epoch, seq);
                    let pcm = pcm?;
                    tracing::debug!(
                        elapsed_ms = start.elapsed().as_millis(),
                        samples = pcm.len(),
                        "duplex synthesis"
                    );
                    if !pcm.is_empty()
                        && out.blocking_send(Event::Data(epoch, encode(&pcm))).is_err()
                    {
                        break;
                    }
                }
                Ok(())
            };
            // Report initialization failures directly: capture waits for
            // Ready and otherwise cannot wake the listener's blocking_recv.
            if let Err(error) = synthesize() {
                let _ = out.blocking_send(Event::Error(error));
            }
        });
        let listen = (|| -> Result<(), String> {
            let mut last = gate.current();
            while let Some(Input {
                epoch,
                seq,
                pcm,
                frame,
                samples_before_interrupt,
            }) = input.blocking_recv()
            {
                if gate.closed() || speaker.is_finished() {
                    break;
                }
                if epoch != last {
                    session.interrupt(samples_before_interrupt);
                    last = epoch;
                }
                let start = std::time::Instant::now();
                let frame = frame.filter(|f| gate.camera.valid(f));
                let camera_seq = frame.as_ref().map(|f| f.seq);
                let Some(unit) =
                    session.unit(&pcm, frame.map(|f| f.image), || gate.cancel(epoch))?
                else {
                    gate.camera.decided(seq);
                    continue;
                };
                if unit.speaking {
                    gate.camera.reserve_audio(epoch, seq);
                }
                gate.camera.decided(seq);
                let msg = json!({"type":"unit","seq":seq,"epoch":epoch,"text":unit.text,"speaking":unit.speaking,
                    "end_of_turn":unit.end_of_turn,"p_speak":unit.p_speak,
                    "elapsed_ms":start.elapsed().as_millis(), "camera_seq": camera_seq});
                if out
                    .blocking_send(Event::Data(epoch, Message::Text(msg.to_string().into())))
                    .is_err()
                {
                    break;
                }
                if unit.speaking {
                    if gate.cancel(epoch) {
                        gate.camera.finish_audio(epoch, seq);
                        continue;
                    }
                    match tx.try_send((epoch, seq, unit)) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Closed(_)) => break,
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            return Err("Speech synthesis fell behind real time".into());
                        }
                    }
                }
            }
            Ok(())
        })();
        // Signal the actual failure before joining the synthesis workers.
        // Otherwise capture can overflow while the workers drain, masking
        // a synthesis or device error as an input problem.
        if let Err(message) = &listen {
            let _ = out.blocking_send(Event::Error(message.clone()));
        }
        drop(tx);
        coder.join().map_err(|_| "Speech token worker stopped")?;
        speaker.join().map_err(|_| "Voice worker stopped")?;
        Ok(())
    })
}

async fn send(socket: &mut WebSocket, message: Message) -> Result<(), String> {
    timeout(Duration::from_secs(5), socket.send(message))
        .await
        .map_err(|_| "Slow WebSocket reader")?
        .map_err(|_| "Socket closed".into())
}
async fn send_error(socket: &mut WebSocket, message: &str) {
    let _ = send(
        socket,
        Message::Text(json!({"type":"error","message":message}).to_string().into()),
    )
    .await;
}

async fn session(st: Arc<AppState>, mut socket: WebSocket) {
    let slot = match timeout(Duration::from_secs(10), st.slots.acquire()).await {
        Ok(s) => s,
        Err(_) => return send_error(&mut socket, "All model slots are busy").await,
    };
    let gate = Arc::new(Gate::default());
    let guard = SessionGuard(gate.clone());
    let (input, rx) = mpsc::channel(3);
    let (out, mut events) = mpsc::channel(8);
    let worker = tokio::task::spawn_blocking(move || {
        if let Err(err) = run(slot, rx, &out, &gate) {
            let _ = out.blocking_send(Event::Error(err));
        }
    });
    if let Err(err) = pump(&mut socket, &guard.0, &input, &mut events).await {
        tracing::warn!("duplex session: {err}");
        send_error(&mut socket, &err).await;
    }
    drop(guard);
    drop(input);
    drop(events);
    let _ = worker.await;
}

async fn pump(
    socket: &mut WebSocket,
    gate: &Gate,
    input: &mpsc::Sender<Input>,
    events: &mut mpsc::Receiver<Event>,
) -> Result<(), String> {
    let mut capture = Capture::default();
    let mut ready = false;
    let idle = Duration::from_secs(12);
    let mut deadline = Instant::now() + Duration::from_secs(180);
    loop {
        tokio::select! {
            _=tokio::time::sleep_until(deadline)=>return Err("Live session timed out".into()),
            event=events.recv()=>match event {
                None=>return Err("Live worker stopped".into()),
                Some(Event::Ready)=>{
                    send(socket,Message::Text(json!({"type":"ready","input_rate":16000,"output_rate":24000}).to_string().into())).await?;
                    ready=true;
                    deadline=Instant::now()+idle;
                }
                Some(Event::Data(epoch,msg))=>if !gate.cancel(epoch){send(socket,msg).await?;},
                Some(Event::Error(message))=>return Err(message),
            },
            packet=socket.recv()=>match packet {
                None|Some(Err(_))|Some(Ok(Message::Close(_)))=>return Ok(()),
                Some(Ok(Message::Ping(_)|Message::Pong(_)))=>{},
                _ if !ready=>return Err("Wait for ready before sending media".into()),
                Some(Ok(Message::Binary(bytes)))=>{
                    if let Some(mut unit)=capture.push(&bytes,gate.current())?{
                        unit.frame = gate.camera.take(unit.seq);
                        input.try_send(unit).map_err(|_|"Audio processing fell behind real time")?;
                        deadline=Instant::now()+idle;
                    }
                },
                Some(Ok(Message::Text(text)))=>{
                    match serde_json::from_str::<Control>(&text).map_err(|_|"Expected frame or interrupt")?{
                        Control::Interrupt=>{
                            capture.samples_before_interrupt = capture.pcm.len();
                            gate.interrupt();
                            send(socket,Message::Text(json!({"type":"interrupted","epoch":gate.current()}).to_string().into())).await?;
                        },
                        Control::CameraOff=>gate.camera.clear(true),
                        Control::Frame{data}=>{
                            let jpeg=STANDARD.decode(data).map_err(|_|"Invalid base64 JPEG")?;
                            if !jpeg.starts_with(&[255,216]){return Err("Expected JPEG".into());}
                            gate.camera.offer(capture.seq+1,jpeg);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minicpmo_live_irregular_packets_do_not_drop_audio() {
        let mut c = Capture::default();
        assert!(c.push(&[1], 0).is_err());
        assert!(c.push(&vec![0; 31000], 0).unwrap().is_none());
        c.samples_before_interrupt = c.pcm.len();
        let bytes = vec![0, 128].repeat(1000);
        let unit = c.push(&bytes, 1).unwrap().unwrap();
        assert_eq!((unit.pcm.len(), unit.epoch), (16000, 1));
        assert_eq!(unit.pcm[15500], -1.);
        assert_eq!(unit.seq, 1);
        assert_eq!(c.pcm, vec![-1.; 500]);
        assert_eq!(unit.samples_before_interrupt, 15500);
        let next = c.push(&vec![0; 31000], 1).unwrap().unwrap();
        assert_eq!(next.samples_before_interrupt, 0);
        assert!(unit.frame.is_none());
    }
    #[test]
    fn minicpmo_live_invalidates_inflight_and_queued_output() {
        let gate = Arc::new(Gate::default());
        let before = gate.current();
        gate.interrupt();
        assert!(gate.cancel(before));
        let now = gate.current();
        assert!(!gate.cancel(now));
        drop(SessionGuard(gate.clone()));
        assert!(gate.cancel(now));
    }
    #[test]
    fn minicpmo_live_rejects_cross_origin_browser_sessions() {
        let mut headers = HeaderMap::new();
        headers.insert("host", "localhost:18155".parse().unwrap());
        for (v, expected) in [
            ("null", false),
            ("https://site.invalid", false),
            ("http://localhost:18155", true),
        ] {
            headers.insert("origin", v.parse().unwrap());
            assert_eq!(origin_allowed(&headers), expected);
        }
    }
}

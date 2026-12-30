//! Bounded latest-frame mailbox. Never let a slow vision tower back up the
//! microphone. Only the worker touches the cached weights; no inference,
//! decompression or channel send runs under the mailbox lock.
use super::*;
use cortiq_engine::minicpmo_vision::{EncodedImage, LiveVision};
use std::sync::{Condvar, Mutex};

#[derive(Default)]
pub(super) struct Camera {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    generation: u64,
    next: Option<(u64, Vec<u8>)>,
    ready: Option<Frame>,
    release: bool,
    stopped: bool,
    // The audio decoder and camera share a single accelerator. One pending
    // JPEG is enough while a speech unit is waiting for the vocoder.
    speech: Option<(u64, u64)>,
    // A new JPEG often arrives just 100 ms after the unit boundary,
    // before we know whether this unit needs the card for speech.
    deciding: Option<u64>,
    earliest: u64,
}

pub(super) struct Frame {
    pub seq: u64,
    generation: u64,
    pub image: EncodedImage,
}

impl Camera {
    pub fn offer(&self, seq: u64, jpeg: Vec<u8>) {
        self.state.lock().unwrap().next = Some((seq, jpeg));
        self.changed.notify_one();
    }
    pub fn clear(&self, off: bool) {
        let mut state = self.state.lock().unwrap();
        state.generation += 1;
        state.earliest = 0;
        if !off {
            state.speech = None;
        }
        state.next = None;
        state.ready = None;
        state.release |= off;
        self.changed.notify_one();
    }
    pub fn decided(&self, seq: u64) {
        let mut state = self.state.lock().unwrap();
        if state.deciding == Some(seq) {
            state.deciding = None;
            self.changed.notify_one();
        }
    }
    pub fn reserve_audio(&self, epoch: u64, seq: u64) {
        self.state.lock().unwrap().speech = Some((epoch, seq));
    }
    pub fn finish_audio(&self, epoch: u64, seq: u64) {
        let mut s = self.state.lock().unwrap();
        if s.speech == Some((epoch, seq)) {
            s.speech = None;
            self.changed.notify_one();
        }
    }
    pub fn take(&self, seq: u64) -> Option<Frame> {
        // Never insert a future frame or an old snapshot into a new utterance.
        let mut state = self.state.lock().unwrap();
        state.deciding = Some(seq);
        state
            .ready
            .take()
            .filter(|f| f.seq <= seq && seq - f.seq <= 2)
    }
    pub fn valid(&self, f: &Frame) -> bool {
        self.state.lock().unwrap().generation == f.generation
    }
    pub fn worker(
        &self,
        model: Arc<cortiq_core::CmfModel>,
        device: usize,
        out: &mpsc::Sender<Event>,
    ) {
        gpu::set_current_device(device);
        let mut cache = None;
        loop {
            let mut state = self
                .changed
                .wait_while(self.state.lock().unwrap(), |s| {
                    !s.release
                        && !s.stopped
                        && (s.deciding.is_some()
                            || s.speech.is_some()
                            || s.next.as_ref().is_none_or(|(seq, _)| *seq < s.earliest))
                })
                .unwrap();
            if state.stopped {
                return;
            }
            let release = std::mem::take(&mut state.release);
            let next = if state.speech.is_none() {
                state.next.take()
            } else {
                None
            };
            let generation = state.generation;
            drop(state);
            if release {
                cache = None;
            }
            let Some((seq, jpeg)) = next else { continue };
            let start = std::time::Instant::now();
            let result = (|| {
                if cache.is_none() {
                    cache = Some(LiveVision::new(&model)?);
                }
                cache.as_mut().unwrap().encode_jpeg(&jpeg)
            })();
            tracing::debug!(
                seq,
                elapsed_ms = start.elapsed().as_millis(),
                "duplex vision"
            );
            let mut state = self.state.lock().unwrap();
            if state.generation != generation || state.stopped {
                continue;
            }
            // If the visual encoder alone takes a full tick, leave the
            // next two ticks to the microphone and the visual prefill.
            state.earliest = seq
                + if start.elapsed() >= Duration::from_secs(1) {
                    3
                } else {
                    1
                };
            match result {
                Ok(image) => {
                    state.ready = Some(Frame {
                        seq,
                        generation,
                        image,
                    })
                }
                Err(err) => {
                    drop(state);
                    let _ = out.blocking_send(Event::Error(err));
                    return;
                }
            }
        }
    }
}

/// Wake the scoped worker even if the decoder returns an error or unwinds.
pub(super) struct Stop<'a>(pub &'a Camera);
impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().stopped = true;
        self.0.changed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minicpmo_live_camera_yields_only_to_pending_voice() {
        let c = Camera::default();
        c.reserve_audio(0, 3);
        c.reserve_audio(0, 4);
        c.finish_audio(0, 3);
        assert_eq!(c.state.lock().unwrap().speech, Some((0, 4)));
        c.clear(false);
        assert!(c.state.lock().unwrap().speech.is_none());
        c.reserve_audio(1, 6);
        c.finish_audio(0, 4);
        assert_eq!(c.state.lock().unwrap().speech, Some((1, 6)));
        c.finish_audio(1, 6);
        assert!(c.state.lock().unwrap().speech.is_none());
    }
    #[test]
    fn minicpmo_live_camera_bounds_and_invalidation() {
        let camera = Camera::default();
        camera.offer(2, vec![1]);
        camera.offer(3, vec![2]);
        assert_eq!(camera.state.lock().unwrap().next.take(), Some((3, vec![2])));
        let store = || {
            camera.state.lock().unwrap().ready = Some(Frame {
                seq: 3,
                generation: 0,
                image: EncodedImage {
                    rows: vec![],
                    grids: vec![],
                    slice_grid: None,
                },
            });
        };
        store();
        assert!(camera.take(6).is_none());
        store();
        let f = camera.take(4).unwrap();
        assert!(camera.valid(&f));
        assert!(camera.take(4).is_none());
        camera.decided(3);
        assert_eq!(camera.state.lock().unwrap().deciding, Some(4));
        camera.decided(4);
        assert!(camera.state.lock().unwrap().deciding.is_none());
        camera.clear(false);
        assert!(!camera.valid(&f));
        camera.offer(5, vec![3]);
        camera.clear(true);
        let state = camera.state.lock().unwrap();
        assert!(state.release && state.next.is_none());
    }
}

//! The processor's part of the gate/up pairs that take turns in a card slot (`PairSlot`).
//!
//! A card far too small for its file waits for the bus: every pass copies the pairs past the card again. The processor
//! reads the same memory, so it takes the pairs' last channels itself while the card runs the first ones: the normed
//! rows come out through mapped memory, `silu(gate) * up` of its channels goes back the same way, into the planes the
//! down projection reads. Its rows are the exact ones (`qtensor::q4tp_host_pair`): each depends on its input row alone,
//! so a verify window gives a decode step's bits.
use super::*;

pub(super) struct HostPart {
    /// The channels the card keeps: the first of them.
    pub on: usize,
    /// The card's rows out, the processor's channels back.
    x: HostArena,
    y: HostArena,
    /// The rows are in `x`.
    out: cs::CUevent,
    model: Arc<CmfModel>,
    scratch: std::sync::Mutex<Vec<f32>>,
}

// SAFETY: driven under the state's lock; the event is the context's.
unsafe impl Send for HostPart {}
unsafe impl Sync for HostPart {}

/// The part of a pair's channels the processor takes, in percent (`CMF_HYB_HOST_PART`; 0: none). Beside the integer
/// tiles (`int_rows`) it is 30 where the processor multiplies 16-bit integers and has 12 threads or more: Muse Glimmer's
/// q4tp on an RTX 3060 12 GB and an i9-11900K, a verify of 16 rows: 188 ms alone, 165 at 15, 156 at 25, 149 at 30, 161 at 35. Its threads: half of them (30 %: 149 ms with 8, 150 with 10, 152 with 12).
pub(super) fn percent() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let auto = || if int_rows() <= NMAX && crate::qtensor::q4tp_host_pair_fast() && threads() >= 12 { 30 } else { 0 };
        std::env::var("CMF_HYB_HOST_PART").ok().and_then(|v| v.trim().parse().ok()).unwrap_or_else(auto).min(90)
    })
}

/// The threads this process may take.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The channels of `ffn` the card keeps when the processor takes its part; None: the pair stays whole.
pub(super) fn on_card(model: &CmfModel, ffn: &GraphFfn, inter: usize, cols: usize) -> Option<usize> {
    let GraphFfn::Dense { gate, up, act, limit, .. } = ffn else { return None };
    let q4 = |w: &GraphW| w.kind == 6 && model.tensors.get(w.idx).is_some_and(|e| e.dtype == cortiq_core::TensorDtype::Q4TiledP);
    let on = (inter - inter * percent() / 100).next_multiple_of(64);
    (percent() > 0 && on < inter && q4(gate) && q4(up) && *act == GraphAct::Silu && *limit == 0.0 && crate::qtensor::q4tp_host_pair_ready(cols)).then_some(on)
}

fn pool() -> &'static crate::pool::Pool {
    static P: std::sync::OnceLock<crate::pool::Pool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("CMF_HYB_HOST_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok());
        crate::pool::Pool::with_spin(n.unwrap_or_else(|| threads() / 2).max(1), 400_000)
    })
}

impl HostPart {
    pub fn new(model: &Arc<CmfModel>, on: usize, inter: usize, cols: usize) -> Res<Self> {
        let mut out = std::ptr::null_mut();
        // SAFETY: plain handle creation in the current context (2: no timing)
        curesult(unsafe { cs::cuEventCreate(&mut out, 2) }, "event")?;
        let _ = pool();
        Ok(Self { on, x: HostArena::new(NMAX * cols * 4)?, y: HostArena::new(NMAX * (inter - on) * 4)?, out, model: model.clone(), scratch: Default::default() })
    }

    /// The `n` input rows on their way to the processor, behind what the stream holds.
    pub fn send(&self, c: &Ctx, fx: &HFuncs, x: &Planes, cols: usize, n: usize) -> Res<()> {
        let (ps_i, cols_i, n_i) = (x.stride as i32, cols as i32, n as i32);
        // SAFETY: `n * cols` floats of `x`, `NMAX * cols` long
        unsafe { c.launch(fx.join, ((n * cols).div_ceil(256) as u32, 1), 256, 0, kargs!(x.p0, x.p1, ps_i, cols_i, n_i, self.x.dev))? };
        c.record_event(self.out)
    }

    /// The processor's channels of pair (`gate`, `up`) into `mid`, once the rows of `send` are here.
    pub fn work(&self, c: &Ctx, fx: &HFuncs, (gate, up): (usize, usize), mid: &Planes, (inter, cols): (usize, usize), n: usize) -> Res<()> {
        loop {
            // SAFETY: the event is this struct's own
            match unsafe { cs::cuEventQuery(self.out) } {
                cs::cudaError_enum::CUDA_SUCCESS => break,
                cs::cudaError_enum::CUDA_ERROR_NOT_READY => std::hint::spin_loop(),
                e => return Err(format!("the rows for the processor: {e:?}")),
            }
        }
        let bytes = |i: usize| self.model.tensors.get(i).map(|e| self.model.entry_bytes(e)).ok_or("tensor index out of range");
        let (g, u, off) = (bytes(gate)?, bytes(up)?, inter - self.on);
        // SAFETY: the card is through with `x`; it reads `y` only behind the launch below, and what it read of the last
        // layer's was read before `x` was written
        let (xs, ys) = unsafe {
            (std::slice::from_raw_parts(self.x.host.cast::<f32>(), n * cols), std::slice::from_raw_parts_mut(self.y.host.cast::<f32>(), n * off))
        };
        let xs: Vec<&[f32]> = xs.chunks_exact(cols).collect();
        if !crate::qtensor::q4tp_host_pair(g, u, (inter, cols), self.on, &xs, ys, &mut self.scratch.lock().unwrap(), pool()) {
            return Err("the processor's part of a pair: no exact rows here".into());
        }
        let (off_i, os_i, n_i, at) = (off as i32, mid.stride as i32, n as i32, (self.on * 2) as u64);
        // SAFETY: `off` columns from `on` on of each of `mid`'s rows
        unsafe { c.launch(fx.split, ((n * off).div_ceil(256) as u32, 1), 256, 0, kargs!(self.y.dev, off_i, off_i, mid.p0 + at, mid.p1 + at, mid.p2 + at, os_i, n_i)) }
    }
}

impl Drop for HostPart {
    fn drop(&mut self) {
        // SAFETY: this struct's own handle
        let _ = unsafe { cs::cuEventDestroy_v2(self.out) };
    }
}

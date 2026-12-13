//! Weights of a file larger than the RAM, asked for before they are computed
//! (the host path of a mixture of experts).
//!
//! An expert is three matrices, half a megabyte apiece, anywhere in a mapping
//! the page cache holds a part of. Left to the page faults of the kernels, a
//! missing matrix comes in a few pages at a time, each fault in the middle of a
//! row, and the threads that would compute wait for the disk instead. The route
//! is known before the first row is: the missing parts go to threads of their
//! own, which wait for the disk while the pool computes what is there.

use crate::pipeline::MoeFfn;
use crate::qtensor::QTensor;

/// The matrices of the routed experts, in file order within an expert.
pub(crate) fn experts<'a>(m: &'a MoeFfn, idx: &'a [usize]) -> impl Iterator<Item = &'a QTensor> {
    idx.iter().flat_map(|&e| {
        let d = &m.experts[e];
        [&d.gate_proj, &d.up_proj, &d.down_proj]
    })
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
pub(crate) use imp::Ahead;

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
mod imp {
    use crate::qtensor::QTensor;
    use cortiq_core::CmfModel;
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};

    /// Threads that wait for the disk. Phone flash gives what it has at four
    /// requests of this size in flight (iPhone 16: 0.58 GB/s at one, 0.75 at
    /// four and at eight).
    const THREADS: usize = 4;
    /// One request: a layer's experts share out evenly, and it is still a
    /// large read.
    const PART: usize = 256 << 10;

    /// (address, length) of whole pages of the model's mapping.
    type Part = (usize, usize);

    struct Queue {
        /// The parts to read, and whether the reader is gone.
        parts: Mutex<(VecDeque<Part>, bool)>,
        wake: Condvar,
        page: usize,
        /// The mapping the parts point into.
        _model: Arc<CmfModel>,
    }

    /// The read-ahead of one model.
    pub(crate) struct Ahead(Arc<Queue>);

    impl Ahead {
        /// `None` for a file the RAM holds: it is read once and stays.
        /// `CMF_MOE_READ`: 0 = never, 1 = whatever the sizes.
        pub(crate) fn new(model: &Arc<CmfModel>) -> Option<Self> {
            // SAFETY: a plain sysconf query.
            let pages = usize::try_from(unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) }).ok()?;
            let ram = pages.saturating_mul(page_size()?) as u64;
            let on = match std::env::var("CMF_MOE_READ").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => model.tensors.iter().map(|t| t.nbytes).sum::<u64>() > ram,
            };
            on.then(|| Self::start(model)).flatten()
        }

        pub(super) fn start(model: &Arc<CmfModel>) -> Option<Self> {
            let page = page_size()?;
            let q = Arc::new(Queue { parts: Mutex::default(), wake: Condvar::new(), page, _model: model.clone() });
            for _ in 0..THREADS {
                let q = q.clone();
                std::thread::Builder::new().name("cmf-read".into()).spawn(move || q.serve()).ok()?;
            }
            Some(Self(q))
        }

        /// Ask for what the page cache does not hold of these matrices, in
        /// this order. Returns the bytes asked for; does not wait for them.
        pub(crate) fn ask<'a>(&self, qs: impl IntoIterator<Item = &'a QTensor>) -> usize {
            let parts = missing(qs, self.0.page);
            let bytes = parts.iter().map(|p| p.1).sum();
            if bytes > 0 {
                self.0.parts.lock().unwrap().0.extend(parts);
                self.0.wake.notify_all();
            }
            bytes
        }
    }

    impl Drop for Ahead {
        fn drop(&mut self) {
            if let Ok(mut g) = self.0.parts.lock() {
                g.0.clear();
                g.1 = true;
            }
            self.0.wake.notify_all();
        }
    }

    impl Queue {
        fn serve(&self) {
            while let Some((a, n)) = self.next() {
                // SAFETY: an advice on whole pages of a mapping `_model` keeps.
                unsafe { libc::madvise(a as *mut libc::c_void, n, libc::MADV_WILLNEED) };
                for p in (a..a + n).step_by(self.page) {
                    // SAFETY: a readable byte of that mapping; volatile so it is not elided.
                    unsafe { std::ptr::read_volatile(p as *const u8) };
                }
            }
        }

        fn next(&self) -> Option<Part> {
            let mut g = self.parts.lock().ok()?;
            loop {
                if g.1 {
                    return None;
                }
                if let Some(p) = g.0.pop_front() {
                    return Some(p);
                }
                g = self.wake.wait(g).ok()?;
            }
        }
    }

    fn page_size() -> Option<usize> {
        // SAFETY: a plain sysconf query.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page).ok().filter(|p| p.is_power_of_two() && *p <= PART)
    }

    /// The parts of the matrices with a page out of memory.
    fn missing<'a>(qs: impl IntoIterator<Item = &'a QTensor>, page: usize) -> Vec<Part> {
        // neighbours in the file are one span
        let mut spans: Vec<Part> = Vec::new();
        for b in qs.into_iter().filter_map(QTensor::mapped_bytes) {
            let start = b.as_ptr() as usize / page * page;
            let end = (b.as_ptr() as usize + b.len()).div_ceil(page) * page;
            match spans.last_mut() {
                Some((a, n)) if start >= *a && start <= *a + *n => *n = (*n).max(end - *a),
                _ => spans.push((start, end - start)),
            }
        }
        let mut parts = Vec::new();
        let mut held: Vec<u8> = Vec::new();
        for (a, n) in spans {
            held.clear();
            held.resize(n / page, 0);
            // SAFETY: whole pages of a live mapping, one byte of `held` a page.
            let known = unsafe { libc::mincore(a as *mut _, n, held.as_mut_ptr().cast()) } == 0;
            for at in (0..n).step_by(PART) {
                let len = PART.min(n - at);
                if !known || held[at / page..(at + len) / page].iter().any(|&b| b & 1 == 0) {
                    parts.push((a + at, len));
                }
            }
        }
        parts
    }
}

/// No advice to give here: the kernels fault the weights in.
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
pub(crate) struct Ahead;

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
impl Ahead {
    pub(crate) fn new(_: &std::sync::Arc<cortiq_core::CmfModel>) -> Option<Self> {
        None
    }

    pub(crate) fn ask<'a>(&self, _: impl IntoIterator<Item = &'a QTensor>) -> usize {
        0
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;
    use cortiq_core::{CMF_VERSION, CmfHeader, CmfModel, QuantType, TensorDtype, TensorSpec};
    use std::sync::Arc;

    #[test]
    fn the_reader_leaves_nothing_missing_and_lets_the_model_go() {
        let (rows, cols) = (1024usize, 1024usize);
        let arch: cortiq_core::ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": "tiny-q4tp",
            "hidden_size": cols,
            "intermediate_size": cols * 2,
            "num_layers": 1,
            "num_attention_heads": 2,
            "num_kv_heads": 1,
            "head_dim": 32,
            "vocab_size": 16,
            "layer_types": ["FullAttention"],
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8,
            "linear_conv_kernel_dim": 0,
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 0
        }))
        .unwrap();
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::F16,
            provenance: None,
            tokenizer_config: None,
            section_hashes: None,
            skills: Vec::new(),
            shard: None,
            calibration: None,
            routing: None,
            genome: None,
            lineage: Vec::new(),
            router: None,
            segments: Vec::new(),
        };
        let spec = |name: &str| TensorSpec { name: name.into(), dtype: TensorDtype::F16, shape: vec![rows, cols], data: vec![0; rows * cols * 2] };
        let dir = std::env::temp_dir().join(format!("cmf-ahead-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &[spec("a"), spec("b")], None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        let q = ["a", "b"].map(|n| QTensor::from_model_f16_mapped(&model, n).unwrap());
        let plain = QTensor::from_f32(vec![0.0; 4], 2, 2);

        let ahead = Ahead::start(&model).unwrap();
        let wait = |done: &dyn Fn() -> bool| {
            let t0 = std::time::Instant::now();
            while !done() && t0.elapsed().as_secs() < 20 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(done());
        };
        // a matrix that is no mapping has nothing to ask for
        assert_eq!(ahead.ask([&plain]), 0);
        wait(&|| ahead.ask([&q[0], &plain, &q[1]]) == 0);
        drop(ahead);
        drop(q);
        wait(&|| Arc::strong_count(&model) == 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

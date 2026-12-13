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
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Condvar, Mutex};

    /// Threads that wait for the disk. Phone flash wants several requests of
    /// this size in flight: an iPhone 16 gives 0.58 GB/s at one and 0.75 at
    /// four, a Snapdragon 778G phone reads a prompt 8 % sooner at eight.
    const THREADS: usize = if cfg!(target_os = "ios") { 4 } else { 8 };
    /// One request: a layer's experts share out evenly, and it is still a
    /// large read.
    const PART: usize = 256 << 10;

    /// (address, length) of whole pages of the model's mapping.
    type Part = (usize, usize);

    #[derive(Default)]
    struct Todo {
        /// Small scattered reads, named to the kernel and not waited for.
        hints: VecDeque<Part>,
        /// Parts the pool will wait for.
        parts: VecDeque<Part>,
        /// Parts a guess asked for, read when nothing else is due.
        maybe: VecDeque<Part>,
        /// The reader is gone.
        over: bool,
    }

    struct Queue {
        /// What is left to do.
        todo: Mutex<Todo>,
        wake: Condvar,
        page: usize,
        guess: bool,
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
            // on the iPhone 16 it gained nothing
            let guess = std::env::var("CMF_MOE_GUESS").map_or(!cfg!(target_os = "ios"), |v| v != "0");
            let q = Arc::new(Queue { todo: Mutex::default(), wake: Condvar::new(), page, guess, _model: model.clone() });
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
                self.0.todo.lock().unwrap().parts.extend(parts);
                self.0.wake.notify_all();
            }
            bytes
        }

        /// The same for matrices that may turn out to be wanted: read while
        /// the disk has nothing else to do, and forgotten at the next guess.
        pub(crate) fn maybe<'a>(&self, qs: impl IntoIterator<Item = &'a QTensor>) {
            let parts = missing(qs, self.0.page);
            let some = !parts.is_empty();
            self.0.todo.lock().unwrap().maybe = parts.into();
            if some {
                self.0.wake.notify_all();
            }
        }

        /// Name small reads (address, length) to the kernel, all at once.
        pub(crate) fn hint(&self, spans: &[Part]) {
            let page = self.0.page;
            let mut pages: Vec<usize> = spans.iter().flat_map(|&(a, n)| a / page..(a + n).div_ceil(page)).collect();
            pages.sort_unstable();
            pages.dedup();
            let mut runs: Vec<Part> = Vec::new();
            for p in pages {
                match runs.last_mut() {
                    Some((a, n)) if *a + *n == p * page => *n += page,
                    _ => runs.push((p * page, page)),
                }
            }
            self.0.todo.lock().unwrap().hints.extend(runs);
            self.0.wake.notify_all();
        }

        /// What every token reads, moved out of the page cache's reach: whole
        /// pages of these matrices become memory of the process's own, with
        /// the same bytes at the same addresses. Linux drops the pages of a
        /// file that were read longest ago, and over a set larger than the
        /// cache that is always the one the next layer wants: a phone with
        /// 7 GB read all 2.4 GB of them again for each token, 3.6 s instead of
        /// 0.6. A quarter of the RAM at most (`CMF_MOE_KEEP`, MB; 0 = none).
        /// Returns the bytes kept, and of how many.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        pub(crate) fn keep(&self, qs: &[&QTensor]) -> (usize, usize) {
            const STEP: usize = 1 << 20;
            let page = self.0.page;
            // SAFETY: a plain sysconf query.
            let ram = usize::try_from(unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) }).unwrap_or(0) * page;
            let asked = std::env::var("CMF_MOE_KEEP").ok().and_then(|v| v.parse::<usize>().ok());
            let mut room = asked.map_or(ram / 4, |mb| mb << 20);
            let mut parts: Vec<Part> = Vec::new();
            let mut of = 0;
            for b in qs.iter().filter_map(|q| q.mapped_bytes()) {
                of += b.len();
                let end = (b.as_ptr() as usize + b.len()) / page * page;
                let mut at = (b.as_ptr() as usize).next_multiple_of(page);
                while at < end && room >= page {
                    let n = STEP.min(end - at).min(room / page * page);
                    parts.push((at, n));
                    (at, room) = (at + n, room - n);
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let kept = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..THREADS {
                    s.spawn(|| {
                        while let Some(&(at, n)) = parts.get(next.fetch_add(1, Relaxed)) {
                            if !own(at, n) {
                                break;
                            }
                            kept.fetch_add(n, Relaxed);
                        }
                    });
                }
            });
            (kept.into_inner(), of)
        }

        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        pub(crate) fn keep(&self, _: &[&QTensor]) -> (usize, usize) {
            (0, 0)
        }

        /// Whether a layer's experts are guessed from the layer below
        /// (`CMF_MOE_GUESS`; 0 = never).
        pub(crate) fn guesses(&self) -> bool {
            self.0.guess
        }
    }

    impl Drop for Ahead {
        fn drop(&mut self) {
            if let Ok(mut g) = self.0.todo.lock() {
                *g = Todo { over: true, ..Todo::default() };
            }
            self.0.wake.notify_all();
        }
    }

    impl Queue {
        fn serve(&self) {
            while let Some((a, n, wait)) = self.next() {
                // SAFETY: an advice on whole pages of a mapping `_model` keeps.
                unsafe { libc::madvise(a as *mut libc::c_void, n, libc::MADV_WILLNEED) };
                if !wait {
                    continue;
                }
                for p in (a..a + n).step_by(self.page) {
                    // SAFETY: a readable byte of that mapping; volatile so it is not elided.
                    unsafe { std::ptr::read_volatile(p as *const u8) };
                }
            }
        }

        /// The next part, and whether to wait until it is here.
        fn next(&self) -> Option<(usize, usize, bool)> {
            let mut g = self.todo.lock().ok()?;
            loop {
                if g.over {
                    return None;
                }
                if let Some((a, n)) = g.hints.pop_front() {
                    return Some((a, n, false));
                }
                if let Some((a, n)) = g.parts.pop_front().or_else(|| g.maybe.pop_front()) {
                    return Some((a, n, true));
                }
                g = self.wake.wait(g).ok()?;
            }
        }
    }

    /// `n` bytes at `at`, whole pages of a live read-only mapping, replaced by
    /// private memory that holds the same. False = the system refused, and
    /// nothing changed.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn own(at: usize, n: usize) -> bool {
        // SAFETY: the copy is complete and read-only before it takes the
        // place of the mapped pages, in one step, so a reader finds the same
        // bytes before and after; whoever unmaps the file unmaps it too.
        unsafe {
            let (rw, private) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS);
            let m = libc::mmap(std::ptr::null_mut(), n, rw, private, -1, 0);
            if m == libc::MAP_FAILED {
                return false;
            }
            libc::madvise(at as *mut libc::c_void, n, libc::MADV_WILLNEED);
            std::ptr::copy_nonoverlapping(at as *const u8, m.cast(), n);
            libc::mprotect(m, n, libc::PROT_READ);
            // MREMAP_MAYMOVE | MREMAP_FIXED; for bionic the `libc` crate has
            // the call's number and not the call
            let moved = libc::syscall(libc::SYS_mremap, m, n, n, 3usize, at) != -1;
            if !moved {
                libc::munmap(m, n);
            }
            moved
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

    pub(crate) fn maybe<'a>(&self, _: impl IntoIterator<Item = &'a QTensor>) {}

    pub(crate) fn hint(&self, _: &[(usize, usize)]) {}

    pub(crate) fn keep(&self, _: &[&QTensor]) -> (usize, usize) {
        (0, 0)
    }

    pub(crate) fn guesses(&self) -> bool {
        false
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "android", target_os = "macos")))]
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
        let spec = |name: &str| TensorSpec { name: name.into(), dtype: TensorDtype::F16, shape: vec![rows, cols], data: (0..rows * cols).flat_map(|i| (i as u16 % 0x7c00).to_le_bytes()).collect() };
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
        ahead.maybe([&q[0]]);
        ahead.hint(&[(q[1].mapped_bytes().unwrap().as_ptr() as usize + 5, 90)]);

        // whole pages at most, at the same addresses and with the same bytes
        let before = q.each_ref().map(|q| q.mapped_bytes().unwrap().to_vec());
        let (kept, of) = ahead.keep(&[&q[0], &plain, &q[1]]);
        assert!(kept <= of);
        if cfg!(any(target_os = "linux", target_os = "android")) {
            assert!(of == 2 * rows * cols * 2 && kept >= of - 2 * (64 << 10), "{kept} of {of}");
        }
        q.iter().zip(&before).for_each(|(q, b)| assert!(q.mapped_bytes().unwrap() == &b[..]));
        drop(ahead);
        drop(q);
        wait(&|| Arc::strong_count(&model) == 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

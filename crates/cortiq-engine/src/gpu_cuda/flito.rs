//! FLiTo (image to 3-D Gaussians) on CUDA: the stages of `crate::flito` as
//! device programs on cuBLAS products and the kernels of `flito.cu`. The
//! container's matrices stay on the card in their codec and are expanded
//! to an f16 plane right before their product (the H3 store, `expand`);
//! norms, biases and the 3-D convolutions' kernels go up once. Activations
//! are f32, products take f16 operands with f32 sums. The host builds the
//! small inputs of each stage (patch embedding, time tokens, Fourier
//! positions, voxel windows) and takes back the stage's output.
//! `CMF_FLITO_CUDA=0` keeps the host path, `CMF_FLITO_CUDA_PROF=1` prints
//! each stage's milliseconds.

use super::*;
use crate::flito::{FlitoDevice, Gaussians, GsOut, Windows};

const FL_SRC: &str = include_str!("flito.cu");

#[derive(Clone, Copy)]
pub(super) struct FlFuncs {
    norm: cs::CUfunction,
    resid: cs::CUfunction,
    resid_norm: cs::CUfunction,
    lin_small: cs::CUfunction,
    act: cs::CUfunction,
    glu: cs::CUfunction,
    heads: cs::CUfunction,
    im2col3: cs::CUfunction,
    shuffle3: cs::CUfunction,
    rows: cs::CUfunction,
    to_half: cs::CUfunction,
    /// flash attention and windows by head width 64, the flash by 128
    flash64: cs::CUfunction,
    window64: cs::CUfunction,
    flash128: cs::CUfunction,
    /// the same with eight warps a block
    flash64_8: cs::CUfunction,
    flash128_8: cs::CUfunction,
    gauss: cs::CUfunction,
}

fn funcs(st: &mut State, c: &Ctx) -> Res<FlFuncs> {
    if let Some(f) = st.h3.fl_funcs {
        return Ok(f);
    }
    // `CMF_FLITO_MINB`: blocks of eight warps the flash kernels are built to
    // fit on one multiprocessor (registers capped to match)
    let minb = std::env::var("CMF_FLITO_MINB").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2).clamp(1, 4);
    let m64 = compile(FL_SRC, vec!["-DHD=64".into(), format!("-DFL_MINB={minb}")], c.arch)?;
    let m128 = compile(FL_SRC, vec!["-DHD=128".into(), format!("-DFL_MINB={minb}")], c.arch)?;
    let f = FlFuncs {
        norm: func(m64, "fl_norm")?,
        resid: func(m64, "fl_resid")?,
        resid_norm: func(m64, "fl_resid_norm")?,
        lin_small: func(m64, "fl_lin_small")?,
        act: func(m64, "fl_act")?,
        glu: func(m64, "fl_glu")?,
        heads: func(m64, "fl_heads")?,
        im2col3: func(m64, "fl_im2col3")?,
        shuffle3: func(m64, "fl_shuffle3")?,
        rows: func(m64, "fl_rows")?,
        to_half: st.h3.funcs(c)?.to_half,
        flash64: func(m64, "fl_flash")?,
        window64: func(m64, "fl_window")?,
        flash128: func(m128, "fl_flash")?,
        flash64_8: func(m64, "fl_flash8")?,
        flash128_8: func(m128, "fl_flash8")?,
        gauss: func(m64, "fl_gauss")?,
    };
    if std::env::var("CMF_FLITO_CUDA_PROF").as_deref() == Ok("1") {
        for (name, k, threads) in [("fl_flash", f.flash64, 128), ("fl_flash8", f.flash64_8, 256), ("fl_flash hd128", f.flash128, 128), ("fl_window", f.window64, 64)] {
            let (mut regs, mut blocks) = (0i32, 0i32);
            unsafe {
                let _ = cs::cuFuncGetAttribute(&mut regs, cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS, k);
                let _ = cs::cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut blocks, k, threads, 0);
            }
            eprintln!("flito cuda {name}: {regs} registers, {blocks} blocks of {threads} a multiprocessor");
        }
    }
    st.h3.fl_funcs = Some(f);
    Ok(f)
}

/// A 3-D convolution's kernel as an f16 `[co][ci·k³]` plane.
struct Conv {
    w: Buf,
    co: usize,
    k: usize,
    b: u64,
}

pub struct FlitoCuda {
    model: Arc<CmfModel>,
    /// every 1-D tensor (norms, biases, scales) and the small tables, f32
    consts: Buf,
    at: HashMap<String, usize>,
    /// 2-D weights that are not container matrices: f16 planes
    dense: HashMap<String, (Buf, usize, usize)>,
    conv: HashMap<String, Conv>,
    /// DINO's learned paddings `[5, 1024]` and the latents' positions
    /// (none when the table is all zero, as in the release)
    pads: Buf,
    pos: Option<Buf>,
    /// the host copy of the conditioning tokens the card still holds
    /// ("fl cond"): the vector `cond` returned, by `key_of`
    cond_key: Option<(usize, usize, u64)>,
    /// pinned staging for the larger downloads
    pinned: Option<Pinned>,
    /// the voxel decoder's queries, by the host slice's (address, length)
    vox_q: Option<((usize, usize, u64), Buf)>,
    keep: bool,
    prof: bool,
}

/// A host slice's identity for the copies the card keeps: its address,
/// length and a hash of every 509th value (a freed vector's address can come
/// back with other contents).
fn key_of(x: &[f32]) -> (usize, usize, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x.iter().step_by(509) {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
    }
    (x.as_ptr() as usize, x.len(), h)
}

/// `src` copied into the destinations one after another, by several threads.
fn spread(src: &[f32], dst: &mut [&mut [f32]]) {
    let total: usize = dst.iter().map(|d| d.len()).sum();
    assert_eq!(total, src.len());
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).clamp(1, 16);
    let ch = total.div_ceil(threads).max(1 << 16);
    std::thread::scope(|sc| {
        let mut off = 0;
        for d in dst.iter_mut() {
            let n = d.len();
            for (i, part) in d.chunks_mut(ch).enumerate() {
                let s = &src[off + i * ch..off + i * ch + part.len()];
                sc.spawn(move || part.copy_from_slice(s));
            }
            off += n;
        }
    });
}

/// Page-locked host memory: downloads land at the bus's speed.
struct Pinned {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: plain memory owned by this value.
unsafe impl Send for Pinned {}

impl Pinned {
    fn new(len: usize) -> Res<Pinned> {
        let p = unsafe { cu::malloc_host(len.max(64) * 4, 0) }.map_err(|e| format!("pinned host memory of {} bytes: {e:?}", len * 4))?;
        Ok(Pinned { ptr: p.cast::<f32>(), len: len.max(64) })
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: from `cu::malloc_host` above.
        let _ = unsafe { cu::free_host(self.ptr.cast()) };
    }
}

/// The device program, or `None` (said once) to run on the host.
pub fn flito_prepare(model: &Arc<CmfModel>) -> Option<FlitoCuda> {
    if std::env::var("CMF_FLITO_CUDA").as_deref() == Ok("0") {
        return None;
    }
    let c = ctx()?;
    if c.current().is_err() {
        return None;
    }
    let mut st = c.st.lock().unwrap();
    match unsafe { prepare(c, &mut st, model) } {
        Ok(p) => Some(p),
        Err(e) => {
            let _ = c.sync();
            decline("flito prepare", &e);
            None
        }
    }
}

fn f32_of(model: &CmfModel, name: &str) -> Res<Vec<f32>> {
    crate::dit::cmf_f32(model, name)
}

unsafe fn prepare(c: &Ctx, st: &mut State, model: &Arc<CmfModel>) -> Res<FlitoCuda> {
    let f = funcs(st, c)?;
    let mut cv: Vec<f32> = Vec::new();
    let mut at = HashMap::new();
    let mut matrix_bytes = 0u64;
    let mut conv_src: Vec<(String, Vec<f32>, usize, usize)> = Vec::new();
    for (ix, e) in model.tensors.iter().enumerate() {
        let name = e.name.as_str();
        if !["dino.", "enc.", "dit.", "vox.", "ss.", "gs."].iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let dims = e.shape.iter().filter(|&&d| d > 1).count();
        if e.shape.len() == 5 {
            // a 3-D convolution
            conv_src.push((name.to_string(), f32_of(model, name)?, e.shape[0], e.shape[1..].iter().product()));
        } else if dims <= 1 {
            at.insert(name.to_string(), cv.len());
            cv.extend(f32_of(model, name)?);
        } else if e.shape.len() == 2 {
            if packed(model, ix).is_ok() {
                let (kind, r, co, _) = packed(model, ix)?;
                matrix_bytes += packed_dev_bytes(kind, r, co);
            }
        }
    }
    let consts = Buf::from_slice(&cv)?;
    let mut conv = HashMap::new();
    for (name, w, co, k) in conv_src {
        let stem = name.trim_end_matches(".weight").to_string();
        let b = at.get(&format!("{stem}.bias")).copied().ok_or_else(|| format!("{stem}: no bias"))?;
        // [co][ci][27] → [co][27][ci], the order `fl_im2col3` writes
        let ci = k / 27;
        if ci % 8 != 0 {
            return Err(format!("{stem}: {ci} input channels, not a multiple of 8"));
        }
        let mut wt = vec![0f32; w.len()];
        for o in 0..co {
            for cc in 0..ci {
                for t in 0..27 {
                    wt[o * k + t * ci + cc] = w[o * k + cc * 27 + t];
                }
            }
        }
        let wb = unsafe { half_buf(c, st, f, &wt)? };
        conv.insert(stem, Conv { w: wb, co, k, b: consts.ptr + (b * 4) as u64 });
    }
    // which matrices stay on the card: all of them when they fit beside the
    // stages' buffers (the generator's at 9662 tokens is the widest)
    let (free, total) = cu::mem_get_info().map_err(derr)?;
    let acts = 3i64 << 30;
    let room = match ceiling() {
        Some(b) => b as i64 - (total - free) as i64,
        None => free as i64,
    } - acts;
    let keep = room > matrix_bytes as i64;
    // the Gaussian decoder's first layer, its 195 inputs padded to 208
    let mut dense = HashMap::new();
    if let Some(e) = model.tensor("gs.point_linear.weight") {
        let (rows, cols) = (e.shape[0], e.shape[1]);
        let cp = cols.next_multiple_of(16);
        let w = f32_of(model, "gs.point_linear.weight")?;
        let mut wp = vec![0f32; rows * cp];
        for r in 0..rows {
            wp[r * cp..r * cp + cols].copy_from_slice(&w[r * cols..(r + 1) * cols]);
        }
        dense.insert("gs.point_linear".to_string(), (unsafe { half_buf(c, st, f, &wp)? }, rows, cp));
    }
    // the learned RGBA patch embedding: a 14x14 convolution as [1024, 784]
    let e = model.tensor("enc.learnable_model.weight").ok_or("missing tensor enc.learnable_model.weight")?;
    let (rows, cols) = (e.shape[0], e.shape[1..].iter().product::<usize>());
    if cols % 8 != 0 {
        return Err("the RGBA patch embedding's columns are not a multiple of 8".into());
    }
    let w = f32_of(model, "enc.learnable_model.weight")?;
    dense.insert("enc.learnable_model".to_string(), (unsafe { half_buf(c, st, f, &w)? }, rows, cols));
    let pads = Buf::from_slice(&f32_of(model, "enc.learnable_paddings")?)?;
    let pos = f32_of(model, "dit.pos_mtx")?;
    let pos = if pos.iter().all(|&v| v == 0.0) { None } else { Some(Buf::from_slice(&pos)?) };
    c.sync()?;
    Ok(FlitoCuda {
        model: model.clone(),
        consts,
        at,
        dense,
        conv,
        pads,
        pos,
        cond_key: None,
        pinned: None,
        vox_q: None,
        keep,
        prof: std::env::var("CMF_FLITO_CUDA_PROF").as_deref() == Ok("1"),
    })
}

/// A host f32 slice as an f16 buffer on the card.
unsafe fn half_buf(c: &Ctx, st: &mut State, f: FlFuncs, v: &[f32]) -> Res<Buf> {
    let tmp = st.h3.buf(c, "fl up", v.len() * 4)?;
    let bf = Buf::direct(v.len() * 2 + 64)?;
    let n = v.len() as u64;
    unsafe {
        cu::memcpy_htod_async(tmp, v, c.stream).map_err(derr)?;
        c.launch(f.to_half, (v.len().div_ceil(256) as u32, 1), 256, 0, kargs!(tmp, bf.ptr, n))?;
    }
    c.sync()?;
    Ok(bf)
}

const NUL: u64 = 0;
const QK_EPS: f32 = crate::flito::QK_RMS_EPS;

impl FlitoCuda {
    fn v(&self, name: &str) -> Res<u64> {
        self.at.get(name).map(|&o| self.consts.ptr + (o * 4) as u64).ok_or_else(|| format!("missing tensor {name}"))
    }

    fn vo(&self, name: &str) -> u64 {
        self.v(name).unwrap_or(NUL)
    }

    /// `y[n][rows] = x16[n][cols] · Wᵀ` for the container matrix `{p}.weight`
    /// (`rows_at`: write into a plane at that row offset, for two matrices
    /// in one product).
    unsafe fn lin(&self, c: &Ctx, st: &mut State, p: &str, x: u64, n: usize, y: u64) -> Res<usize> {
        let name = format!("{p}.weight");
        let ix = self.model.tensor_index(&name).ok_or_else(|| format!("missing tensor {name}"))?;
        let (w, rows, cols) = unsafe { self.weight(c, st, ix)? };
        unsafe { c.gemm(true, false, rows, n, cols, 1.0, w, cols, x, cols, 0.0, y, rows, Gemm::Half)? };
        Ok(rows)
    }

    /// A matrix as a dense f16 operand: the copy the card keeps when the
    /// file's is f16, else expanded into "fl w".
    unsafe fn weight(&self, c: &Ctx, st: &mut State, ix: usize) -> Res<(u64, usize, usize)> {
        let (kind, rows, cols, _) = packed(&self.model, ix)?;
        let kept = (kind == crate::gpu::GRAPH_KIND_F16 && self.keep).then(|| st.h3.mats.get(&(self.model.uid(), ix)).map(|m| m.w.ptr)).flatten();
        let w = match kept {
            Some(p) => p,
            None => {
                let w = st.h3.buf(c, "fl w", rows * cols * 2)?;
                unsafe { expand(c, st, &self.model, ix, w, self.keep, true)? };
                w
            }
        };
        Ok((w, rows, cols))
    }

    /// `y[n][rows] = x[n][cols] · Wᵀ + b` with f32 inputs (`fl_lin_small`),
    /// for the narrow input projections.
    unsafe fn lin_f32(&self, c: &Ctx, st: &mut State, f: &FlFuncs, p: &str, x: u64, n: usize, y: u64) -> Res<usize> {
        let name = format!("{p}.weight");
        let ix = self.model.tensor_index(&name).ok_or_else(|| format!("missing tensor {name}"))?;
        let (w, rows, cols) = unsafe { self.weight(c, st, ix)? };
        let b = self.at.get(&format!("{p}.bias")).map_or(NUL, |&o| self.consts.ptr + (o * 4) as u64);
        let tot = (n * rows) as u64;
        let (ki, mi) = (cols as i32, rows as i32);
        unsafe { c.launch(f.lin_small, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x, w, b, y, ki, mi, tot))? };
        Ok(rows)
    }

    /// Two matrices of one input stacked into one product: `y[n][ra + rb]`.
    unsafe fn lin2(&self, c: &Ctx, st: &mut State, a: &str, b: &str, x: u64, n: usize, y: u64) -> Res<usize> {
        let ia = self.model.tensor_index(&format!("{a}.weight")).ok_or("missing tensor")?;
        let ib = self.model.tensor_index(&format!("{b}.weight")).ok_or("missing tensor")?;
        let (_, ra, cols, _) = packed(&self.model, ia)?;
        let (_, rb, cb, _) = packed(&self.model, ib)?;
        if cb != cols {
            return Err(format!("{a} and {b} take different inputs"));
        }
        if self.at.contains_key(&format!("{a}.bias")) || self.at.contains_key(&format!("{b}.bias")) {
            return Err(format!("{a}, {b}: biased gate products are not in the program"));
        }
        let w = st.h3.buf(c, "fl w", (ra + rb) * cols * 2)?;
        unsafe {
            expand(c, st, &self.model, ia, w, self.keep, true)?;
            expand(c, st, &self.model, ib, w + (ra * cols * 2) as u64, self.keep, true)?;
            c.gemm(true, false, ra + rb, n, cols, 1.0, w, cols, x, cols, 0.0, y, ra + rb, Gemm::Half)?;
        }
        Ok(ra + rb)
    }

    /// `lin` with the bias (when there is one) added in place.
    unsafe fn lin_b(&self, c: &Ctx, st: &mut State, f: &FlFuncs, p: &str, x: u64, n: usize, y: u64) -> Res<usize> {
        let r = unsafe { self.lin(c, st, p, x, n, y)? };
        let b = self.vo(&format!("{p}.bias"));
        if b != NUL {
            unsafe { self.act(c, f, y, b, NUL, r, n, 0)? };
        }
        Ok(r)
    }

    unsafe fn norm(&self, c: &Ctx, f: &FlFuncs, x: u64, out: u64, n: usize, width: usize, w: u64, b: u64, eps: f32, mode: i32, act: i32) -> Res<()> {
        let wi = width as i32;
        unsafe { c.launch(f.norm, (n as u32, 1), 256, 0, kargs!(x, out, NUL, w, b, wi, eps, mode, act)) }
    }

    unsafe fn resid(&self, c: &Ctx, f: &FlFuncs, x: u64, y: u64, g: u64, b: u64, width: usize, n: usize) -> Res<()> {
        let tot = (n * width) as u64;
        let wi = width as i32;
        unsafe { c.launch(f.resid, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x, y, g, b, wi, tot)) }
    }

    /// `resid` then `norm` (no activation) of the same rows in one pass.
    #[allow(clippy::too_many_arguments)]
    unsafe fn resid_norm(&self, c: &Ctx, f: &FlFuncs, x: u64, y: u64, g: u64, rb: u64, out: u64, n: usize, width: usize, w: u64, b: u64, eps: f32, mode: i32) -> Res<()> {
        if width > 2048 {
            unsafe {
                self.resid(c, f, x, y, g, rb, width, n)?;
                return self.norm(c, f, x, out, n, width, w, b, eps, mode, 0);
            }
        }
        let wi = width as i32;
        unsafe { c.launch(f.resid_norm, (n as u32, 1), 256, 0, kargs!(x, y, g, rb, out, w, b, wi, eps, mode)) }
    }

    unsafe fn act(&self, c: &Ctx, f: &FlFuncs, y: u64, b: u64, out: u64, width: usize, n: usize, act: i32) -> Res<()> {
        let tot = (n * width) as u64;
        let wi = width as i32;
        unsafe { c.launch(f.act, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(y, b, out, wi, act, tot)) }
    }

    unsafe fn glu(&self, c: &Ctx, f: &FlFuncs, y: u64, out: u64, ff: usize, n: usize) -> Res<()> {
        let tot = (n * ff) as u64;
        let fi = ff as i32;
        unsafe { c.launch(f.glu, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(y, out, fi, tot)) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn heads(&self, c: &Ctx, f: &FlFuncs, src: u64, stride: usize, bias: u64, w: u64, out: u64, layout: i32, n: usize, heads: usize, hd: usize, eps: f32) -> Res<()> {
        let ns = n.next_multiple_of(16);
        let (si, ni, nsi, hi, hdi) = (stride as i32, n as i32, ns as i32, heads as i32, hd as i32);
        unsafe { c.launch(f.heads, (n as u32, 1), 128, 0, kargs!(src, si, bias, w, out, layout, ni, nsi, hi, hdi, eps)) }
    }

    /// Attention of `nq` queries over `nk` keys from projections in rows:
    /// q at `qsrc` (stride `qs`), k and v at `ksrc`, `vsrc` (stride `ks`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention(
        &self,
        c: &Ctx,
        st: &mut State,
        f: &FlFuncs,
        q: (u64, usize, u64, u64),
        k: (u64, usize, u64, u64),
        v: (u64, u64),
        nq: usize,
        nk: usize,
        heads: usize,
        hd: usize,
        ao: u64,
    ) -> Res<()> {
        let nks = nk.next_multiple_of(16);
        let d = heads * hd;
        let qb = st.h3.buf(c, "fl q", nq * d * 2)?;
        let kb = st.h3.buf(c, "fl k", nk * d * 2)?;
        let vb = st.h3.buf(c, "fl v", nks * d * 2 + 64)?;
        let w = flash_warps();
        let fl = match (hd, w) {
            (64, 4) => f.flash64,
            (64, _) => f.flash64_8,
            (128, 4) => f.flash128,
            (128, _) => f.flash128_8,
            _ => return Err(format!("no flash attention for head width {hd}")),
        };
        unsafe {
            if nks != nk {
                cu::memset_d8_async(vb, 0, nks * d * 2, c.stream).map_err(derr)?;
            }
            self.heads(c, f, q.0, q.1, q.2, q.3, qb, 0, nq, heads, hd, QK_EPS)?;
            self.heads(c, f, k.0, k.1, k.2, k.3, kb, 1, nk, heads, hd, QK_EPS)?;
            self.heads(c, f, v.0, k.1, v.1, NUL, vb, 2, nk, heads, hd, 0.0)?;
            let (nqi, nki, nksi, hi) = (nq as i32, nk as i32, nks as i32, heads as i32);
            let scale = 1.0 / (hd as f32).sqrt();
            c.launch(fl, (nq.div_ceil(16 * w) as u32, heads as u32), (32 * w) as u32, 0, kargs!(qb, kb, vb, ao, nqi, nki, nksi, hi, scale))?;
        }
        Ok(())
    }

    fn lap(&self, c: &Ctx, t: &mut std::time::Instant, what: &str) {
        if self.prof {
            let _ = c.sync();
            eprintln!("flito cuda {what}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            *t = std::time::Instant::now();
        }
    }

    /// `count` f32 from the card into the pinned staging (grown as needed).
    unsafe fn stage(&mut self, c: &Ctx, src: u64, count: usize) -> Res<&[f32]> {
        if self.pinned.as_ref().is_none_or(|p| p.len < count) {
            self.pinned = None;
            self.pinned = Some(Pinned::new(count.next_power_of_two())?);
        }
        let p = self.pinned.as_ref().unwrap();
        // SAFETY: `p` holds at least `count` f32 and nothing else uses it now.
        let stage = unsafe { std::slice::from_raw_parts_mut(p.ptr, count) };
        let t = std::time::Instant::now();
        unsafe { cu::memcpy_dtoh_async(stage, src, c.stream).map_err(derr)? };
        c.sync()?;
        if self.prof {
            eprintln!("flito cuda download of {} MB: {:.1} ms", count * 4 >> 20, t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(stage)
    }

    /// `count` f32 from the card through the pinned staging, into a vector
    /// filled by several threads (fresh pages fault in parallel).
    unsafe fn download(&mut self, c: &Ctx, src: u64, count: usize) -> Res<Vec<f32>> {
        let prof = self.prof;
        let stage = unsafe { self.stage(c, src, count)? };
        let t = std::time::Instant::now();
        let mut out = Vec::<f32>::with_capacity(count);
        // SAFETY: every element is written by `spread` below.
        unsafe { out.set_len(count) };
        spread(stage, &mut [&mut out[..]]);
        if prof {
            eprintln!("flito cuda host copy of {} MB: {:.1} ms", count * 4 >> 20, t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    /// DINO's blocks, their taken outputs normed together, the learned RGBA
    /// patches and paddings: the conditioning tokens in "fl cond".
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_cond(&mut self, c: &Ctx, st: &mut State, x0: &[f32], n: usize, layers: usize, take: &[usize], cols: &[f32]) -> Res<Vec<f32>> {
        let f = funcs(st, c)?;
        let (d, heads, hd) = (1024usize, 16usize, 64usize);
        if x0.len() != n * d {
            return Err("DINO tokens of the wrong size".into());
        }
        let nt = take.len();
        let dd = nt * d;
        let (dl, kc) = self.dense.get("enc.learnable_model").map(|e| (e.1, e.2)).ok_or("no RGBA patch plane")?;
        let dc = dd + dl;
        let np = cols.len() / kc;
        let nx = n - np;
        let mut t = std::time::Instant::now();
        let x = st.h3.buf(c, "fl x", n * d * 4)?;
        let xn = st.h3.buf(c, "fl xn", n * 4 * d * 2)?;
        let y = st.h3.buf(c, "fl y", n * 4 * d * 4)?;
        let ao = st.h3.buf(c, "fl ao", n * d * 2)?;
        let cat = st.h3.buf(c, "fl cat", n * dd * 4)?;
        let cond = st.h3.buf(c, "fl cond", n * dc * 4)?;
        unsafe {
            cu::memcpy_htod_async(x, x0, c.stream).map_err(derr)?;
            let mut slot = 0usize;
            for i in 0..layers {
                let p = format!("dino.blocks.{i}");
                self.norm(c, &f, x, xn, n, d, self.v(&format!("{p}.norm1.weight"))?, self.v(&format!("{p}.norm1.bias"))?, 1e-6, 0, 0)?;
                self.lin(c, st, &format!("{p}.attn.qkv"), xn, n, y)?;
                let b = self.v(&format!("{p}.attn.qkv.bias"))?;
                let (b4, d4) = (b, (d * 4) as u64);
                self.attention(c, st, &f, (y, 3 * d, b4, NUL), (y + d4, 3 * d, b4 + d4, NUL), (y + 2 * d4, b4 + 2 * d4), n, n, heads, hd, ao)?;
                self.lin(c, st, &format!("{p}.attn.proj"), ao, n, y)?;
                self.resid(c, &f, x, y, self.v(&format!("{p}.ls1.gamma"))?, self.v(&format!("{p}.attn.proj.bias"))?, d, n)?;
                self.norm(c, &f, x, xn, n, d, self.v(&format!("{p}.norm2.weight"))?, self.v(&format!("{p}.norm2.bias"))?, 1e-6, 0, 0)?;
                let ff = self.lin(c, st, &format!("{p}.mlp.fc1"), xn, n, y)?;
                self.act(c, &f, y, self.v(&format!("{p}.mlp.fc1.bias"))?, xn, ff, n, 1)?;
                self.lin(c, st, &format!("{p}.mlp.fc2"), xn, n, y)?;
                self.resid(c, &f, x, y, self.v(&format!("{p}.ls2.gamma"))?, self.v(&format!("{p}.mlp.fc2.bias"))?, d, n)?;
                if take.contains(&i) {
                    self.rows(c, &f, x, cat + (slot * d * 4) as u64, d, dd, n)?;
                    slot += 1;
                }
            }
            if slot != nt {
                return Err("a taken DINO block is past the last".into());
            }
            self.lap(c, &mut t, "dino");
            // the taken blocks normed together (no affine), into columns 0..dd
            let (wi, eps, mode, act) = (dd as i32, 1e-5f32, 0i32, 0i32);
            c.launch(f.norm, (n as u32, 1), 256, 0, kargs!(cat, NUL, y, NUL, NUL, wi, eps, mode, act))?;
            self.rows(c, &f, y, cond, dd, dc, n)?;
            // the paddings, then the learned patches, into columns dd..dc
            self.rows(c, &f, self.pads.ptr, cond + (dd * 4) as u64, dl, dc, nx)?;
            let up = st.h3.buf(c, "fl up", cols.len() * 4)?;
            cu::memcpy_htod_async(up, cols, c.stream).map_err(derr)?;
            let k = cols.len() as u64;
            c.launch(f.to_half, (k.div_ceil(256) as u32, 1), 256, 0, kargs!(up, xn, k))?;
            let w = self.dense.get("enc.learnable_model").unwrap().0.ptr;
            c.gemm(true, false, dl, np, kc, 1.0, w, kc, xn, kc, 0.0, y, dl, Gemm::Half)?;
            self.act(c, &f, y, self.v("enc.learnable_model.bias")?, NUL, dl, np, 0)?;
            self.rows(c, &f, y, cond + ((nx * dc + dd) * 4) as u64, dl, dc, np)?;
        }
        let out = unsafe { self.download(c, cond, n * dc)? };
        self.cond_key = Some(key_of(&out));
        self.lap(c, &mut t, "cond assembly");
        Ok(out)
    }

    /// Rows of `width` from a packed plane into a wider one (`ld` apart).
    unsafe fn rows(&self, c: &Ctx, f: &FlFuncs, x: u64, y: u64, width: usize, ld: usize, n: usize) -> Res<()> {
        let tot = (n * width) as u64;
        let (wi, li) = (width as i32, ld as i32);
        unsafe { c.launch(f.rows, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x, y, wi, li, tot)) }
    }

    /// `cond_here`: "fl cond" already holds these image tokens.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_dit(&self, c: &Ctx, st: &mut State, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize, cond_here: bool) -> Res<Vec<f32>> {
        let f = funcs(st, c)?;
        let (d, heads, hd, ff) = (1536usize, 24usize, 64usize, 3072usize);
        let zi = self.model.tensor("dit.z_proj.weight").ok_or("missing tensor dit.z_proj.weight")?;
        let dz = zi.shape[1];
        let nl = x0.len() / dz;
        let nt = time.len() / d;
        let n = nl + nc + nt;
        let dc = cond.len() / nc;
        let mut t = std::time::Instant::now();
        let x = st.h3.buf(c, "fl x", n * d * 4)?;
        let xn = st.h3.buf(c, "fl xn", n * ff * 2)?;
        let y = st.h3.buf(c, "fl y", n * 2 * ff * 4)?;
        let ao = st.h3.buf(c, "fl ao", n * d * 2)?;
        let cu16 = st.h3.buf(c, "fl c16", nc * dc * 2)?;
        let condb = st.h3.buf(c, "fl cond", nc * dc * 4)?;
        let up = st.h3.buf(c, "fl up", nl * dz * 4)?;
        unsafe {
            // the latents: z_proj of the noise, its bias and positions
            cu::memcpy_htod_async(up, x0, c.stream).map_err(derr)?;
            self.lin_f32(c, st, &f, "dit.z_proj", up, nl, x)?;
            if let Some(pos) = &self.pos {
                self.resid(c, &f, x, pos.ptr, NUL, NUL, d, nl)?;
            }
            // the image tokens through y_proj
            if !cond_here {
                cu::memcpy_htod_async(condb, cond, c.stream).map_err(derr)?;
            }
            let k = (nc * dc) as u64;
            c.launch(f.to_half, (k.div_ceil(256) as u32, 1), 256, 0, kargs!(condb, cu16, k))?;
            let r = self.lin(c, st, "dit.cond_embedder.y_proj.fc1", cu16, nc, y)?;
            self.act(c, &f, y, self.v("dit.cond_embedder.y_proj.fc1.bias")?, xn, r, nc, 2)?;
            let xc = x + (nl * d * 4) as u64;
            self.lin(c, st, "dit.cond_embedder.y_proj.fc2", xn, nc, xc)?;
            self.act(c, &f, xc, self.v("dit.cond_embedder.y_proj.fc2.bias")?, NUL, d, nc, 0)?;
            // the time tokens as the host made them
            cu::memcpy_htod_async(x + ((nl + nc) * d * 4) as u64, time, c.stream).map_err(derr)?;
            self.lap(c, &mut t, "dit cond");
            let d4 = (d * 4) as u64;
            let eps = crate::flito::DIT_RMS_EPS;
            self.norm(c, &f, x, xn, n, d, self.v("dit.shared_blocks.0.norm1.scale")?, NUL, eps, 1, 0)?;
            for i in 0..blocks {
                let p = format!("dit.shared_blocks.{i}");
                self.lin(c, st, &format!("{p}.attn.linear_qkv"), xn, n, y)?;
                let b = self.v(&format!("{p}.attn.linear_qkv.bias"))?;
                let (qn, kn) = (self.v(&format!("{p}.attn.rmsnorm_q.scale"))?, self.v(&format!("{p}.attn.rmsnorm_k.scale"))?);
                self.attention(c, st, &f, (y, 3 * d, b, qn), (y + d4, 3 * d, b + d4, kn), (y + 2 * d4, b + 2 * d4), n, n, heads, hd, ao)?;
                self.lin(c, st, &format!("{p}.attn.linear_out"), ao, n, y)?;
                let (g, b) = (self.v(&format!("{p}.attn_scale"))?, self.v(&format!("{p}.attn.linear_out.bias"))?);
                self.resid_norm(c, &f, x, y, g, b, xn, n, d, self.v(&format!("{p}.norm2.scale"))?, NUL, eps, 1)?;
                self.lin2(c, st, &format!("{p}.mlp.w1"), &format!("{p}.mlp.w3"), xn, n, y)?;
                self.glu(c, &f, y, xn, ff, n)?;
                self.lin(c, st, &format!("{p}.mlp.w2"), xn, n, y)?;
                let (g, b) = (self.v(&format!("{p}.mlp_scale"))?, self.v(&format!("{p}.mlp.w2.bias"))?);
                if i + 1 < blocks {
                    let next = self.v(&format!("dit.shared_blocks.{}.norm1.scale", i + 1))?;
                    self.resid_norm(c, &f, x, y, g, b, xn, n, d, next, NUL, eps, 1)?;
                } else {
                    self.resid(c, &f, x, y, g, b, d, n)?;
                }
            }
            self.lap(c, &mut t, "dit blocks");
            self.norm(c, &f, x, xn, nl, d, self.v("dit.modality_final_layers.0.norm.scale")?, NUL, crate::flito::DIT_RMS_EPS, 1, 0)?;
            let r = self.lin(c, st, "dit.modality_final_layers.0.linear", xn, nl, y)?;
            self.act(c, &f, y, self.v("dit.modality_final_layers.0.linear.bias")?, NUL, r, nl, 0)?;
            let mut u = vec![0f32; nl * r];
            cu::memcpy_dtoh_async(&mut u, y, c.stream).map_err(derr)?;
            c.sync()?;
            Ok(u)
        }
    }

    /// One perceiver block on the card: `q` `[nq][dq]` in place, `kv` the
    /// latents' f32 rows `[nk][dk]`. `windows`: per self-attention layer,
    /// the voxel windows (order, window, starts) or full attention.
    #[allow(clippy::too_many_arguments)]
    unsafe fn perceiver(
        &self,
        c: &Ctx,
        st: &mut State,
        f: &FlFuncs,
        p: &str,
        q: u64,
        nq: usize,
        dq: usize,
        kv: u64,
        nk: usize,
        dk: usize,
        heads: usize,
        windows: &[(u64, u64, u64)],
    ) -> Res<()> {
        let xn = st.h3.buf(c, "fl xn", nq * 4096 * 2)?;
        let y = st.h3.buf(c, "fl y", nq.max(nk) * 4096 * 4)?;
        let y2 = st.h3.buf(c, "fl y2", nk * 2048 * 4)?;
        let kn = st.h3.buf(c, "fl kn", nk * dk.max(512) * 2)?;
        let kvp = st.h3.buf(c, "fl kvp", nk * dk * 4)?;
        let has = |s: &str| self.model.tensor(s).is_some();
        unsafe {
            let src = if has(&format!("{p}.kv_linear.weight")) {
                self.norm(c, f, kv, kn, nk, dk, NUL, NUL, 0.0, 2, 0)?;
                self.lin_b(c, st, f, &format!("{p}.kv_linear"), kn, nk, kvp)?;
                kvp
            } else {
                kv
            };
            // cross-attention
            let a = format!("{p}.ca_layer");
            self.norm(c, f, src, kn, nk, dk, self.v(&format!("{a}.layernorm_kv.weight"))?, self.vo(&format!("{a}.layernorm_kv.bias")), 1e-5, 0, 0)?;
            let dkv = self.lin(c, st, &format!("{a}.linear_kv"), kn, nk, y2)? / 2;
            self.norm(c, f, q, xn, nq, dq, self.v(&format!("{a}.layernorm_q.weight"))?, self.vo(&format!("{a}.layernorm_q.bias")), 1e-5, 0, 0)?;
            self.lin(c, st, &format!("{a}.linear_q"), xn, nq, y)?;
            let hd = dkv / heads;
            let bkv = self.vo(&format!("{a}.linear_kv.bias"));
            let bkv_v = if bkv == NUL { NUL } else { bkv + (dkv * 4) as u64 };
            let ao = st.h3.buf(c, "fl ao", nq * dkv * 2)?;
            self.attention(
                c,
                st,
                f,
                (y, dkv, self.vo(&format!("{a}.linear_q.bias")), self.v(&format!("{a}.rmsnorm_q.scale"))?),
                (y2, 2 * dkv, bkv, self.v(&format!("{a}.rmsnorm_k.scale"))?),
                (y2 + (dkv * 4) as u64, bkv_v),
                nq,
                nk,
                heads,
                hd,
                ao,
            )?;
            self.lin(c, st, &format!("{a}.linear_out"), ao, nq, y)?;
            self.resid(c, f, q, y, NUL, self.vo(&format!("{a}.linear_out.bias")), dq, nq)?;
            self.mlp(c, st, f, &format!("{p}.ca_mlp"), &format!("{p}.ca_ln"), q, nq, dq)?;
            // self-attention layers
            let mut i = 0;
            while has(&format!("{p}.sa_layers.{i}.linear_qkv.weight")) {
                let s = format!("{p}.sa_layers.{i}");
                self.norm(c, f, q, xn, nq, dq, self.v(&format!("{p}.ln1_layers.{i}.weight"))?, self.vo(&format!("{p}.ln1_layers.{i}.bias")), 1e-6, 0, 0)?;
                let d3 = self.lin(c, st, &format!("{s}.linear_qkv"), xn, nq, y)?;
                let d = d3 / 3;
                let hd = d / heads;
                let b = self.vo(&format!("{s}.linear_qkv.bias"));
                let bo = |o: usize| if b == NUL { NUL } else { b + (o * 4) as u64 };
                let (qn, kn2) = (self.v(&format!("{s}.rmsnorm_q.scale"))?, self.v(&format!("{s}.rmsnorm_k.scale"))?);
                let ao = st.h3.buf(c, "fl ao", nq * d * 2)?;
                let d4 = (d * 4) as u64;
                match windows.get(i) {
                    Some(&(order, win, starts)) => {
                        if hd != 64 {
                            return Err("windowed attention takes head width 64".into());
                        }
                        let pq = st.h3.buf(c, "fl pq", nq * d * 2)?;
                        let pk = st.h3.buf(c, "fl pk", nq * d * 2)?;
                        let pv = st.h3.buf(c, "fl pv", nq * d * 2)?;
                        self.heads(c, f, y, d3, bo(0), qn, pq, 3, nq, heads, hd, QK_EPS)?;
                        self.heads(c, f, y + d4, d3, bo(d), kn2, pk, 3, nq, heads, hd, QK_EPS)?;
                        self.heads(c, f, y + 2 * d4, d3, bo(2 * d), NUL, pv, 3, nq, heads, hd, 0.0)?;
                        let (ni, hi) = (nq as i32, heads as i32);
                        let scale = 1.0 / (hd as f32).sqrt();
                        c.launch(f.window64, (nq.div_ceil(64) as u32, heads as u32), 64, 0, kargs!(pq, pk, pv, ao, order, win, starts, ni, hi, scale))?;
                    }
                    None => {
                        self.attention(c, st, f, (y, d3, bo(0), qn), (y + d4, d3, bo(d), kn2), (y + 2 * d4, bo(2 * d)), nq, nq, heads, hd, ao)?;
                    }
                }
                self.lin(c, st, &format!("{s}.linear_out"), ao, nq, y)?;
                self.resid(c, f, q, y, NUL, self.vo(&format!("{s}.linear_out.bias")), dq, nq)?;
                self.mlp(c, st, f, &format!("{p}.mlp_layers.{i}"), &format!("{p}.ln2_layers.{i}"), q, nq, dq)?;
                i += 1;
            }
        }
        Ok(())
    }

    /// `x += mlp(LN(x))`: timm's (fc1, tanh GELU, fc2) or the packed SwiGLU.
    #[allow(clippy::too_many_arguments)]
    unsafe fn mlp(&self, c: &Ctx, st: &mut State, f: &FlFuncs, p: &str, ln: &str, x: u64, n: usize, d: usize) -> Res<()> {
        let xn = st.h3.buf(c, "fl xn", n * 4096 * 2)?;
        let y = st.h3.buf(c, "fl y", n * 4096 * 4)?;
        unsafe {
            self.norm(c, f, x, xn, n, d, self.v(&format!("{ln}.weight"))?, self.vo(&format!("{ln}.bias")), 1e-6, 0, 0)?;
            if self.model.tensor(&format!("{p}.w12.weight")).is_some() {
                let r = self.lin_b(c, st, f, &format!("{p}.w12"), xn, n, y)?;
                self.glu(c, f, y, xn, r / 2, n)?;
                self.lin(c, st, &format!("{p}.w3"), xn, n, y)?;
                self.resid(c, f, x, y, NUL, self.vo(&format!("{p}.w3.bias")), d, n)?;
            } else {
                let r = self.lin(c, st, &format!("{p}.fc1"), xn, n, y)?;
                self.act(c, f, y, self.vo(&format!("{p}.fc1.bias")), xn, r, n, 2)?;
                self.lin(c, st, &format!("{p}.fc2"), xn, n, y)?;
                self.resid(c, f, x, y, NUL, self.vo(&format!("{p}.fc2.bias")), d, n)?;
            }
        }
        Ok(())
    }

    /// An output head: LN, SwiGLU, LN, linear with bias, into `out` f32.
    unsafe fn head(&self, c: &Ctx, st: &mut State, f: &FlFuncs, p: &str, x: u64, n: usize, d: usize, out: u64) -> Res<usize> {
        let xn = st.h3.buf(c, "fl xn", n * 4096 * 2)?;
        let y = st.h3.buf(c, "fl y", n * 4096 * 4)?;
        unsafe {
            self.norm(c, f, x, xn, n, d, self.v(&format!("{p}.0.weight"))?, self.vo(&format!("{p}.0.bias")), 1e-6, 0, 0)?;
            let r = self.lin_b(c, st, f, &format!("{p}.1.w12"), xn, n, y)?;
            self.glu(c, f, y, xn, r / 2, n)?;
            let r = self.lin_b(c, st, f, &format!("{p}.1.w3"), xn, n, y)?;
            self.norm(c, f, y, xn, n, r, self.v(&format!("{p}.2.norm_final.weight"))?, self.vo(&format!("{p}.2.norm_final.bias")), 1e-6, 0, 0)?;
            let r = self.lin(c, st, &format!("{p}.2.linear"), xn, n, out)?;
            self.act(c, f, out, self.vo(&format!("{p}.2.linear.bias")), NUL, r, n, 0)?;
            Ok(r)
        }
    }

    unsafe fn run_vox(&mut self, c: &Ctx, st: &mut State, q0: &[f32], lat: &[f32], nk: usize) -> Res<Vec<f32>> {
        let f = funcs(st, c)?;
        let dq = 512usize;
        let nq = q0.len() / dq;
        let dl = lat.len() / nk;
        let mut t = std::time::Instant::now();
        let key = key_of(q0);
        if self.vox_q.as_ref().is_none_or(|(k, _)| *k != key) {
            self.vox_q = Some((key, Buf::from_slice(q0)?));
        }
        let qsrc = self.vox_q.as_ref().unwrap().1.ptr;
        let q = st.h3.buf(c, "fl x", nq * dq * 4)?;
        let kv = st.h3.buf(c, "fl lat", nk * dq * 4)?;
        let up = st.h3.buf(c, "fl up", nk * dl * 4)?;
        unsafe {
            cu::memcpy_dtod_async(q, qsrc, nq * dq * 4, c.stream).map_err(derr)?;
            // the shape tokens: the input projection of the latents
            cu::memcpy_htod_async(up, lat, c.stream).map_err(derr)?;
            if self.lin_f32(c, st, &f, "vox.input_linear", up, nk, kv)? != dq {
                return Err("the voxel decoder's input projection is not 512 wide".into());
            }
            let mut i = 0;
            while self.model.tensor(&format!("vox.net.encoder.blocks.{i}.ca_ln.weight")).is_some() {
                self.perceiver(c, st, &f, &format!("vox.net.encoder.blocks.{i}"), q, nq, dq, kv, nk, dq, crate::flito::VOX_HEADS, &[])?;
                i += 1;
            }
            let xn = st.h3.buf(c, "fl xn", nq * dq * 2)?;
            let y = st.h3.buf(c, "fl y", nq * dq * 4)?;
            self.norm(c, &f, q, xn, nq, dq, self.v("vox.final_layer.norm_final.weight")?, self.v("vox.final_layer.norm_final.bias")?, 1e-6, 0, 0)?;
            let r = self.lin(c, st, "vox.final_layer.linear", xn, nq, y)?;
            self.act(c, &f, y, self.v("vox.final_layer.linear.bias")?, NUL, r, nq, 0)?;
            let mut o = vec![0f32; nq * r];
            cu::memcpy_dtoh_async(&mut o, y, c.stream).map_err(derr)?;
            c.sync()?;
            self.lap(c, &mut t, "voxel decoder");
            Ok(o)
        }
    }

    /// A 3x3x3 convolution of `x16` `[s³][ci]` into `y` `[s³][co]` plus bias.
    unsafe fn conv3(&self, c: &Ctx, st: &mut State, f: &FlFuncs, name: &str, x16: u64, s: usize, y: u64) -> Res<usize> {
        let cv = self.conv.get(name).ok_or_else(|| format!("missing convolution {name}"))?;
        let vox = s * s * s;
        let col = st.h3.buf(c, "fl col", vox * cv.k * 2)?;
        let tot = (vox * cv.k / 8) as u64;
        let (si, c8) = (s as i32, (cv.k / 27 / 8) as i32);
        unsafe {
            c.launch(f.im2col3, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x16, col, si, c8, tot))?;
            c.gemm(true, false, cv.co, vox, cv.k, 1.0, cv.w.ptr, cv.k, col, cv.k, 0.0, y, cv.co, Gemm::Half)?;
            self.act(c, f, y, cv.b, NUL, cv.co, vox, 0)?;
        }
        Ok(cv.co)
    }

    unsafe fn run_ss(&self, c: &Ctx, st: &mut State, z: &[f32], s0: usize) -> Res<(Vec<f32>, usize)> {
        let f = funcs(st, c)?;
        let mut t = std::time::Instant::now();
        let mut s = s0;
        let ci0 = z.len() / (s * s * s);
        let top = 64usize;
        let maxc = 512 * 16 * 16 * 16;
        let big = (top * top * top * 32).max(maxc).max(32 * 32 * 32 * 256);
        let mut h = st.h3.buf(c, "fl ha", big * 4)?;
        let mut h2 = st.h3.buf(c, "fl hb", big * 4)?;
        let tb = st.h3.buf(c, "fl ht", big * 4)?;
        let h16 = st.h3.buf(c, "fl h16", big * 2)?;
        unsafe {
            cu::memcpy_htod_async(tb, z, c.stream).map_err(derr)?;
            self.norm(c, &f, tb, h16, s * s * s, ci0, NUL, NUL, 0.0, 2, 0)?;
            let mut ch = self.conv3(c, st, &f, "ss.input_layer", h16, s, h)?;
            let res = |this: &Self, st: &mut State, p: &str, h: u64, s: usize, ch: usize| -> Res<()> {
                let vox = s * s * s;
                this.norm(c, &f, h, h16, vox, ch, this.v(&format!("{p}.norm1.weight"))?, this.v(&format!("{p}.norm1.bias"))?, 1e-5, 0, 3)?;
                this.conv3(c, st, &f, &format!("{p}.conv1"), h16, s, tb)?;
                this.norm(c, &f, tb, h16, vox, ch, this.v(&format!("{p}.norm2.weight"))?, this.v(&format!("{p}.norm2.bias"))?, 1e-5, 0, 3)?;
                let conv2 = this.conv.get(&format!("{p}.conv2")).ok_or("missing conv2")?;
                let col = st.h3.buf(c, "fl col", vox * conv2.k * 2)?;
                let tot = (vox * conv2.k / 8) as u64;
                let (si, c8) = (s as i32, (conv2.k / 27 / 8) as i32);
                c.launch(f.im2col3, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(h16, col, si, c8, tot))?;
                c.gemm(true, false, conv2.co, vox, conv2.k, 1.0, conv2.w.ptr, conv2.k, col, conv2.k, 0.0, tb, conv2.co, Gemm::Half)?;
                this.resid(c, &f, h, tb, NUL, conv2.b, ch, vox)?;
                Ok(())
            };
            let mut i = 0;
            while self.conv.contains_key(&format!("ss.middle_block.{i}.conv1")) {
                res(self, st, &format!("ss.middle_block.{i}"), h, s, ch)?;
                i += 1;
            }
            let mut i = 0;
            loop {
                let p = format!("ss.blocks.{i}");
                if self.conv.contains_key(&format!("{p}.conv1")) {
                    res(self, st, &p, h, s, ch)?;
                } else if self.conv.contains_key(&format!("{p}.conv")) {
                    let vox = s * s * s;
                    self.norm(c, &f, h, h16, vox, ch, NUL, NUL, 0.0, 2, 0)?;
                    let co = self.conv3(c, st, &f, &format!("{p}.conv"), h16, s, tb)?;
                    let cn = co / 8;
                    let tot = (8 * vox * cn) as u64;
                    let (si, ci) = (s as i32, cn as i32);
                    c.launch(f.shuffle3, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(tb, h2, si, ci, tot))?;
                    std::mem::swap(&mut h, &mut h2);
                    s *= 2;
                    ch = cn;
                } else {
                    break;
                }
                i += 1;
            }
            let vox = s * s * s;
            self.norm(c, &f, h, h16, vox, ch, self.v("ss.out_layer.0.weight")?, self.v("ss.out_layer.0.bias")?, 1e-5, 0, 3)?;
            self.conv3(c, st, &f, "ss.out_layer.2", h16, s, tb)?;
            let mut o = vec![0f32; vox];
            cu::memcpy_dtoh_async(&mut o, tb, c.stream).map_err(derr)?;
            c.sync()?;
            self.lap(c, &mut t, "sparse-structure decoder");
            Ok((o, s))
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gs(&mut self, c: &Ctx, st: &mut State, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Res<GsOut> {
        let f = funcs(st, c)?;
        let n = inp.len() / cols;
        let dq = 512usize;
        let mut t = std::time::Instant::now();
        // the first linear's inputs (195 wide) padded to a multiple of 16
        let cp = cols.next_multiple_of(16);
        let (pl, _, pcols) = self.dense.get("gs.point_linear").map(|d| (d.0.ptr, d.1, d.2)).ok_or("no point_linear plane")?;
        if pcols != cp {
            return Err("the point inputs do not match the decoder's first layer".into());
        }
        let mut ip = vec![0f32; n * cp];
        for r in 0..n {
            ip[r * cp..r * cp + cols].copy_from_slice(&inp[r * cols..(r + 1) * cols]);
        }
        let q = st.h3.buf(c, "fl x", n * dq * 4)?;
        let kv = st.h3.buf(c, "fl lat", nk * 32 * 4)?;
        let up = st.h3.buf(c, "fl gup", n * cp * 4)?;
        let i16 = st.h3.buf(c, "fl i16", n * cp * 2)?;
        let tmp = st.h3.buf(c, "fl tmp", n * dq * 4)?;
        let mut wins = Vec::new();
        // the windows' tables in one upload: order, window of each position, starts
        let mut tab: Vec<u32> = Vec::new();
        let mut offs = Vec::new();
        for w in windows {
            let mut win = vec![0u32; w.order.len()];
            for g in 0..w.count() {
                for p in w.starts[g]..w.starts[g + 1] {
                    win[p as usize] = g as u32;
                }
            }
            let o = tab.len();
            tab.extend_from_slice(&w.order);
            tab.extend_from_slice(&win);
            tab.extend_from_slice(&w.starts);
            offs.push((o, o + w.order.len(), o + 2 * w.order.len()));
        }
        let tb = st.h3.buf(c, "fl wins", tab.len() * 4)?;
        unsafe { cu::memcpy_htod_async(tb, &tab, c.stream).map_err(derr)? };
        for (a, b, s) in offs {
            wins.push((tb + (a * 4) as u64, tb + (b * 4) as u64, tb + (s * 4) as u64));
        }
        unsafe {
            cu::memcpy_htod_async(up, &ip, c.stream).map_err(derr)?;
            let k = (n * cp) as u64;
            c.launch(f.to_half, (k.div_ceil(256) as u32, 1), 256, 0, kargs!(up, i16, k))?;
            c.gemm(true, false, dq, n, cp, 1.0, pl, cp, i16, cp, 0.0, tmp, dq, Gemm::Half)?;
            self.act(c, &f, tmp, self.v("gs.point_linear.bias")?, NUL, dq, n, 0)?;
            self.head(c, st, &f, "gs.point_mlp", tmp, n, dq, q)?;
            cu::memcpy_htod_async(kv, lat, c.stream).map_err(derr)?;
            let mut i = 0;
            while self.model.tensor(&format!("gs.perceiver.blocks.{i}.ca_ln.weight")).is_some() {
                self.perceiver(c, st, &f, &format!("gs.perceiver.blocks.{i}"), q, n, dq, kv, nk, 32, crate::flito::GS_HEADS, &wins)?;
                i += 1;
            }
            self.lap(c, &mut t, "gaussian perceiver");
            let so = st.h3.buf(c, "fl so", n * 640 * 4)?;
            let rs = self.head(c, st, &f, "gs.gs_output_shape_mlp", q, n, dq, so)?;
            let co = st.h3.buf(c, "fl co", n * 3136 * 4)?;
            let rc = self.head(c, st, &f, "gs.gs_output_color_mlp", q, n, dq, co)?;
            self.lap(c, &mut t, "gaussian heads");
            let Some(cells) = cells else {
                let shape = self.download(c, so, n * rs)?;
                let color = self.download(c, co, n * rc)?;
                                self.lap(c, &mut t, "gaussian download");
                return Ok(GsOut::Raw(shape, color));
            };
            use crate::flito::{GS_PER_CELL, MIN_SCALING, OPACITY_BIAS, REGION_SCALING, SCALING_SCALAR};
            let per = GS_PER_CELL;
            if rs != per * 10 || rc != per * 49 || cells.len() != n {
                return Err("the heads' widths do not match the Gaussians'".into());
            }
            let total = n * per;
            let cb = st.h3.buf(c, "fl cells", n * 3 * 4)?;
            let gb = st.h3.buf(c, "fl gauss", total * 60 * 4)?;
            cu::memcpy_htod_async(cb, cells.as_flattened(), c.stream).map_err(derr)?;
            let (ti, pi) = (total as i32, per as i32);
            c.launch(f.gauss, (total.div_ceil(256) as u32, 1), 256, 0, kargs!(so, co, cb, gb, ti, pi, REGION_SCALING, SCALING_SCALAR, MIN_SCALING, OPACITY_BIAS))?;
                        let prof = self.prof;
            let stage = self.stage(c, gb, total * 60)?;
            let t2 = std::time::Instant::now();
            let mut g = Gaussians {
                xyz: Vec::with_capacity(total),
                rot: Vec::with_capacity(total),
                scale: Vec::with_capacity(total),
                opacity: Vec::with_capacity(total),
                opacity_logit: Vec::with_capacity(total),
                sh: Vec::with_capacity(total),
            };
            // SAFETY: plain f32 arrays, every element written by `spread`.
            g.xyz.set_len(total);
            g.rot.set_len(total);
            g.scale.set_len(total);
            g.opacity.set_len(total);
            g.opacity_logit.set_len(total);
            g.sh.set_len(total);
            spread(
                stage,
                &mut [
                    g.xyz.as_flattened_mut(),
                    g.rot.as_flattened_mut(),
                    g.scale.as_flattened_mut(),
                    &mut g.opacity[..],
                    &mut g.opacity_logit[..],
                    g.sh.as_flattened_mut(),
                ],
            );
            if prof {
                eprintln!("flito cuda host copy of the Gaussians: {:.1} ms", t2.elapsed().as_secs_f64() * 1e3);
            }
            self.lap(c, &mut t, "gaussian decode and download");
            Ok(GsOut::Gaussians(g))
        }
    }

}

/// `CMF_FLITO_WARPS` (4 or 8): warps a flash-attention block, 16 query rows each.
fn flash_warps() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| match std::env::var("CMF_FLITO_WARPS").as_deref() {
        Ok("4") => 4,
        _ => 8,
    })
}

/// `f` with the context current and the state locked; a failure leaves the
/// stream drained.
fn on_card<R>(f: impl FnOnce(&Ctx, &mut State) -> Res<R>) -> Result<R, String> {
    let c = ctx().ok_or("no CUDA context")?;
    c.current().map_err(|e| format!("{e:?}"))?;
    let mut st = c.st.lock().unwrap();
    let r = f(c, &mut st);
    if r.is_err() {
        let _ = c.sync();
    }
    r
}

/// `CMF_FLITO_KT=1`: each stage's kernels timed one by one (`kt_start`),
/// a table a stage.
fn kt<R>(label: &str, f: impl FnOnce() -> R) -> R {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("CMF_FLITO_KT").as_deref() == Ok("1")) {
        return f();
    }
    crate::gpu_cuda::kt_start();
    let r = f();
    crate::gpu_cuda::kt_stop_as(label);
    r
}

impl FlitoDevice for FlitoCuda {
    fn cond(&mut self, x: &[f32], n: usize, layers: usize, take: &[usize], rgba_cols: &[f32]) -> Result<Vec<f32>, String> {
        self.cond_key = None;
        kt("flito cond", || on_card(|c, st| unsafe { self.run_cond(c, st, x, n, layers, take, rgba_cols) }))
    }
    fn dit(&mut self, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize) -> Result<Vec<f32>, String> {
        let here = self.cond_key == Some(key_of(cond));
        kt("flito dit", || on_card(|c, st| unsafe { self.run_dit(c, st, x0, time, cond, nc, blocks, here) }))
    }
    fn vox(&mut self, q: &[f32], lat: &[f32], nk: usize) -> Result<Vec<f32>, String> {
        kt("flito vox", || on_card(|c, st| unsafe { self.run_vox(c, st, q, lat, nk) }))
    }
    fn ss(&mut self, z: &[f32], s: usize) -> Result<(Vec<f32>, usize), String> {
        kt("flito ss", || on_card(|c, st| unsafe { self.run_ss(c, st, z, s) }))
    }
    fn gs(&mut self, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Result<GsOut, String> {
        kt("flito gs", || on_card(|c, st| unsafe { self.run_gs(c, st, inp, cols, lat, nk, windows, cells) }))
    }
}

//! Zero-copy Metal 4 `matmul2d` bridge for `gpu_wgpu::qwen4` on Apple9 / Apple10 (M5).
//!
//! Buffers created through [`create_buffer`] are backed by `MTLStorageModeShared`
//! `MTLBuffer`s wrapped into `wgpu::Buffer` via `wgpu_hal::metal`, and retained in
//! a small map keyed by `wgpu::Buffer`. On prompt frames (`nt > TMAX`), `qwen4.rs`
//! flushes the open wgpu command buffer to Metal's FIFO queue and immediately runs
//! native Metal 4 `matmul2d` compute kernels on the exact same buffers — zero copy,
//! no CPU sync, no extra dependencies.
//!
//! Escape hatches:
//! - `CMF_QWEN_M4=0`: disable Metal 4 path entirely (fall back to wgpu c8 / scalar).
//! - `CMF_QWEN_M4=1`: enable on any Metal 4 device.
//! - `CMF_QWEN_M4_TILE=MxNxSG`: dense tile (default `16x64x1`).
//! - `CMF_QWEN_M4_MOE_TILE=MxNxSG`: sorted MoE tile (default `16x64x1`).
//! - `CMF_QWEN_M4_MOE=0`: disable Metal 4 MoE experts only (keep dense GEMMs on M4).

use super::Ctx;

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn active(_c: &Ctx) -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn create_buffer(c: &Ctx, desc: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
    c.device.create_buffer(desc)
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn forget_buffer(_buf: &wgpu::Buffer) {}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn take_deferred() -> Vec<wgpu::CommandBuffer> {
    Vec::new()
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn clear_deferred() {}

#[cfg(target_os = "macos")]
mod imp {
    use super::Ctx;
    use metal::foreign_types::{ForeignType, ForeignTypeRef};
    use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef, MTLResourceOptions, MTLSize};
    use objc::rc::autoreleasepool;
    use objc::{msg_send, sel, sel_impl};
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    const M4MSL: &str = include_str!("metal4_msl.metal");
    const APPLE9: i64 = 1009;
    const APPLE10: i64 = 1010;
    const METAL4: i64 = 5002;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4Args {
        pub nb: u32,
        pub rows: u32,
        pub cols: u32,
        pub ldx: u32,
        pub ldy: u32,
        pub y_off: u32,
        pub flags: u32,
        pub inv_bits: u32,
        pub rs_off: u32,
        pub cf_off: u32,
        pub pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4MoeArgs {
        pub nw: u32,
        pub rows: u32,
        pub cols: u32,
        pub ldx: u32,
        pub slots: u32,
        pub mat_bytes: u32,
        pub segment_slots: u32,
        pub n_segs: u32,
    }

    /// Dense weight descriptor for a Metal 4 `matmul2d` call.
    #[derive(Clone, Copy)]
    pub(crate) enum DenseCodec {
        /// Standard `Q8_2f`: `int8[rows*cols]`, `f16 rs[rows]`, `f16 cf[cols]`.
        Q8_2f,
        /// `hcq_bytes` layout: `int8[rows*cols]`, `f32 rs[rows]`, `f32 cf[cols]`.
        Hcq,
        /// Dense `F16` weights.
        F16,
        /// Dense `Q4TiledP` weights (uses `uint4b_format` on Apple10).
        Q4tp,
    }

    pub(crate) struct DenseJob<'a> {
        pub codec: DenseCodec,
        pub w: &'a wgpu::Buffer,
        pub rows: usize,
        pub cols: usize,
        pub x: &'a wgpu::Buffer,
        pub ldx: usize,
        pub y: &'a wgpu::Buffer,
        pub ldy: usize,
        pub y_off: usize,
        pub nb: usize,
        /// Epilogue: bit 0 = SiLU(v * inv), bit 1 = sigmoid(v).
        pub act: u32,
        pub inv: f32,
        /// Reuse the `x16` / `up` buffer from the immediately preceding job when
        /// the input `X` and codec field are identical (e.g. `pair_w`, `qkv/z/a/b`,
        /// `index_qk/q/k/v`).
        pub reuse_x: bool,
    }

    pub(crate) struct Metal4Pipes {
        x16: ComputePipelineState,
        moe_gather_x16: ComputePipelineState,
        mm_i8: ComputePipelineState,
        mm_f16: ComputePipelineState,
        mm_q4tp_nib: Option<ComputePipelineState>,
        moe_gu_nib: Option<ComputePipelineState>,
        moe_dn_nib: Option<ComputePipelineState>,
        tile: [u64; 3],
        moe_tile: [u64; 3],
        dev_raw: usize, // *mut metal::MTLDevice retained by wgpu::Device
    }

    // SAFETY: `Metal4Pipes` holds immutable Metal pipeline states and a pointer
    // to wgpu's process-lifetime Metal device.
    unsafe impl Send for Metal4Pipes {}
    unsafe impl Sync for Metal4Pipes {}

    pub(crate) struct M4Scratch {
        x16: Option<(usize, Buffer)>,
        up: Option<(usize, Buffer)>,
        sums: Option<(usize, Buffer)>,
        moe_x16: Option<(usize, Buffer)>,
        moe_up: Option<(usize, Buffer)>,
        moe_sums: Option<(usize, Buffer)>,
        moe_act_f32: Option<(usize, Buffer)>,
        moe_act16: Option<(usize, Buffer)>,
        moe_act_up: Option<(usize, Buffer)>,
        moe_act_sums: Option<(usize, Buffer)>,
    }

    impl M4Scratch {
        const fn new() -> Self {
            Self {
                x16: None,
                up: None,
                sums: None,
                moe_x16: None,
                moe_up: None,
                moe_sums: None,
                moe_act_f32: None,
                moe_act16: None,
                moe_act_up: None,
                moe_act_sums: None,
            }
        }

        fn ensure(slot: &mut Option<(usize, Buffer)>, dev: &DeviceRef, need: usize) -> Buffer {
            let need = need.max(64).next_multiple_of(256);
            if let Some((cap, b)) = slot.as_ref()
                && *cap >= need
            {
                return b.clone();
            }
            let cap = need.next_power_of_two();
            let b = dev.new_buffer(cap as u64, MTLResourceOptions::StorageModeShared);
            *slot = Some((cap, b.clone()));
            b
        }
    }

    static BUFS: OnceLock<Mutex<HashMap<wgpu::Buffer, Buffer>>> = OnceLock::new();
    static PIPES: OnceLock<Option<Metal4Pipes>> = OnceLock::new();
    static SCRATCH: Mutex<M4Scratch> = Mutex::new(M4Scratch::new());
    static ENABLED: OnceLock<bool> = OnceLock::new();
    thread_local! {
        static DEFERRED: std::cell::RefCell<Vec<wgpu::CommandBuffer>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    pub(crate) fn take_deferred() -> Vec<wgpu::CommandBuffer> {
        DEFERRED.with(|d| std::mem::take(&mut *d.borrow_mut()))
    }

    pub(crate) fn clear_deferred() {
        DEFERRED.with(|d| d.borrow_mut().clear());
    }

    fn buf_map() -> &'static Mutex<HashMap<wgpu::Buffer, Buffer>> {
        BUFS.get_or_init(Default::default)
    }

    fn supports(dev: &DeviceRef, family: i64) -> bool {
        // SAFETY: `-[MTLDevice supportsFamily:]` takes an integer GPU family enum.
        let yes: objc::runtime::BOOL = unsafe { msg_send![dev, supportsFamily: family] };
        yes != objc::runtime::NO
    }

    fn parse_tile(var: &str, default: [u64; 3]) -> [u64; 3] {
        std::env::var(var)
            .ok()
            .and_then(|s| {
                let v: Vec<u64> = s.split('x').filter_map(|x| x.parse().ok()).collect();
                <[u64; 3]>::try_from(v).ok()
            })
            .filter(|t| t[0] >= 8 && t[1] >= 8 && t[2] >= 1 && t[2] <= 8)
            .unwrap_or(default)
    }

    fn with_raw_device<R>(c: &Ctx, f: impl FnOnce(&DeviceRef) -> R) -> Option<R> {
        if c.adapter_info.backend != wgpu::Backend::Metal {
            return None;
        }
        unsafe {
            let hal = c.device.as_hal::<wgpu::hal::api::Metal>()?;
            let raw: *const ProtocolObject<dyn objc2_metal::MTLDevice> = Retained::as_ptr(hal.raw_device());
            let dev = DeviceRef::from_ptr(raw as *mut metal::MTLDevice);
            Some(f(dev))
        }
    }

    fn build(c: &Ctx) -> Result<Metal4Pipes, String> {
        let dev_ptr = with_raw_device(c, |d| d.as_ptr() as usize)
            .ok_or_else(|| "not a Metal backend".to_string())?;
        let dev = unsafe { DeviceRef::from_ptr(dev_ptr as *mut metal::MTLDevice) };
        if !supports(dev, METAL4) {
            return Err("device lacks Metal 4 family".into());
        }
        let tile = parse_tile("CMF_QWEN_M4_TILE", [16, 64, 1]);
        let moe_tile = parse_tile("CMF_QWEN_M4_MOE_TILE", [16, 64, 1]);
        let opts = metal::CompileOptions::new();
        // SAFETY: MTLLanguageVersion4_0, supported whenever METAL4 family is true.
        unsafe {
            let () = msg_send![&*opts, setLanguageVersion: 0x4_0000u64];
        }
        let src = format!(
            "#define M4_M {}\n#define M4_N {}\n#define M4_SG {}\n#define M4_MOE_M {}\n#define M4_MOE_N {}\n#define M4_MOE_SG {}\n{M4MSL}",
            tile[0], tile[1], tile[2], moe_tile[0], moe_tile[1], moe_tile[2]
        );
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("metal4_msl compile: {e}"))?;
        let pso = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib.get_function(name, None).map_err(|e| format!("kernel {name}: {e}"))?;
            dev.new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("pipeline {name}: {e}"))
        };
        let want_nib = match std::env::var("CMF_QWEN_M4_Q4").as_deref() {
            Ok("nib") => true,
            Ok("off") => false,
            _ => supports(dev, APPLE10),
        };
        let want_moe = std::env::var("CMF_QWEN_M4_MOE").as_deref() != Ok("0");
        let mm_q4tp_nib = if want_nib { pso("m4_mm_q4tp_nib").ok() } else { None };
        let moe_gu_nib = if want_nib && want_moe { pso("m4_moe_gu_nib").ok() } else { None };
        let moe_dn_nib = if want_nib && want_moe { pso("m4_moe_dn_nib").ok() } else { None };
        tracing::info!(
            "qwen4 Metal 4 matmul2d ready: dense={}x{}x{} moe={}x{}x{} q4_nib={} moe_nib={}",
            tile[0], tile[1], tile[2], moe_tile[0], moe_tile[1], moe_tile[2],
            mm_q4tp_nib.is_some(), moe_gu_nib.is_some() && moe_dn_nib.is_some(),
        );
        Ok(Metal4Pipes {
            x16: pso("m4_x16")?,
            moe_gather_x16: pso("m4_moe_gather_x16")?,
            mm_i8: pso("m4_mm_i8")?,
            mm_f16: pso("m4_mm_f16")?,
            mm_q4tp_nib,
            moe_gu_nib,
            moe_dn_nib,
            tile,
            moe_tile,
            dev_raw: dev_ptr,
        })
    }

    pub(crate) fn pipes(c: &Ctx) -> Option<&'static Metal4Pipes> {
        if !active(c) {
            return None;
        }
        PIPES
            .get_or_init(|| {
                build(c)
                    .inspect_err(|e| tracing::warn!("qwen4 Metal 4 matmul2d unavailable ({e}) — keeping wgpu kernels"))
                    .ok()
            })
            .as_ref()
    }

    pub(crate) fn active(c: &Ctx) -> bool {
        if c.adapter_info.backend != wgpu::Backend::Metal {
            return false;
        }
        *ENABLED.get_or_init(|| {
            let env = std::env::var("CMF_QWEN_M4").ok();
            if env.as_deref() == Some("0") {
                return false;
            }
            with_raw_device(c, |dev| {
                let m4 = supports(dev, METAL4);
                let hw = match env.as_deref() {
                    Some("1") => true,
                    _ => supports(dev, APPLE9),
                };
                m4 && hw
            })
            .unwrap_or(false)
        })
    }

    pub(crate) fn moe_active(c: &Ctx) -> bool {
        pipes(c).is_some_and(|p| p.moe_gu_nib.is_some() && p.moe_dn_nib.is_some())
    }

    pub(crate) fn dense_q4_active(c: &Ctx) -> bool {
        pipes(c).is_some_and(|p| p.mm_q4tp_nib.is_some())
    }

    /// Allocate a zero-copy `StorageModeShared` buffer usable by both wgpu and
    /// Metal 4 `matmul2d`. Falls back to `c.device.create_buffer(desc)` when
    /// Metal 4 is inactive or the buffer requires CPU mapping flags.
    pub(crate) fn create_buffer(c: &Ctx, desc: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
        if !active(c)
            || desc.mapped_at_creation
            || !desc.usage.contains(wgpu::BufferUsages::STORAGE)
            || desc.usage.intersects(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE)
        {
            return c.device.create_buffer(desc);
        }
        let size = desc.size.max(16);
        let made = with_raw_device(c, |dev| unsafe {
            let mb = dev.new_buffer(size, MTLResourceOptions::StorageModeShared);
            let ptr = mb.as_ptr() as *mut ProtocolObject<dyn objc2_metal::MTLBuffer>;
            let raw_buf = Retained::retain(ptr)?;
            let hb = wgpu::hal::metal::Device::buffer_from_raw(raw_buf, size);
            let wb = c.device.create_buffer_from_hal::<wgpu::hal::api::Metal>(hb, desc);
            buf_map().lock().unwrap().insert(wb.clone(), mb);
            Some(wb)
        });
        made.flatten().unwrap_or_else(|| c.device.create_buffer(desc))
    }

    pub(crate) fn forget_buffer(buf: &wgpu::Buffer) {
        if let Some(m) = BUFS.get() {
            m.lock().unwrap().remove(buf);
        }
    }

    #[inline]
    pub(crate) fn lookup(buf: &wgpu::Buffer) -> Option<Buffer> {
        BUFS.get()?.lock().unwrap().get(buf).cloned()
    }

    #[cfg(test)]
    pub(crate) fn registry_len() -> usize {
        BUFS.get().map_or(0, |m| m.lock().unwrap().len())
    }

    /// Defer queued wgpu commands on `enc` and a native Metal 4 compute command
    /// buffer onto the thread-local batch so the frame's single `queue.submit`
    /// runs after `seed_rows` / `finalize_pending` with only one fence.
    pub(crate) fn submit<R>(
        c: &Ctx,
        enc: &mut wgpu::CommandEncoder,
        f: impl FnOnce(&Metal4Pipes, &DeviceRef, &mut M4Scratch, &ComputeCommandEncoderRef) -> Option<R>,
    ) -> Option<R> {
        let p = pipes(c)?;
        let dev = unsafe { DeviceRef::from_ptr(p.dev_raw as *mut metal::MTLDevice) };
        let mut m4_enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("qwen4-m4-raw"),
        });
        let out = autoreleasepool(|| unsafe {
            m4_enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|h| {
                let raw_cb = h?.raw_command_buffer()?;
                let cb = metal::CommandBufferRef::from_ptr(raw_cb as *const _ as *mut metal::MTLCommandBuffer);
                let ce = cb.new_compute_command_encoder();
                let mut sc = SCRATCH.lock().unwrap();
                let out = f(p, dev, &mut sc, ce);
                ce.end_encoding();
                out
            })
        })?;
        let m4_cb = m4_enc.finish();
        let prev = std::mem::replace(
            enc,
            c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("qwen4-m4-resume"),
            }),
        );
        let prev_cb = prev.finish();
        DEFERRED.with(|d| {
            let mut v = d.borrow_mut();
            v.push(prev_cb);
            v.push(m4_cb);
        });
        Some(out)
    }

    /// Pre-check that every `wgpu::Buffer` in a batch is registered for Metal 4 zero-copy.
    pub(crate) fn all_registered(bufs: &[&wgpu::Buffer]) -> bool {
        let Some(m) = BUFS.get() else { return false };
        let g = m.lock().unwrap();
        bufs.iter().all(|b| g.contains_key(*b))
    }

    /// Encode one or more dense GEMMs into the currently open Metal 4 compute encoder.
    /// Every buffer referenced by `jobs` must be registered in `BUFS`.
    pub(crate) fn encode_dense_jobs(
        p: &Metal4Pipes,
        dev: &DeviceRef,
        sc: &mut M4Scratch,
        ce: &ComputeCommandEncoderRef,
        jobs: &[DenseJob<'_>],
    ) -> Option<()> {
        if jobs.is_empty() {
            return Some(());
        }
        let max_x = jobs.iter().map(|j| j.nb * j.cols).max().unwrap_or(0);
        let max_nb = jobs.iter().map(|j| j.nb).max().unwrap_or(0);
        let max_gpr = jobs
            .iter()
            .filter(|j| matches!(j.codec, DenseCodec::Q4tp))
            .map(|j| j.nb * (j.cols / 32))
            .max()
            .unwrap_or(0);
        let x16 = M4Scratch::ensure(&mut sc.x16, dev, max_x * 2);
        let up = M4Scratch::ensure(&mut sc.up, dev, max_nb * 4);
        let sums = if max_gpr > 0 {
            Some(M4Scratch::ensure(&mut sc.sums, dev, max_gpr * 4))
        } else {
            None
        };
        let map = buf_map().lock().unwrap();
        for j in jobs {
            if j.nb == 0 || j.rows == 0 || j.cols == 0 || j.cols % 32 != 0 {
                return None;
            }
            let wb = map.get(j.w)?;
            let xb = map.get(j.x)?;
            let yb = map.get(j.y)?;
            let (rs_off, cf_off, x_flags, mm_flags) = match j.codec {
                DenseCodec::Q8_2f => (
                    (j.rows * j.cols) as u32,
                    (j.rows * j.cols + j.rows * 2) as u32,
                    1u32,
                    j.act | 4u32,
                ),
                DenseCodec::Hcq => (
                    (j.rows * j.cols) as u32,
                    (j.rows * j.cols + j.rows * 4) as u32,
                    1u32 | 8u32,
                    j.act | 4u32 | 8u32,
                ),
                DenseCodec::F16 => (0u32, 0u32, 0u32, j.act),
                DenseCodec::Q4tp => (0u32, 0u32, 2u32, j.act),
            };
            if !j.reuse_x {
                let a = M4Args {
                    nb: j.nb as u32,
                    rows: j.rows as u32,
                    cols: j.cols as u32,
                    ldx: j.ldx as u32,
                    ldy: j.ldy as u32,
                    y_off: j.y_off as u32,
                    flags: x_flags,
                    inv_bits: j.inv.to_bits(),
                    rs_off,
                    cf_off,
                    pad: [0; 2],
                };
                ce.set_compute_pipeline_state(&p.x16);
                ce.set_buffer(0, Some(xb), 0);
                ce.set_buffer(1, Some(&x16), 0);
                ce.set_buffer(2, Some(&up), 0);
                ce.set_buffer(3, Some(wb), 0);
                ce.set_buffer(4, Some(sums.as_ref().unwrap_or(&up)), 0);
                ce.set_bytes(5, std::mem::size_of::<M4Args>() as u64, &a as *const M4Args as *const c_void);
                ce.dispatch_thread_groups(MTLSize::new(j.nb as u64, 1, 1), MTLSize::new(256, 1, 1));
            }
            let a = M4Args {
                nb: j.nb as u32,
                rows: j.rows as u32,
                cols: j.cols as u32,
                ldx: j.ldx as u32,
                ldy: j.ldy as u32,
                y_off: j.y_off as u32,
                flags: mm_flags,
                inv_bits: j.inv.to_bits(),
                rs_off,
                cf_off,
                pad: [0; 2],
            };
            let pso = match j.codec {
                DenseCodec::Q8_2f | DenseCodec::Hcq => &p.mm_i8,
                DenseCodec::F16 => &p.mm_f16,
                DenseCodec::Q4tp => p.mm_q4tp_nib.as_ref()?,
            };
            ce.set_compute_pipeline_state(pso);
            ce.set_buffer(0, Some(&x16), 0);
            ce.set_buffer(1, Some(wb), 0);
            ce.set_buffer(2, Some(yb), 0);
            ce.set_buffer(3, Some(&up), 0);
            match j.codec {
                DenseCodec::Q4tp => ce.set_buffer(4, Some(sums.as_ref()?), 0),
                _ => ce.set_buffer(4, Some(wb), 0),
            }
            ce.set_bytes(5, std::mem::size_of::<M4Args>() as u64, &a as *const M4Args as *const c_void);
            let [tm, tn, sg] = p.tile;
            ce.dispatch_thread_groups(
                MTLSize::new((j.rows as u64).div_ceil(tn), (j.nb as u64).div_ceil(tm), 1),
                MTLSize::new(32 * sg, 1, 1),
            );
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_sorted(
        p: &Metal4Pipes,
        dev: &DeviceRef,
        sc: &mut M4Scratch,
        ce: &ComputeCommandEncoderRef,
        gate_segs: &[wgpu::Buffer],
        up_segs: &[wgpu::Buffer],
        down_segs: &[wgpu::Buffer],
        x2: &wgpu::Buffer,
        ldx: usize,
        mwt: &wgpu::Buffer,
        part: &wgpu::Buffer,
        ord: &wgpu::Buffer,
        segb: &wgpu::Buffer,
        nw: usize,
        nseg: u32,
        hidden: usize,
        inter: usize,
        slots: usize,
        mat_gu_bytes: usize,
        mat_dn_bytes: usize,
        segment_slots: usize,
    ) -> Option<()> {
        let p_gu = p.moe_gu_nib.as_ref()?;
        let p_dn = p.moe_dn_nib.as_ref()?;
        if gate_segs.is_empty()
            || gate_segs.len() > 8
            || up_segs.len() != gate_segs.len()
            || down_segs.len() != gate_segs.len()
            || hidden % 32 != 0
            || inter % 32 != 0
            || nw == 0
            || nseg == 0
        {
            return None;
        }
        let moe_x16 = M4Scratch::ensure(&mut sc.moe_x16, dev, nw * hidden * 2);
        let moe_up = M4Scratch::ensure(&mut sc.moe_up, dev, nw * 4);
        let moe_sums = M4Scratch::ensure(&mut sc.moe_sums, dev, nw * (hidden / 32) * 4);
        let moe_act_f32 = M4Scratch::ensure(&mut sc.moe_act_f32, dev, nw * inter * 4);
        let moe_act16 = M4Scratch::ensure(&mut sc.moe_act16, dev, nw * inter * 2);
        let moe_act_up = M4Scratch::ensure(&mut sc.moe_act_up, dev, nw * 4);
        let moe_act_sums = M4Scratch::ensure(&mut sc.moe_act_sums, dev, nw * (inter / 32) * 4);

        let map = buf_map().lock().unwrap();
        let x2b = map.get(x2)?;
        let mwtb = map.get(mwt)?;
        let partb = map.get(part)?;
        let ordb = map.get(ord)?;
        let segbb = map.get(segb)?;
        let mut gbufs: Vec<&Buffer> = Vec::with_capacity(8);
        let mut ubufs: Vec<&Buffer> = Vec::with_capacity(8);
        let mut dbufs: Vec<&Buffer> = Vec::with_capacity(8);
        for s in 0..gate_segs.len() {
            gbufs.push(map.get(&gate_segs[s])?);
            ubufs.push(map.get(&up_segs[s])?);
            dbufs.push(map.get(&down_segs[s])?);
        }
        while gbufs.len() < 8 {
            gbufs.push(gbufs[0]);
            ubufs.push(ubufs[0]);
            dbufs.push(dbufs[0]);
        }

        // 1. Gather X rows in sorted winner order -> contiguous f16 + up + sums.
        let ga = M4MoeArgs {
            nw: nw as u32,
            rows: inter as u32,
            cols: hidden as u32,
            ldx: ldx as u32,
            slots: slots as u32,
            mat_bytes: mat_gu_bytes as u32,
            segment_slots: segment_slots as u32,
            n_segs: gate_segs.len() as u32,
        };
        ce.set_compute_pipeline_state(&p.moe_gather_x16);
        ce.set_buffer(0, Some(x2b), 0);
        ce.set_buffer(1, Some(ordb), 0);
        ce.set_buffer(2, Some(&moe_x16), 0);
        ce.set_buffer(3, Some(&moe_up), 0);
        ce.set_buffer(4, Some(&moe_sums), 0);
        ce.set_bytes(5, std::mem::size_of::<M4MoeArgs>() as u64, &ga as *const M4MoeArgs as *const c_void);
        ce.dispatch_thread_groups(MTLSize::new(nw as u64, 1, 1), MTLSize::new(256, 1, 1));

        // 2. Gate+Up on Apple10 4-bit matmul2d -> contiguous moe_act_f32.
        let [_mm, mn, msg] = p.moe_tile;
        ce.set_compute_pipeline_state(p_gu);
        ce.set_buffer(0, Some(&moe_x16), 0);
        ce.set_buffer(1, Some(&moe_up), 0);
        ce.set_buffer(2, Some(&moe_sums), 0);
        ce.set_buffer(3, Some(&moe_act_f32), 0);
        ce.set_buffer(4, Some(segbb), 0);
        ce.set_bytes(5, std::mem::size_of::<M4MoeArgs>() as u64, &ga as *const M4MoeArgs as *const c_void);
        for i in 0..8u64 {
            ce.set_buffer(8 + i, Some(gbufs[i as usize]), 0);
            ce.set_buffer(16 + i, Some(ubufs[i as usize]), 0);
        }
        ce.dispatch_thread_groups(
            MTLSize::new((inter as u64).div_ceil(mn), nseg as u64, 1),
            MTLSize::new(32 * msg, 1, 1),
        );

        // 3. Convert contiguous moe_act_f32 -> f16 + up + sums.
        let xa = M4Args {
            nb: nw as u32,
            rows: hidden as u32,
            cols: inter as u32,
            ldx: inter as u32,
            ldy: inter as u32,
            y_off: 0,
            flags: 2,
            inv_bits: 0,
            rs_off: 0,
            cf_off: 0,
            pad: [0; 2],
        };
        ce.set_compute_pipeline_state(&p.x16);
        ce.set_buffer(0, Some(&moe_act_f32), 0);
        ce.set_buffer(1, Some(&moe_act16), 0);
        ce.set_buffer(2, Some(&moe_act_up), 0);
        ce.set_buffer(3, Some(&moe_act_up), 0);
        ce.set_buffer(4, Some(&moe_act_sums), 0);
        ce.set_bytes(5, std::mem::size_of::<M4Args>() as u64, &xa as *const M4Args as *const c_void);
        ce.dispatch_thread_groups(MTLSize::new(nw as u64, 1, 1), MTLSize::new(256, 1, 1));

        // 4. Down on Apple10 4-bit matmul2d -> scattered weighted part[bslot * hidden + r].
        let da = M4MoeArgs {
            nw: nw as u32,
            rows: hidden as u32,
            cols: inter as u32,
            ldx: inter as u32,
            slots: slots as u32,
            mat_bytes: mat_dn_bytes as u32,
            segment_slots: segment_slots as u32,
            n_segs: down_segs.len() as u32,
        };
        ce.set_compute_pipeline_state(p_dn);
        ce.set_buffer(0, Some(&moe_act16), 0);
        ce.set_buffer(1, Some(&moe_act_up), 0);
        ce.set_buffer(2, Some(&moe_act_sums), 0);
        ce.set_buffer(3, Some(mwtb), 0);
        ce.set_buffer(4, Some(partb), 0);
        ce.set_buffer(5, Some(ordb), 0);
        ce.set_buffer(6, Some(segbb), 0);
        ce.set_bytes(7, std::mem::size_of::<M4MoeArgs>() as u64, &da as *const M4MoeArgs as *const c_void);
        for i in 0..8u64 {
            ce.set_buffer(8 + i, Some(dbufs[i as usize]), 0);
        }
        ce.dispatch_thread_groups(
            MTLSize::new((hidden as u64).div_ceil(mn), nseg as u64, 1),
            MTLSize::new(32 * msg, 1, 1),
        );
        Some(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use cortiq_core::quant::{dequant_q4tp, encode_q8_2f, f16_to_f32, f32_to_f16, q4tp_put_code, q4tp_sections};

        fn make_q4tp(rows: usize, cols: usize, next: &mut impl FnMut() -> f32) -> Vec<u8> {
            let gpr = cols / 32;
            let (params_off, codes_off, total) = q4tp_sections(rows, cols);
            let cst = (gpr * 5).div_ceil(8);
            let mut b = vec![0u8; total];
            for r in 0..rows {
                let lo = f32_to_f16(-8.0);
                let step = f32_to_f16(0.25);
                b[params_off + r * 4..params_off + r * 4 + 2].copy_from_slice(&lo.to_le_bytes());
                b[params_off + r * 4 + 2..params_off + r * 4 + 4].copy_from_slice(&step.to_le_bytes());
                for g in 0..gpr {
                    let code = ((next() + 0.5) * 31.0).clamp(0.0, 31.0) as usize;
                    q4tp_put_code(&mut b[codes_off + r * cst..codes_off + (r + 1) * cst], g, code);
                    for j in 0..16 {
                        let n0 = ((next() + 0.5) * 15.0).clamp(0.0, 15.0) as u8;
                        let n1 = ((next() + 0.5) * 15.0).clamp(0.0, 15.0) as u8;
                        b[r * gpr * 16 + g * 16 + j] = n0 | (n1 << 4);
                    }
                }
            }
            b
        }

        fn cpu_q82(q: &[u8], rows: usize, cols: usize, x: &[f32], nb: usize, f32_scales: bool) -> Vec<f32> {
            let body = rows * cols;
            let mut rs = vec![0f32; rows];
            let mut cf = vec![0f32; cols];
            if f32_scales {
                for r in 0..rows {
                    rs[r] = f32::from_le_bytes(q[body + r * 4..body + r * 4 + 4].try_into().unwrap());
                }
                let c0 = body + rows * 4;
                for c in 0..cols {
                    cf[c] = f32::from_le_bytes(q[c0 + c * 4..c0 + c * 4 + 4].try_into().unwrap());
                }
            } else {
                for r in 0..rows {
                    rs[r] = f16_to_f32(u16::from_le_bytes([q[body + r * 2], q[body + r * 2 + 1]]));
                }
                let c0 = body + rows * 2;
                for c in 0..cols {
                    cf[c] = f16_to_f32(u16::from_le_bytes([q[c0 + c * 2], q[c0 + c * 2 + 1]]));
                }
            }
            let mut y = vec![0f32; nb * rows];
            for b in 0..nb {
                for r in 0..rows {
                    let mut s = 0f32;
                    for c in 0..cols {
                        s += (q[r * cols + c] as i8 as f32) * (x[b * cols + c] * cf[c]);
                    }
                    y[b * rows + r] = s * rs[r];
                }
            }
            y
        }

        #[test]
        fn metal4_dense_and_moe_parity() {
            let Some(c) = crate::gpu_wgpu::ctx() else {
                eprintln!("skip: no wgpu context");
                return;
            };
            if !active(c) {
                eprintln!("skip: Metal 4 not active on {}", c.adapter_info.name);
                return;
            }
            let Some(p) = pipes(c) else {
                let err = build(c).err().unwrap_or_default();
                panic!("Metal 4 pipelines failed to compile: {err}");
            };
            let _ = p;

            let make_buf = |bytes: &[u8]| {
                let b = create_buffer(
                    c,
                    &wgpu::BufferDescriptor {
                        label: Some("m4-test"),
                        size: bytes.len().max(16) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    },
                );
                c.queue.write_buffer(&b, 0, bytes);
                b
            };
            let read_f32 = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
                let sz = (n * 4) as u64;
                let stg = c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("m4-read"),
                    size: sz,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = c.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(b, 0, &stg, 0, sz);
                c.queue.submit([enc.finish()]);
                let sl = stg.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                sl.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
                let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
                rx.recv().unwrap().unwrap();
                let data = bytemuck::cast_slice::<u8, f32>(&sl.get_mapped_range().unwrap()).to_vec();
                stg.unmap();
                data
            };

            let (nb, rows, cols) = (48usize, 64usize, 128usize);
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 33) as f32) / (u32::MAX as f32 / 2.0)) - 0.5
            };
            let wf: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            let xf: Vec<f32> = (0..nb * cols).map(|_| next()).collect();

            // 1. Q8_2f parity
            let q8 = encode_q8_2f(&wf, rows, cols);
            let wb = make_buf(&q8);
            let xb = make_buf(bytemuck::cast_slice(&xf));
            let yb = make_buf(&vec![0u8; nb * rows * 4]);
            let mut enc = c.device.create_command_encoder(&Default::default());
            submit(c, &mut enc, |p, dev, sc, ce| {
                encode_dense_jobs(
                    p, dev, sc, ce,
                    &[DenseJob {
                        codec: DenseCodec::Q8_2f,
                        w: &wb, rows, cols, x: &xb, ldx: cols, y: &yb, ldy: rows, y_off: 0, nb,
                        act: 0, inv: 1.0, reuse_x: false,
                    }],
                )
            })
            .expect("m4 q82");
            let mut batch = take_deferred();
            batch.push(enc.finish());
            c.queue.submit(batch);
            let got = read_f32(&yb, nb * rows);
            let exp = cpu_q82(&q8, rows, cols, &xf, nb, false);
            let max_err = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_err < 2e-2, "m4_mm_i8 max_err={max_err}");

            // 2. F16 parity (with sigmoid)
            let wf16: Vec<u16> = wf.iter().map(|&v| f32_to_f16(v)).collect();
            let wfb = make_buf(bytemuck::cast_slice(&wf16));
            let yfb = make_buf(&vec![0u8; nb * rows * 4]);
            let mut enc = c.device.create_command_encoder(&Default::default());
            submit(c, &mut enc, |p, dev, sc, ce| {
                encode_dense_jobs(
                    p, dev, sc, ce,
                    &[DenseJob {
                        codec: DenseCodec::F16,
                        w: &wfb, rows, cols, x: &xb, ldx: cols, y: &yfb, ldy: rows, y_off: 0, nb,
                        act: 2, inv: 1.0, reuse_x: false,
                    }],
                )
            })
            .expect("m4 f16");
            let mut batch = take_deferred();
            batch.push(enc.finish());
            c.queue.submit(batch);
            let got = read_f32(&yfb, nb * rows);
            let mut max_err = 0f32;
            for b in 0..nb {
                for r in 0..rows {
                    let mut s = 0f32;
                    for k in 0..cols {
                        s += xf[b * cols + k] * f16_to_f32(wf16[r * cols + k]);
                    }
                    let want = 1.0 / (1.0 + (-s).exp());
                    max_err = max_err.max((got[b * rows + r] - want).abs());
                }
            }
            assert!(max_err < 1e-2, "m4_mm_f16 max_err={max_err}");

            // 3. Sorted MoE q4tp parity (Apple10 only)
            if moe_active(c) {
                let (hidden, inter, slots, nt) = (64usize, 64usize, 2usize, 16usize);
                let nw = nt * slots;
                let gq = make_q4tp(inter, hidden, &mut next);
                let uq = make_q4tp(inter, hidden, &mut next);
                let dq = make_q4tp(hidden, inter, &mut next);
                let x2f: Vec<f32> = (0..nt * hidden).map(|_| next()).collect();
                let mwtf: Vec<f32> = (0..nw).map(|i| 0.3 + 0.01 * i as f32).collect();
                let ordv: Vec<u32> = (0..nw as u32).collect();
                let mut segbv = vec![[0u32; 4]; 4097];
                segbv[0] = [0, 0, nw as u32, 0];
                segbv[4096] = [1, 0, 0, 0];

                let gb = make_buf(&gq);
                let ub = make_buf(&uq);
                let db = make_buf(&dq);
                let x2b = make_buf(bytemuck::cast_slice(&x2f));
                let mwtb = make_buf(bytemuck::cast_slice(&mwtf));
                let partb = make_buf(&vec![0u8; nw * hidden * 4]);
                let ordb = make_buf(bytemuck::cast_slice(&ordv));
                let segbb = make_buf(bytemuck::cast_slice(&segbv));
                let mut enc = c.device.create_command_encoder(&Default::default());
                submit(c, &mut enc, |p, dev, sc, ce| {
                    encode_moe_sorted(
                        p, dev, sc, ce,
                        &[gb.clone()], &[ub.clone()], &[db.clone()],
                        &x2b, hidden, &mwtb, &partb, &ordb, &segbb,
                        nw, 1, hidden, inter, slots, gq.len(), dq.len(), 1,
                    )
                })
                .expect("m4 moe");
                let mut batch = take_deferred();
                batch.push(enc.finish());
                c.queue.submit(batch);
                let got = read_f32(&partb, nw * hidden);
                let mut gd = vec![0f32; inter * hidden];
                let mut ud = vec![0f32; inter * hidden];
                let mut dd = vec![0f32; hidden * inter];
                dequant_q4tp(&gq, inter, hidden, &mut gd);
                dequant_q4tp(&uq, inter, hidden, &mut ud);
                dequant_q4tp(&dq, hidden, inter, &mut dd);
                let mut max_err = 0f32;
                for w in 0..nw {
                    let tok = w / slots;
                    let mut act = vec![0f32; inter];
                    for r in 0..inter {
                        let (mut sg, mut su) = (0f32, 0f32);
                        for k in 0..hidden {
                            let xv = x2f[tok * hidden + k];
                            sg += xv * gd[r * hidden + k];
                            su += xv * ud[r * hidden + k];
                        }
                        act[r] = (sg / (1.0 + (-sg).exp())) * su;
                    }
                    for r in 0..hidden {
                        let mut sd = 0f32;
                        for k in 0..inter {
                            sd += act[k] * dd[r * inter + k];
                        }
                        let want = sd * mwtf[w];
                        max_err = max_err.max((got[w * hidden + r] - want).abs());
                    }
                }
                assert!(max_err < 5e-2, "m4_moe max_err={max_err}");
                for b in [&gb, &ub, &db, &x2b, &mwtb, &partb, &ordb, &segbb] {
                    forget_buffer(b);
                }
            }

            // Clean up registry entries created by this test.
            for b in [&wb, &xb, &yb, &wfb, &yfb] {
                forget_buffer(b);
            }
            let _ = registry_len();
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) use imp::*;

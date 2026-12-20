//! Zero-copy Metal 4 `matmul2d` bridge for `gpu_wgpu::qwen4` on Apple10 (M5), by `CMF_QWEN_M4=1` on Apple9.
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
pub(crate) fn m5() -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn moe_active(_c: &Ctx) -> bool {
    false
}

/// [`active`] on this process's card.
#[cfg(test)]
pub(crate) fn on() -> bool {
    super::ctx().is_some_and(active)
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
pub(crate) fn flush() {}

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

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4GnArgs {
        pub groups: u32,
        pub n: u32,
        pub eps: f32,
        pub xs: u32,
        pub os: u32,
        pub pad: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4PleGateArgs {
        pub hc: u32,
        pub hidden: u32,
        pub inv_sqrt: f32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4PleConvArgs {
        pub width: u32,
        pub kernel_sz: u32,
        pub dil: u32,
        pub cap: u32,
        pub head: u32,
        pub rows: u32,
        pub start: u32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4InjectArgs {
        pub hc: u32,
        pub hidden: u32,
        pub inv: f32,
        pub hs: u32,
        pub bs: u32,
        pub ws: u32,
        pub pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4HcFoldArgs {
        pub hc: u32,
        pub hidden: u32,
        pub nt: u32,
        pub inv: f32,
        pub ys: u32,
        pub ns: u32,
        pub os: u32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4GdnConvArgs {
        pub cdim: u32,
        pub kk: u32,
        pub kb: u32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4GdnScanArgs {
        pub nv: u32,
        pub dk: u32,
        pub dv: u32,
        pub kd: u32,
        pub rep: u32,
        pub cdim: u32,
        pub eps: f32,
        pub kb: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4GdnNormArgs {
        pub nv: u32,
        pub dv: u32,
        pub eps: f32,
        pub os: u32,
        pub zs: u32,
        pub pad: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4RouteArgs {
        pub n: u32,
        pub top_k: u32,
        pub flags: u32,
        pub scale: f32,
        pub ss: u32,
        pub fs: u32,
        pub is: u32,
        pub cs: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4SortArgs {
        pub n: u32,
        pub split: u32,
        pub pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4SumArgs {
        pub hidden: u32,
        pub slots: u32,
        pub nt: u32,
        pub ys: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaRopeArgs {
        pub nh: u32,
        pub nkv: u32,
        pub hd: u32,
        pub rd: u32,
        pub flags: u32,
        pub eps: f32,
        pub qs: u32,
        pub ks: u32,
        pub qos: u32,
        pub gos: u32,
        pub pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaKvArgs {
        pub nkv: u32,
        pub hd: u32,
        pub cap: u32,
        pub ks: u32,
        pub vs: u32,
        pub idim: u32,
        pub ioff: u32,
        pub iqks: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaBkeyArgs {
        pub cr: u32,
        pub idim: u32,
        pub block0: u32,
        pub rd: u32,
        pub eps: f32,
        pub nblocks: u32,
        pub pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaIxArgs {
        pub nh: u32,
        pub hd: u32,
        pub qs: u32,
        pub os: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaTopkArgs {
        pub ss: u32,
        pub ps: u32,
        pub cs: u32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct M4QsaFlashArgs {
        pub nt: u32,
        pub nh: u32,
        pub nkv: u32,
        pub hd: u32,
        pub groups: u32,
        pub cap: u32,
        pub cr: u32,
        pub max_complete: u32,
        pub all_kept: u32,
        pub scale: f32,
        pub qs: u32,
        pub ps: u32,
        pub gs: u32,
        pub os: u32,
        pub pad: [u32; 2],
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
        group_rmsnorm: ComputePipelineState,
        ple_gate: ComputePipelineState,
        ple_conv: ComputePipelineState,
        ple_hist_push: ComputePipelineState,
        inject: ComputePipelineState,
        hc_fold: ComputePipelineState,
        gdn_conv: ComputePipelineState,
        gdn_scan: ComputePipelineState,
        gdn_norm: ComputePipelineState,
        route3: ComputePipelineState,
        moe_sort: ComputePipelineState,
        moe_segs: ComputePipelineState,
        moe_sum: ComputePipelineState,
        qsa_rope: ComputePipelineState,
        qsa_kv_append: ComputePipelineState,
        qsa_rawk: ComputePipelineState,
        qsa_block_key: ComputePipelineState,
        qsa_ix_scores: ComputePipelineState,
        qsa_topk: ComputePipelineState,
        qsa_flash_attend: ComputePipelineState,
        mm_f16_small: ComputePipelineState,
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
        qsa_q16: Option<(usize, Buffer)>,
        qsa_kv16: Option<(usize, Buffer)>,
        qsa_p16: Option<(usize, Buffer)>,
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
                qsa_q16: None,
                qsa_kv16: None,
                qsa_p16: None,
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

    struct OpenM4 {
        wgpu_enc: Option<wgpu::CommandEncoder>,
        ce: Option<metal::ComputeCommandEncoder>,
    }

    impl Drop for OpenM4 {
        fn drop(&mut self) {
            if let Some(ce) = self.ce.take() {
                autoreleasepool(|| {
                    ce.end_encoding();
                    drop(ce);
                });
            }
        }
    }

    static BUFS: OnceLock<Mutex<HashMap<wgpu::Buffer, Buffer>>> = OnceLock::new();
    static PIPES: OnceLock<Option<Metal4Pipes>> = OnceLock::new();
    static SCRATCH: Mutex<M4Scratch> = Mutex::new(M4Scratch::new());
    static ENABLED: OnceLock<bool> = OnceLock::new();
    thread_local! {
        static DEFERRED: std::cell::RefCell<Vec<wgpu::CommandBuffer>> = const { std::cell::RefCell::new(Vec::new()) };
        static OPEN_M4: std::cell::RefCell<Option<OpenM4>> = const { std::cell::RefCell::new(None) };
    }

    /// End the currently open persistent Metal 4 compute encoder (if any) and
    /// push its command buffer onto `DEFERRED` before any wgpu pass encodes.
    pub(crate) fn flush() {
        let open = OPEN_M4.with(|o| o.borrow_mut().take());
        if let Some(mut open) = open {
            if let Some(ce) = open.ce.take() {
                autoreleasepool(|| {
                    ce.end_encoding();
                    drop(ce);
                });
            }
            if let Some(wgpu_enc) = open.wgpu_enc.take() {
                let cb = wgpu_enc.finish();
                DEFERRED.with(|d| d.borrow_mut().push(cb));
            }
        }
    }

    pub(crate) fn take_deferred() -> Vec<wgpu::CommandBuffer> {
        flush();
        DEFERRED.with(|d| std::mem::take(&mut *d.borrow_mut()))
    }

    pub(crate) fn clear_deferred() {
        let open = OPEN_M4.with(|o| o.borrow_mut().take());
        drop(open);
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
        let tile = parse_tile("CMF_QWEN_M4_TILE", [32, 32, 1]);
        let moe_tile = parse_tile("CMF_QWEN_M4_MOE_TILE", [16, 64, 2]);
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
            group_rmsnorm: pso("m4_group_rmsnorm")?,
            ple_gate: pso("m4_ple_gate")?,
            ple_conv: pso("m4_ple_conv")?,
            ple_hist_push: pso("m4_ple_hist_push")?,
            inject: pso("m4_inject")?,
            hc_fold: pso("m4_hc_fold")?,
            gdn_conv: pso("m4_gdn_conv")?,
            gdn_scan: pso("m4_gdn_scan")?,
            gdn_norm: pso("m4_gdn_norm")?,
            route3: pso("m4_route3")?,
            moe_sort: pso("m4_moe_sort")?,
            moe_segs: pso("m4_moe_segs")?,
            moe_sum: pso("m4_moe_sum")?,
            qsa_rope: pso("m4_qsa_rope")?,
            qsa_kv_append: pso("m4_qsa_kv_append")?,
            qsa_rawk: pso("m4_qsa_rawk")?,
            qsa_block_key: pso("m4_qsa_block_key")?,
            qsa_ix_scores: pso("m4_qsa_ix_scores")?,
            qsa_topk: pso("m4_qsa_topk")?,
            qsa_flash_attend: pso("m4_qsa_flash_attend")?,
            mm_f16_small: pso("m4_mm_f16_small")?,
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
                // Measured on an M5 only, and its operands are f16: an M3 or M4 keeps the f32 kernels unless asked.
                m4 && (env.as_deref() == Some("1") || supports(dev, APPLE10))
            })
            .unwrap_or(false)
        })
    }

    /// An M5 or later: the GPU cores have matrix units.
    pub(crate) fn m5() -> bool {
        crate::gpu_wgpu::ctx().and_then(|c| with_raw_device(c, |dev| supports(dev, APPLE10))).unwrap_or(false)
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

    /// Run native Metal 4 commands inside the thread-local persistent
    /// `MTLComputeCommandEncoder` (`OPEN_M4`). When none is open, finishes and
    /// defers the preceding wgpu `enc` and opens one raw Metal 4 command buffer;
    /// back-to-back calls across stages and layers keep encoding into that exact
    /// same command buffer until [`flush`] (called automatically by `begin_pass`
    /// and `take_deferred`).
    pub(crate) fn submit<R>(
        c: &Ctx,
        enc: &mut wgpu::CommandEncoder,
        f: impl FnOnce(&Metal4Pipes, &DeviceRef, &mut M4Scratch, &ComputeCommandEncoderRef) -> Option<R>,
    ) -> Option<R> {
        let p = pipes(c)?;
        let dev = unsafe { DeviceRef::from_ptr(p.dev_raw as *mut metal::MTLDevice) };
        let need_open = OPEN_M4.with(|o| o.borrow().is_none());
        if need_open {
            let mut m4_enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("qwen4-m4-raw"),
            });
            let ce = autoreleasepool(|| unsafe {
                m4_enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|h| {
                    let raw_cb = h?.raw_command_buffer()?;
                    let cb = metal::CommandBufferRef::from_ptr(raw_cb as *const _ as *mut metal::MTLCommandBuffer);
                    Some(cb.new_compute_command_encoder().to_owned())
                })
            })?;
            super::super::flush_pass(&*enc);
            let prev = std::mem::replace(
                enc,
                c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qwen4-m4-resume"),
                }),
            );
            let prev_cb = prev.finish();
            DEFERRED.with(|d| d.borrow_mut().push(prev_cb));
            OPEN_M4.with(|o| {
                *o.borrow_mut() = Some(OpenM4 {
                    wgpu_enc: Some(m4_enc),
                    ce: Some(ce),
                });
            });
        }
        let out = OPEN_M4.with(|o| {
            let borrow = o.borrow();
            let open = borrow.as_ref()?;
            let ce = open.ce.as_ref()?;
            autoreleasepool(|| {
                let mut sc = SCRATCH.lock().unwrap();
                f(p, dev, &mut sc, ce)
            })
        });
        if out.is_none() {
            flush();
        }
        out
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
        let small_on = std::env::var("CMF_QWEN_M4_F16_SMALL").as_deref() != Ok("0");
        let mut x16_valid = false;
        for j in jobs {
            if j.nb == 0 || j.rows == 0 || j.cols == 0 || j.cols % 32 != 0 {
                return None;
            }
            let wb = map.get(j.w)?;
            let xb = map.get(j.x)?;
            let yb = map.get(j.y)?;
            if small_on && matches!(j.codec, DenseCodec::F16) && j.rows <= 32 && j.cols % 4 == 0 {
                let a = M4Args {
                    nb: j.nb as u32,
                    rows: j.rows as u32,
                    cols: j.cols as u32,
                    ldx: j.ldx as u32,
                    ldy: j.ldy as u32,
                    y_off: j.y_off as u32,
                    flags: j.act,
                    inv_bits: j.inv.to_bits(),
                    rs_off: 0,
                    cf_off: 0,
                    pad: [0; 2],
                };
                ce.set_compute_pipeline_state(&p.mm_f16_small);
                ce.set_buffer(0, Some(xb), 0);
                ce.set_buffer(1, Some(wb), 0);
                ce.set_buffer(2, Some(yb), 0);
                ce.set_bytes(3, std::mem::size_of::<M4Args>() as u64, &a as *const M4Args as *const c_void);
                ce.dispatch_thread_groups(MTLSize::new(j.rows as u64, j.nb as u64, 1), MTLSize::new(32, 1, 1));
                x16_valid = false;
                continue;
            }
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
            if !(j.reuse_x && x16_valid) {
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
                x16_valid = matches!(j.codec, DenseCodec::F16 | DenseCodec::Q4tp);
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

    #[inline]
    fn set_bytes_val<T: Copy>(ce: &ComputeCommandEncoderRef, idx: u64, v: &T) {
        ce.set_bytes(idx, std::mem::size_of::<T>() as u64, v as *const T as *const c_void);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_group_rmsnorm(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        o: &wgpu::Buffer,
        xs: u32,
        os: u32,
        groups: usize,
        n: usize,
        eps: f32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (xb, wb, ob) = (map.get(x)?, map.get(w)?, map.get(o)?);
        let a = M4GnArgs { groups: groups as u32, n: n as u32, eps, xs, os, pad: [0; 3] };
        ce.set_compute_pipeline_state(&p.group_rmsnorm);
        ce.set_buffer(0, Some(xb), 0);
        ce.set_buffer(1, Some(wb), 0);
        ce.set_buffer(2, Some(ob), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(MTLSize::new(groups as u64, nt as u64, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_ple_gate(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        key: &wgpu::Buffer,
        q: &wgpu::Buffer,
        val: &wgpu::Buffer,
        out: &wgpu::Buffer,
        hc: usize,
        hidden: usize,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (kb, qb, vb, ob) = (map.get(key)?, map.get(q)?, map.get(val)?, map.get(out)?);
        let a = M4PleGateArgs { hc: hc as u32, hidden: hidden as u32, inv_sqrt: (hidden as f32).sqrt().recip(), pad: 0 };
        ce.set_compute_pipeline_state(&p.ple_gate);
        ce.set_buffer(0, Some(kb), 0);
        ce.set_buffer(1, Some(qb), 0);
        ce.set_buffer(2, Some(vb), 0);
        ce.set_buffer(3, Some(ob), 0);
        set_bytes_val(ce, 4, &a);
        ce.dispatch_thread_groups(MTLSize::new(hc as u64, nt as u64, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_ple_conv(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        pnorm: &wgpu::Buffer,
        hist: &wgpu::Buffer,
        taps: &wgpu::Buffer,
        gated: &wgpu::Buffer,
        h: &wgpu::Buffer,
        width: usize,
        kernel_sz: usize,
        dil: usize,
        cap: usize,
        head: usize,
        rows: usize,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (pnb, hb, tb, gb, outb) = (map.get(pnorm)?, map.get(hist)?, map.get(taps)?, map.get(gated)?, map.get(h)?);
        let a = M4PleConvArgs {
            width: width as u32,
            kernel_sz: kernel_sz as u32,
            dil: dil as u32,
            cap: cap as u32,
            head: head as u32,
            rows: rows as u32,
            start: 0,
            pad: 0,
        };
        ce.set_compute_pipeline_state(&p.ple_conv);
        ce.set_buffer(0, Some(pnb), 0);
        ce.set_buffer(1, Some(hb), 0);
        ce.set_buffer(2, Some(tb), 0);
        ce.set_buffer(3, Some(gb), 0);
        ce.set_buffer(4, Some(outb), 0);
        set_bytes_val(ce, 5, &a);
        ce.dispatch_thread_groups(MTLSize::new((width as u64).div_ceil(256), nt as u64, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_ple_hist_push(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        pnorm: &wgpu::Buffer,
        hist: &wgpu::Buffer,
        width: usize,
        cap: usize,
        head: usize,
        nt: usize,
    ) -> Option<()> {
        let start = nt.saturating_sub(cap);
        let count = nt - start;
        if count == 0 {
            return Some(());
        }
        let map = buf_map().lock().unwrap();
        let (pnb, hb) = (map.get(pnorm)?, map.get(hist)?);
        let a = M4PleConvArgs {
            width: width as u32,
            kernel_sz: 0,
            dil: 0,
            cap: cap as u32,
            head: head as u32,
            rows: 0,
            start: start as u32,
            pad: 0,
        };
        ce.set_compute_pipeline_state(&p.ple_hist_push);
        ce.set_buffer(0, Some(pnb), 0);
        ce.set_buffer(1, Some(hb), 0);
        set_bytes_val(ce, 2, &a);
        ce.dispatch_thread_groups(MTLSize::new((width as u64).div_ceil(256), count as u64, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_inject(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        h: &wgpu::Buffer,
        blk: &wgpu::Buffer,
        w: &wgpu::Buffer,
        hc: usize,
        hidden: usize,
        hs: u32,
        bs: u32,
        ws: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (hb, bb, wb) = (map.get(h)?, map.get(blk)?, map.get(w)?);
        let a = M4InjectArgs {
            hc: hc as u32,
            hidden: hidden as u32,
            inv: 1.0 / hc as f32,
            hs,
            bs,
            ws,
            pad: [0; 2],
        };
        ce.set_compute_pipeline_state(&p.inject);
        ce.set_buffer(0, Some(hb), 0);
        ce.set_buffer(1, Some(bb), 0);
        ce.set_buffer(2, Some(wb), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(
            MTLSize::new(((hc * hidden) as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_hc_fold(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        y: &wgpu::Buffer,
        normed: &wgpu::Buffer,
        out: &wgpu::Buffer,
        hc: usize,
        hidden: usize,
        ys: u32,
        ns: u32,
        os: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (yb, nb, ob) = (map.get(y)?, map.get(normed)?, map.get(out)?);
        let a = M4HcFoldArgs {
            hc: hc as u32,
            hidden: hidden as u32,
            nt: nt as u32,
            inv: 1.0 / hc as f32,
            ys,
            ns,
            os,
            pad: 0,
        };
        ce.set_compute_pipeline_state(&p.hc_fold);
        ce.set_buffer(0, Some(yb), 0);
        ce.set_buffer(1, Some(nb), 0);
        ce.set_buffer(2, Some(ob), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(
            MTLSize::new((hidden as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }


    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gdn_conv(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        qkv: &wgpu::Buffer,
        taps: &wgpu::Buffer,
        ring: &wgpu::Buffer,
        cq: &wgpu::Buffer,
        cdim: usize,
        kk: usize,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (qb, tb, rb, cb) = (map.get(qkv)?, map.get(taps)?, map.get(ring)?, map.get(cq)?);
        let a = M4GdnConvArgs { cdim: cdim as u32, kk: kk as u32, kb: nt as u32, pad: 0 };
        ce.set_compute_pipeline_state(&p.gdn_conv);
        ce.set_buffer(0, Some(qb), 0);
        ce.set_buffer(1, Some(tb), 0);
        ce.set_buffer(2, Some(rb), 0);
        ce.set_buffer(3, Some(cb), 0);
        set_bytes_val(ce, 4, &a);
        ce.dispatch_thread_groups(MTLSize::new((cdim as u64).div_ceil(256), 1, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gdn_scan(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        cq: &wgpu::Buffer,
        a_buf: &wgpu::Buffer,
        b_buf: &wgpu::Buffer,
        alog: &wgpu::Buffer,
        dtb: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        nk: usize,
        nv: usize,
        dk: usize,
        dv: usize,
        cdim: usize,
        eps: f32,
        nt: usize,
    ) -> Option<()> {
        if dk != 128 || nk == 0 || nv % nk != 0 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let (cqb, ab, bb, alb, dtbb, sb, ob) = (
            map.get(cq)?,
            map.get(a_buf)?,
            map.get(b_buf)?,
            map.get(alog)?,
            map.get(dtb)?,
            map.get(state)?,
            map.get(out)?,
        );
        let a = M4GdnScanArgs {
            nv: nv as u32,
            dk: dk as u32,
            dv: dv as u32,
            kd: (nk * dk) as u32,
            rep: (nv / nk) as u32,
            cdim: cdim as u32,
            eps,
            kb: nt as u32,
        };
        ce.set_compute_pipeline_state(&p.gdn_scan);
        ce.set_buffer(0, Some(cqb), 0);
        ce.set_buffer(1, Some(ab), 0);
        ce.set_buffer(2, Some(bb), 0);
        ce.set_buffer(3, Some(alb), 0);
        ce.set_buffer(4, Some(dtbb), 0);
        ce.set_buffer(5, Some(sb), 0);
        ce.set_buffer(6, Some(ob), 0);
        set_bytes_val(ce, 7, &a);
        ce.dispatch_thread_groups(MTLSize::new(nv as u64, (dv as u64).div_ceil(32), 1), MTLSize::new(128, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gdn_norm(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        o: &wgpu::Buffer,
        z: &wgpu::Buffer,
        norm: &wgpu::Buffer,
        nv: usize,
        dv: usize,
        eps: f32,
        os: u32,
        zs: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (ob, zb, nb) = (map.get(o)?, map.get(z)?, map.get(norm)?);
        let a = M4GdnNormArgs { nv: nv as u32, dv: dv as u32, eps, os, zs, pad: [0; 3] };
        ce.set_compute_pipeline_state(&p.gdn_norm);
        ce.set_buffer(0, Some(ob), 0);
        ce.set_buffer(1, Some(zb), 0);
        ce.set_buffer(2, Some(nb), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(MTLSize::new(nv as u64, nt as u64, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_route3(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        scores: &wgpu::Buffer,
        forced: &wgpu::Buffer,
        idx: &wgpu::Buffer,
        wt: &wgpu::Buffer,
        cnt: &wgpu::Buffer,
        rmap: &wgpu::Buffer,
        cold: &wgpu::Buffer,
        n: usize,
        top_k: usize,
        flags: u32,
        scale: f32,
        ss: u32,
        fs: u32,
        is: u32,
        cs: u32,
        nt: usize,
    ) -> Option<()> {
        if n > 1024 || top_k > 64 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let (sb, fb, ib, wb, cb, rb, clb) = (
            map.get(scores)?,
            map.get(forced)?,
            map.get(idx)?,
            map.get(wt)?,
            map.get(cnt)?,
            map.get(rmap)?,
            map.get(cold)?,
        );
        let a = M4RouteArgs { n: n as u32, top_k: top_k as u32, flags, scale, ss, fs, is, cs };
        ce.set_compute_pipeline_state(&p.route3);
        ce.set_buffer(0, Some(sb), 0);
        ce.set_buffer(1, Some(fb), 0);
        ce.set_buffer(2, Some(ib), 0);
        ce.set_buffer(3, Some(wb), 0);
        ce.set_buffer(4, Some(cb), 0);
        ce.set_buffer(5, Some(rb), 0);
        ce.set_buffer(6, Some(clb), 0);
        set_bytes_val(ce, 7, &a);
        ce.dispatch_thread_groups(MTLSize::new(nt as u64, 1, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    pub(crate) fn encode_moe_sort(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        sel: &wgpu::Buffer,
        ord: &wgpu::Buffer,
        nw: usize,
    ) -> Option<()> {
        if nw == 0 || nw > 4096 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let (sb, ob) = (map.get(sel)?, map.get(ord)?);
        let a = M4SortArgs { n: nw as u32, split: 0, pad: [0; 2] };
        ce.set_compute_pipeline_state(&p.moe_sort);
        ce.set_buffer(0, Some(sb), 0);
        ce.set_buffer(1, Some(ob), 0);
        set_bytes_val(ce, 2, &a);
        ce.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
        Some(())
    }

    pub(crate) fn encode_moe_segs(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        sel: &wgpu::Buffer,
        ord: &wgpu::Buffer,
        seg: &wgpu::Buffer,
        nw: usize,
        split: usize,
    ) -> Option<()> {
        if nw == 0 || nw > 4096 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let (sb, ob, sgb) = (map.get(sel)?, map.get(ord)?, map.get(seg)?);
        let a = M4SortArgs { n: nw as u32, split: split as u32, pad: [0; 2] };
        ce.set_compute_pipeline_state(&p.moe_segs);
        ce.set_buffer(0, Some(sb), 0);
        ce.set_buffer(1, Some(ob), 0);
        ce.set_buffer(2, Some(sgb), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_sum(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        part: &wgpu::Buffer,
        sel: &wgpu::Buffer,
        y: &wgpu::Buffer,
        hidden: usize,
        slots: usize,
        nt: usize,
        ys: u32,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let (pb, sb, yb) = (map.get(part)?, map.get(sel)?, map.get(y)?);
        let a = M4SumArgs { hidden: hidden as u32, slots: slots as u32, nt: nt as u32, ys };
        ce.set_compute_pipeline_state(&p.moe_sum);
        ce.set_buffer(0, Some(pb), 0);
        ce.set_buffer(1, Some(sb), 0);
        ce.set_buffer(2, Some(yb), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(
            MTLSize::new((hidden as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_rope(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        qraw: &wgpu::Buffer,
        kbuf: &wgpu::Buffer,
        qout: &wgpu::Buffer,
        gout: &wgpu::Buffer,
        qnw: &wgpu::Buffer,
        knw: &wgpu::Buffer,
        invf: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        mpos: &wgpu::Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        rd: usize,
        flags: u32,
        eps: f32,
        qs: u32,
        ks: u32,
        qos: u32,
        gos: u32,
        nt: usize,
    ) -> Option<()> {
        if hd > 256 || nh + nkv == 0 || nt == 0 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let a = M4QsaRopeArgs {
            nh: nh as u32,
            nkv: nkv as u32,
            hd: hd as u32,
            rd: rd as u32,
            flags,
            eps,
            qs,
            ks,
            qos,
            gos,
            pad: [0; 2],
        };
        ce.set_compute_pipeline_state(&p.qsa_rope);
        ce.set_buffer(0, Some(map.get(qraw)?), 0);
        ce.set_buffer(1, Some(map.get(kbuf)?), 0);
        ce.set_buffer(2, Some(map.get(qout)?), 0);
        ce.set_buffer(3, Some(map.get(gout)?), 0);
        ce.set_buffer(4, Some(map.get(qnw)?), 0);
        ce.set_buffer(5, Some(map.get(knw)?), 0);
        ce.set_buffer(6, Some(map.get(invf)?), 0);
        ce.set_buffer(7, Some(map.get(tab)?), 0);
        set_bytes_val(ce, 8, &a);
        ce.set_buffer(9, Some(map.get(mpos)?), 0);
        ce.dispatch_thread_groups(MTLSize::new((nh + nkv) as u64, nt as u64, 1), MTLSize::new(32, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_kv_append(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        kb: &wgpu::Buffer,
        vb: &wgpu::Buffer,
        kc: &wgpu::Buffer,
        vc: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        nkv: usize,
        hd: usize,
        cap: usize,
        ks: u32,
        vs: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let a = M4QsaKvArgs {
            nkv: nkv as u32,
            hd: hd as u32,
            cap: cap as u32,
            ks,
            vs,
            idim: 0,
            ioff: 0,
            iqks: 0,
        };
        ce.set_compute_pipeline_state(&p.qsa_kv_append);
        ce.set_buffer(0, Some(map.get(kb)?), 0);
        ce.set_buffer(1, Some(map.get(vb)?), 0);
        ce.set_buffer(2, Some(map.get(kc)?), 0);
        ce.set_buffer(3, Some(map.get(vc)?), 0);
        ce.set_buffer(4, Some(map.get(tab)?), 0);
        set_bytes_val(ce, 5, &a);
        ce.dispatch_thread_groups(
            MTLSize::new(((nkv * hd) as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_rawk(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        iqk: &wgpu::Buffer,
        rawk: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        idim: usize,
        ioff: usize,
        iqks: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let a = M4QsaKvArgs {
            nkv: 0,
            hd: 0,
            cap: 0,
            ks: 0,
            vs: 0,
            idim: idim as u32,
            ioff: ioff as u32,
            iqks,
        };
        ce.set_compute_pipeline_state(&p.qsa_rawk);
        ce.set_buffer(0, Some(map.get(iqk)?), 0);
        ce.set_buffer(1, Some(map.get(rawk)?), 0);
        ce.set_buffer(2, Some(map.get(tab)?), 0);
        set_bytes_val(ce, 3, &a);
        ce.dispatch_thread_groups(
            MTLSize::new((idim as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_block_key(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        rawk: &wgpu::Buffer,
        w: &wgpu::Buffer,
        invf: &wgpu::Buffer,
        ckeys: &wgpu::Buffer,
        mpos: &wgpu::Buffer,
        cr: usize,
        idim: usize,
        block0: usize,
        nblocks: usize,
        rd: usize,
        eps: f32,
    ) -> Option<()> {
        if nblocks == 0 || idim > 256 || cr == 0 {
            return Some(());
        }
        let map = buf_map().lock().unwrap();
        let a = M4QsaBkeyArgs {
            cr: cr as u32,
            idim: idim as u32,
            block0: block0 as u32,
            rd: rd as u32,
            eps,
            nblocks: nblocks as u32,
            pad: [0; 2],
        };
        ce.set_compute_pipeline_state(&p.qsa_block_key);
        ce.set_buffer(0, Some(map.get(rawk)?), 0);
        ce.set_buffer(1, Some(map.get(w)?), 0);
        ce.set_buffer(2, Some(map.get(invf)?), 0);
        ce.set_buffer(3, Some(map.get(ckeys)?), 0);
        set_bytes_val(ce, 4, &a);
        ce.set_buffer(5, Some(map.get(mpos)?), 0);
        ce.dispatch_thread_groups(MTLSize::new(nblocks as u64, 1, 1), MTLSize::new(256, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_ix_scores(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        iq: &wgpu::Buffer,
        ckeys: &wgpu::Buffer,
        ixw: &wgpu::Buffer,
        scores: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        ih: usize,
        idim: usize,
        qs: u32,
        os: u32,
        max_complete: usize,
        nt: usize,
    ) -> Option<()> {
        if max_complete == 0 || ih * idim > 1024 || idim % 4 != 0 {
            return None;
        }
        let map = buf_map().lock().unwrap();
        let a = M4QsaIxArgs { nh: ih as u32, hd: idim as u32, qs, os };
        ce.set_compute_pipeline_state(&p.qsa_ix_scores);
        ce.set_buffer(0, Some(map.get(iq)?), 0);
        ce.set_buffer(1, Some(map.get(ckeys)?), 0);
        ce.set_buffer(2, Some(map.get(ixw)?), 0);
        ce.set_buffer(3, Some(map.get(scores)?), 0);
        ce.set_buffer(4, Some(map.get(tab)?), 0);
        set_bytes_val(ce, 5, &a);
        ce.dispatch_thread_groups(
            MTLSize::new((max_complete as u64).div_ceil(256), nt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_topk(
        p: &Metal4Pipes,
        ce: &ComputeCommandEncoderRef,
        scores: &wgpu::Buffer,
        pick: &wgpu::Buffer,
        cnt: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        ss: u32,
        ps: u32,
        cs: u32,
        nt: usize,
    ) -> Option<()> {
        let map = buf_map().lock().unwrap();
        let a = M4QsaTopkArgs { ss, ps, cs, pad: 0 };
        ce.set_compute_pipeline_state(&p.qsa_topk);
        ce.set_buffer(0, Some(map.get(scores)?), 0);
        ce.set_buffer(1, Some(map.get(pick)?), 0);
        ce.set_buffer(2, Some(map.get(cnt)?), 0);
        ce.set_buffer(3, Some(map.get(tab)?), 0);
        set_bytes_val(ce, 4, &a);
        ce.dispatch_thread_groups(MTLSize::new(nt as u64, 1, 1), MTLSize::new(1024, 1, 1));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_qsa_flash_attend(
        p: &Metal4Pipes,
        dev: &DeviceRef,
        sc: &mut M4Scratch,
        ce: &ComputeCommandEncoderRef,
        qb: &wgpu::Buffer,
        kc: &wgpu::Buffer,
        vc: &wgpu::Buffer,
        pick: &wgpu::Buffer,
        gate: &wgpu::Buffer,
        att: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        nt: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        cap: usize,
        cr: usize,
        max_complete: usize,
        all_kept: bool,
        qs: u32,
        ps: u32,
        gs: u32,
        os: u32,
    ) -> Option<()> {
        let groups = nh / nkv.max(1);
        if hd != 256 || groups != 8 || nh != nkv * 8 || nt == 0 || nkv == 0 || cr == 0 {
            return None;
        }
        let n_tg = nkv * nt.div_ceil(8);
        let q16 = M4Scratch::ensure(&mut sc.qsa_q16, dev, n_tg * 64 * 256 * 2);
        let kv16 = M4Scratch::ensure(&mut sc.qsa_kv16, dev, n_tg * 32 * 256 * 2);
        let p16 = M4Scratch::ensure(&mut sc.qsa_p16, dev, n_tg * 64 * 32 * 2);
        let map = buf_map().lock().unwrap();
        let a = M4QsaFlashArgs {
            nt: nt as u32,
            nh: nh as u32,
            nkv: nkv as u32,
            hd: hd as u32,
            groups: groups as u32,
            cap: cap as u32,
            cr: cr as u32,
            max_complete: max_complete as u32,
            all_kept: u32::from(all_kept),
            scale: (hd as f32).sqrt().recip(),
            qs,
            ps,
            gs,
            os,
            pad: [0; 2],
        };
        ce.set_compute_pipeline_state(&p.qsa_flash_attend);
        ce.set_buffer(0, Some(map.get(qb)?), 0);
        ce.set_buffer(1, Some(map.get(kc)?), 0);
        ce.set_buffer(2, Some(map.get(vc)?), 0);
        ce.set_buffer(3, Some(map.get(pick)?), 0);
        ce.set_buffer(4, Some(map.get(gate)?), 0);
        ce.set_buffer(5, Some(map.get(att)?), 0);
        ce.set_buffer(6, Some(map.get(tab)?), 0);
        ce.set_buffer(7, Some(&q16), 0);
        ce.set_buffer(8, Some(&kv16), 0);
        ce.set_buffer(9, Some(&p16), 0);
        set_bytes_val(ce, 10, &a);
        ce.dispatch_thread_groups(
            MTLSize::new(nkv as u64, nt.div_ceil(8) as u64, 1),
            MTLSize::new(256, 1, 1),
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

        #[test]
        fn metal4_layer_glue_parity() {
            let Some(c) = crate::gpu_wgpu::ctx() else {
                eprintln!("skip: no wgpu context");
                return;
            };
            if !active(c) {
                eprintln!("skip: Metal 4 not active on {}", c.adapter_info.name);
                return;
            }
            let _ = pipes(c).expect("Metal 4 pipes");

            let make_buf = |bytes: &[u8]| {
                let b = create_buffer(
                    c,
                    &wgpu::BufferDescriptor {
                        label: Some("m4-glue-test"),
                        size: bytes.len().max(16) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    },
                );
                c.queue.write_buffer(&b, 0, bytes);
                b
            };
            let read_u32 = |b: &wgpu::Buffer, n: usize| -> Vec<u32> {
                let sz = (n * 4) as u64;
                let stg = c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("m4-glue-read"),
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
                let data = bytemuck::cast_slice::<u8, u32>(&sl.get_mapped_range().unwrap()).to_vec();
                stg.unmap();
                data
            };
            let read_f32 = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
                read_u32(b, n).into_iter().map(f32::from_bits).collect()
            };
            let mut seed = 0xfeed_face_cafe_beefu64;
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 33) as f32) / (u32::MAX as f32 / 2.0)) - 0.5
            };
            let eps = 1e-5f32;
            let nt = 12usize;
            let hc = 4usize;
            let hidden = 64usize;
            let hh = hc * hidden;
            let mut enc = c.device.create_command_encoder(&Default::default());
            let mut cleanup: Vec<wgpu::Buffer> = Vec::new();

            // 1. m4_group_rmsnorm
            let gn_x: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let gn_w: Vec<f32> = (0..hh).map(|_| next() * 0.2).collect();
            let b_gnx = make_buf(bytemuck::cast_slice(&gn_x));
            let b_gnw = make_buf(bytemuck::cast_slice(&gn_w));
            let b_gno = make_buf(&vec![0u8; nt * hh * 4]);
            submit(c, &mut enc, |p, _, _, ce| {
                encode_group_rmsnorm(p, ce, &b_gnx, &b_gnw, &b_gno, hh as u32, hh as u32, hc, hidden, eps, nt)
            }).expect("gn");

            // 2. m4_ple_gate
            let pg_k: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let pg_q: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let pg_v: Vec<f32> = (0..nt * hidden).map(|_| next()).collect();
            let b_pgk = make_buf(bytemuck::cast_slice(&pg_k));
            let b_pgq = make_buf(bytemuck::cast_slice(&pg_q));
            let b_pgv = make_buf(bytemuck::cast_slice(&pg_v));
            let b_pgo = make_buf(&vec![0u8; nt * hh * 4]);
            submit(c, &mut enc, |p, _, _, ce| {
                encode_ple_gate(p, ce, &b_pgk, &b_pgq, &b_pgv, &b_pgo, hc, hidden, nt)
            }).expect("ple_gate");

            // 3 & 4. m4_ple_conv + m4_ple_hist_push
            let (kk, dil, cap, head, rows) = (3usize, 2usize, 6usize, 2usize, 4usize);
            let pc_norm: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let pc_hist0: Vec<f32> = (0..cap * hh).map(|_| next()).collect();
            let pc_taps: Vec<f32> = (0..hh * kk).map(|_| next() * 0.3).collect();
            let pc_h0: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let b_pcn = make_buf(bytemuck::cast_slice(&pc_norm));
            let b_pch = make_buf(bytemuck::cast_slice(&pc_hist0));
            let b_pct = make_buf(bytemuck::cast_slice(&pc_taps));
            let b_pcout = make_buf(bytemuck::cast_slice(&pc_h0));
            submit(c, &mut enc, |p, _, _, ce| {
                encode_ple_conv(p, ce, &b_pcn, &b_pch, &b_pct, &b_pgo, &b_pcout, hh, kk, dil, cap, head, rows, nt)?;
                encode_ple_hist_push(p, ce, &b_pcn, &b_pch, hh, cap, head, nt)
            }).expect("ple_conv+push");

            // 5. m4_inject
            let inj_h0: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let inj_blk: Vec<f32> = (0..nt * hidden).map(|_| next()).collect();
            let inj_w: Vec<f32> = (0..nt * hc).map(|_| next()).collect();
            let b_ih = make_buf(bytemuck::cast_slice(&inj_h0));
            let b_ib = make_buf(bytemuck::cast_slice(&inj_blk));
            let b_iw = make_buf(bytemuck::cast_slice(&inj_w));
            submit(c, &mut enc, |p, _, _, ce| {
                encode_inject(p, ce, &b_ih, &b_ib, &b_iw, hc, hidden, hh as u32, hidden as u32, hc as u32, nt)
            }).expect("inject");

            // 6. m4_hc_fold
            let hf_y: Vec<f32> = (0..nt * hh).map(|_| next()).collect();
            let b_hfy = make_buf(bytemuck::cast_slice(&hf_y));
            let b_hfo = make_buf(&vec![0u8; nt * hidden * 4]);
            submit(c, &mut enc, |p, _, _, ce| {
                encode_hc_fold(p, ce, &b_hfy, &b_gno, &b_hfo, hc, hidden, hh as u32, hh as u32, hidden as u32, nt)
            }).expect("hc_fold");

            // 7, 8, 9. m4_gdn_conv -> m4_gdn_scan -> m4_gdn_norm (single open encoder!)
            let (nk, nv, dk, dv, gkk) = (1usize, 2usize, 128usize, 64usize, 4usize);
            let cdim = 2 * nk * dk + nv * dv;
            let g_qkv: Vec<f32> = (0..nt * cdim).map(|_| next() * 0.5).collect();
            let g_taps: Vec<f32> = (0..cdim * gkk).map(|_| next() * 0.25).collect();
            let g_ring0: Vec<f32> = (0..(gkk - 1) * cdim).map(|_| next() * 0.2).collect();
            let g_a: Vec<f32> = (0..nt * nv).map(|_| next() * 0.3).collect();
            let g_b: Vec<f32> = (0..nt * nv).map(|_| next() * 0.3).collect();
            let g_al: Vec<f32> = (0..nv).map(|_| -0.5 + next() * 0.2).collect();
            let g_dt: Vec<f32> = (0..nv).map(|_| next() * 0.1).collect();
            let g_s0: Vec<f32> = (0..nv * dk * dv).map(|_| next() * 0.1).collect();
            let g_z: Vec<f32> = (0..nt * nv * dv).map(|_| next()).collect();
            let g_nw: Vec<f32> = (0..dv).map(|_| 0.8 + next() * 0.3).collect();
            let b_gqkv = make_buf(bytemuck::cast_slice(&g_qkv));
            let b_gtaps = make_buf(bytemuck::cast_slice(&g_taps));
            let b_gring = make_buf(bytemuck::cast_slice(&g_ring0));
            let b_gcq = make_buf(&vec![0u8; nt * cdim * 4]);
            let b_ga = make_buf(bytemuck::cast_slice(&g_a));
            let b_gb = make_buf(bytemuck::cast_slice(&g_b));
            let b_gal = make_buf(bytemuck::cast_slice(&g_al));
            let b_gdt = make_buf(bytemuck::cast_slice(&g_dt));
            let b_gs = make_buf(bytemuck::cast_slice(&g_s0));
            let b_go = make_buf(&vec![0u8; nt * nv * dv * 4]);
            let b_gz = make_buf(bytemuck::cast_slice(&g_z));
            let b_gdnnw = make_buf(bytemuck::cast_slice(&g_nw));
            submit(c, &mut enc, |p, _, _, ce| {
                encode_gdn_conv(p, ce, &b_gqkv, &b_gtaps, &b_gring, &b_gcq, cdim, gkk, nt)?;
                encode_gdn_scan(p, ce, &b_gcq, &b_ga, &b_gb, &b_gal, &b_gdt, &b_gs, &b_go, nk, nv, dk, dv, cdim, eps, nt)?;
                encode_gdn_norm(p, ce, &b_go, &b_gz, &b_gdnnw, nv, dv, eps, (nv * dv) as u32, (nv * dv) as u32, nt)
            }).expect("gdn");

            // 10, 11, 12, 13. m4_route3 -> m4_moe_sort -> m4_moe_segs -> m4_moe_sum
            let (ne, top_k) = (32usize, 4usize);
            let slots = top_k + 1;
            let nw = nt * slots;
            let r_sc: Vec<f32> = (0..nt * ne).map(|_| next() * 3.0).collect();
            let mut r_fc = vec![0u32; nt * slots];
            for t in 0..nt { r_fc[t * slots + top_k] = 0.7f32.to_bits(); }
            let r_map: Vec<u32> = (0..ne).map(|i| if i % 7 == 0 { u32::MAX } else { (i + 1) as u32 }).collect();
            let b_rsc = make_buf(bytemuck::cast_slice(&r_sc));
            let b_rfc = make_buf(bytemuck::cast_slice(&r_fc));
            let b_ridx = make_buf(&vec![0u8; nw * 4]);
            let b_rwt = make_buf(&vec![0u8; nw * 4]);
            let b_rcnt = make_buf(&vec![0u8; nt * 16]);
            let b_rmap = make_buf(bytemuck::cast_slice(&r_map));
            let b_rcold = make_buf(&vec![0u8; nt * 4 * top_k * 4]);
            let b_ord = make_buf(&vec![0u8; nw * 4]);
            let b_seg = make_buf(&vec![0u8; 4097 * 16]);
            let m_part: Vec<f32> = (0..nw * hidden).map(|_| next()).collect();
            let b_mpart = make_buf(bytemuck::cast_slice(&m_part));
            let b_my = make_buf(&vec![0u8; nt * hidden * 4]);
            let shared_slot = 0u32;
            let rflags = 8 | 16 | 32 | 64 | (shared_slot << 8);
            submit(c, &mut enc, |p, _, _, ce| {
                encode_route3(
                    p, ce, &b_rsc, &b_rfc, &b_ridx, &b_rwt, &b_rcnt, &b_rmap, &b_rcold,
                    ne, top_k, rflags, 1.0, ne as u32, slots as u32, slots as u32, (4 * top_k) as u32, nt,
                )?;
                encode_moe_sort(p, ce, &b_ridx, &b_ord, nw)?;
                encode_moe_segs(p, ce, &b_ridx, &b_ord, &b_seg, nw, 16)?;
                encode_moe_sum(p, ce, &b_mpart, &b_ridx, &b_my, hidden, slots, nt, hidden as u32)
            }).expect("route+sort+segs+sum");

            // All 13 kernels above encoded into ONE single Metal 4 command buffer!
            let mut batch = take_deferred();
            assert_eq!(batch.len(), 2, "expected 1 empty prev CB + 1 single fused M4 CB, got {}", batch.len());
            batch.push(enc.finish());
            c.queue.submit(batch);

            // Verify 1: group_rmsnorm
            let got_gn = read_f32(&b_gno, nt * hh);
            let mut exp_gn = vec![0f32; nt * hh];
            for t in 0..nt {
                for g in 0..hc {
                    let b = t * hh + g * hidden;
                    let ss: f32 = gn_x[b..b + hidden].iter().map(|v| v * v).sum();
                    let inv = (ss / hidden as f32 + eps).sqrt().recip();
                    for i in 0..hidden {
                        exp_gn[b + i] = gn_x[b + i] * inv * (1.0 + gn_w[g * hidden + i]);
                    }
                }
            }
            let e = got_gn.iter().zip(&exp_gn).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-5, "m4_group_rmsnorm err={e}");

            // Verify 2: ple_gate
            let got_pg = read_f32(&b_pgo, nt * hh);
            let mut exp_pg = vec![0f32; nt * hh];
            for t in 0..nt {
                for s in 0..hc {
                    let o = (t * hc + s) * hidden;
                    let d: f32 = (0..hidden).map(|i| pg_k[o + i] * pg_q[o + i]).sum();
                    let dv = d * (hidden as f32).sqrt().recip();
                    let root = dv.signum() * dv.abs().max(1e-6).sqrt();
                    let g = 1.0 / (1.0 + (-root).exp());
                    for i in 0..hidden { exp_pg[o + i] = g * pg_v[t * hidden + i]; }
                }
            }
            let e = got_pg.iter().zip(&exp_pg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-5, "m4_ple_gate err={e}");

            // Verify 3 & 4: ple_conv + ple_hist_push
            let got_pc = read_f32(&b_pcout, nt * hh);
            let got_hist = read_f32(&b_pch, cap * hh);
            let mut exp_pc = pc_h0.clone();
            for t in 0..nt {
                let rcap = (rows + t).min(cap);
                for ch in 0..hh {
                    let mut sum = pc_taps[ch * kk + kk - 1] * pc_norm[t * hh + ch];
                    for tap in 0..kk - 1 {
                        let lag = (kk - 1 - tap) * dil;
                        if lag <= rcap {
                            let hv = if lag <= t {
                                pc_norm[(t - lag) * hh + ch]
                            } else {
                                let sl = (head + t + cap - lag) % cap;
                                pc_hist0[sl * hh + ch]
                            };
                            sum += pc_taps[ch * kk + tap] * hv;
                        }
                    }
                    exp_pc[t * hh + ch] += sum / (1.0 + (-sum).exp()) + exp_pg[t * hh + ch];
                }
            }
            let e = got_pc.iter().zip(&exp_pc).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-5, "m4_ple_conv err={e}");
            let mut exp_hist = pc_hist0.clone();
            for t in nt.saturating_sub(cap)..nt {
                let dst = (head + t) % cap;
                exp_hist[dst * hh..(dst + 1) * hh].copy_from_slice(&pc_norm[t * hh..(t + 1) * hh]);
            }
            let e = got_hist.iter().zip(&exp_hist).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-6, "m4_ple_hist_push err={e}");

            // Verify 5: inject
            let got_inj = read_f32(&b_ih, nt * hh);
            let mut e = 0f32;
            for t in 0..nt {
                for s in 0..hc {
                    let gate = 2.0 / (1.0 + (-inj_w[t * hc + s] / hc as f32).exp());
                    for d in 0..hidden {
                        let idx = t * hh + s * hidden + d;
                        e = e.max((got_inj[idx] - (inj_h0[idx] + gate * inj_blk[t * hidden + d])).abs());
                    }
                }
            }
            assert!(e < 1e-5, "m4_inject err={e}");

            // Verify 6: hc_fold
            let got_hf = read_f32(&b_hfo, nt * hidden);
            let mut e = 0f32;
            for t in 0..nt {
                for d in 0..hidden {
                    let mut a = 0f32;
                    for s in 0..hc {
                        let o = t * hh + s * hidden + d;
                        a += (1.0 / (1.0 + (-hf_y[o]).exp())) * exp_gn[o] / hc as f32;
                    }
                    e = e.max((got_hf[t * hidden + d] - a).abs());
                }
            }
            assert!(e < 1e-5, "m4_hc_fold err={e}");

            // Verify 7, 8, 9: gdn_conv -> gdn_scan -> gdn_norm
            let mut ring = g_ring0.clone();
            let mut exp_cq = vec![0f32; nt * cdim];
            for i in 0..nt {
                for ch in 0..cdim {
                    let x = g_qkv[i * cdim + ch];
                    let mut acc = x * g_taps[ch * gkk + gkk - 1];
                    for j in 0..gkk - 1 { acc += ring[j * cdim + ch] * g_taps[ch * gkk + j]; }
                    exp_cq[i * cdim + ch] = acc / (1.0 + (-acc).exp());
                    for j in 0..gkk - 2 { ring[j * cdim + ch] = ring[(j + 1) * cdim + ch]; }
                    ring[(gkk - 2) * cdim + ch] = x;
                }
            }
            let got_ring = read_f32(&b_gring, ring.len());
            let e = got_ring.iter().zip(&ring).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-5, "m4_gdn_conv ring err={e}");
            let mut st = g_s0.clone();
            let mut exp_go = vec![0f32; nt * nv * dv];
            let rep = nv / nk;
            for i in 0..nt {
                for h in 0..nv {
                    let ko = h / rep;
                    let qoff = i * cdim + ko * dk;
                    let koff = qoff + nk * dk;
                    let voff = i * cdim + 2 * nk * dk + h * dv;
                    let qq: f32 = (0..dk).map(|r| exp_cq[qoff + r].powi(2)).sum();
                    let kk: f32 = (0..dk).map(|r| exp_cq[koff + r].powi(2)).sum();
                    let invq = (qq + 1e-6).sqrt().recip() * (dk as f32).sqrt().recip();
                    let invk = (kk + 1e-6).sqrt().recip();
                    let sp = { let x = g_a[i * nv + h] + g_dt[h]; if x > 20.0 { x } else { (1.0 + x.exp()).ln() } };
                    let g = (-g_al[h].exp() * sp).exp();
                    let beta = 1.0 / (1.0 + (-g_b[i * nv + h]).exp());
                    for j in 0..dv {
                        let kv: f32 = (0..dk).map(|r| st[(h * dk + r) * dv + j] * exp_cq[koff + r]).sum();
                        let dlt = (exp_cq[voff + j] - g * (kv * invk)) * beta * invk;
                        for r in 0..dk {
                            st[(h * dk + r) * dv + j] = g * st[(h * dk + r) * dv + j] + exp_cq[koff + r] * dlt;
                        }
                        let o: f32 = (0..dk).map(|r| exp_cq[qoff + r] * st[(h * dk + r) * dv + j]).sum();
                        exp_go[(i * nv + h) * dv + j] = o * invq;
                    }
                    let bo = (i * nv + h) * dv;
                    let ss: f32 = exp_go[bo..bo + dv].iter().map(|v| v * v).sum();
                    let inv = (ss / dv as f32 + eps).sqrt().recip();
                    for j in 0..dv {
                        let zz = g_z[bo + j];
                        exp_go[bo + j] = exp_go[bo + j] * inv * g_nw[j] * (1.0 / (1.0 + (-zz).exp()));
                    }
                }
            }
            let got_go = read_f32(&b_go, exp_go.len());
            let got_gs = read_f32(&b_gs, st.len());
            let eg = got_go.iter().zip(&exp_go).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let es = got_gs.iter().zip(&st).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(eg < 1e-4 && es < 1e-4, "m4_gdn_scan/norm err_o={eg} err_s={es}");

            // Verify 10, 11, 12, 13: route3, moe_sort, moe_segs, moe_sum
            let got_ridx = read_u32(&b_ridx, nw);
            let got_ord = read_u32(&b_ord, nw);
            let got_seg = read_u32(&b_seg, 4097 * 4);
            let got_my = read_f32(&b_my, nt * hidden);
            // Check sort order is non-decreasing in sel[ord[i]]
            for w in 1..nw {
                let a = got_ridx[got_ord[w - 1] as usize];
                let b = got_ridx[got_ord[w] as usize];
                assert!(a <= b, "m4_moe_sort out of order at {w}: {a} > {b}");
            }
            // Check segment table covers all nw entries with segment count <= 16
            let nseg = got_seg[4096 * 4] as usize;
            let mut covered = 0usize;
            for s in 0..nseg {
                let cnt = got_seg[s * 4 + 2] as usize;
                assert!(cnt > 0 && cnt <= 16, "m4_moe_segs bad cnt={cnt}");
                covered += cnt;
            }
            assert_eq!(covered, nw, "m4_moe_segs covered {covered} != {nw}");
            // Check moe_sum exact
            let mut e = 0f32;
            for t in 0..nt {
                for d in 0..hidden {
                    let mut sum = 0f32;
                    for k in 0..slots {
                        let b = t * slots + k;
                        if got_ridx[b] != u32::MAX { sum += m_part[b * hidden + d]; }
                    }
                    e = e.max((got_my[t * hidden + d] - sum).abs());
                }
            }
            assert!(e < 1e-5, "m4_moe_sum err={e}");

            cleanup.extend([
                b_gnx, b_gnw, b_gno, b_pgk, b_pgq, b_pgv, b_pgo, b_pcn, b_pch, b_pct, b_pcout,
                b_ih, b_ib, b_iw, b_hfy, b_hfo, b_gqkv, b_gtaps, b_gring, b_gcq, b_ga, b_gb, b_gal,
                b_gdt, b_gs, b_go, b_gz, b_gdnnw, b_rsc, b_rfc, b_ridx, b_rwt, b_rcnt, b_rmap, b_rcold,
                b_ord, b_seg, b_mpart, b_my,
            ]);
            for b in &cleanup {
                forget_buffer(b);
            }
        }

        #[test]
        fn metal4_qsa_parity() {
            let Some(c) = crate::gpu_wgpu::ctx() else { return };
            if !active(c) { return }
            let mut seed = 0x51A0_2026_1220u64;
            let mut rnd = |scale: f32| -> f32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            };
            let mk_f32 = |data: &[f32]| -> wgpu::Buffer {
                let b = create_buffer(c, &wgpu::BufferDescriptor {
                    label: Some("m4-qsa-test"),
                    size: (data.len() * 4).max(16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                c.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
                b
            };
            let mk_u32 = |data: &[u32]| -> wgpu::Buffer {
                let b = create_buffer(c, &wgpu::BufferDescriptor {
                    label: Some("m4-qsa-test-u32"),
                    size: (data.len() * 4).max(16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                c.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
                b
            };
            let read_bytes = |b: &wgpu::Buffer, nbytes: usize| -> Vec<u8> {
                let sz = nbytes as u64;
                let stg = c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("m4-qsa-read"),
                    size: sz,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut e = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                e.copy_buffer_to_buffer(b, 0, &stg, 0, sz);
                c.queue.submit([e.finish()]);
                let sl = stg.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                sl.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
                c.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let data = sl.get_mapped_range().unwrap().to_vec();
                stg.unmap();
                data
            };
            let read_f32 = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
                bytemuck::cast_slice::<u8, f32>(&read_bytes(b, n * 4)).to_vec()
            };
            let read_u32 = |b: &wgpu::Buffer, n: usize| -> Vec<u32> {
                bytemuck::cast_slice::<u8, u32>(&read_bytes(b, n * 4)).to_vec()
            };

            let (nh, nkv, hd, rd, ih, idim, cr, eps) = (16usize, 2usize, 256usize, 64usize, 4usize, 128usize, 4usize, 1e-6f32);
            let nt = 19usize; // crosses BQ=8 and cr=4 boundaries
            let cap = 64usize;
            let ird = rd.min(idim);
            let inv_freq: Vec<f32> = (0..rd / 2).map(|i| 10000f32.powf(-(i as f32 * 2.0) / rd as f32)).collect();
            let qnw: Vec<f32> = (0..hd).map(|_| rnd(0.2)).collect();
            let knw: Vec<f32> = (0..hd).map(|_| rnd(0.2)).collect();
            let iqnw: Vec<f32> = (0..idim).map(|_| rnd(0.2)).collect();
            let iknw: Vec<f32> = (0..idim).map(|_| rnd(0.2)).collect();
            let ixw: Vec<f32> = (0..ih).map(|_| 0.25 + rnd(0.2)).collect();
            let qg: Vec<f32> = (0..nt * nh * hd * 2).map(|_| rnd(0.8)).collect();
            let kb: Vec<f32> = (0..nt * nkv * hd).map(|_| rnd(0.8)).collect();
            let vb: Vec<f32> = (0..nt * nkv * hd).map(|_| rnd(0.8)).collect();
            let iqk: Vec<f32> = (0..nt * (ih + 1) * idim).map(|_| rnd(0.8)).collect();
            let kc0: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd(0.8)).collect();
            let vc0: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd(0.8)).collect();
            let rawk0: Vec<f32> = (0..cap * idim).map(|_| rnd(0.8)).collect();
            let ckeys0: Vec<f32> = (0..(cap / cr) * idim).map(|_| rnd(0.8)).collect();

            // Case 1: dense causal (`pos0 = 0`, `all_kept = true`)
            let mut tab_d = vec![0u32; nt * 4];
            for t in 0..nt {
                let pos = t;
                let comp = (pos + 1) / cr;
                tab_d[t * 4..t * 4 + 4].copy_from_slice(&[pos as u32, comp as u32, comp as u32, (pos + 1) as u32]);
            }
            let b_qg = mk_f32(&qg);
            let b_kb = mk_f32(&kb);
            let b_vb = mk_f32(&vb);
            let b_iqk = mk_f32(&iqk);
            let b_iq = mk_f32(&vec![0f32; nt * ih * idim]);
            let b_qb = mk_f32(&vec![0f32; nt * nh * hd]);
            let b_gate = mk_f32(&vec![0f32; nt * nh * hd]);
            let b_att_d = mk_f32(&vec![0f32; nt * nh * hd]);
            let b_att_s = mk_f32(&vec![0f32; nt * nh * hd]);
            let b_kc = mk_f32(&kc0);
            let b_vc = mk_f32(&vc0);
            let b_rawk = mk_f32(&rawk0);
            let b_ckeys = mk_f32(&ckeys0);
            let b_sc = mk_f32(&vec![0f32; nt * 32]);
            let b_pick = mk_u32(&vec![0u32; nt * 16]);
            let b_cnt = mk_u32(&vec![0u32; nt * 4]);
            let b_zero = mk_f32(&[0f32; 4]);
            let b_freq = mk_f32(&inv_freq);
            let b_qnw = mk_f32(&qnw);
            let b_knw = mk_f32(&knw);
            let b_iqnw = mk_f32(&iqnw);
            let b_iknw = mk_f32(&iknw);
            let b_ixw = mk_f32(&ixw);
            let b_tab_d = mk_u32(&tab_d);
            let b_mpos_zero = mk_u32(&[0u32; 8]);

            // Case 2: sparse (`pos0 = 23`, `keep = 4` non-contiguous blocks out of `>= 6`)
            let pos0_s = 23usize;
            let keep_s = 4usize;
            let mut tab_s = vec![0u32; nt * 4];
            let mut max_comp_s = 0usize;
            for t in 0..nt {
                let pos = pos0_s + t;
                let comp = (pos + 1) / cr;
                max_comp_s = max_comp_s.max(comp);
                let m = keep_s * cr + (pos + 1 - comp * cr);
                tab_s[t * 4..t * 4 + 4].copy_from_slice(&[pos as u32, comp as u32, keep_s as u32, m as u32]);
            }
            let b_tab_s = mk_u32(&tab_s);
            let b_kc_s = mk_f32(&kc0);
            let b_vc_s = mk_f32(&vc0);

            // Manual sparse pick (ascending blocks, skipping block 1 & 2)
            let mut pick_s = vec![0u32; nt * 16];
            for t in 0..nt {
                let comp = tab_s[t * 4 + 1] as usize;
                let chosen = [0usize, (comp / 2).max(1), comp.saturating_sub(2).max(2), comp.saturating_sub(1).max(3)];
                let mut uniq = chosen.to_vec();
                uniq.sort_unstable();
                uniq.dedup();
                let mut next = 0usize;
                while uniq.len() < keep_s {
                    if !uniq.contains(&next) { uniq.push(next); }
                    next += 1;
                }
                uniq.sort_unstable();
                for (j, &b) in uniq.iter().enumerate() { pick_s[t * 16 + j] = b as u32; }
            }
            let b_pick_s = mk_u32(&pick_s);

            let (qgs, kvs, iqs, qbs, gts, iqks, ats) = (
                (nh * hd * 2) as u32, (nkv * hd) as u32, (ih * idim) as u32,
                (nh * hd) as u32, (nh * hd) as u32, ((ih + 1) * idim) as u32, (nh * hd) as u32,
            );
            let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m4-qsa-test") });
            let ok = submit(c, &mut enc, |mp, dev, sc, ce| {
                encode_qsa_rope(mp, ce, &b_iqk, &b_zero, &b_iq, &b_zero, &b_iqnw, &b_iknw, &b_freq, &b_tab_d, &b_mpos_zero, ih, 0, idim, ird, 2 | 8, eps, iqks, 0, iqs, 0, nt)?;
                encode_qsa_rope(mp, ce, &b_qg, &b_kb, &b_qb, &b_gate, &b_qnw, &b_knw, &b_freq, &b_tab_d, &b_mpos_zero, nh, nkv, hd, rd, 1 | 2 | 4 | 8, eps, qgs, kvs, qbs, gts, nt)?;
                encode_qsa_kv_append(mp, ce, &b_kb, &b_vb, &b_kc, &b_vc, &b_tab_d, nkv, hd, cap, kvs, kvs, nt)?;
                encode_qsa_rawk(mp, ce, &b_iqk, &b_rawk, &b_tab_d, idim, ih * idim, iqks, nt)?;
                encode_qsa_block_key(mp, ce, &b_rawk, &b_iknw, &b_freq, &b_ckeys, &b_mpos_zero, cr, idim, 0, nt / cr, ird, eps)?;
                encode_qsa_ix_scores(mp, ce, &b_iq, &b_ckeys, &b_ixw, &b_sc, &b_tab_d, ih, idim, iqs, 32, nt / cr, nt)?;
                encode_qsa_topk(mp, ce, &b_sc, &b_pick, &b_cnt, &b_tab_d, 32, 16, 4, nt)?;
                encode_qsa_flash_attend(mp, dev, sc, ce, &b_qb, &b_kc, &b_vc, &b_pick, &b_gate, &b_att_d, &b_tab_d, nt, nh, nkv, hd, cap, cr, nt / cr, true, qbs, 16, gts, ats)?;
                encode_qsa_flash_attend(mp, dev, sc, ce, &b_qb, &b_kc_s, &b_vc_s, &b_pick_s, &b_gate, &b_att_s, &b_tab_s, nt, nh, nkv, hd, cap, cr, max_comp_s, false, qbs, 16, gts, ats)
            });
            assert!(ok.is_some(), "m4_qsa encode failed");
            let mut batch = take_deferred();
            batch.push(enc.finish());
            c.queue.submit(batch);

            // Verify dense & sparse flash attention against CPU reference (using GPU-produced qb/kc/vc/gate)
            let qb_g = read_f32(&b_qb, nt * nh * hd);
            let gate_g = read_f32(&b_gate, nt * nh * hd);
            let kc_g = read_f32(&b_kc, nkv * cap * hd);
            let vc_g = read_f32(&b_vc, nkv * cap * hd);
            let att_d_g = read_f32(&b_att_d, nt * nh * hd);
            let att_s_g = read_f32(&b_att_s, nt * nh * hd);
            let scale = (hd as f32).sqrt().recip();

            // Verify dense causal
            let mut max_ed = 0f32;
            for t in 0..nt {
                for h in 0..nh {
                    let kvh = h / 8;
                    let mut scs = vec![0f32; t + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for kp in 0..=t {
                        let mut dot = 0f32;
                        for d in 0..hd { dot += qb_g[(t * nh + h) * hd + d] * kc_g[(kvh * cap + kp) * hd + d]; }
                        scs[kp] = dot * scale;
                        mx = mx.max(scs[kp]);
                    }
                    let mut den = 0f32;
                    for v in &mut scs { *v = (*v - mx).exp(); den += *v; }
                    for d in 0..hd {
                        let mut o = 0f32;
                        for kp in 0..=t { o += scs[kp] * vc_g[(kvh * cap + kp) * hd + d]; }
                        let sig = 1.0 / (1.0 + (-gate_g[(t * nh + h) * hd + d]).exp());
                        let exp_v = (o / den) * sig;
                        max_ed = max_ed.max((att_d_g[(t * nh + h) * hd + d] - exp_v).abs());
                    }
                }
            }
            assert!(max_ed < 3e-3, "m4_qsa_flash_attend dense err={max_ed}");

            // Verify sparse
            let mut max_es = 0f32;
            for t in 0..nt {
                let pos = tab_s[t * 4] as usize;
                let comp = tab_s[t * 4 + 1] as usize;
                let mut pos_list = Vec::new();
                for j in 0..keep_s {
                    let b = pick_s[t * 16 + j] as usize;
                    for cc in 0..cr { pos_list.push(b * cr + cc); }
                }
                for kp in comp * cr..=pos { pos_list.push(kp); }
                for h in 0..nh {
                    let kvh = h / 8;
                    let mut scs = vec![0f32; pos_list.len()];
                    let mut mx = f32::NEG_INFINITY;
                    for (idx, &kp) in pos_list.iter().enumerate() {
                        let mut dot = 0f32;
                        for d in 0..hd { dot += qb_g[(t * nh + h) * hd + d] * kc0[(kvh * cap + kp) * hd + d]; }
                        scs[idx] = dot * scale;
                        mx = mx.max(scs[idx]);
                    }
                    let mut den = 0f32;
                    for v in &mut scs { *v = (*v - mx).exp(); den += *v; }
                    for d in 0..hd {
                        let mut o = 0f32;
                        for (idx, &kp) in pos_list.iter().enumerate() { o += scs[idx] * vc0[(kvh * cap + kp) * hd + d]; }
                        let sig = 1.0 / (1.0 + (-gate_g[(t * nh + h) * hd + d]).exp());
                        let exp_v = (o / den) * sig;
                        max_es = max_es.max((att_s_g[(t * nh + h) * hd + d] - exp_v).abs());
                    }
                }
            }
            assert!(max_es < 3e-3, "m4_qsa_flash_attend sparse err={max_es}");

            // Verify topk wrote valid counts and sorted indices for every token
            let got_cnt = read_u32(&b_cnt, nt * 4);
            let got_pick = read_u32(&b_pick, nt * 16);
            for t in 0..nt {
                let comp = tab_d[t * 4 + 1];
                assert_eq!(got_cnt[t * 4], comp, "m4_qsa_topk cnt mismatch at t={t}");
                for j in 0..comp as usize {
                    assert_eq!(got_pick[t * 16 + j], j as u32, "m4_qsa_topk pick mismatch at t={t} j={j}");
                }
            }

            // Verify MRoPE parity for both m4_qsa_rope and m4_qsa_block_key
            let m_nt = 16usize;
            let m_sec = [11usize, 11, 10];
            let m_pos = crate::sensenova::mrope_positions(m_nt, &[(2, 1, 2, 3)]);
            let mut m_flat: Vec<i32> = Vec::with_capacity(2 + 3 * m_nt);
            m_flat.push(m_nt as i32);
            m_flat.push(((m_sec[1] & 0xff) | ((m_sec[2] & 0xff) << 8)) as i32);
            for p in &m_pos {
                for &v in p { m_flat.push(v as i32); }
            }
            let b_mpos = mk_u32(bytemuck::cast_slice(&m_flat));
            let b_m_qb = mk_f32(&vec![0f32; m_nt * nh * hd]);
            let b_m_kb = mk_f32(&kb[..m_nt * nkv * hd]);
            let b_m_gt = mk_f32(&vec![0f32; m_nt * nh * hd]);
            let b_m_ck = mk_f32(&vec![0f32; (m_nt / cr) * idim]);
            let b_m_rawk = mk_f32(&rawk0);
            let mut enc_m = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m4-mrope-test") });
            let ok_m = submit(c, &mut enc_m, |mp, _dev, _sc, ce| {
                encode_qsa_rope(mp, ce, &b_qg, &b_m_kb, &b_m_qb, &b_m_gt, &b_qnw, &b_knw, &b_freq, &b_tab_d, &b_mpos, nh, nkv, hd, rd, 1 | 2 | 4 | 8, eps, qgs, kvs, qbs, gts, m_nt)?;
                encode_qsa_block_key(mp, ce, &b_m_rawk, &b_iknw, &b_freq, &b_m_ck, &b_mpos, cr, idim, 0, m_nt / cr, ird, eps)
            });
            assert!(ok_m.is_some(), "m4_mrope encode failed");
            let mut batch_m = take_deferred();
            batch_m.push(enc_m.finish());
            c.queue.submit(batch_m);
            let m_qb_g = read_f32(&b_m_qb, m_nt * nh * hd);
            let m_ck_g = read_f32(&b_m_ck, (m_nt / cr) * idim);
            let mut max_mr = 0f32;
            for t in 0..m_nt {
                for h in 0..nh {
                    let src = &qg[t * qgs as usize + h * 2 * hd..t * qgs as usize + h * 2 * hd + hd];
                    let ss: f32 = src.iter().map(|x| x * x).sum();
                    let inv = (ss / hd as f32 + eps).sqrt().recip();
                    let mut v: Vec<f32> = src.iter().zip(&qnw).map(|(x, w)| x * inv * (1.0 + w)).collect();
                    let half = rd / 2;
                    for ri in 0..half {
                        let ax = crate::sensenova::mrope_axis(ri, m_sec);
                        let ang = m_pos[t][ax] as f32 * inv_freq[ri];
                        let (s, cs) = ang.sin_cos();
                        let (x0, x1) = (v[ri], v[ri + half]);
                        v[ri] = x0 * cs - x1 * s;
                        v[ri + half] = x0 * s + x1 * cs;
                    }
                    let got = &m_qb_g[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    for d in 0..hd { max_mr = max_mr.max((got[d] - v[d]).abs()); }
                }
            }
            let mut max_mb = 0f32;
            for blk in 0..(m_nt / cr) {
                let mut v = vec![0f32; idim];
                for t in 0..cr {
                    for d in 0..idim { v[d] += rawk0[(blk * cr + t) * idim + d] / cr as f32; }
                }
                let ss: f32 = v.iter().map(|x| x * x).sum();
                let inv = (ss / idim as f32 + eps).sqrt().recip();
                for d in 0..idim { v[d] = v[d] * inv * (1.0 + iknw[d]); }
                let half = ird / 2;
                let bp = blk * cr;
                for ri in 0..half {
                    let ax = crate::sensenova::mrope_axis(ri, m_sec);
                    let ang = m_pos[bp][ax] as f32 * inv_freq[ri];
                    let (s, cs) = ang.sin_cos();
                    let (x0, x1) = (v[ri], v[ri + half]);
                    v[ri] = x0 * cs - x1 * s;
                    v[ri + half] = x1 * cs + x0 * s;
                }
                let got = &m_ck_g[blk * idim..(blk + 1) * idim];
                for d in 0..idim { max_mb = max_mb.max((got[d] - v[d]).abs()); }
            }
            assert!(max_mr < 1e-4 && max_mb < 1e-4, "m4_mrope parity rope={max_mr} bkey={max_mb}");

            // Cleanup
            for b in [
                b_qg, b_kb, b_vb, b_iqk, b_iq, b_qb, b_gate, b_att_d, b_att_s,
                b_kc, b_vc, b_kc_s, b_vc_s, b_rawk, b_ckeys, b_sc, b_pick, b_pick_s,
                b_cnt, b_zero, b_freq, b_qnw, b_knw, b_iqnw, b_iknw, b_ixw, b_tab_d, b_tab_s,
                b_mpos_zero, b_mpos, b_m_qb, b_m_kb, b_m_gt, b_m_ck, b_m_rawk,
            ] {
                forget_buffer(&b);
            }
        }

        #[test]
        fn metal4_small_f16_parity() {
            let Some(c) = crate::gpu_wgpu::ctx() else { return };
            if !active(c) { return }
            let mut seed = 0x9D40_2026_1220u64;
            let mut rnd = |scale: f32| -> f32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            };
            let mk_bytes = |bytes: &[u8]| -> wgpu::Buffer {
                let b = create_buffer(c, &wgpu::BufferDescriptor {
                    label: Some("m4-small-f16-test"),
                    size: bytes.len().max(16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                c.queue.write_buffer(&b, 0, bytes);
                b
            };
            let mk_f32 = |data: &[f32]| -> wgpu::Buffer { mk_bytes(bytemuck::cast_slice(data)) };
            let read_f32 = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
                let sz = (n * 4) as u64;
                let stg = c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("m4-small-f16-read"),
                    size: sz,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut e = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                e.copy_buffer_to_buffer(b, 0, &stg, 0, sz);
                c.queue.submit([e.finish()]);
                let sl = stg.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                sl.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
                c.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let data = bytemuck::cast_slice::<u8, f32>(&sl.get_mapped_range().unwrap()).to_vec();
                stg.unmap();
                data
            };

            let cols = 2048usize;
            let nb = 17usize;
            let x_data: Vec<f32> = (0..nb * cols).map(|_| rnd(0.5)).collect();
            let b_x = mk_f32(&x_data);
            let mut cleanup = vec![b_x.clone()];
            for (rows, act) in [(1usize, 2u32), (4, 0), (32, 1)] {
                let wf: Vec<f32> = (0..rows * cols).map(|_| rnd(0.1)).collect();
                let wh: Vec<u16> = wf.iter().map(|&v| f32_to_f16(v)).collect();
                let b_w = mk_bytes(bytemuck::cast_slice(&wh));
                let b_y = mk_f32(&vec![0f32; nb * rows]);
                let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m4-small-f16") });
                let ok = submit(c, &mut enc, |mp, dev, sc, ce| {
                    encode_dense_jobs(mp, dev, sc, ce, &[DenseJob {
                        codec: DenseCodec::F16,
                        w: &b_w,
                        rows,
                        cols,
                        x: &b_x,
                        ldx: cols,
                        y: &b_y,
                        ldy: rows,
                        y_off: 0,
                        nb,
                        act,
                        inv: 0.25,
                        reuse_x: false,
                    }])
                });
                assert!(ok.is_some());
                let mut batch = take_deferred();
                batch.push(enc.finish());
                c.queue.submit(batch);
                let got = read_f32(&b_y, nb * rows);
                let mut max_e = 0f32;
                for b in 0..nb {
                    for r in 0..rows {
                        let mut dot = 0f32;
                        for k in 0..cols { dot += x_data[b * cols + k] * f16_to_f32(wh[r * cols + k]); }
                        let exp_v = match act {
                            1 => { let z = dot * 0.25; z / (1.0 + (-z).exp()) }
                            2 => 1.0 / (1.0 + (-dot).exp()),
                            _ => dot,
                        };
                        max_e = max_e.max((got[b * rows + r] - exp_v).abs());
                    }
                }
                assert!(max_e < 1e-4, "m4_mm_f16_small rows={rows} act={act} err={max_e}");
                cleanup.extend([b_w, b_y]);
            }
            for b in &cleanup {
                forget_buffer(b);
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) use imp::*;

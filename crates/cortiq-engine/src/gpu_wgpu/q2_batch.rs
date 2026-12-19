//! The batched prefill's two-bit (`q2tp`) GEMMs on the matrix units: the weight is unpacked once into the packed-f16
//! plane the four-bit route reads, and the rest is that route (`encode_batch_zi_gemm`: the device's activation scale,
//! the 128-row tile). The scalar `q2tp_mm` held Muse Glimmer's prompt at 145 tok/s on an L4 against 502 for its
//! four-bit file, whose gate and up already ran there.
//!
//! A verify's few rows go through `ROWS` instead: the decode matvec with the weight read once for four of them, where
//! the tile GEMM took 410 ms for Muse Glimmer's gate and up whatever the number of rows.
//!
//! Only for a model that asks (`gpu::enter_batch_q2_units`); `CMF_BATCH_Q2=0|1` overrides it for any file.

use super::*;

/// One thread per 32-column group: its scale once, its two words of codes, its 32 halves as four stores.
const UNPACK: &str = r#"
struct P { cols: u32, rows: u32, center: f32, pad: u32 };
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read_write> plane: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> p: P;

fn byte_at(off: u32) -> u32 {
    return (q[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
// The eight weights of a half-word, as four pairs of halves.
fn eight(h: u32, s: f32) -> vec4<u32> {
    let a = (vec4<f32>((vec4<u32>(h) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - p.center) * s;
    let b = (vec4<f32>((vec4<u32>(h) >> vec4<u32>(8u, 10u, 12u, 14u)) & vec4<u32>(3u)) - p.center) * s;
    return vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
}
@compute @workgroup_size(256)
fn unpack2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * (65535u * 256u) + gid.x;
    let gpr = p.cols >> 5u;
    if (i >= p.rows * gpr) { return; }
    let row = i / gpr;
    let g = i % gpr;
    let params = p.rows * gpr * 8u;
    let bit = g * 5u;
    let cb = params + p.rows * 4u + row * ((gpr * 5u + 7u) / 8u) + (bit >> 3u);
    let sh = bit & 7u;
    var cv = byte_at(cb);
    if (sh > 3u) { cv = cv | (byte_at(cb + 1u) << 8u); }
    let rung = (cv >> sh) & 31u;
    let pr = unpack2x16float(q[(params >> 2u) + row]);
    // rung 0 is the zero group
    let s = select(exp2(pr.x + f32(max(rung, 1u) - 1u) * pr.y), 0.0, rung == 0u);
    let w0 = q[i * 2u];
    let w1 = q[i * 2u + 1u];
    let o = i * 4u;
    plane[o] = eight(w0 & 0xFFFFu, s);
    plane[o + 1u] = eight(w0 >> 16u, s);
    plane[o + 2u] = eight(w1 & 0xFFFFu, s);
    plane[o + 3u] = eight(w1 >> 16u, s);
}
"#;

/// `q2tp_matvec16w` over up to four vectors a pass: sixteen rows a workgroup, four a thread, the half-word unpacked
/// once for all of them. Every sum is taken in that kernel's order, so a verified row is the plain token's row but for
/// the last bit of some sums (relative rms 6e-8 on an L4).
const ROWS: &str = r#"
struct P { gpr: u32, rows: u32, nb: u32, center2: f32 };
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> lad: array<f32, 512>;
var<workgroup> part: array<vec4<f32>, 256>;

fn byte_at(off: u32) -> u32 {
    return (q[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rung(row: u32, g: u32, codes: u32, cstride: u32) -> u32 {
    let bit = g * 5u;
    let o = codes + row * cstride + (bit >> 3u);
    let sh = bit & 7u;
    var v = byte_at(o);
    if (sh > 3u) { v = v | (byte_at(o + 1u) << 8u); }
    return (v >> sh) & 31u;
}
// Twice (code - center), exactly: the doubled code in the mantissa of 2^23.
fn four(w: u32, sh: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>((((vec4<u32>(w) >> (vec4<u32>(0u, 2u, 4u, 6u) + sh)) & vec4<u32>(3u)) << vec4<u32>(1u)) | vec4<u32>(0x4B000000u)) - p.center2;
}
// Eight weights against the same eight columns of four vectors (`u`, `v`: a column's value in each), in order.
fn chain(t: vec4<f32>, a: vec4<f32>, b: vec4<f32>, u: mat4x4<f32>, v: mat4x4<f32>) -> vec4<f32> {
    return t + a.x * u[0] + a.y * u[1] + a.z * u[2] + a.w * u[3] + b.x * v[0] + b.y * v[1] + b.z * v[2] + b.w * v[3];
}
@compute @workgroup_size(256)
fn rows2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let gpr = p.gpr;
    let last = p.rows - 1u;
    let params = p.rows * gpr * 2u;
    let codes = p.rows * gpr * 8u + p.rows * 4u;
    let cstride = (gpr * 5u + 7u) / 8u;
    let sub = lid >> 6u;
    let l = lid & 63u;
    let blocks = (p.rows + 15u) / 16u;
    var wb = wid.x;
    loop {
        if (wb >= blocks) { break; }
        let base = wb * 16u;
        for (var t = lid; t < 512u; t = t + 256u) {
            let pr = unpack2x16float(q[params + min(base + (t >> 5u), last)]);
            let r = t & 31u;
            lad[t] = select(exp2(pr.x + f32(max(r, 1u) - 1u) * pr.y), 0.0, r == 0u);
        }
        workgroupBarrier();
        // A block that ends early computes its last row again and stores it once.
        let r0 = min(base + sub, last);
        let r1 = min(base + sub + 4u, last);
        let r2 = min(base + sub + 8u, last);
        let r3 = min(base + sub + 12u, last);
        var first = 0u;
        loop {
            if (first >= p.nb) { break; }
            let n = min(p.nb - first, 4u);
            var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
            var g = l;
            loop {
                if (g >= gpr) { break; }
                let s0 = lad[(sub << 5u) + rung(r0, g, codes, cstride)];
                let s1 = lad[128u + (sub << 5u) + rung(r1, g, codes, cstride)];
                let s2 = lad[256u + (sub << 5u) + rung(r2, g, codes, cstride)];
                let s3 = lad[384u + (sub << 5u) + rung(r3, g, codes, cstride)];
                var d0 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
                for (var j = 0u; j < 2u; j = j + 1u) {
                    let w0 = q[(r0 * gpr + g) * 2u + j];
                    let w1 = q[(r1 * gpr + g) * 2u + j];
                    let w2 = q[(r2 * gpr + g) * 2u + j];
                    let w3 = q[(r3 * gpr + g) * 2u + j];
                    var t0 = vec4<f32>(0.0); var t1 = vec4<f32>(0.0); var t2 = vec4<f32>(0.0); var t3 = vec4<f32>(0.0);
                    for (var h = 0u; h < 2u; h = h + 1u) {
                        let sh = h * 16u;
                        let c0 = four(w0, sh); let e0 = four(w0, sh + 8u);
                        let c1 = four(w1, sh); let e1 = four(w1, sh + 8u);
                        let c2 = four(w2, sh); let e2 = four(w2, sh + 8u);
                        let c3 = four(w3, sh); let e3 = four(w3, sh + 8u);
                        let at = g * 8u + j * 4u + h * 2u;
                        // a pass of fewer than four vectors repeats its last one, and stores it once
                        let o0 = first * gpr * 8u + at;
                        let o1 = (first + min(1u, n - 1u)) * gpr * 8u + at;
                        let o2 = (first + min(2u, n - 1u)) * gpr * 8u + at;
                        let o3 = (first + n - 1u) * gpr * 8u + at;
                        let u = transpose(mat4x4<f32>(x[o0], x[o1], x[o2], x[o3]));
                        let v = transpose(mat4x4<f32>(x[o0 + 1u], x[o1 + 1u], x[o2 + 1u], x[o3 + 1u]));
                        t0 = chain(t0, c0, e0, u, v);
                        t1 = chain(t1, c1, e1, u, v);
                        t2 = chain(t2, c2, e2, u, v);
                        t3 = chain(t3, c3, e3, u, v);
                    }
                    d0 = d0 + t0 * 0.5; d1 = d1 + t1 * 0.5; d2 = d2 + t2 * 0.5; d3 = d3 + t3 * 0.5;
                }
                a0 = a0 + s0 * d0; a1 = a1 + s1 * d1; a2 = a2 + s2 * d2; a3 = a3 + s3 * d3;
                g = g + 64u;
            }
            for (var i = 0u; i < 4u; i = i + 1u) {
                var mine = a0;
                if (i == 1u) { mine = a1; }
                if (i == 2u) { mine = a2; }
                if (i == 3u) { mine = a3; }
                part[lid] = mine;
                workgroupBarrier();
                if (l < 16u) { part[lid] = (part[lid] + part[lid + 32u]) + (part[lid + 16u] + part[lid + 48u]); }
                workgroupBarrier();
                if (l < 4u) { part[lid] = (part[lid] + part[lid + 8u]) + (part[lid + 4u] + part[lid + 12u]); }
                workgroupBarrier();
                let row = base + sub + i * 4u;
                if (l == 0u && row <= last) {
                    let v = (part[lid] + part[lid + 2u]) + (part[lid + 1u] + part[lid + 3u]);
                    for (var b = 0u; b < n; b = b + 1u) { y[(first + b) * p.rows + row] = v[b]; }
                }
                workgroupBarrier();
            }
            first = first + 4u;
        }
        wb = wb + nwg.x;
    }
}
"#;

/// The most rows `encode_rows` takes: past them its re-reads of the weight, one for four rows, outgrow the tile GEMM's.
pub(super) const FEW: usize = 16;

/// `y = xs * weight^T` for `k` vectors, `2 <= k <= FEW`. False when the device has no such kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_rows(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    weight: &wgpu::Buffer,
    affine: bool,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    cols: usize,
    k: usize,
) -> bool {
    if cols % 32 != 0 {
        return false;
    }
    let Some(pipe) = prefill_pipe(c, "q2tp-rows", ROWS, "rows2") else {
        return false;
    };
    let center2 = if affine { 8_388_610.0f32 } else { 8_388_611.0 };
    let u = uniform_u32x4(
        c,
        [(cols / 32) as u32, rows as u32, k as u32, center2.to_bits()],
    );
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q2tp-rows"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            bind_buf(0, weight),
            bind_buf(1, xs),
            bind_buf(2, y),
            bind_buf(3, &u),
        ],
    });
    let mut pass = begin_pass_with(enc, Some("q2tp-rows"), None);
    pass.set_pipeline(&pipe);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(mv_grid((rows as u32).div_ceil(16)), 1, 1);
    true
}

/// Whether this thread's two-bit prompt GEMMs take the matrix units.
pub(super) fn on() -> bool {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    let env = *V.get_or_init(|| match std::env::var("CMF_BATCH_Q2").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    });
    env.unwrap_or_else(crate::gpu::batch_q2_units)
}

pub(super) fn pipe(c: &Ctx) -> Option<Arc<wgpu::ComputePipeline>> {
    prefill_pipe(c, "q2tp-unpack", UNPACK, "unpack2")
}

/// Unpacks the q2tp `weight` into `plane` (`rows * cols` halves).
pub(super) fn encode_unpack(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    weight: &wgpu::Buffer,
    plane: &wgpu::Buffer,
    rows: usize,
    cols: usize,
    affine: bool,
) {
    let center = if affine { 1.0f32 } else { 1.5 };
    let u = uniform_u32x4(c, [cols as u32, rows as u32, center.to_bits(), 0]);
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q2tp-unpack"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            bind_buf(0, weight),
            bind_buf_off(1, plane, 0, (rows * cols * 2) as u64),
            bind_buf(2, &u),
        ],
    });
    let mut pass = begin_pass_with(enc, Some("q2tp-unpack"), None);
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, &bind, &[]);
    let groups = ((rows * cols / 32) as u32).div_ceil(256);
    pass.dispatch_workgroups(groups.min(MAX_WG), groups.div_ceil(MAX_WG), 1);
}

/// A q2tp payload, `k` activation vectors and the host's decode of their product (`affine`: center 1, else 1.5).
#[cfg(test)]
fn sample(
    rows: usize,
    cols: usize,
    k: usize,
    affine: bool,
    amp: f32,
) -> Option<(Vec<u8>, Vec<f32>, Vec<f32>)> {
    use cortiq_core::quant;
    let gpr = cols / 32;
    let (params_off, codes_off, stride) = quant::q2tp_sections(rows, cols);
    let mut w: Vec<u8> =
        (0..quant::expected_nbytes(cortiq_core::TensorDtype::Q2TiledP, &[rows, cols])?)
            .map(|i| ((i * 19 + i / 251 + 7) % 251) as u8)
            .collect();
    for r in 0..rows {
        let o = params_off + r * 4;
        w[o..o + 2].copy_from_slice(&quant::f32_to_f16(-6.0 + (r % 5) as f32 * 0.5).to_le_bytes());
        w[o + 2..o + 4].copy_from_slice(&quant::f32_to_f16(0.1).to_le_bytes());
        let row = &mut w[codes_off + r * stride..codes_off + (r + 1) * stride];
        row.fill(0);
        (0..gpr).for_each(|g| quant::q4tp_put_code(row, g, (g * 11 + r * 3) % 32));
    }
    let xs: Vec<f32> = (0..k * cols)
        .map(|i| (((i * 7919) % 1009) as f32 / 1009.0 - 0.5) * 2.0 * amp)
        .collect();
    let mut want = vec![0f32; k * rows];
    for r in 0..rows {
        let (tab, codes) = (
            quant::q2tp_ladder(&w[params_off..params_off + rows * 4], r),
            &w[codes_off + r * stride..codes_off + (r + 1) * stride],
        );
        let center = if affine { 1.0 } else { 1.5 };
        let row: Vec<f32> = (0..cols)
            .map(|i| {
                (f32::from((w[(r * gpr + i / 32) * 8 + i % 32 / 4] >> (2 * (i % 4))) & 3) - center)
                    * tab[quant::q4tp_code(codes, i / 32)]
            })
            .collect();
        for b in 0..k {
            want[b * rows + r] = row.iter().zip(&xs[b * cols..]).map(|(a, x)| a * x).sum();
        }
    }
    Some((w, xs, want))
}

/// Relative rms of the matrix-unit GEMM against the host's decode. None without a device that has the units.
#[cfg(test)]
fn rel_to_host(rows: usize, cols: usize, k: usize, affine: bool, amp: f32) -> Option<f64> {
    let c = ctx()?;
    let _op = c.op_gate.enter();
    let (w, xs, want) = sample(rows, cols, k, affine, amp)?;
    let (wb, xb) = (
        storage_bytes(c, &w),
        storage_bytes(c, bytemuck::cast_slice(&xs)),
    );
    let y = rw_f32(c, zimage::pad_rows(k) * rows, true);
    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("q2-units"),
        });
    if !encode_batch_zi_gemm_of(c, &mut enc, &wb, Some(affine), &xb, &y, rows, cols, k) {
        return None;
    }
    let bytes = (k * rows * 4) as u64;
    let stage = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut got = vec![0f32; k * rows];
    assert!(readback(c, enc, &y, &stage, bytes, &mut got));
    Some(rel(&got, &want))
}

#[cfg(test)]
fn rel(got: &[f32], want: &[f32]) -> f64 {
    let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| {
        (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2))
    });
    (num / den.max(1e-30)).sqrt()
}

/// A verify's rows against the host's decode and against the plain token's kernel, one vector at a time: both within
/// rounding.
#[test]
fn q2_rows_are_the_plain_tokens_rows() {
    let _env = crate::gpu::test_gpu_env("wgpu");
    let Some(c) = ctx() else {
        return eprintln!("no device: skipped");
    };
    let _op = c.op_gate.enter();
    for (rows, cols, k, affine) in [
        (256, 6656, 2, false),
        (250, 2080, 3, false),
        (96, 512, 5, true),
        (640, 4096, 8, false),
        (33, 2048, 16, false),
    ] {
        let (w, xs, want) = sample(rows, cols, k, affine, 1.0).unwrap();
        let (wb, xb) = (
            storage_bytes(c, &w),
            storage_bytes(c, bytemuck::cast_slice(&xs)),
        );
        let read = |enc: wgpu::CommandEncoder, y: &wgpu::Buffer, n: usize| {
            let stage = c.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut v = vec![0f32; n];
            assert!(readback(c, enc, y, &stage, (n * 4) as u64, &mut v));
            v
        };
        let y = rw_f32(c, k * rows, true);
        let mut enc = c
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("q2-rows"),
            });
        assert!(encode_rows(
            c, &mut enc, &wb, affine, &xb, &y, rows, cols, k
        ));
        let got = read(enc, &y, k * rows);
        let mut plain = Vec::with_capacity(k * rows);
        for b in 0..k {
            let one = storage_bytes(c, bytemuck::cast_slice(&xs[b * cols..(b + 1) * cols]));
            let y1 = rw_f32(c, rows, true);
            let mut enc = c
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("q2-one"),
                });
            encode_q2tp_mv16w(c, &mut enc, &wb, &one, &y1, rows, cols, affine);
            plain.extend(read(enc, &y1, rows));
        }
        let off = got
            .iter()
            .zip(&plain)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "q2tp rows {rows}x{cols} k={k} affine={affine}: rel to host {:.2e}, to one at a time {:.2e}, {off} of {} differ",
            rel(&got, &want),
            rel(&got, &plain),
            got.len()
        );
        assert!(
            rel(&got, &want) < 2e-6 && rel(&got, &plain) < 1e-6,
            "{rows}x{cols} k={k}"
        );
    }
}

/// The two-bit prompt GEMM against the host's decode: whole tiles and a short last one, both centers, activations past
/// the range of a half.
#[test]
fn q2_units_match_the_host_decode() {
    let _env = crate::gpu::test_gpu_env("wgpu");
    for (rows, cols, k, affine, amp) in [
        (256, 512, 128, false, 1.0),
        (384, 1024, 200, false, 1.0),
        (256, 512, 128, true, 1.0),
        (256, 512, 256, false, 3.0e5),
    ] {
        match rel_to_host(rows, cols, k, affine, amp) {
            Some(rel) => {
                eprintln!(
                    "q2tp on the matrix units {rows}x{cols} k={k} affine={affine} amp={amp}: rel rms {rel:.2e}"
                );
                assert!(rel < 2e-3, "{rows}x{cols} k={k}: {rel:.2e}");
            }
            None => eprintln!("no matrix units here: skipped"),
        }
    }
}

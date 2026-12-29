//! The encoders of TinyASR on Metal (`gpu::tinyasr_encode`): the dispatches
//! of `tinyasr::plan`, a batch of segments from log-mel to the output rows.
//! The kernels between the products are the bodies of `tinyasr/device.wgsl`,
//! which this language takes after the few definitions of [`HEAD`]; products
//! and attention are 64×64 tiles on the SIMD groups' 8×8 matrices, plain f32
//! throughout. Command buffers go out as they are encoded, so the front end
//! runs while the stacks are still being written down.
//!
//! `CMF_TINYASR_PROF=1` prints a batch's times; `CMF_TINYASR_KT=1` runs every
//! dispatch alone and adds the device's time up by kernel (slow).

use super::Ctx;
use crate::tinyasr::net::Program;
use crate::tinyasr::plan::{self, SLOT, Stock, TILE, sections};
use metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};

/// Packs kept on the device.
const PACKS: usize = 4;
/// Dispatches of a command buffer.
const CHUNK: usize = 96;

/// WGSL's words in Metal's, and the common functions of `device.wgsl`.
const HEAD: &str = r#"
#include <metal_stdlib>
using namespace metal;
template <typename T> using vec4 = vec<T, 4>;
typedef float f32;
typedef uint u32;
#define let const auto
#define var auto
#define workgroupBarrier() threadgroup_barrier(mem_flags::mem_threadgroup)
#define word(at, i) (uint(t[(at) + (i) / 4u][(i) & 3u]))
#define span(at, i) (uint4(t[(at) + (i)]))
#define BUFFERS device const float4* w [[buffer(0)]], device float4* p [[buffer(1)]], device const int4* t [[buffer(2)]]

inline float4 sigm(float4 x) { return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f))); }
inline float4 softplus(float4 x) { return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }
inline float4 gelu(float4 x) {
    const float4 z = abs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
    const float4 tail = 0.5f * t * (0.2548296f + t * (-0.28449674f + t * (1.4214137f + t * (-1.453152f + t * 1.0614054f)))) * exp(-z * z);
    return x * select(1.0f - tail, tail, x < 0.0f);
}
inline float4 act(float4 v, uint kind) {
    switch (kind) {
        case 1u: return v * sigm(v);
        case 2u: return softplus(v - 4.0f) - 0.08f * v - 0.035f;
        case 3u: return softplus(v - 1.0f) - 0.08f * v - 0.313261687f;
        case 4u: return 0.25f * (softplus(4.0f * v - 1.0f) - 0.32f * v - 0.313261687f);
        case 5u: return gelu(v);
        default: return v;
    }
}
"#;

/// y[m][n] = Σ_k alpha x[m][k] w[n][k], a 64×64 tile a threadgroup of 2×2
/// SIMD groups, sixteen 8×8 sums each, straight from device memory. The
/// loops over the sums are unrolled by hand: left to itself the compiler
/// keeps them, and the sums in memory, at a third of the speed. A matrix is
/// read whole even where its last rows are none ([`SLACK`]); those are not
/// written. `KIND` as in `device.wgsl`: 0 a weight matrix, 1 the scores of an
/// attention map, 2 a map applied to values.
const TILES: &str = r#"struct Tile { uint x, w, y, m0, n0, nb, rows, k, sx, sy; };
inline Tile tile_of(uint3 wid, device const int4* t, constant U& u) {
    if (KIND == 0u) return Tile{u.x, u.w, u.y, wid.y * 64u, wid.x * 64u, u.nb, u.rows, u.k, u.cx, u.cy};
    const uint4 job = uint4(t[u.jobs + wid.x]);
    const uint4 s = span(u.seg, job.x);
    const uint n4 = (s.y + 3u) / 4u, map = s.w * u.heads + wid.y * s.y * n4, head = wid.y * u.share;
    if (KIND == 1u) return Tile{u.x + s.x * u.cx + head, u.w + s.x * u.cx + head, u.y + map, job.y, job.z, s.y, 4u * n4, u.k, u.cx, n4};
    return Tile{u.x + map, u.w + s.x * u.cy + head, u.y + s.x * u.cy + head, job.y, wid.z * 64u, s.y, 4u * u.share, s.y, n4, u.cy};
}
#define EACH4(i) _Pragma("clang loop unroll(full)") for (uint i = 0u; i < 4u; i++)
kernel void KERNEL(BUFFERS, constant U& u [[buffer(3)]], uint3 wid [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared[256];
    threadgroup float* own = shared + sg * 64u;
    const Tile g = tile_of(wid, t, u);
    const uint m1 = g.m0 + sg / 2u * 32u, n1 = g.n0 + sg % 2u * 32u, sx = 4u * g.sx;
    if (m1 >= g.nb || n1 >= g.rows) return;
    device const float* x = (device const float*)(p + g.x) + m1 * sx;
#if KIND == 0
    const uint sw = u.k;
    device const float* y = (device const float*)(w + g.w) + n1 * sw;
#elif KIND == 1
    const uint sw = 4u * u.cx;
    device const float* y = (device const float*)(p + g.w) + n1 * sw;
#else
    const uint sw = 4u * u.cy;
    device const float* y = (device const float*)(p + g.w) + n1;
#endif
    simdgroup_float8x8 c[4][4];
    EACH4(i) EACH4(j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define STEP(k0, MASK)                                                                             \
    {                                                                                              \
        simdgroup_float8x8 b[4];                                                                   \
        EACH4(j) {                                                                                 \
            if (KIND == 2u) simdgroup_load(b[j], y + (k0) * sw + j * 8u, sw);                      \
            else simdgroup_load(b[j], y + j * 8u * sw + (k0), sw, ulong2(0, 0), true);             \
        }                                                                                          \
        EACH4(i) {                                                                                 \
            simdgroup_float8x8 a;                                                                  \
            simdgroup_load(a, x + i * 8u * sx + (k0), sx);                                         \
            MASK;                                                                                  \
            EACH4(j) simdgroup_multiply_accumulate(c[i][j], a, b[j], c[i][j]);                     \
        }                                                                                          \
    }
    const uint whole = g.k & ~7u;
    for (uint k0 = 0u; k0 < whole; k0 += 8u) STEP(k0, )
    if (whole < g.k) {
        // ones on the diagonal for the columns that are left
        for (uint e = lane; e < 64u; e += 32u) own[e] = e % 9u == 0u && e / 9u < g.k - whole ? 1.0f : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 left;
        simdgroup_load(left, own, 8);
        STEP(whole, a = a * left)
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (u.alpha != 1.0f) {
        const simdgroup_float8x8 by = simdgroup_float8x8(u.alpha);
        EACH4(i) EACH4(j) c[i][j] = c[i][j] * by;
    }
    const uint ld = g.sy * 4u;
    device float* out = (device float*)(p + g.y) + m1 * ld + n1;
    if (m1 + 32u <= g.nb && n1 + 32u <= g.rows) {
        EACH4(i) EACH4(j) simdgroup_store(c[i][j], out + i * 8u * ld + j * 8u, ld);
        return;
    }
    EACH4(i) EACH4(j) {
        simdgroup_store(c[i][j], own, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            const uint m = i * 8u + e / 8u, n = j * 8u + e % 8u;
            if (m1 + m < g.nb && n1 + n < g.rows) out[m * ld + n] = own[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"#;

/// Bytes after the weights and the planes that a tile may read past their end.
const SLACK: usize = 1 << 20;

struct Pipe {
    state: ComputePipelineState,
    /// threads of a group
    wide: u64,
}

/// Every kernel as (its name, its text, threads of a group).
fn sources() -> Vec<(String, String, u64)> {
    let numbers = |words: &str| {
        let fields: String = words.split_whitespace().map(|w| w.strip_suffix(":f").map_or(format!("uint {w}; "), |w| format!("float {w}; "))).collect();
        format!("struct U {{ {fields}}};\n")
    };
    let mut out = Vec::new();
    for (name, kind, words, body) in sections() {
        let (wide, start) = match kind {
            "each" => (256, "uint i [[thread_position_in_grid]]) {\n"),
            "row" => (
                64,
                "uint3 gid [[threadgroup_position_in_grid]], uint3 many [[threadgroups_per_grid]], uint id [[thread_index_in_threadgroup]]) {\n\
                 threadgroup float red[64];\nconst uint job = gid.x + gid.y * many.x;\nif (job >= u.n) return;\n",
            ),
            _ => continue,
        };
        out.push((name.to_string(), format!("{HEAD}{}kernel void ta_{name}(BUFFERS, constant U& u [[buffer(3)]], {start}{body}}}\n", numbers(words)), wide));
    }
    for kind in 0..3 {
        let name = format!("tile{kind}");
        out.push((name.clone(), format!("{HEAD}#define KIND {kind}u\n#define KERNEL ta_{name}\n{}{TILES}", numbers(TILE)), 128));
    }
    out
}

fn pipes(c: &Ctx) -> Option<&'static HashMap<String, Pipe>> {
    static PIPES: OnceLock<Option<HashMap<String, Pipe>>> = OnceLock::new();
    PIPES
        .get_or_init(|| {
            let make = |(name, text, wide): &(String, String, u64)| -> Result<(String, Pipe), String> {
                let opts = metal::CompileOptions::new();
                opts.set_language_version(metal::MTLLanguageVersion::V3_0);
                let lib = c._device.new_library_with_source(text, &opts).map_err(|e| format!("{name}: {e}"))?;
                let f = lib.get_function(&format!("ta_{name}"), None).map_err(|e| format!("{name}: {e}"))?;
                let state = c._device.new_compute_pipeline_state_with_function(&f).map_err(|e| format!("{name}: {e}"))?;
                if state.max_total_threads_per_threadgroup() < *wide || (name.starts_with("tile") && state.thread_execution_width() != 32) {
                    return Err(format!("{name}: a device of narrower groups"));
                }
                Ok((name.clone(), Pipe { state, wide: *wide }))
            };
            // each compiles alone, so they compile side by side
            let all = sources();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let done = Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        while let Some(one) = all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            let made = make(one);
                            done.lock().unwrap().push(made);
                        }
                    });
                }
            });
            match done.into_inner().unwrap().into_iter().collect::<Result<HashMap<_, _>, _>>() {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!("TinyASR kernels (Metal) rejected: {e}");
                    None
                }
            }
        })
        .as_ref()
}

struct State {
    /// by [`Program::key`], the last used at the end
    packs: Vec<(u64, Buffer, Stock)>,
    /// arena, tables, numbers; they only grow
    work: [Option<Buffer>; 3],
}

static STATE: Mutex<State> = Mutex::new(State { packs: Vec::new(), work: [None, None, None] });

/// Output rows of the segments `mels` (log-mel, `[frames, 80]` each) in the
/// languages `langs`, back to back; `None` = declined (said once).
pub(crate) fn encode(p: &Program, mels: &[&[f32]], langs: &[usize]) -> Option<Vec<f32>> {
    let c = super::ctx()?;
    let pipes = pipes(c)?;
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    match objc::rc::autoreleasepool(|| batch(c, pipes, &mut s, p, mels, langs)) {
        Ok(out) => Some(out),
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!("TinyASR encoder (Metal) declined: {e}"));
            None
        }
    }
}

/// The batch as it is, or in halves where it is too much for one buffer.
fn batch(c: &Ctx, pipes: &HashMap<String, Pipe>, s: &mut State, p: &Program, mels: &[&[f32]], langs: &[usize]) -> Result<Vec<f32>, String> {
    let started = std::time::Instant::now();
    match s.packs.iter().position(|(k, ..)| *k == p.key) {
        Some(i) => {
            let d = s.packs.remove(i);
            s.packs.push(d);
        }
        None => {
            if s.packs.len() >= PACKS {
                s.packs.remove(0);
            }
            let (mut all, stock) = plan::stock(p)?;
            all.resize(all.len() + SLACK / 4, 0.0);
            let buf = c._device.new_buffer_with_data(all.as_ptr().cast(), (all.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
            if buf.contents().is_null() {
                return Err("no device memory for the weights".into());
            }
            s.packs.push((p.key, buf, stock));
        }
    }
    let (_, weights, stock) = s.packs.last().expect("added above");
    let b = plan::plan(p, stock, mels, langs)?;
    let bytes = b.arena as u64 * 16;
    if b.too_wide() || bytes > c._device.max_buffer_length().min(c._device.recommended_max_working_set_size() / 3) {
        if mels.len() < 2 {
            return Err("a segment past the device's buffer size".into());
        }
        let half = mels.len() / 2;
        let mut out = batch(c, pipes, s, p, &mels[..half], &langs[..half])?;
        out.extend(batch(c, pipes, s, p, &mels[half..], &langs[half..])?);
        return Ok(out);
    }
    for (have, bytes) in s.work.iter_mut().zip([bytes + SLACK as u64, b.table.len() as u64 * 4, b.numbers.len() as u64 * 4]) {
        if have.as_ref().is_none_or(|h| h.length() < bytes) {
            // the old one goes first
            *have = None;
            *have = Some(c._device.new_buffer(bytes.next_multiple_of(1 << 20), MTLResourceOptions::StorageModeShared));
        }
    }
    let [Some(arena), Some(table), Some(numbers)] = &s.work else { return Err("no working buffers".into()) };
    if [arena, table, numbers].iter().any(|b| b.contents().is_null()) {
        s.work = [None, None, None];
        return Err("no device memory for the working buffers".into());
    }
    // SAFETY: the buffers hold at least these many values (above, and `mel` lies
    // in the arena), are shared with the host, and no command that uses them runs.
    unsafe {
        std::ptr::copy_nonoverlapping(b.feats.as_ptr(), arena.contents().cast::<f32>().add(b.mel * 4), b.feats.len());
        std::ptr::copy_nonoverlapping(b.table.as_ptr(), table.contents().cast(), b.table.len());
        std::ptr::copy_nonoverlapping(b.numbers.as_ptr(), numbers.contents().cast(), b.numbers.len());
    }
    let timed = std::env::var("CMF_TINYASR_KT").as_deref() == Ok("1");
    let mut spent: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    let mut sent = Vec::new();
    for (part, steps) in b.steps.chunks(if timed { 1 } else { CHUNK }).enumerate() {
        let first = part * if timed { 1 } else { CHUNK };
        let cmd = c.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_buffer(0, Some(weights), 0);
        enc.set_buffer(1, Some(arena), 0);
        enc.set_buffer(2, Some(table), 0);
        for (i, (name, [x, y, z])) in steps.iter().enumerate() {
            let at = (first + i) * SLOT;
            let pipe = &pipes[*name];
            enc.set_compute_pipeline_state(&pipe.state);
            enc.set_buffer(3, Some(numbers), at as u64);
            let group = MTLSize::new(pipe.wide, 1, 1);
            if pipe.wide == 256 {
                // an invocation a vec4, and no more than there are
                enc.dispatch_threads(MTLSize::new(b.numbers[at / 4] as u64, 1, 1), group);
            } else {
                enc.dispatch_thread_groups(MTLSize::new(*x as u64, *y as u64, *z as u64), group);
            }
        }
        enc.end_encoding();
        cmd.commit();
        if timed {
            super::wait_fast_checked(cmd)?;
            let e = spent.entry(steps[0].0).or_default();
            *e = (e.0 + 1, e.1 + super::cmd_gpu_ms(cmd));
        } else {
            sent.push(cmd.to_owned());
        }
    }
    let ready = started.elapsed();
    for cmd in &sent {
        super::wait_fast_checked(cmd)?;
    }
    if timed {
        let mut all: Vec<_> = spent.into_iter().collect();
        all.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let line: Vec<String> = all.iter().map(|(n, (k, s))| format!("{n} {s:.1} ({k})")).collect();
        eprintln!("tinyasr encoder (Metal), ms by kernel, each dispatch alone: {}", line.join(" | "));
    }
    // SAFETY: the output plane is the arena's beginning, and the work is done.
    let out = unsafe { std::slice::from_raw_parts(arena.contents().cast::<f32>(), b.out) };
    let out = b.cut(p, out)?;
    if std::env::var("CMF_TINYASR_PROF").as_deref() == Ok("1") {
        eprintln!(
            "tinyasr encoder (Metal): {} segments, {} frames, {} dispatches encoded in {:.1} ms, all {:.1} ms, arena {:.0} MB",
            mels.len(),
            b.out / p.regs[p.output].cols,
            b.steps.len(),
            ready.as_secs_f64() * 1e3,
            started.elapsed().as_secs_f64() * 1e3,
            bytes as f64 / 1e6
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_compiles() {
        let Some(device) = metal::Device::system_default() else { return };
        for (name, text, _) in sources() {
            let opts = metal::CompileOptions::new();
            opts.set_language_version(metal::MTLLanguageVersion::V3_0);
            if let Err(e) = device.new_library_with_source(&text, &opts) {
                panic!("{name}: {e}");
            }
        }
    }
}

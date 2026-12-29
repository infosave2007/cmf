//! The encoders of TinyASR on wgpu (`gpu::tinyasr_encode`): a batch of
//! segments from log-mel to the output rows in one submit — the dispatches of
//! `tinyasr::plan` under a single bind group, each with its numbers at an
//! offset of its own. Products and attention are 64×64 tiles, on the matrix
//! units (f16 operands, an f32 sum) where the device has them, or in plain
//! f32 (`CMF_TINYASR_GEMM=f32` asks for that).

use super::{Ctx, PerDev, bind_buf, ctx};
use crate::tinyasr::net::Program;
use crate::tinyasr::plan::{self, NUMBERS, SLOT, Stock, TILE, sections};
use std::collections::HashMap;
use std::sync::Mutex;

/// Packs kept on the card.
const PACKS: usize = 4;

struct Pipes {
    layout: wgpu::BindGroupLayout,
    by: HashMap<String, wgpu::ComputePipeline>,
}

static PIPES: PerDev<Option<Pipes>> = PerDev::new();

/// A pack's weights on the card.
struct Dev {
    buf: wgpu::Buffer,
    bytes: u64,
    stock: Stock,
}

/// Working buffers; they only grow.
struct Work {
    arena: wgpu::Buffer,
    table: wgpu::Buffer,
    uni: wgpu::Buffer,
    stage: wgpu::Buffer,
}

struct State {
    /// by [`Program::key`], the last used at the end
    packs: Vec<(u64, Dev)>,
    work: Option<Work>,
}

static STATE: Mutex<State> = Mutex::new(State { packs: Vec::new(), work: None });

enum No {
    /// the batch is past what a buffer or a dispatch takes
    Big,
    Why(String),
}

impl From<String> for No {
    fn from(s: String) -> Self {
        No::Why(s)
    }
}

impl From<&str> for No {
    fn from(s: &str) -> Self {
        No::Why(s.into())
    }
}

fn uniform(words: &str) -> String {
    let fields: Vec<String> = words.split_whitespace().map(|w| w.strip_suffix(":f").map_or(format!("{w}: u32"), |w| format!("{w}: f32"))).collect();
    format!("struct U {{ {} }}\n@group(0) @binding(3) var<uniform> u: U;\n", fields.join(", "))
}

/// Every kernel as (its name, its text); products three times, by kind.
fn sources(units: bool) -> Vec<(String, String)> {
    let common = sections().next().map_or("", |s| s.3);
    let part = |name: &str| sections().find(|s| s.0 == name).map_or("", |s| s.3);
    let mut out = Vec::new();
    for (name, kind, words, body) in sections() {
        let head = match kind {
            "each" => {
                "@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) many: vec3<u32>) {\n\
                 let i = gid.x + gid.y * many.x * 256u;\nif (i >= u.n) { return; }\n"
            }
            "row" => {
                "var<workgroup> red: array<f32, 64>;\n@compute @workgroup_size(64)\n\
                 fn main(@builtin(workgroup_id) gid: vec3<u32>, @builtin(num_workgroups) many: vec3<u32>, @builtin(local_invocation_index) id: u32) {\n\
                 let job = gid.x + gid.y * many.x;\nif (job >= u.n) { return; }\n"
            }
            _ => continue,
        };
        out.push((name.to_string(), format!("{common}{}{head}{body}}}\n", uniform(words))));
    }
    let enable = if units { "enable wgpu_cooperative_matrix;\nenable f16;\n" } else { "" };
    for kind in 0..3 {
        let body = part(if units { "units" } else { "cores" });
        out.push((format!("tile{kind}"), format!("{enable}{common}{}const KIND: u32 = {kind}u;\n{}{body}", uniform(TILE), part("tile"))));
    }
    out
}

fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    PIPES
        .get(c, || {
            let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let entry = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
                count: None,
            };
            let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
            let entries = [entry(0, storage(true), false), entry(1, storage(false), false), entry(2, storage(true), false), entry(3, wgpu::BufferBindingType::Uniform, true)];
            let layout = c.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ta"), entries: &entries });
            let whole = c.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ta"), bind_group_layouts: &[Some(&layout)], ..Default::default() });
            let units = c.gemm_nt_coop.is_some() && std::env::var("CMF_TINYASR_GEMM").as_deref() != Ok("f32");
            let by = sources(units)
                .into_iter()
                .map(|(name, text)| {
                    let desc = wgpu::ShaderModuleDescriptor { label: Some("ta"), source: wgpu::ShaderSource::Wgsl(text.into()) };
                    // SAFETY: every place a kernel touches comes from `plan::plan`, which keeps the
                    // planes inside the arena, and the tiles are guarded by their bounds.
                    let m = unsafe { c.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
                    let pipe = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&name),
                        layout: Some(&whole),
                        module: &m,
                        entry_point: Some("main"),
                        compilation_options: super::pco(),
                        cache: None,
                    });
                    (name, pipe)
                })
                .collect();
            if let Some(e) = pollster::block_on(sc.pop()) {
                tracing::warn!("TinyASR kernels rejected: {e}");
                return None;
            }
            Some(Pipes { layout, by })
        })
        .as_ref()
}

fn buffer(c: &Ctx, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ta"), size: bytes.max(16).next_multiple_of(16), usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

fn upload(c: &Ctx, p: &Program, limit: u64) -> Result<Dev, String> {
    let (all, stock) = plan::stock(p)?;
    let bytes = (all.len() * 4) as u64;
    if bytes > limit || super::resident_bytes() + bytes > c.vram_budget {
        return Err("the weights do not fit the device's buffers or its budget".into());
    }
    let buf = buffer(c, bytes, wgpu::BufferUsages::STORAGE);
    for (i, part) in all.chunks(16 << 20).enumerate() {
        c.queue.write_buffer(&buf, (i as u64) << 26, bytemuck::cast_slice(part));
        super::submit_empty(c);
        let _ = c.device.poll(wgpu::PollType::Poll);
    }
    Ok(Dev { buf, bytes, stock })
}

/// Output rows of the segments `mels` (log-mel, `[frames, 80]` each) in the
/// languages `langs`, back to back; `None` = declined (said once).
pub(crate) fn encode(p: &Program, mels: &[&[f32]], langs: &[usize]) -> Option<Vec<f32>> {
    let c = ctx()?;
    let pipes = pipes(c)?;
    let _op = c.op_gate.enter();
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    match batch(c, pipes, &mut s, p, mels, langs) {
        Ok(out) => Some(out),
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            let why = match e {
                No::Big => "a segment past the device's buffer size".to_string(),
                No::Why(w) => w,
            };
            SAID.call_once(|| tracing::warn!("TinyASR encoder (wgpu) declined: {why}"));
            None
        }
    }
}

/// The batch as it is, or in halves where it is too much at once.
fn batch(c: &Ctx, pipes: &Pipes, s: &mut State, p: &Program, mels: &[&[f32]], langs: &[usize]) -> Result<Vec<f32>, No> {
    match run(c, pipes, s, p, mels, langs) {
        Err(No::Big) if mels.len() > 1 => {
            let half = mels.len() / 2;
            let mut out = batch(c, pipes, s, p, &mels[..half], &langs[..half])?;
            out.extend(batch(c, pipes, s, p, &mels[half..], &langs[half..])?);
            Ok(out)
        }
        other => other,
    }
}

fn run(c: &Ctx, pipes: &Pipes, s: &mut State, p: &Program, mels: &[&[f32]], langs: &[usize]) -> Result<Vec<f32>, No> {
    let started = std::time::Instant::now();
    let lim = c.device.limits();
    let limit = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
    match s.packs.iter().position(|(k, _)| *k == p.key) {
        Some(i) => {
            let d = s.packs.remove(i);
            s.packs.push(d);
        }
        None => {
            while s.packs.len() >= PACKS || (!s.packs.is_empty() && super::resident_bytes() + s.packs.iter().map(|d| d.1.bytes).sum::<u64>() > c.vram_budget / 2) {
                s.packs.remove(0);
            }
            s.packs.push((p.key, upload(c, p, limit)?));
        }
    }
    let State { packs, work } = s;
    let dev = &packs.last().expect("added above").1;

    let b = plan::plan(p, &dev.stock, mels, langs)?;
    let arena_bytes = b.arena as u64 * 16;
    if b.too_wide() || arena_bytes > limit || super::resident_bytes() + arena_bytes + packs.iter().map(|d| d.1.bytes).sum::<u64>() > c.vram_budget {
        return Err(No::Big);
    }

    let mut out = vec![0f32; b.out];
    let sc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let val = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let usage = wgpu::BufferUsages::STORAGE;
    let make = [
        (arena_bytes, usage | wgpu::BufferUsages::COPY_SRC),
        (b.table.len() as u64 * 4, usage),
        (b.numbers.len() as u64 * 4, wgpu::BufferUsages::UNIFORM),
        (out.len() as u64 * 4, wgpu::BufferUsages::MAP_READ),
    ];
    let have = work.take().map(|w| [w.arena, w.table, w.uni, w.stage]);
    let mut have = have.map_or([None, None, None, None], |w| w.map(Some));
    let mut got = have.iter_mut().zip(make).map(|(h, (bytes, usage))| match h.take() {
        Some(b) if b.size() >= bytes => b,
        // the old one goes first
        old => {
            drop(old);
            buffer(c, bytes.next_multiple_of(1 << 20).min(limit), usage)
        }
    });
    let mut next = || got.next().expect("four buffers");
    let wk = Work { arena: next(), table: next(), uni: next(), stage: next() };
    c.queue.write_buffer(&wk.arena, b.mel as u64 * 16, bytemuck::cast_slice(&b.feats));
    c.queue.write_buffer(&wk.table, 0, bytemuck::cast_slice(&b.table));
    c.queue.write_buffer(&wk.uni, 0, bytemuck::cast_slice(&b.numbers));
    let window = wgpu::BufferBinding { buffer: &wk.uni, offset: 0, size: std::num::NonZeroU64::new(NUMBERS as u64) };
    let entries = [bind_buf(0, &dev.buf), bind_buf(1, &wk.arena), bind_buf(2, &wk.table), wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(window) }];
    let group = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ta"), layout: &pipes.layout, entries: &entries });
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ta") });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ta"), timestamp_writes: None });
        for (i, (name, [x, y, z])) in b.steps.iter().enumerate() {
            pass.set_pipeline(&pipes.by[*name]);
            pass.set_bind_group(0, &group, &[(i * SLOT) as u32]);
            pass.dispatch_workgroups(*x, *y, *z);
        }
    }
    let ready = started.elapsed();
    let bytes = out.len() as u64 * 4;
    let read = super::readback(c, enc, &wk.arena, &wk.stage, bytes, &mut out);
    let (val, oom) = (pollster::block_on(val.pop()), pollster::block_on(sc.pop()));
    if let Some(e) = val.or(oom) {
        return Err(No::Why(e.to_string()));
    }
    if !read {
        return Err("the readback failed".into());
    }
    *work = Some(wk);
    if std::env::var("CMF_TINYASR_PROF").as_deref() == Ok("1") {
        eprintln!(
            "tinyasr encoder (wgpu): {} segments, {} frames, {} dispatches recorded in {:.1} ms, all {:.1} ms, arena {:.0} MB",
            mels.len(),
            b.out / p.regs[p.output].cols,
            b.steps.len(),
            ready.as_secs_f64() * 1e3,
            started.elapsed().as_secs_f64() * 1e3,
            arena_bytes as f64 / 1e6
        );
    }
    Ok(b.cut(p, &out)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_is_valid_wgsl() {
        for units in [false, true] {
            let all = sources(units);
            assert_eq!(all.len(), 24);
            for (name, text) in all {
                if units && name.starts_with("tile") {
                    // the matrix units' types are an extension the front end takes only when asked
                    continue;
                }
                naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
            }
        }
    }
}

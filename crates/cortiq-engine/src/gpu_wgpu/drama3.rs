//! Drama 3's codebook tower on wgpu: a frame in one submit.
//!
//! What `gpu_cuda/hyb/drama3.rs` does on CUDA, in kernels of its own
//! (`drama3.wgsl`): the main token's draw, then 13 blocks of attention over
//! time and a SwiGLU, each reading a code drawn just before it. The prompt
//! runs through the layers' own graphs; their K/V rows are taken over here
//! before the first frame, and the frames append to them. The blocks' weights
//! are the ones the graphs hold on the card.

use super::zimage as zi;
use super::{Ctx, bind_buf};
use crate::drama3::card::{Block, Geometry, PARAMS, TowerIn};
use crate::gpu::{GraphAct, GraphAttn, GraphFfn, GraphW};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const SRC: &str = include_str!("drama3.wgsl");
/// `GraphW::kind` of a q8_2f matrix.
const Q8_2F: u8 = 7;
/// Rows of an attention block (`d3_attend`), and the head's width.
const ROWS: usize = 256;
const HD: usize = 256;
const F_WORDS: usize = 4 + 4 * 64 + 4 * 9;

struct Layer {
    hnorm: wgpu::Buffer,
    final_norm: wgpu::Buffer,
    hidden_proj: wgpu::Buffer,
    table: wgpu::Buffer,
    head: Option<(wgpu::Buffer, usize)>,
}

enum Grid {
    To(u32),
    /// a head by a block of the rows there are
    Attend,
}

struct Step {
    pipe: Arc<wgpu::ComputePipeline>,
    bind: wgpu::BindGroup,
    grid: Grid,
}

/// The K/V rows (`[row][K/V head][256]`, f16) and what is recorded over them.
struct Seq {
    kv: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    cap: usize,
    rows: usize,
    steps: Vec<Step>,
}

pub struct Tower {
    d: usize,
    layers: Vec<Layer>,
    enorm: wgpu::Buffer,
    embed_proj: wgpu::Buffer,
    main_head: (wgpu::Buffer, usize),
    h0: wgpu::Buffer,
    own: wgpu::Buffer,
    codes: wgpu::Buffer,
    back: wgpu::Buffer,
    frame: wgpu::Buffer,
    bytes: u64,
    seq: Option<Seq>,
}

fn pipe(c: &Ctx, entry: &str, section: &str) -> Option<Arc<wgpu::ComputePipeline>> {
    let head = SRC.split("//--").next()?;
    let body = SRC.split("//--").find_map(|s| s.strip_prefix(section).filter(|r| r.starts_with('\n')))?;
    zi::pipeline(c, entry, &format!("{head}{body}"), entry)
}

/// A norm's scale: the file holds `w` of `1 + w`.
fn ones(c: &Ctx, w: &[f32]) -> wgpu::Buffer {
    zi::sbuf_init(c, bytemuck::cast_slice(&w.iter().map(|v| v + 1.0).collect::<Vec<f32>>()), "d3_n")
}

impl Tower {
    pub fn new(w: &TowerIn) -> Result<Self, String> {
        let c = super::ctx().ok_or("no wgpu device")?;
        let d = w.hidden;
        if !d.is_multiple_of(256) || d > 2048 {
            return Err(format!("a tower of width {d}"));
        }
        let lim = c.device.limits();
        if lim.max_storage_buffers_per_shader_stage < 8 || lim.max_compute_invocations_per_workgroup < 256 || lim.max_compute_workgroup_storage_size < 16384 {
            return Err("the device's limits".into());
        }
        let words = w.layers.iter().map(|l| l.hidden_proj.len() + l.table.len() + l.head.as_ref().map_or(0, Vec::len)).sum::<usize>() + w.embed_proj.len() + w.main_head.len();
        let bytes = 2 * words as u64;
        if super::resident_bytes() + bytes > c.vram_budget {
            return Err("no room on the card for its tables".into());
        }
        let f16 = |v: &[u16]| zi::sbuf_init(c, bytemuck::cast_slice(v), "d3_w");
        let one = |v: &[f32]| ones(c, v);
        let layers: Vec<Layer> = w
            .layers
            .iter()
            .map(|l| Layer { hnorm: one(&l.hnorm), final_norm: one(&l.final_norm), hidden_proj: f16(&l.hidden_proj), table: f16(&l.table), head: l.head.as_ref().map(|h| (f16(h), h.len() / d)) })
            .collect();
        let n = layers.len();
        c.resident.fetch_add(bytes, Ordering::Relaxed);
        Ok(Self {
            d,
            enorm: one(&w.enorm),
            embed_proj: f16(&w.embed_proj),
            main_head: (f16(&w.main_head), w.main_head.len() / d),
            h0: zi::sbuf(c, (d * 4) as u64, "d3_h0"),
            own: zi::sbuf(c, (d * 4) as u64, "d3_own"),
            codes: zi::sbuf(c, (n * 4) as u64, "d3_codes"),
            back: c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("d3_back"), size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            frame: c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("d3_frame"), size: (F_WORDS * 4) as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            layers,
            bytes,
            seq: None,
        })
    }

    /// The next frame's prompt is another one.
    pub fn restart(&mut self) {
        if let Some(s) = &mut self.seq {
            s.rows = usize::MAX;
        }
    }

    fn shared(&self) -> usize {
        self.layers.iter().take_while(|l| l.head.is_none()).count()
    }

    /// As `gpu_cuda::drama3::Tower::frame`; `hint` rows are made room for.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, blocks: &[Block], g: &Geometry, h0: &[f32], own: &[f32], params: &[f32; PARAMS], position: usize, hint: usize) -> Result<Vec<i32>, bool> {
        let c = super::ctx().ok_or(false)?;
        let d = self.d;
        let fits = g.hd == HD && g.nkv > 0 && g.nh.is_multiple_of(g.nkv) && g.nh * HD <= 65536 && g.rd == g.invf.len() * 2 && g.invf.len() <= 128;
        if blocks.len() != self.layers.len() || h0.len() != d || own.len() != d || !fits {
            return Err(false);
        }
        // before a frame has run, the layers' own caches hold every row
        let begun = self.seq.as_ref().is_some_and(|s| s.rows == position);
        let no = |e: String| {
            tracing::warn!("wgpu: Drama 3's tower stays off the card's kernels: {e}");
            begun
        };
        if !begun {
            self.take_over(c, blocks, g, position, hint).map_err(no)?;
        } else if self.seq.as_ref().is_some_and(|s| s.cap <= position) {
            self.record(c, blocks, g, hint.max(position + 1), position).map_err(no)?;
        }
        let shared = self.shared();
        let seq = self.seq.as_mut().ok_or(false)?;
        let mut f = vec![0u32; F_WORDS];
        let blocks_n = (position + 1).div_ceil(ROWS) as u32;
        f[..3].copy_from_slice(&[position as u32, position as u32 + 1, blocks_n]);
        for (i, &w) in g.invf.iter().enumerate() {
            let (s, co) = (position as f32 * w).sin_cos();
            (f[4 + 2 * i], f[5 + 2 * i]) = (s.to_bits(), co.to_bits());
        }
        f[4 + 4 * 64..][..PARAMS].iter_mut().zip(params).for_each(|(a, b)| *a = b.to_bits());
        let _op = c.op_gate.enter();
        c.queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&f));
        c.queue.write_buffer(&self.h0, 0, bytemuck::cast_slice(h0));
        c.queue.write_buffer(&self.own, 0, bytemuck::cast_slice(own));
        let mut enc = c.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for s in &seq.steps {
                pass.set_pipeline(&s.pipe);
                pass.set_bind_group(0, &s.bind, &[]);
                match s.grid {
                    Grid::To(n) => pass.dispatch_workgroups(n, 1, 1),
                    Grid::Attend => pass.dispatch_workgroups(g.nh as u32, blocks_n, 1),
                }
            }
        }
        let n = self.layers.len() - shared + 1;
        enc.copy_buffer_to_buffer(&self.codes, 0, &self.back, 0, (n * 4) as u64);
        c.queue.submit(Some(enc.finish()));
        let slice = self.back.slice(..(n * 4) as u64);
        let ok = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = ok.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| done.store(r.is_ok(), Ordering::Release));
        zi::wait(c);
        if !ok.load(Ordering::Acquire) {
            tracing::error!("wgpu: Drama 3's tower: the codes did not come back");
            return Err(true);
        }
        let codes = bytemuck::pod_collect_to_vec(&slice.get_mapped_range().map_err(|_| true)?[..]);
        self.back.unmap();
        seq.rows = position + 1;
        Ok(codes)
    }

    /// The prompt's `rows` K/V rows out of the layers' caches.
    fn take_over(&mut self, c: &'static Ctx, blocks: &[Block], g: &Geometry, rows: usize, hint: usize) -> Result<(), String> {
        let wide = g.nkv * HD;
        let mut all = Vec::with_capacity(blocks.len());
        for b in blocks {
            if rows == 0 {
                break;
            }
            let GraphAttn::Full { cpu_k, cpu_v, cpu_base, .. } = &b.layer.attn else { return Err("a layer without attention".into()) };
            let host = *cpu_base == 0 && cpu_k.len() == g.nkv && cpu_k.iter().chain(cpu_v.iter()).all(|h| h.len() == rows * HD);
            let turned = |h: &[Vec<f32>]| -> Vec<f32> { (0..rows).flat_map(|r| h.iter().flat_map(move |k| k[r * HD..(r + 1) * HD].iter().copied())).collect() };
            let kv = match crate::gpu::graph_kv_pull_host(b.kv_id, 0, 0, rows, g.nkv, HD) {
                Some((k, v, 0)) => (k, v),
                _ if host => (turned(cpu_k), turned(cpu_v)),
                _ => return Err("the prompt's K/V rows are not at hand".into()),
            };
            if kv.0.len() != rows * wide || kv.1.len() != rows * wide {
                return Err("K/V rows of another shape".into());
            }
            all.push(kv);
        }
        if self.seq.as_ref().is_none_or(|s| s.cap < hint) {
            self.record(c, blocks, g, hint, 0)?;
        }
        let seq = self.seq.as_mut().ok_or("no sequence")?;
        for ((k, v), (kb, vb)) in all.iter().zip(&seq.kv) {
            for (x, b) in [(k, kb), (v, vb)] {
                let h: Vec<u16> = x.iter().map(|&v| cortiq_core::quant::f32_to_f16(v)).collect();
                c.queue.write_buffer(b, 0, bytemuck::cast_slice(&h));
            }
        }
        seq.rows = rows;
        Ok(())
    }

    /// Room for `need` rows, the `keep` there are copied, and the frame's
    /// steps bound to it.
    fn record(&mut self, c: &'static Ctx, blocks: &[Block], g: &Geometry, need: usize, keep: usize) -> Result<(), String> {
        let cap = need.next_multiple_of(ROWS * 4);
        let row = (g.nkv * HD * 2) as u64;
        if cap as u64 * row > c.device.limits().max_storage_buffer_binding_size {
            return Err(format!("{cap} rows in one buffer"));
        }
        let _op = c.op_gate.enter();
        let oom = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let bad = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let kv: Vec<_> = blocks.iter().map(|_| (zi::sbuf(c, cap as u64 * row, "d3_k"), zi::sbuf(c, cap as u64 * row, "d3_v"))).collect();
        if let Some(old) = self.seq.as_ref().filter(|_| keep > 0) {
            let mut enc = c.device.create_command_encoder(&Default::default());
            for ((k, v), (ok, ov)) in kv.iter().zip(&old.kv) {
                enc.copy_buffer_to_buffer(ok, 0, k, 0, keep as u64 * row);
                enc.copy_buffer_to_buffer(ov, 0, v, 0, keep as u64 * row);
            }
            c.queue.submit(Some(enc.finish()));
        }
        let steps = self.steps(c, blocks, g, &kv, cap);
        if let Some(e) = [pollster::block_on(bad.pop()), pollster::block_on(oom.pop())].into_iter().flatten().next() {
            return Err(e.to_string());
        }
        self.seq = Some(Seq { kv, cap, rows: keep, steps: steps? });
        Ok(())
    }

    fn steps(&self, c: &'static Ctx, blocks: &[Block], g: &Geometry, kv: &[(wgpu::Buffer, wgpu::Buffer)], cap: usize) -> Result<Vec<Step>, String> {
        let d = self.d;
        let widest = blocks.iter().map(|b| if let GraphFfn::Dense { gate, .. } = &b.layer.ffn { b.model.tensors[gate.idx].shape[0] } else { 0 }).max().unwrap_or(0);
        let buf = |n: usize, what: &str| zi::sbuf(c, (n * 4) as u64, what);
        // `nul` and `nul2` stand in for what a kernel does not read
        let (nul, nul2) = (buf(4, "d3_nul"), buf(4, "d3_nul2"));
        let (h, n, a, x, t, e) = (buf(d, "d3_h"), buf(d, "d3_x"), buf(d, "d3_a"), buf(d, "d3_x"), buf(d, "d3_t"), buf(d, "d3_e"));
        let (qr, kr, vr, q, ao, o) = (buf(g.nh * HD * 2, "d3_qr"), buf(g.nkv * HD, "d3_kr"), buf(g.nkv * HD, "d3_vr"), buf(g.nh * HD, "d3_q"), buf(g.nh * HD, "d3_ao"), buf(d, "d3_o"));
        let (gate, up) = (buf(widest, "d3_g"), buf(widest, "d3_u"));
        let part = buf(g.nh * cap.div_ceil(ROWS) * 65 * 4, "d3_part");
        let logits = buf(self.layers.iter().filter_map(|l| l.head.as_ref()).map(|h| h.1).max().unwrap_or(1).max(self.main_head.1), "d3_logits");
        let geo = zi::ubuf(c, &[g.nh as u32, g.nkv as u32, g.invf.len() as u32, 0, g.scale.to_bits(), g.eps.to_bits(), 0, 0]);
        let mut steps = Vec::new();
        let mut step = |entry: &str, section: &str, bufs: &[&wgpu::Buffer], grid: Grid| -> Result<(), String> {
            let pipe = pipe(c, entry, section).ok_or_else(|| format!("no kernel {entry}"))?;
            let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| bind_buf(i as u32, b)).collect();
            let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("d3"), layout: &pipe.get_bind_group_layout(0), entries: &entries });
            steps.push(Step { pipe, bind, grid });
            Ok(())
        };
        let num = |rows: usize, cols: usize, slot: usize, flags: u32| zi::ubuf(c, &[rows as u32, cols as u32, slot as u32, flags]);
        let groups = |rows: usize| Grid::To(rows.div_ceil(64) as u32);
        // (flags of `d3_mv16`: 1 adds a vector, 2 a table's row)
        macro_rules! mv16 {
            ($w:expr, $x:expr, $rows:expr, $add:expr, $table:expr, $slot:expr, $flags:expr, $y:expr) => {
                step("d3_mv16", "mv16", &[$w, $x, $add, $table, &self.codes, $y, &num($rows, d, $slot, $flags)], groups($rows))
            };
        }
        macro_rules! norm {
            ($h:expr, $add:expr, $w:expr, $y:expr) => {
                step("d3_norm", "norm", &[$h, $add.unwrap_or(&nul), $w, $y, &num(1, d, 0, $add.is_some() as u32), &geo], Grid::To(1))
            };
        }
        let none = None::<&wgpu::Buffer>;
        let shared = self.shared();
        mv16!(&self.main_head.0, &self.h0, self.main_head.1, &nul, &nul2, 0, 0, &logits)?;
        step("d3_pick", "pick", &[&logits, &self.codes, &num(self.main_head.1, 0, 0, 0), &self.frame], Grid::To(1))?;
        step("d3_first", "first", &[&self.layers[0].table, &self.codes, &self.own, &e, &num(1, d, 0, 0)], Grid::To(1))?;
        norm!(&e, none, &self.enorm, &a)?;
        mv16!(&self.embed_proj, &a, d, &nul, &nul2, 0, 0, &t)?;
        norm!(&self.h0, none, &self.layers[0].hnorm, &x)?;
        mv16!(&self.layers[0].hidden_proj, &x, d, &t, &nul2, 0, 1, &h)?;
        for (l, (b, (kc, vc))) in blocks.iter().zip(kv).enumerate() {
            let mat = |w: &GraphW, rows: Option<usize>, cols: usize| -> Result<(wgpu::Buffer, usize), String> {
                let t = &b.model.tensors[w.idx];
                let r = t.shape[0];
                if w.kind != Q8_2F || w.affine || t.shape[1] != cols || rows.is_some_and(|n| n != r) || !cols.is_multiple_of(256) || !(r + cols).is_multiple_of(8) || !r.is_multiple_of(2) {
                    return Err(format!("{} is no q8_2f matrix these kernels read", t.name));
                }
                Ok((super::weight_buffer_l(c, (b.model.uid() as usize, w.idx), b.model.entry_bytes(t), l as u16).ok_or("no room on the card for its blocks")?, r))
            };
            let GraphAttn::Full { wq, wk, wv, wo, q_norm: Some(qn), k_norm: Some(kn), late_qk_norm: false, bias: None, output_gate: true, geom: None, head_gate: None, .. } = &b.layer.attn else {
                return Err("an attention these kernels have no arm for".into());
            };
            let GraphFfn::Dense { gate: wg, up: wu, down: wd, act: GraphAct::Silu, limit, hot: None } = &b.layer.ffn else {
                return Err("a feed-forward these kernels have no arm for".into());
            };
            if *limit != 0.0 || qn.len() != HD || kn.len() != HD || b.layer.input_norm.len() != d || b.layer.post_norm.len() != d {
                return Err("a block of another shape".into());
            }
            let (bq, rq) = mat(wq, Some(g.nh * HD * 2), d)?;
            let (bk, rk) = mat(wk, Some(g.nkv * HD), d)?;
            let (bv, rv) = mat(wv, Some(g.nkv * HD), d)?;
            let (bo, _) = mat(wo, Some(d), g.nh * HD)?;
            let (bg, wide) = mat(wg, None, d)?;
            let (bu, _) = mat(wu, Some(wide), d)?;
            let (bd, _) = mat(wd, Some(d), wide)?;
            macro_rules! mv8 {
                ($w:expr, $x:expr, $x2:expr, $rows:expr, $cols:expr, $y:expr) => {
                    step("d3_mv8", "mv8", &[$w, $x, $x2.unwrap_or(&nul), $y, &num($rows, $cols, 0, $x2.is_some() as u32)], groups($rows))
                };
            }
            norm!(&h, none, &ones(c, b.layer.input_norm), &n)?;
            mv8!(&bq, &n, none, rq, d, &qr)?;
            mv8!(&bk, &n, none, rk, d, &kr)?;
            mv8!(&bv, &n, none, rv, d, &vr)?;
            step("d3_qk", "qk", &[&qr, &kr, &vr, &ones(c, qn), &ones(c, kn), &q, kc, vc, &self.frame, &geo], Grid::To((g.nh + g.nkv) as u32))?;
            step("d3_attend", "attend", &[&q, kc, vc, &part, &self.frame, &geo], Grid::Attend)?;
            step("d3_join", "join", &[&part, &qr, &ao, &self.frame], Grid::To(g.nh as u32))?;
            mv8!(&bo, &ao, none, d, g.nh * HD, &o)?;
            norm!(&h, Some(&o), &ones(c, b.layer.post_norm), &n)?;
            mv8!(&bg, &n, none, wide, d, &gate)?;
            mv8!(&bu, &n, none, wide, d, &up)?;
            mv8!(&bd, &gate, Some(&up), d, wide, &o)?;
            norm!(&h, Some(&o), &self.layers[l].final_norm, &a)?;
            if let Some((w, rows)) = &self.layers[l].head {
                mv16!(w, &a, *rows, &nul, &nul2, 0, 0, &logits)?;
                step("d3_pick", "pick", &[&logits, &self.codes, &num(*rows, 0, l - shared + 1, 0), &self.frame], Grid::To(1))?;
            }
            if let Some(next) = self.layers.get(l + 1) {
                // (the end of speech reads row 0: its frame is not used)
                norm!(&a, none, &next.hnorm, &x)?;
                mv16!(&next.hidden_proj, &x, d, &nul, &next.table, (l + 1).saturating_sub(shared), 2, &h)?;
            }
        }
        Ok(steps)
    }
}

impl Drop for Tower {
    fn drop(&mut self) {
        if let Some(c) = super::ctx() {
            c.resident.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

//! Kandinsky ImageSR on wgpu/Vulkan: a tile's forward as one resident program
//! on the Kandinsky S2V kernels (`s2v.rs`: the in-place q/k norm with the
//! rotation, the codecs' expansion) and the Z-Image ones (`zi_mm`,
//! `zi_flash`). The container's quantized bytes stay on the card and a block's
//! f16 planes are expanded right before it runs, in the same command stream.
//! Per block: `expand · qkv GEMM · bias + norm + rotation · flash · O GEMM ·
//! row op (residual, the next LayerNorm and its modulation) · w1 GEMM with the
//! GELU · w2 GEMM · row op`. `CMF_KSR_WGPU=0` keeps the host path,
//! `CMF_KSR_CLASS=1` times the classes of two blocks.

use super::Ctx;
use super::s2v::{Disp, NORM_SRC, Op, RawT, args, encode_ops, raw_block};
use super::zimage::{Epi, MmCfg, bg, default_cfg, default_flash, flash_calls, mm_call, pad_rows, pipeline, sbuf, sbuf_init, ubuf, wait, zctx};
use crate::gpu::{KsrPrepareArgs, KsrStepper};
use crate::ksr::{HEAD_DIM, MODS, RMS_EPS};

const ROW_SRC: &str = r#"
struct RP { h: u32, mode: u32, g: u32, c: u32, sc: u32, sh: u32, eps: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> br: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> xn: array<u32>;
@group(0) @binding(3) var<storage, read> mods: array<f32>;
@group(0) @binding(4) var<uniform> rp: RP;
var<workgroup> red: array<f32, 256>;

fn wsum(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
    workgroupBarrier();
    st = st >> 1u;
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Modes: 1 x += g·br, 2 and + c, 4 xn = f16(LN(x) · sc + sh), 8 x = br + c.
// One workgroup per row; each of the 256 threads owns up to 8 column pairs.
@compute @workgroup_size(256)
fn ksr_row(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wid.x;
  let base = row * rp.h;
  let np = rp.h / 512u;
  var xv: array<vec2<f32>, 8>;
  for (var j = 0u; j < np; j = j + 1u) {
    let c = 2u * (lid + j * 256u);
    var o = vec2<f32>(x[base + c], x[base + c + 1u]);
    if ((rp.mode & 8u) != 0u) {
      o = vec2<f32>(br[base + c] + mods[rp.c + c], br[base + c + 1u] + mods[rp.c + c + 1u]);
    }
    if ((rp.mode & 1u) != 0u) {
      o = o + vec2<f32>(mods[rp.g + c], mods[rp.g + c + 1u]) * vec2<f32>(br[base + c], br[base + c + 1u]);
    }
    if ((rp.mode & 2u) != 0u) { o = o + vec2<f32>(mods[rp.c + c], mods[rp.c + c + 1u]); }
    if ((rp.mode & 11u) != 0u) {
      x[base + c] = o.x;
      x[base + c + 1u] = o.y;
    }
    xv[j] = o;
  }
  if ((rp.mode & 4u) == 0u) { return; }
  var s = 0.0;
  for (var j = 0u; j < np; j = j + 1u) { s = s + xv[j].x + xv[j].y; }
  let mean = wsum(s, lid) / f32(rp.h);
  var v = 0.0;
  for (var j = 0u; j < np; j = j + 1u) { let d = xv[j] - vec2<f32>(mean); v = v + dot(d, d); }
  let inv = inverseSqrt(wsum(v, lid) / f32(rp.h) + rp.eps);
  for (var j = 0u; j < np; j = j + 1u) {
    let c = 2u * (lid + j * 256u);
    let y = (xv[j] - vec2<f32>(mean)) * inv * vec2<f32>(mods[rp.sc + c], mods[rp.sc + c + 1u]) + vec2<f32>(mods[rp.sh + c], mods[rp.sh + c + 1u]);
    xn[(base + c) / 2u] = pack2x16float(y);
  }
}
"#;

/// f16 range guard of the feed-forward's middle, as log2 of the divisor.
const HID_SHIFT: i32 = 4;

pub struct KsrDev {
    c: &'static Ctx,
    /// every block's expansion and operations, in order
    prog: Vec<Vec<Op>>,
    embed: Vec<Op>,
    fin: Vec<Op>,
    _raw: Vec<wgpu::Buffer>,
    tok: wgpu::Buffer,
    out: wgpu::Buffer,
    stage: wgpu::Buffer,
    out_b: Vec<f32>,
    n: usize,
}

unsafe impl Send for KsrDev {}

fn decline(why: &str) -> Option<KsrDev> {
    eprintln!("upscale: no Vulkan program ({why}); the transformer runs on the CPU");
    None
}

/// A tile's device program, or `None` to run on the host.
pub fn prepare(a: &KsrPrepareArgs<'_>) -> Option<KsrDev> {
    if std::env::var("CMF_KSR_WGPU").as_deref() == Ok("0") {
        return None;
    }
    let c = zctx()?;
    let (n, h, inner, ff) = (a.n, a.dim, a.inner, a.ff);
    let nh = inner / HEAD_DIM;
    if !n.is_multiple_of(256) || n > 65_535 || !h.is_multiple_of(512) || h > 4096 {
        return decline("a geometry outside its kernels");
    }
    let mp = pad_rows(n);
    let acts = (mp * (h * (4 + 2 + 4) + inner * 8 + ff * 2) + (3 * inner * h + h * ff) * 2) as u64;
    let raw_total: u64 = a.blocks.iter().flat_map(|b| b.w).map(|ix| a.model.entry_bytes(&a.model.tensors[ix]).len() as u64).sum();
    let budget = crate::gpu::vram_budget();
    if budget > 0 && acts + raw_total > budget {
        return decline("the memory ceiling");
    }
    // activations and the planes a block expands into
    let x = sbuf(c, (mp * h * 4) as u64, "ksr_x");
    let xn = sbuf(c, (mp * h * 2) as u64, "ksr_xn");
    let qkv = sbuf(c, (mp * 3 * inner * 2) as u64, "ksr_qkv");
    let att = sbuf(c, (mp * inner * 2) as u64, "ksr_att");
    let br = sbuf(c, (mp * h * 4) as u64, "ksr_br");
    let hid = sbuf(c, (mp * ff * 2) as u64, "ksr_hid");
    let rc = sbuf_init(c, bytemuck::cast_slice(a.rope.0), "ksr_rc");
    let rs = sbuf_init(c, bytemuck::cast_slice(a.rope.1), "ksr_rs");
    let p_qkv = sbuf(c, (3 * inner * h * 2) as u64, "ksr_p_qkv");
    let p_o = sbuf(c, (h * inner * 2) as u64, "ksr_p_o");
    let p_w1 = sbuf(c, (ff * h * 2) as u64, "ksr_p_w1");
    let p_w2 = sbuf(c, (h * ff * 2) as u64, "ksr_p_w2");
    // parameters: the modulation, the output layer's, the embedder's bias,
    // then each block's biases and norms
    let mut aux: Vec<f32> = a.mods.to_vec();
    let mut put = |v: &[f32]| -> u32 {
        let at = aux.len() as u32;
        aux.extend_from_slice(v);
        at
    };
    let o_fin = put(a.fin);
    let o_emb_b = put(a.embed.1);
    let blk: Vec<[u32; 5]> = a.blocks.iter().map(|b| [put(b.b[0]), put(b.b[1]), put(b.b[2]), put(b.qn), put(b.kn)]).collect();
    let aux = sbuf_init(c, bytemuck::cast_slice(&aux), "ksr_aux");
    let row = pipeline(c, "ksr_row", ROW_SRC, "ksr_row")?;
    let norm = pipeline(c, "s2v_norm", NORM_SRC, "s2v_norm")?;
    let row_op = |mode: u32, g: u32, cc: u32, sc: u32, sh: u32| -> Op {
        let u = ubuf(c, &[h as u32, mode, g, cc, sc, sh, 1e-5f32.to_bits(), 0]);
        let b = bg(c, &row, &[&br, &x, &xn, &aux, &u]);
        Op::D(Disp { name: "row", pipe: row.clone(), bg: b, grid: (n as u32, 1, 1) })
    };
    let norm_op = |col: usize, flags: u32, w: u32, b_off: u32| -> Op {
        let u = ubuf(c, &[(3 * inner) as u32, col as u32, flags, w, b_off, RMS_EPS.to_bits(), 1f32.to_bits(), n as u32]);
        let b = bg(c, &norm, &[&qkv, &aux, &rc, &rs, &u]);
        Op::D(Disp { name: "norm", pipe: norm.clone(), bg: b, grid: (nh as u32, n as u32, 1) })
    };
    let tall = |epi: Epi| -> MmCfg {
        let g = MmCfg::new(256, 128, 32, 4, 2, epi);
        if g.valid() { g } else { default_cfg(epi) }
    };
    let mm = |cfg: MmCfg, nn: usize, k: usize, sc: f32, plane: &wgpu::Buffer, act: &wgpu::Buffer, out: &wgpu::Buffer| -> Option<Op> {
        Some(Op::M(mm_call(c, cfg, &args(n, nn, k, nn, sc), plane, act, out)?))
    };
    let hid = &hid;
    let hid_sc = (HID_SHIFT as f32).exp2();
    let planes = [&p_qkv, &p_o, &p_w1, &p_w2];
    let (mut prog, mut raw) = (Vec::with_capacity(a.blocks.len()), Vec::with_capacity(a.blocks.len()));
    for (i, (b, off)) in a.blocks.iter().zip(&blk).enumerate() {
        let [q, k, v, o, w1, w2] = b.w;
        let items = [
            RawT { idx: q, rows: inner, cols: h, plane: 0, row0: 0 },
            RawT { idx: k, rows: inner, cols: h, plane: 0, row0: inner },
            RawT { idx: v, rows: inner, cols: h, plane: 0, row0: 2 * inner },
            RawT { idx: o, rows: h, cols: inner, plane: 1, row0: 0 },
            RawT { idx: w1, rows: ff, cols: h, plane: 2, row0: 0 },
            RawT { idx: w2, rows: h, cols: ff, plane: 3, row0: 0 },
        ];
        let Some((rb, mut ops)) = raw_block(c, a.model, &items, &planes) else {
            return decline("a weight of another codec or shape");
        };
        raw.push(rb);
        let m = |b: usize, k: usize| ((b * MODS + k) * h) as u32;
        if i == 0 {
            ops.push(row_op(4, 0, 0, m(0, 0), m(0, 1)));
        }
        ops.push(mm(tall(Epi::F16), 3 * inner, h, 1.0, &p_qkv, &xn, &qkv)?);
        ops.push(norm_op(0, 3, off[3], off[0]));
        ops.push(norm_op(inner, 3, off[4], off[1]));
        ops.push(norm_op(2 * inner, 0, 0, off[2]));
        for f in flash_calls(c, default_flash(), nh, &qkv, &att, &[(0, n)])? {
            ops.push(Op::F(f));
        }
        ops.push(mm(default_cfg(Epi::F32), h, inner, 1.0, &p_o, &att, &br)?);
        ops.push(row_op(1 | 2 | 4, m(i, 2), m(i, 3), m(i, 4), m(i, 5)));
        ops.push(mm(default_cfg(Epi::Gelu), ff, h, 1.0 / hid_sc, &p_w1, &xn, hid)?);
        ops.push(mm(tall(Epi::F32), h, ff, hid_sc, &p_w2, hid, &br)?);
        let (sc, sh) = if i + 1 < a.blocks.len() { (m(i + 1, 0), m(i + 1, 1)) } else { (o_fin, o_fin + h as u32) };
        ops.push(row_op(1 | 4, m(i, 6), 0, sc, sh));
        prog.push(ops);
    }
    let f16s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| cortiq_core::quant::f32_to_f16(*x).to_le_bytes()).collect() };
    let p_emb = sbuf_init(c, &f16s(a.embed.0), "ksr_emb");
    let tok = sbuf(c, (mp * 64 * 2) as u64, "ksr_tok");
    let embed = vec![mm(default_cfg(Epi::F32), h, 64, 1.0, &p_emb, &tok, &br)?, row_op(8, 0, o_emb_b, 0, 0)];
    let mut head = a.out.0.to_vec();
    head.resize(128 * h, 0.0);
    let p_head = sbuf_init(c, &f16s(&head), "ksr_head");
    let out = sbuf(c, (mp * 128 * 4) as u64, "ksr_out");
    let fin = vec![mm(default_cfg(Epi::F32), 128, h, 1.0, &p_head, &xn, &out)?];
    let stage = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ksr_stage"),
        size: (n * 128 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    Some(KsrDev { c, prog, embed, fin, _raw: raw, tok, out, stage, out_b: a.out.1.to_vec(), n })
}

impl KsrDev {
    /// Times every class of operation of two blocks, one submission each.
    fn class_profile(&self) {
        let mut by: std::collections::BTreeMap<String, f64> = Default::default();
        for ops in self.prog.iter().skip(1).take(2) {
            for op in ops {
                let mut t = 0.0;
                for _ in 0..2 {
                    let t0 = std::time::Instant::now();
                    self.c.queue.submit(Some(encode_ops(self.c, &[std::slice::from_ref(op)])));
                    wait(self.c);
                    t = t0.elapsed().as_secs_f64();
                }
                *by.entry(op.class()).or_default() += t;
            }
        }
        for (k, v) in &by {
            eprintln!("  {k:<22} {:>8.2} ms a block", v * 5e2);
        }
    }
}

impl KsrStepper for KsrDev {
    fn step(&mut self, tok: &[f32]) -> Result<Vec<f32>, String> {
        let (c, n) = (self.c, self.n);
        if tok.len() != n * 64 {
            return Err("tokens of the wrong size".into());
        }
        let packed: Vec<u8> = tok.iter().flat_map(|v| cortiq_core::quant::f32_to_f16(*v).to_le_bytes()).collect();
        c.queue.write_buffer(&self.tok, 0, &packed);
        if std::env::var("CMF_KSR_CLASS").is_ok() {
            self.class_profile();
        }
        let mut lists: Vec<&[Op]> = vec![&self.embed];
        lists.extend(self.prog.iter().map(|v| v.as_slice()));
        lists.push(&self.fin);
        // a few submissions: one long one would trip a display's watchdog
        for part in lists.chunks(8) {
            c.queue.submit(Some(encode_ops(c, part)));
        }
        let bytes = (n * 128 * 4) as u64;
        let mut enc = c.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.out, 0, &self.stage, 0, bytes);
        c.queue.submit(Some(enc.finish()));
        let slice = self.stage.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        let mapped = slice.get_mapped_range().map_err(|e| format!("ksr readback: {e:?}"))?;
        let raw: &[f32] = bytemuck::cast_slice(&mapped);
        let mut y = vec![0f32; n * 64];
        for (r, o) in y.chunks_mut(64).enumerate() {
            for (i, v) in o.iter_mut().enumerate() {
                *v = raw[r * 128 + i] + self.out_b[i];
            }
        }
        drop(mapped);
        self.stage.unmap();
        if y.iter().any(|v| !v.is_finite()) {
            return Err("the forward produced a value that is not finite".into());
        }
        Ok(y)
    }
}

//! The convolutions of a DAC waveform decoder or encoder on wgpu
//! (`gpu::dac_chain`): `qwen3_tts::DacOp`s over `[T][channels]` rows, f32,
//! the rows up once and back once. One kernel does a causal convolution, a
//! strided one and a transposed one: a tile of 16 rows by 16 channels gathers
//! its taps 16 values at a time into shared memory, so a weight and an input
//! are read once a tile. No feature beyond the base ones is asked for.
//!
//! `CMF_DAC_WGPU=0` keeps the host path.

use super::zimage as zi;
use super::{Ctx, bind_buf};
use crate::qwen3_tts::DacOp;
use std::collections::HashMap;

/// `y[t * out_mul + phase][o] = bias[o] + sum over j, i of
/// x[t * x_mul + j * x_step + x_off][i] * w[o][phase + j * w_mul][i]`;
/// rows of x before the first or past the last are zeros.
const CONV: &str = r#"
struct P { t: u32, co: u32, ci: u32, taps: u32, k: u32, rows_in: i32, x_mul: i32, x_step: i32, x_off: i32, w_mul: u32, out_mul: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> xs: array<vec4<f32>, 64>;
var<workgroup> ws: array<vec4<f32>, 64>;

fn xat(t: u32, n: u32) -> f32 {
  if (n >= p.taps * p.ci || t >= p.t) { return 0.0; }
  let r = i32(t) * p.x_mul + i32(n / p.ci) * p.x_step + p.x_off;
  if (r < 0 || r >= p.rows_in) { return 0.0; }
  return x[u32(r) * p.ci + n % p.ci];
}
fn wat(o: u32, n: u32, phase: u32) -> f32 {
  if (n >= p.taps * p.ci || o >= p.co) { return 0.0; }
  return w[(o * p.k + phase + (n / p.ci) * p.w_mul) * p.ci + n % p.ci];
}

@compute @workgroup_size(256)
fn dac_conv(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let r = l >> 4u;
  let c = l & 15u;
  let t0 = g.x * 16u;
  let o0 = g.y * 16u;
  var s = 0.0;
  let total = p.taps * p.ci;
  for (var n0 = 0u; n0 < total; n0 = n0 + 16u) {
    if (l < 64u) {
      let row = l >> 2u;
      let n = n0 + (l & 3u) * 4u;
      xs[l] = vec4<f32>(xat(t0 + row, n), xat(t0 + row, n + 1u), xat(t0 + row, n + 2u), xat(t0 + row, n + 3u));
    } else if (l < 128u) {
      let row = (l - 64u) >> 2u;
      let n = n0 + (l & 3u) * 4u;
      ws[l - 64u] = vec4<f32>(wat(o0 + row, n, g.z), wat(o0 + row, n + 1u, g.z), wat(o0 + row, n + 2u, g.z), wat(o0 + row, n + 3u, g.z));
    }
    workgroupBarrier();
    s = s + dot(xs[r * 4u], ws[c * 4u]) + dot(xs[r * 4u + 1u], ws[c * 4u + 1u]) + dot(xs[r * 4u + 2u], ws[c * 4u + 2u]) + dot(xs[r * 4u + 3u], ws[c * 4u + 3u]);
    workgroupBarrier();
  }
  let t = t0 + r;
  let o = o0 + c;
  if (t < p.t && o < p.co) { y[(t * p.out_mul + g.z) * p.co + o] = s + b[o]; }
}
"#;

/// `x + sin^2(a x) * inv_b`, or `x + y` in place (`dac_add`).
const POINT: &str = r#"
struct P { n: u32, c: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> ib: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

@compute @workgroup_size(256)
fn dac_snake(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x + g.y * 16776960u;
  if (i >= p.n) { return; }
  let v = x[i];
  let q = sin(a[i % p.c] * v);
  x[i] = v + q * q * ib[i % p.c];
}
"#;

const ADD: &str = r#"
struct P { n: u32, c: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn dac_add(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x + g.y * 16776960u;
  if (i < p.n) { x[i] = x[i] + k[i]; }
}
"#;

/// Workgroups of 256 over `n` values; x holds 65535 of them.
fn line(n: usize) -> (u32, u32, u32) {
    let g = (n as u32).div_ceil(256).max(1);
    (g.min(65535), g.div_ceil(65535), 1)
}

/// `ops` over each of `parts` (`[t][c]`); `None`: the host runs them.
pub(crate) fn dac_chain(ops: &[DacOp<'_>], parts: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
    if std::env::var("CMF_DAC_WGPU").as_deref() == Ok("0") {
        return None;
    }
    let c = super::ctx()?;
    let cin = ops.iter().find_map(|op| if let DacOp::Conv(v, _) = op { Some(v.parts().2) } else { None })?;
    // the widest rows of the chain
    let longest = parts.iter().map(|p| p.len()).max()?;
    let (mut rows, mut width) = (longest / cin, longest);
    for op in ops {
        match op {
            DacOp::Conv(v, s) => {
                rows = rows.div_ceil(*s);
                width = width.max(rows * v.parts().3);
            }
            DacOp::ConvT(v) => {
                let (_, _, _, cout, k, s) = v.parts();
                if !k.is_multiple_of(s) {
                    return None;
                }
                rows *= s;
                width = width.max(rows * cout);
            }
            _ => (),
        }
    }
    let lim = c.device.limits();
    if (width * 4) as u64 > lim.max_storage_buffer_binding_size.min(lim.max_buffer_size) || super::resident_bytes() + (width * 16) as u64 > c.vram_budget {
        return None;
    }
    let _op = c.op_gate.enter();
    let sc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let sv = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut chain = Chain { c, held: HashMap::new(), cur: zi::sbuf(c, (width * 4) as u64, "dac_a"), other: zi::sbuf(c, (width * 4) as u64, "dac_b"), kept: zi::sbuf(c, (width * 4) as u64, "dac_k") };
    let out = parts.iter().map(|x| chain.run(ops, x, cin)).collect::<Option<Vec<_>>>();
    let bad = [pollster::block_on(sv.pop()), pollster::block_on(sc.pop())];
    if let Some(e) = bad.into_iter().flatten().next() {
        tracing::warn!("wgpu: the speech codec stays on the host: {e}");
        return None;
    }
    out
}

struct Chain<'a> {
    c: &'a Ctx,
    /// weights on the card, by the host slice's address
    held: HashMap<usize, wgpu::Buffer>,
    cur: wgpu::Buffer,
    other: wgpu::Buffer,
    kept: wgpu::Buffer,
}

impl Chain<'_> {
    fn put(&mut self, v: &[f32]) -> wgpu::Buffer {
        let c = self.c;
        self.held.entry(v.as_ptr() as usize).or_insert_with(|| zi::sbuf_init(c, bytemuck::cast_slice(v), "dac_w")).clone()
    }

    /// One dispatch, submitted at once: a decode is seconds of work on a
    /// small card, and a driver ends a command buffer that takes too long.
    fn go(&self, key: &str, src: &str, bufs: &[&wgpu::Buffer], words: &[u32], grid: (u32, u32, u32)) -> Option<()> {
        let c = self.c;
        let pipe = zi::pipeline(c, key, src, key)?;
        let u = zi::ubuf(c, words);
        let mut entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| bind_buf(i as u32, b)).collect();
        entries.push(bind_buf(bufs.len() as u32, &u));
        let bg = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("dac"), layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let mut enc = c.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(grid.0, grid.1, grid.2);
        }
        c.queue.submit(Some(enc.finish()));
        Some(())
    }

    fn run(&mut self, ops: &[DacOp<'_>], x: &[f32], cin: usize) -> Option<Vec<f32>> {
        let (mut t, mut n) = (x.len() / cin, x.len());
        self.c.queue.write_buffer(&self.cur, 0, bytemuck::cast_slice(x));
        for op in ops {
            match op {
                DacOp::Conv(v, s) => {
                    let (w, b, ci, co, k, dil) = v.parts();
                    // `Conv::apply_strided`: this many zero rows before the first
                    let ahead = ((k - 1) * dil + 1).checked_sub(*s)?;
                    let rows_in = t;
                    t = t.div_ceil(*s);
                    self.conv(w, b, [t, co, ci, k, k, rows_in, *s, dil, 0usize.wrapping_sub(ahead), 1, 1], 1)?;
                    n = t * co;
                }
                DacOp::ConvT(v) => {
                    let (w, b, ci, co, k, s) = v.parts();
                    self.conv(w, b, [t, co, ci, k / s, k, t, 1, usize::MAX, 0, s, s], s)?;
                    t *= s;
                    n = t * co;
                }
                DacOp::Snake(v) => {
                    let (a, inv_b) = v.parts();
                    let (ab, bb) = (self.put(a), self.put(inv_b));
                    self.go("dac_snake", POINT, &[&self.cur, &ab, &bb], &[n as u32, a.len() as u32, 0, 0], line(n))?;
                }
                DacOp::Keep => {
                    let mut enc = self.c.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(&self.cur, 0, &self.kept, 0, (n * 4) as u64);
                    self.c.queue.submit(Some(enc.finish()));
                }
                DacOp::Add => self.go("dac_add", ADD, &[&self.cur, &self.kept], &[n as u32, 0, 0, 0], line(n))?,
            }
        }
        Some(bytemuck::pod_collect_to_vec(&zi::read_bytes(self.c, &self.cur, (n * 4) as u64)?))
    }

    /// `CONV` with its words in the struct's order (a negative one wrapped),
    /// `phases` layers of the grid.
    fn conv(&mut self, w: &[f32], b: &[f32], g: [usize; 11], phases: usize) -> Option<()> {
        let (wb, bb) = (self.put(w), self.put(b));
        let mut words: Vec<u32> = g.iter().map(|&v| v as u32).collect();
        words.push(0);
        let (rows, cols) = (g[0].div_ceil(16), g[1].div_ceil(16));
        if rows > 65535 {
            return None;
        }
        self.go("dac_conv", CONV, &[&self.cur, &wb, &bb, &self.other], &words, (rows as u32, cols as u32, phases as u32))?;
        std::mem::swap(&mut self.cur, &mut self.other);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_tts::{Conv, ConvT, Snake};

    /// A strided, a dilated and a transposed convolution with a Snake and a
    /// residual, against the host's.
    #[test]
    fn the_chain_equals_the_host() {
        if crate::gpu_wgpu::ctx().is_none() {
            return;
        }
        let mut r = crate::sampler::SplitMix64::new(5);
        let mut v = |n: usize, by: f32| -> Vec<f32> { (0..n).map(|_| (r.next_f32() - 0.5) * by).collect() };
        let down = Conv::of(v(40 * 4 * 24, 0.2), v(40, 0.1), 24, 40, 4, 1);
        let dil = Conv::of(v(40 * 7 * 40, 0.1), v(40, 0.1), 40, 40, 7, 3);
        let up = ConvT::of(v(20 * 16 * 40, 0.2), v(20, 0.1), 40, 20, 16, 8);
        let snake = Snake::of(v(40, 2.0), v(40, 1.0));
        let t = 66;
        let x = v(t * 24, 2.0);
        let mut h = down.apply_strided(&x, t, 2, None);
        let keep = h.clone();
        snake.apply(&mut h, None);
        let mut h = dil.apply(&h, t / 2, None);
        h.iter_mut().zip(&keep).for_each(|(a, b)| *a += b);
        let want = up.apply(&h, t / 2, None);
        let ops = [DacOp::Conv(&down, 2), DacOp::Keep, DacOp::Snake(&snake), DacOp::Conv(&dil, 1), DacOp::Add, DacOp::ConvT(&up)];
        let got = dac_chain(&ops, &[&x, &x[..24 * 32]]).expect("the chain runs");
        assert_eq!(got[0].len(), want.len());
        assert_eq!(got[1].len(), 16 * 8 * 20);
        // causal: the shorter part is the longer one's beginning
        for (g, w) in got.iter().flat_map(|g| g.iter().zip(&want)) {
            assert!((g - w).abs() < 2e-4, "{g} {w}");
        }
    }
}

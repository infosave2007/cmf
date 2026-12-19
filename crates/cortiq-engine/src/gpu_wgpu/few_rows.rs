//! A verify's few rows through the attention the plain token runs, for gated layers whose heads share a K/V group by
//! more than eight (Muse Glimmer: sixteen): `g4_attend_dec`, a K/V row read once for eight heads, 64 positions a
//! workgroup. The batch graph's per-row loop walks a sliding layer's whole window in one workgroup a head, and each of
//! its dispatches waits for the one before: on an L4 four rows took Muse Glimmer 118 ms after a short prompt and
//! 184 ms after 4096 tokens, where a plain token went from 64 to 66.
//!
//! Every row is rotated and appended first, then the rows attend side by side, each into partials of its own.
//!
//! Only for a model that asks (`gpu::enter_batch_tuned`); `CMF_BATCH_DEC=0|1` overrides it for any file.

use super::*;

/// The most rows `encode` takes: a verify's tip and its drafts.
pub(super) const FEW: usize = 8;

/// Whether this thread's verify rows take these kernels.
pub(super) fn on() -> bool {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    let env = *V.get_or_init(|| match std::env::var("CMF_BATCH_DEC").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    });
    env.unwrap_or_else(crate::gpu::batch_tuned)
}

pub(super) struct Kernels<'c> {
    bt: &'c dense_batch::AttnBt,
    g4: &'c gemma_batch::Pipes,
    dec: &'c gemma_batch::Pipe,
    gx: &'c GraphX,
}

/// The kernels for `k` rows of this layer, when the plain token's are these.
pub(super) fn kernels<'c>(
    c: &'c Ctx,
    g: &crate::gpu::GraphAttnGeom,
    nh: usize,
    hd: usize,
    output_gate: bool,
    k: usize,
) -> Option<Kernels<'c>> {
    if k > FEW || g.nkv == 0 || nh / g.nkv <= 8 || !gemma_batch::dec_fits(nh, g.nkv, hd, g.dv) {
        return None;
    }
    let (g4, bt) = gated_geom_bt(c, g, nh, hd, output_gate, k)?;
    Some(Kernels {
        bt,
        g4,
        dec: gemma_batch::dec_pipe(c)?,
        gx: c.graph_x.as_ref()?,
    })
}

/// A layer's geometry and the run's place.
pub(super) struct Geom {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub dv: usize,
    pub cap: usize,
    pub window: Option<usize>,
    pub scale: f32,
    pub pos0: usize,
    pub k: usize,
}

/// What every layer of the call writes over.
pub(super) struct Bufs {
    /// Rotated queries and raw gates, `[k][nh][hd]`.
    pub q: wgpu::Buffer,
    pub gate: wgpu::Buffer,
    /// A row's partials: value sums `[nh][chunks][dv]`, their max and sum.
    parts: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    sink: wgpu::Buffer,
}

impl Bufs {
    /// `new(n)`: a storage buffer of `n` words.
    pub(super) fn new(new: impl Fn(usize) -> wgpu::Buffer, g: &Geom) -> Self {
        let chunks = (g.pos0 + g.k).div_ceil(64);
        Self {
            q: new(g.k * g.nh * g.hd),
            gate: new(g.k * g.nh * g.hd),
            parts: (0..g.k)
                .map(|_| (new(g.nh * chunks * g.dv), new(g.nh * chunks * 2)))
                .collect(),
            sink: new(g.nh),
        }
    }
}

/// The gate split, Q/K norm and RoPE of every row into `b.q`, `b.gate` and, in place, `kb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_rope(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    ks: &Kernels,
    g: &Geom,
    b: &Bufs,
    words: &wgpu::Buffer,
    qraw: &wgpu::Buffer,
    kb: &wgpu::Buffer,
    qnw: &wgpu::Buffer,
    knw: &wgpu::Buffer,
    invf: &wgpu::Buffer,
) {
    let bind = bind_pairs(
        c,
        &ks.bt.rope_l,
        &[
            (0, qraw),
            (1, kb),
            (2, &b.q),
            (3, &b.gate),
            (4, qnw),
            (5, knw),
            (6, invf),
            (7, words),
        ],
    );
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&ks.bt.rope);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups((g.nh + g.nkv) as u32, g.k as u32, 1);
}

/// Every row's K/V into the (ring) mirror, then every row's attention into `out`, `[k][nh][dv]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_attend(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    ks: &Kernels,
    g: &Geom,
    b: &Bufs,
    unif: impl Fn(&[u32]) -> wgpu::Buffer,
    kb: &wgpu::Buffer,
    vb: &wgpu::Buffer,
    kbuf: &wgpu::Buffer,
    vbuf: &wgpu::Buffer,
    out: &wgpu::Buffer,
) {
    let kv_u = unif(&[
        g.nkv as u32,
        g.hd as u32,
        g.dv as u32,
        g.cap as u32,
        g.pos0 as u32,
        0,
        0,
        0,
    ]);
    let bg_kv = bind_pairs(
        c,
        &ks.g4.kv.1,
        &[(8, kb), (9, vb), (10, kbuf), (11, vbuf), (12, &kv_u)],
    );
    let (q_row, o_row) = ((g.nh * g.hd * 4) as u64, (g.nh * g.dv * 4) as u64);
    // a row's positions: how many it sees, and its uniform
    let rows: Vec<(usize, wgpu::Buffer)> = (0..g.k)
        .map(|i| {
            let all = g.pos0 + i + 1;
            let n = g.window.map_or(all, |w| all.min(w));
            let (nc, ck) = if n > ATTEND_SPLIT_MIN {
                (n.div_ceil(64), 64)
            } else {
                (1, 0)
            };
            let mut words = [
                g.nh,
                g.nh / g.nkv,
                g.hd,
                g.dv,
                g.cap,
                n,
                all - n,
                0,
                0,
                nc,
                ck,
                0,
            ]
            .map(|v| v as u32);
            words[7] = g.scale.to_bits();
            (n, unif(&words))
        })
        .collect();
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&ks.g4.kv.0);
    pass.set_bind_group(0, &bg_kv, &[]);
    pass.dispatch_workgroups(
        ((g.nkv * g.hd.max(g.dv)) as u32).div_ceil(256),
        g.k as u32,
        1,
    );
    // no row's partials are another's: the card runs these side by side
    for (i, (n, u)) in rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.0 > ATTEND_SPLIT_MIN)
    {
        let (acc, ml) = &b.parts[i];
        let bind = bind_planes(
            c,
            &ks.dec.1,
            &[
                (0, &b.q, i as u64 * q_row),
                (1, kbuf, 0),
                (2, vbuf, 0),
                (4, u, 0),
                (6, acc, 0),
                (7, ml, 0),
            ],
        );
        pass.set_pipeline(&ks.dec.0);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(g.nh.div_ceil(8) as u32, n.div_ceil(64) as u32, 1);
    }
    for (i, (n, u)) in rows.iter().enumerate() {
        let at = i as u64 * o_row;
        if *n > ATTEND_SPLIT_MIN {
            let (acc, ml) = &b.parts[i];
            let bind = bind_planes(
                c,
                &ks.gx.merge_l,
                &[
                    (3, out, at),
                    (4, u, 0),
                    (5, &b.sink, 0),
                    (6, acc, 0),
                    (7, ml, 0),
                ],
            );
            pass.set_pipeline(&ks.gx.merge);
            pass.set_bind_group(0, &bind, &[]);
        } else {
            let bind = bind_planes(
                c,
                &ks.gx.attend_l,
                &[
                    (0, &b.q, i as u64 * q_row),
                    (1, kbuf, 0),
                    (2, vbuf, 0),
                    (3, out, at),
                    (4, u, 0),
                    (5, &b.sink, 0),
                ],
            );
            pass.set_pipeline(&ks.gx.attend);
            pass.set_bind_group(0, &bind, &[]);
        }
        pass.dispatch_workgroups(g.nh as u32, 1, 1);
    }
}

/// Rows after a context of every kind (a whole one, a window, a window whose ring turns over within the run, one too
/// short to split) against the softmax on the host.
#[test]
fn few_rows_attend_like_the_host() {
    let _env = crate::gpu::test_gpu_env("wgpu");
    let Some(c) = ctx() else {
        return eprintln!("no device: skipped");
    };
    let _op = c.op_gate.enter();
    let (nh, nkv, hd) = (32usize, 2usize, 128usize);
    let noise = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 + seed * 104_729) % 10_007) as f32 / 10_007.0 - 0.5)
            .collect()
    };
    for (window, cap, pos0, k) in [
        (None, 1024usize, 700usize, 8usize),
        (Some(300usize), 1024, 700, 4),
        (Some(300), 1024, 1021, 5),
        (None, 1024, 100, 3),
    ] {
        let geo = crate::gpu::GraphAttnGeom {
            nkv,
            hd,
            dv: hd,
            rd: 0,
            invf: &[0.0],
            rope_scale: 1.0,
            window,
            sink: None,
            v_norm: false,
            dash: None,
            vres: None,
            route: None,
        };
        let Some(ks) = kernels(c, &geo, nh, hd, true, k) else {
            return eprintln!("no kernels here: skipped");
        };
        let g = Geom {
            nh,
            nkv,
            hd,
            dv: hd,
            cap,
            window,
            scale: 1.0 / (hd as f32).sqrt() * 8.0,
            pos0,
            k,
        };
        let (mut km, mut vm) = (noise(nkv * cap * hd, 1), noise(nkv * cap * hd, 2));
        let (qraw, kr, vr) = (
            noise(k * nh * 2 * hd, 3),
            noise(k * nkv * hd, 4),
            noise(k * nkv * hd, 5),
        );
        let buf = |v: &[f32]| {
            c.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(v),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let (kb, vb, kbuf, vbuf, qb) = (buf(&kr), buf(&vr), buf(&km), buf(&vm), buf(&qraw));
        let (ones, out) = (buf(&vec![1.0; hd]), rw_f32(c, k * nh * hd, true));
        let unif = |w: &[u32]| {
            c.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(w),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let b = Bufs::new(|n| rw_f32(c, n.max(1), true), &g);
        let words = unif(&rope_uniform_words(nh, nkv, hd, 0, pos0, 1, 1e-6, 0, 1.0));
        let mut enc = c
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("few-rows"),
            });
        encode_rope(
            c,
            &mut enc,
            &ks,
            &g,
            &b,
            &words,
            &qb,
            &kb,
            &ones,
            &ones,
            &buf(&[0.0; 4]),
        );
        encode_attend(c, &mut enc, &ks, &g, &b, unif, &kb, &vb, &kbuf, &vbuf, &out);
        let bytes = (k * nh * hd * 4) as u64;
        let stage = c.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut got = vec![0f32; k * nh * hd];
        assert!(readback(c, enc, &out, &stage, bytes, &mut got));
        for i in 0..k {
            for j in 0..nkv {
                let (slot, src) = ((j * cap + (pos0 + i) % cap) * hd, (i * nkv + j) * hd);
                km[slot..slot + hd].copy_from_slice(&kr[src..src + hd]);
                vm[slot..slot + hd].copy_from_slice(&vr[src..src + hd]);
            }
        }
        let (mut num, mut den) = (0f64, 0f64);
        for i in 0..k {
            let all = pos0 + i + 1;
            let first = all - window.map_or(all, |w| all.min(w));
            for h in 0..nh {
                let q = &qraw[(i * nh + h) * 2 * hd..][..hd];
                let row =
                    |m: &[f32], p: usize| m[(h / (nh / nkv) * cap + p % cap) * hd..][..hd].to_vec();
                let sc: Vec<f64> = (first..all)
                    .map(|p| {
                        q.iter()
                            .zip(row(&km, p))
                            .map(|(a, b)| f64::from(a * b))
                            .sum::<f64>()
                            * f64::from(g.scale)
                    })
                    .collect();
                let top = sc.iter().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = sc.iter().map(|s| (s - top).exp()).collect();
                let tot: f64 = w.iter().sum();
                let mut want = vec![0f64; hd];
                for (p, w) in (first..all).zip(&w) {
                    want.iter_mut()
                        .zip(row(&vm, p))
                        .for_each(|(o, v)| *o += w / tot * f64::from(v));
                }
                for (a, b) in got[(i * nh + h) * hd..][..hd].iter().zip(&want) {
                    num += (f64::from(*a) - b).powi(2);
                    den += b * b;
                }
            }
        }
        let rel = (num / den).sqrt();
        eprintln!("few rows: window {window:?}, {k} rows from {pos0}: rel rms {rel:.2e}");
        assert!(rel < 1e-4, "window {window:?} pos {pos0}: {rel:.2e}");
    }
}

//! Causal attention of a prompt chunk for narrow heads (64 and 128 wide), on
//! the matrix units.
//!
//! `pf_flash` serves 256-wide heads and the query-tiled split wants a head
//! group that divides its 64 rows. A small Llama has neither: SmolLM2-135M's
//! shape (9 heads of 64 over 3 KV heads) fell to the token-axis split, one
//! token a workgroup, and spent 480 of a 1024-row chunk's 580 ms there at
//! 4 000 positions on an A100. This is the same online softmax for that shape:
//!
//! - a workgroup is one KV group × a tile of 128 query rows
//!   (`128 / hpk` whole tokens; a group that does not divide 128 leaves the
//!   last rows idle), eight subgroups of 16 rows each, all reading the one
//!   staged block of 32 keys;
//! - keys come straight from the K/V mirror, f16 or f32, with a register
//!   prefetch of the next block; rows past the run read as zero;
//! - the softmax is in f32 with a lazy rescale (threshold 2⁸, exact), a key
//!   past a row's own position is masked, blocks past the tile's last token
//!   are never read;
//! - the output is normalized and written as f32 rows of the batch's
//!   attention buffer (`[token][head][hd]`): no partials, no merge.
//!
//! The split's math up to f16 rounding of Q and P and the order of sums.
//! `CMF_PF_NARROW=0` keeps the older arms.

use super::*;

/// Keys a block.
const BC: u32 = 32;
/// Query rows a workgroup: eight subgroups of 16.
const ROWS: u32 = 128;
/// Padded row of a subgroup's 16×32 P tile (halves).
const LDP: u32 = 40;

/// Workgroup bytes of the kernel for `hd`-wide heads.
fn shared_bytes(hd: u32) -> u32 {
    2 * BC * (hd + 8) * 2 + ROWS * BC * 4 + ROWS * LDP * 2 + 1024 + 16
}

/// WGSL for `hd`-wide heads over a mirror of `half` (f16) or f32 rows.
pub(crate) fn src(hd: u32, half: bool) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let ldk = hd + 8;
    let nd = hd / 16;
    let v4 = hd / 4;
    let t = if half { "f16" } else { "f32" };
    // a register prefetch: the block's vec4s over 256 threads
    let npf = BC * v4 / 256;
    let _ = writeln!(s, "enable f16;\nenable wgpu_cooperative_matrix;\ndiagnostic(off, derivative_uniformity);");
    let _ = writeln!(s, "struct FP {{ nh: u32, hpk: u32, cap: u32, pos0: u32, k: u32, tpt: u32, scl: f32, nkv: u32 }};");
    let _ = writeln!(s, "@group(0) @binding(0) var<storage, read> qh: array<f32>;");
    let _ = writeln!(s, "@group(0) @binding(1) var<storage, read> kq: array<vec4<{t}>>;");
    let _ = writeln!(s, "@group(0) @binding(2) var<storage, read> vq: array<vec4<{t}>>;");
    let _ = writeln!(s, "@group(0) @binding(3) var<storage, read_write> ob: array<f32>;");
    let _ = writeln!(s, "@group(0) @binding(4) var<uniform> p: FP;");
    let _ = writeln!(s, "var<workgroup> sk: array<f16, {}>;", BC * ldk);
    let _ = writeln!(s, "var<workgroup> sv: array<f16, {}>;", BC * ldk);
    // A subgroup's 16×32 S tile, later two of its O fragments side by side.
    let _ = writeln!(s, "var<workgroup> ss: array<f32, {}>;", ROWS * BC);
    let _ = writeln!(s, "var<workgroup> sp: array<f16, {}>;", ROWS * LDP);
    let _ = writeln!(s, "var<workgroup> smx: array<f32, 256>;");
    let _ = writeln!(s, "var<workgroup> sfl: array<u32, 4>;");
    let _ = writeln!(
        s,
        "@compute @workgroup_size(256)\nfn pf_narrow(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32, @builtin(subgroup_id) sg: u32) {{"
    );
    let _ = writeln!(s, "  let g = wid.y; let t0 = wid.x * p.tpt;");
    let _ = writeln!(s, "  let lane = tid - sg * 32u; let r = lane & 15u; let hf = lane >> 4u;");
    let _ = writeln!(s, "  let rr = sg * 16u + r;");
    let _ = writeln!(s, "  let tl = t0 + rr / p.hpk; let hh = rr % p.hpk;");
    let _ = writeln!(s, "  let qpos = p.pos0 + tl;");
    let _ = writeln!(s, "  let live = rr < p.tpt * p.hpk && tl < p.k;");
    let _ = writeln!(s, "  let row = (tl * p.nh + g * p.hpk + hh) * {hd}u;");
    let _ = writeln!(s, "  let sb = sg * {}u + r * 32u + hf * 16u;", 16 * BC);
    let _ = writeln!(s, "  let pb = sg * {}u + r * {LDP}u + hf * 16u;", 16 * LDP);
    // Q: 16 rows × 16 dims a round through the P tile.
    for d in 0..nd {
        let _ = writeln!(s, "  for (var e = 0u; e < 8u; e = e + 1u) {{ var x = 0.0; if (live) {{ x = qh[row + {}u + hf * 8u + e]; }} sp[sg * {}u + r * {LDP}u + hf * 8u + e] = f16(x); }}", d * 16, 16 * LDP);
        let _ = writeln!(s, "  workgroupBarrier();");
        let _ = writeln!(s, "  let qa{d} = coopLoadT<coop_mat16x16<f16, A>>(&sp[sg * {}u], {LDP}u);", 16 * LDP);
        let _ = writeln!(s, "  workgroupBarrier();");
    }
    for j in 0..nd {
        let _ = writeln!(s, "  var o{j}: coop_mat16x16<f32, C>;");
    }
    // Never assigned: the zero each block's S starts from.
    let _ = writeln!(s, "  var zc: coop_mat16x16<f32, C>;");
    let _ = writeln!(s, "  var mu = -1.0e30; var ls = 0.0;");
    let _ = writeln!(s, "  if (tid < 4u) {{ sfl[tid] = 0u; }}");
    let _ = writeln!(s, "  let kend = p.pos0 + min(t0 + p.tpt, p.k);");
    let _ = writeln!(s, "  let nkb = (kend + {}u) / {BC}u;", BC - 1);
    let _ = writeln!(s, "  let kvb = g * p.cap * {v4}u;");
    for t in 0..npf {
        let _ = writeln!(
            s,
            "  var rk{t} = vec4<f16>(0.0h); var rv{t} = vec4<f16>(0.0h);\n  {{ let idx = tid + {o}u; if (idx / {v4}u < kend) {{ rk{t} = vec4<f16>(kq[kvb + idx]); rv{t} = vec4<f16>(vq[kvb + idx]); }} }}",
            o = t * 256
        );
    }
    let _ = writeln!(s, "  for (var kb = 0u; kb < nkb; kb = kb + 1u) {{");
    for t in 0..npf {
        let _ = writeln!(
            s,
            "    {{ let idx = tid + {o}u; let d = (idx / {v4}u) * {ldk}u + (idx % {v4}u) * 4u; sk[d] = rk{t}.x; sk[d + 1u] = rk{t}.y; sk[d + 2u] = rk{t}.z; sk[d + 3u] = rk{t}.w; sv[d] = rv{t}.x; sv[d + 1u] = rv{t}.y; sv[d + 2u] = rv{t}.z; sv[d + 3u] = rv{t}.w; }}",
            o = t * 256
        );
    }
    let _ = writeln!(s, "    workgroupBarrier();");
    let _ = writeln!(s, "    if (kb + 1u < nkb) {{");
    for t in 0..npf {
        let _ = writeln!(
            s,
            "      {{ let idx = (kb + 1u) * {}u + tid + {o}u; var a = vec4<f16>(0.0h); var b = vec4<f16>(0.0h); if (idx / {v4}u < kend) {{ a = vec4<f16>(kq[kvb + idx]); b = vec4<f16>(vq[kvb + idx]); }} rk{t} = a; rv{t} = b; }}",
            BC * v4,
            o = t * 256
        );
    }
    let _ = writeln!(s, "    }}");
    // S = Q·Kᵀ, 16 rows × 32 keys.
    for h in 0..2 {
        for d in 0..nd {
            let _ = writeln!(s, "    let kf{h}_{d} = coopLoad<coop_mat16x16<f16, B>>(&sk[{}u], {ldk}u);", h * 16 * ldk + d * 16);
            if d == 0 {
                let _ = writeln!(s, "    var s{h} = coopMultiplyAdd(qa0, kf{h}_0, zc);");
            } else {
                let _ = writeln!(s, "    s{h} = coopMultiplyAdd(qa{d}, kf{h}_{d}, s{h});");
            }
        }
        let _ = writeln!(s, "    coopStoreT(s{h}, &ss[sg * {}u + {}u], 32u);", 16 * BC, h * 16);
    }
    let _ = writeln!(s, "    workgroupBarrier();");
    // A lane's 16 keys of its row: scaled scores, masked past its position.
    let _ = writeln!(s, "    let kbase = kb * {BC}u + hf * 16u;");
    let _ = writeln!(s, "    var pm = -1.0e30;");
    for e in 0..16 {
        let _ = writeln!(
            s,
            "    var sv{e} = -1.0e30; if (kbase + {e}u <= qpos && live) {{ sv{e} = ss[sb + {e}u] * p.scl; }} pm = max(pm, sv{e});"
        );
    }
    let _ = writeln!(s, "    smx[tid] = pm;");
    let _ = writeln!(s, "    if (pm > mu + 8.0 && live) {{ sfl[kb & 1u] = 1u; }}");
    let _ = writeln!(s, "    let need = workgroupUniformLoad(&sfl[kb & 1u]);");
    let _ = writeln!(s, "    if (tid == 0u) {{ sfl[(kb + 1u) & 1u] = 0u; }}");
    let _ = writeln!(s, "    let rmax = max(pm, smx[tid ^ 16u]);");
    let _ = writeln!(s, "    if (need != 0u) {{");
    let _ = writeln!(s, "      let mn = max(mu, rmax);");
    let _ = writeln!(s, "      let alpha = exp2(mu - mn);");
    let _ = writeln!(s, "      ls = ls * alpha; mu = mn;");
    let _ = writeln!(s, "      if (kb > 0u) {{");
    for j in (0..nd).step_by(2) {
        let _ = writeln!(s, "        coopStoreT(o{j}, &ss[sg * {}u], 32u);", 16 * BC);
        let _ = writeln!(s, "        coopStoreT(o{}, &ss[sg * {}u + 16u], 32u);", j + 1, 16 * BC);
        let _ = writeln!(s, "        workgroupBarrier();");
        let _ = writeln!(s, "        for (var e = 0u; e < 16u; e = e + 1u) {{ ss[sb + e] = ss[sb + e] * alpha; }}");
        let _ = writeln!(s, "        workgroupBarrier();");
        let _ = writeln!(s, "        o{j} = coopLoadT<coop_mat16x16<f32, C>>(&ss[sg * {}u], 32u);", 16 * BC);
        let _ = writeln!(s, "        o{} = coopLoadT<coop_mat16x16<f32, C>>(&ss[sg * {}u + 16u], 32u);", j + 1, 16 * BC);
        let _ = writeln!(s, "        workgroupBarrier();");
    }
    let _ = writeln!(s, "      }}");
    let _ = writeln!(s, "    }}");
    // P = 2^(s − mu) → f16, a lane's part of the row sum.
    for e in 0..16 {
        let _ = writeln!(s, "    let pv{e} = select(0.0, exp2(sv{e} - mu), sv{e} > -1.0e29); ls = ls + pv{e}; sp[pb + {e}u] = f16(pv{e});");
    }
    let _ = writeln!(s, "    workgroupBarrier();");
    for h in 0..2 {
        let _ = writeln!(s, "    let pa{h} = coopLoadT<coop_mat16x16<f16, A>>(&sp[sg * {}u + {}u], {LDP}u);", 16 * LDP, h * 16);
    }
    for j in 0..nd {
        for h in 0..2 {
            let _ = writeln!(s, "    let vf{h}_{j} = coopLoadT<coop_mat16x16<f16, B>>(&sv[{}u], {ldk}u);", h * 16 * ldk + j * 16);
            let _ = writeln!(s, "    o{j} = coopMultiplyAdd(pa{h}, vf{h}_{j}, o{j});");
        }
    }
    let _ = writeln!(s, "    workgroupBarrier();");
    let _ = writeln!(s, "  }}");
    // Row sums of the two lanes, then O / l as f32 rows.
    let _ = writeln!(s, "  smx[tid] = ls;");
    let _ = writeln!(s, "  workgroupBarrier();");
    let _ = writeln!(s, "  let lt = ls + smx[tid ^ 16u];");
    let _ = writeln!(s, "  let inv = select(0.0, 1.0 / lt, lt > 0.0);");
    for j in (0..nd).step_by(2) {
        let _ = writeln!(s, "  coopStoreT(o{j}, &ss[sg * {}u], 32u);", 16 * BC);
        let _ = writeln!(s, "  coopStoreT(o{}, &ss[sg * {}u + 16u], 32u);", j + 1, 16 * BC);
        let _ = writeln!(s, "  workgroupBarrier();");
        let _ = writeln!(s, "  if (live) {{ for (var e = 0u; e < 16u; e = e + 1u) {{ ob[row + {}u + hf * 16u + e] = ss[sb + e] * inv; }} }}", j * 16);
        let _ = writeln!(s, "  workgroupBarrier();");
    }
    let _ = writeln!(s, "}}");
    s
}

type Pipe = (wgpu::ComputePipeline, wgpu::BindGroupLayout);

fn build(c: &Ctx, hd: u32, half: bool) -> Option<Pipe> {
    if c.device.limits().max_compute_workgroup_storage_size < shared_bytes(hd) {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-pf-narrow"),
        source: wgpu::ShaderSource::Wgsl(src(hd, half).into()),
    });
    let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pf_narrow"),
        layout: None,
        module: &module,
        entry_point: Some("pf_narrow"),
        compilation_options: crate::gpu_wgpu::pco(),
        cache: c.pipeline_cache.as_ref(),
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-pf-narrow rejected ({e}): the prompt keeps the split attend");
        return None;
    }
    let l = p.get_bind_group_layout(0);
    Some((p, l))
}

/// The kernels for `hd`-wide heads over an f32 and an f16 mirror, built
/// once a device; None without the matrix units, on another width, on a
/// rejection, or under `CMF_PF_NARROW=0`.
fn pipes(c: &Ctx, hd: usize) -> Option<&'static [Pipe; 2]> {
    static W64: PerDev<Option<[Pipe; 2]>> = PerDev::new();
    static W128: PerDev<Option<[Pipe; 2]>> = PerDev::new();
    let slot = match hd {
        64 => &W64,
        128 => &W128,
        _ => return None,
    };
    slot.get(c, || {
        if std::env::var("CMF_PF_NARROW").as_deref() == Ok("0") {
            return None;
        }
        zimage::zctx()?;
        Some([build(c, hd as u32, false)?, build(c, hd as u32, true)?])
    })
    .as_ref()
}

/// A layer of `nh` heads over `nkv` KV heads, `hd` wide, has this arm on
/// the device.
pub(crate) fn ready(c: &Ctx, nh: usize, nkv: usize, hd: usize) -> bool {
    nkv > 0 && nh % nkv == 0 && nh / nkv <= 8 && pipes(c, hd).is_some()
}

/// Attend the chunk's `k` rows (positions `pos0..pos0 + k`, already in the
/// mirror): `qall` is their rotated queries `[k][nh][hd]`, `out` the rows'
/// attention output in the same layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode(
    c: &Ctx,
    pass: &mut wgpu::ComputePass<'_>,
    half: bool,
    qall: &wgpu::Buffer,
    kbuf: &wgpu::Buffer,
    vbuf: &wgpu::Buffer,
    out: &wgpu::Buffer,
    nh: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    pos0: usize,
    k: usize,
    scale: f32,
) {
    let (p, l) = &pipes(c, hd).expect("checked by ready")[usize::from(half)];
    let hpk = nh / nkv;
    let tpt = ROWS as usize / hpk;
    let u = uniform_u32x8(
        c,
        [
            nh as u32,
            hpk as u32,
            cap as u32,
            pos0 as u32,
            k as u32,
            tpt as u32,
            (scale * std::f32::consts::LOG2_E).to_bits(),
            nkv as u32,
        ],
    );
    let bind = bind_pairs(c, l, &[(0, qall), (1, kbuf), (2, vbuf), (3, out), (4, &u)]);
    pass.set_pipeline(p);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(k.div_ceil(tpt) as u32, nkv as u32, 1);
}

#[cfg(test)]
mod tests {
    #[test]
    fn source_validates() {
        for hd in [64, 128] {
            for half in [false, true] {
                let s = super::src(hd, half);
                let module = wgpu::naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{e}"));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
            }
            assert!(super::shared_bytes(hd) <= 49152);
        }
    }
}

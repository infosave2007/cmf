// Mistral 5 / NemoChonk (`mistral_large5`) compute kernels on wgpu (Vulkan / DX12 / Metal), behind `stack.wgsl`.
// Constants prepended by `nemochonk.rs`:
// H, HF, NR, NH, KVH, HD, NI, ID, ITOPK, QKH, VH, QK_HD, V_HD, GNH, CONVK, LAT, INTER, NE, TOPK

// Replicate [n, H] emb_f4 -> [n, NR, H] streams_f4. P.a[0] = (emb_f4, streams_f4, n, 0).
@compute @workgroup_size(256)
fn wide_init(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let tot = P.a[0].z * NR * HF;
    if (idx >= tot) { return; }
    let d4 = idx % HF;
    let t = idx / (NR * HF);
    aset4(P.a[0].y + idx, af4(P.a[0].x + t * HF + d4));
}

// Wide read across NR streams + RMSNorm.
// P.a[0] = (streams_f4, out_f4, rl_seg, rl_w16), P.a[1] = (nw_seg, nw_w16, n, eps_bits).
// `P.a[2].x`: row index override when `P.a[1].z == 1u` (for final readout on last prompt token).
@compute @workgroup_size(256)
fn wide_read_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let src_t = t + P.a[2].x;
    if (lid < NR) { ssc[lid] = sigm(wf1(P.a[0].z, P.a[0].w, lid)); }
    workgroupBarrier();
    let base = P.a[0].x + src_t * NR * HF;
    let obase = P.a[0].y + t * HF;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var s = 0u; s < NR; s++) { acc += ssc[s] * af4(base + s * HF + i); }
        aset4(obase + i, acc);
        ss += dot(acc, acc);
    }
    let tot = bsum(lid, ss);
    let inv = inverseSqrt(tot / f32(H) + fp(P.a[1].w));
    for (var i = lid; i < HF; i += 256u) {
        let nw = wf(P.a[1].x, P.a[1].y + i);
        aset4(obase + i, af4(obase + i) * inv * nw);
    }
}

// Dual wide read across NR streams + RMSNorm. Grid (n, 2), block 256.
// P.a[0] = (streams_f4, out0_f4, rl0_seg, rl0_w16)
// P.a[1] = (nw0_seg, nw0_w16, out1_f4, rl1_seg)
// P.a[2] = (rl1_w16, nw1_seg, nw1_w16, n)
// P.a[3].x = eps_bits
@compute @workgroup_size(256)
fn wide_read_norm2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[2].w) { return; }
    let w1 = wid.y != 0u;
    let out_f4 = select(P.a[0].y, P.a[1].z, w1);
    let rl_seg = select(P.a[0].z, P.a[1].w, w1);
    let rl_w16 = select(P.a[0].w, P.a[2].x, w1);
    let nw_seg = select(P.a[1].x, P.a[2].y, w1);
    let nw_w16 = select(P.a[1].y, P.a[2].z, w1);
    if (lid < NR) { ssc[lid] = sigm(wf1(rl_seg, rl_w16, lid)); }
    workgroupBarrier();
    let base = P.a[0].x + t * NR * HF;
    let obase = out_f4 + t * HF;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var s = 0u; s < NR; s++) { acc += ssc[s] * af4(base + s * HF + i); }
        aset4(obase + i, acc);
        ss += dot(acc, acc);
    }
    let tot = bsum(lid, ss);
    let inv = inverseSqrt(tot / f32(H) + fp(P.a[3].x));
    for (var i = lid; i < HF; i += 256u) {
        let nw = wf(nw_seg, nw_w16 + i);
        aset4(obase + i, af4(obase + i) * inv * nw);
    }
}

// P.a[0] = (streams_f4, upd_f4, wr_seg, wr_w16), P.a[1] = (ret_seg, ret_w16, n, max_forget_bits).
@compute @workgroup_size(256)
fn wide_write(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let tot = P.a[1].z * NR * HF;
    if (idx >= tot) { return; }
    let d4 = idx % HF;
    let sd = idx / HF;
    let s = sd % NR;
    let t = sd / NR;
    let ww_v = 2.0 * sigm(wf1(P.a[0].z, P.a[0].w, s));
    let ret = 1.0 - fp(P.a[1].w) * sigm(-wf1(P.a[1].x, P.a[1].y, s));
    let p = P.a[0].x + idx;
    aset4(p, af4(p) * ret + af4(P.a[0].y + t * HF + d4) * ww_v);
}

// P.a[0] = (src_f4, dst_f4, total_vec4, clamp_bits)
@compute @workgroup_size(256)
fn clamped_relu2(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.a[0].z) { return; }
    let cs = fp(P.a[0].w);
    let x = af4(P.a[0].x + i);
    let c = cs * tanh(x / cs);
    let z = vec4<f32>(0.0);
    aset4(P.a[0].y + i, select(z, c * c, c > z));
}

// P.a[0] = (dst_f4, src_f4, total_vec4, 0)
@compute @workgroup_size(256)
fn add_vec(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.a[0].z) { return; }
    aset4(P.a[0].x + i, af4(P.a[0].x + i) + af4(P.a[0].y + i));
}

// Rows of x, RMS-normalized, times a vector. Grid (n, 1, 1).
// P.a[0] = (x_f4, out_f4, nw_seg, nw_w16), P.a[1] = (a_f4, b_f4, n, eps_bits), P.a[2].x = vec4s from a row of out to the next.
// With `a` (and `b`), not FULL: x takes them in first.
@compute @workgroup_size(256)
fn rms_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let base = P.a[0].x + t * HF;
    let obase = P.a[0].y + t * P.a[2].x;
    let add_a = P.a[1].x != FULL;
    let add_b = P.a[1].y != FULL;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var v = af4(base + i);
        if (add_a) {
            v += af4(P.a[1].x + t * HF + i);
            if (add_b) { v += af4(P.a[1].y + t * HF + i); }
            aset4(base + i, v);
        }
        aset4(obase + i, v);
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(H) + fp(P.a[1].w));
    for (var i = lid; i < HF; i += 256u) {
        aset4(obase + i, af4(obase + i) * inv * wf(P.a[0].z, P.a[0].w + i));
    }
}

// Depthwise causal conv1d + SiLU updating persistent ring in `S` (vec4-vectorized along channels).
// P.a[0] = (xin_f4, xout_f4, cw_seg, cw_w16), P.a[1] = (ring_w16, n, dim4, 0).
@compute @workgroup_size(256)
fn gdp_conv_silu(@builtin(global_invocation_id) g: vec3<u32>) {
    let c4 = g.x;
    let dim4 = P.a[1].z;
    if (c4 >= dim4) { return; }
    let hist = CONVK - 1u;
    var r: array<vec4<f32>, 7>;
    var w: array<vec4<f32>, 8>;
    let rbase = P.a[1].x + c4 * hist;
    for (var j = 0u; j < hist; j++) { r[j] = bitcast<vec4<f32>>(S[rbase + j]); }
    for (var j = 0u; j < CONVK; j++) {
        let c = c4 * 4u;
        w[j] = vec4<f32>(
            wf1(P.a[0].z, P.a[0].w, c * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 1u) * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 2u) * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 3u) * CONVK + j),
        );
    }
    let n = P.a[1].y;
    for (var t = 0u; t < n; t++) {
        let xv = af4(P.a[0].x + t * dim4 + c4);
        var acc = xv * w[hist];
        for (var j = 0u; j < hist; j++) { acc += r[j] * w[j]; }
        for (var j = 0u; j + 1u < hist; j++) { r[j] = r[j + 1u]; }
        if (hist > 0u) { r[hist - 1u] = xv; }
        aset4(P.a[0].y + t * dim4 + c4, siluf4(acc));
    }
    for (var j = 0u; j < hist; j++) { S[rbase + j] = bitcast<vec4<u32>>(r[j]); }
}

// Fused Q/K/V depthwise causal conv1d + SiLU into one launch per GDP layer.
// P.a[0] = (qin_f4, qout_f4, qw_seg, qw_w16)
// P.a[1] = (qr_w16, qd4, kin_f4, kout_f4)
// P.a[2] = (kw_seg, kw_w16, kr_w16, kd4)
// P.a[3] = (vin_f4, vout_f4, vw_seg, vw_w16)
// P.a[4] = (vr_w16, vd4, n, 0)
@compute @workgroup_size(256)
fn gdp_conv_silu_qkv(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let qd4 = P.a[1].y;
    let kd4 = P.a[2].w;
    let vd4 = P.a[4].y;
    if (idx >= qd4 + kd4 + vd4) { return; }
    var c4 = idx;
    var dim4 = qd4;
    var xin_b = P.a[0].x;
    var xout_b = P.a[0].y;
    var w_seg = P.a[0].z;
    var w_w16 = P.a[0].w;
    var ring_b = P.a[1].x;
    if (idx >= qd4 + kd4) {
        c4 = idx - qd4 - kd4;
        dim4 = vd4;
        xin_b = P.a[3].x;
        xout_b = P.a[3].y;
        w_seg = P.a[3].z;
        w_w16 = P.a[3].w;
        ring_b = P.a[4].x;
    } else if (idx >= qd4) {
        c4 = idx - qd4;
        dim4 = kd4;
        xin_b = P.a[1].z;
        xout_b = P.a[1].w;
        w_seg = P.a[2].x;
        w_w16 = P.a[2].y;
        ring_b = P.a[2].z;
    }
    let hist = CONVK - 1u;
    var r: array<vec4<f32>, 7>;
    var w: array<vec4<f32>, 8>;
    let rbase = ring_b + c4 * hist;
    for (var j = 0u; j < hist; j++) { r[j] = bitcast<vec4<f32>>(S[rbase + j]); }
    let c = c4 * 4u;
    for (var j = 0u; j < CONVK; j++) {
        w[j] = vec4<f32>(
            wf1(w_seg, w_w16, c * CONVK + j),
            wf1(w_seg, w_w16, (c + 1u) * CONVK + j),
            wf1(w_seg, w_w16, (c + 2u) * CONVK + j),
            wf1(w_seg, w_w16, (c + 3u) * CONVK + j),
        );
    }
    let n = P.a[4].z;
    for (var t = 0u; t < n; t++) {
        let xv = af4(xin_b + t * dim4 + c4);
        var acc = xv * w[hist];
        for (var j = 0u; j < hist; j++) { acc += r[j] * w[j]; }
        for (var j = 0u; j + 1u < hist; j++) { r[j] = r[j + 1u]; }
        if (hist > 0u) { r[hist - 1u] = xv; }
        aset4(xout_b + t * dim4 + c4, siluf4(acc));
    }
    for (var j = 0u; j < hist; j++) { S[rbase + j] = bitcast<vec4<u32>>(r[j]); }
}

// Gated Delta Product scan (`num_householder = GNH`).
// P.a[0] = (q_f4, k_f4, v_f4, gate_f4)
// P.a[1] = (decay_f, beta_f, o_f4, s_w16)
// P.a[2] = (alog_seg, alog_w16, dtb_seg, dtb_w16)
// P.a[3] = (onorm_seg, onorm_w16, n, eps_bits)
// P.a[4] = (has_lb, lb_bits, 0, 0)
// Grid (VH, 1, 1), block 256 (8 warps x 32 lanes). Each lane holds 1 vec4 along QK_HD (`QK_HD <= 128`).
@compute @workgroup_size(256)
fn gdp_scan(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    if (h >= VH) { return; }
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let kh = h % QKH;
    let qk4 = QK_HD >> 2u;
    let vd4 = V_HD >> 2u;
    let q_stride4 = QKH * qk4;
    let k_stride4 = QKH * GNH * qk4;
    let v_stride = VH * GNH * V_HD;
    let g_stride4 = VH * vd4;
    let q_scale = inverseSqrt(f32(QK_HD));
    let a_exp = exp(wf1(P.a[2].x, P.a[2].y, h));
    let dtb = wf1(P.a[2].z, P.a[2].w, h);
    let has_lb = P.a[4].x != 0u;
    let lb = fp(P.a[4].y);
    let eps = fp(P.a[3].w);

    const NV: u32 = (V_HD + 7u) / 8u;
    var sr: array<vec4<f32>, NV>;
    let s_base = P.a[1].w + h * V_HD * qk4;
    let active_c = lane < qk4;
    for (var ri = 0u; ri < NV; ri++) {
        let dv = warp + ri * 8u;
        if (dv < V_HD && active_c) {
            sr[ri] = bitcast<vec4<f32>>(S[s_base + dv * qk4 + lane]);
        } else {
            sr[ri] = vec4<f32>(0.0);
        }
    }

    let n = P.a[3].z;
    for (var t = 0u; t < n; t++) {
        if (lid == 0u) {
            let sp = softplusf(af(P.a[1].x + t * VH_S + h) + dtb);
            var log_d = -a_exp * sp;
            if (has_lb) { log_d = max(log_d, lb); }
            ssc[0] = exp(log_d);
        }
        workgroupBarrier();
        let d_fac = ssc[0];
        for (var ri = 0u; ri < NV; ri++) { sr[ri] *= d_fac; }

        for (var j = 0u; j < GNH; j++) {
            var k_val = vec4<f32>(0.0);
            if (warp == 0u && active_c) {
                k_val = af4(P.a[0].y + t * k_stride4 + (kh * GNH + j) * qk4 + lane);
            }
            let k_norm_ss = warp_sum(lid, dot(k_val, k_val));
            if (warp == 0u && active_c) {
                sk_s[lane] = k_val * inverseSqrt(k_norm_ss + 1e-6);
            }
            if (warp == 1u) {
                let vbase = P.a[0].z * 4u + t * v_stride + (h * GNH + j) * V_HD;
                for (var dv = lane; dv < V_HD; dv += 32u) { sv_s[dv] = af(vbase + dv); }
                if (lane == 0u) { ssc[1] = sigm(af(P.a[1].y + t * VB_S + h * GNH + j)); }
            }
            workgroupBarrier();

            let b = ssc[1];
            let kv = select(vec4<f32>(0.0), sk_s[lane], active_c);
            for (var ri = 0u; ri < NV; ri++) {
                let dv = warp + ri * 8u;
                let pred = warp_sum(lid, dot(sr[ri], kv));
                let vt = select(0.0, sv_s[dv], dv < V_HD);
                let delta = b * (vt - pred);
                sr[ri] += delta * kv;
            }
            workgroupBarrier();
        }

        var q_val = vec4<f32>(0.0);
        if (warp == 0u && active_c) {
            q_val = af4(P.a[0].x + t * q_stride4 + kh * qk4 + lane);
        }
        let q_ss = warp_sum(lid, dot(q_val, q_val));
        if (warp == 0u && active_c) {
            sq_s[lane] = q_val * (inverseSqrt(q_ss + 1e-6) * q_scale);
        }
        workgroupBarrier();

        let qv = select(vec4<f32>(0.0), sq_s[lane], active_c);
        let gbase = P.a[0].w * 4u + t * VH * V_HD + h * V_HD;
        for (var ri = 0u; ri < NV; ri++) {
            let dv = warp + ri * 8u;
            let dot_v = warp_sum(lid, dot(sr[ri], qv));
            if (lane == 0u && dv < V_HD) {
                sg_s[dv] = dot_v * siluf(af(gbase + dv));
            }
        }
        workgroupBarrier();

        var gss = 0.0;
        if (warp == 0u) {
            for (var dv = lane; dv < V_HD; dv += 32u) {
                let gdv = sg_s[dv];
                gss += gdv * gdv;
            }
        }
        let gtot = warp_sum(lid, gss);
        if (warp == 0u && lane == 0u) { ssc[2] = inverseSqrt(gtot / f32(V_HD) + eps); }
        workgroupBarrier();

        let ninv = ssc[2];
        let obase4 = P.a[1].z + t * g_stride4 + h * vd4;
        for (var dv4 = lid; dv4 < vd4; dv4 += 256u) {
            let dv = dv4 * 4u;
            let gv = vec4<f32>(sg_s[dv], sg_s[dv + 1u], sg_s[dv + 2u], sg_s[dv + 3u]);
            let nw = wf(P.a[3].x, P.a[3].y + h * vd4 + dv4);
            aset4(obase4 + dv4, gv * ninv * nw);
        }
        workgroupBarrier();
    }

    for (var ri = 0u; ri < NV; ri++) {
        let dv = warp + ri * 8u;
        if (dv < V_HD && active_c) {
            S[s_base + dv * qk4 + lane] = bitcast<vec4<u32>>(sr[ri]);
        }
    }
}

// Exact two-pass LayerNorm: P.a[0] = (x_f4, out_f4, w_seg, w_w16), P.a[1] = (b_seg, b_w16, n, dim4), P.a[2].x = eps_bits.
@compute @workgroup_size(256)
fn layernorm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let dim4 = P.a[1].w;
    let dim = dim4 * 4u;
    let xb = P.a[0].x + t * dim4;
    let ob = P.a[0].y + t * dim4;
    var s1 = 0.0;
    for (var i = lid; i < dim4; i += 256u) {
        let v = af4(xb + i);
        s1 += v.x + v.y + v.z + v.w;
    }
    let mean = bsum(lid, s1) / f32(dim);
    var s2 = 0.0;
    let m4 = vec4<f32>(mean);
    for (var i = lid; i < dim4; i += 256u) {
        let d = af4(xb + i) - m4;
        s2 += dot(d, d);
    }
    let inv = inverseSqrt(bsum(lid, s2) / f32(dim) + fp(P.a[2].x));
    for (var i = lid; i < dim4; i += 256u) {
        let w = wf(P.a[0].z, P.a[0].w + i);
        let b = wf(P.a[1].x, P.a[1].y + i);
        aset4(ob + i, (af4(xb + i) - m4) * inv * w + b);
    }
}

// Store K, V, and optional IK as packed FP16 (`vec4<u32>` = 8 floats = 4 f16 pairs) into `S`.
// P.a[0] = (k_f4, v_f4, ik_f4, kc_w16), P.a[1] = (vc_w16, ikc_w16, pos0, n), P.a[2] = (kv_stride8, id8, has_ix, 0).
@compute @workgroup_size(256)
fn dsa_kv_put(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let n = P.a[1].w;
    let pos0 = P.a[1].z;
    let kv8 = P.a[2].x;
    if (idx < n * kv8) {
        let t = idx / kv8;
        let d8 = idx % kv8;
        let c_at = (pos0 + t) * kv8 + d8;
        let s_at = idx * 2u;
        let k0 = af4(P.a[0].x + s_at);
        let k1 = af4(P.a[0].x + s_at + 1u);
        S[P.a[0].w + c_at] = vec4<u32>(
            pack2x16float(k0.xy), pack2x16float(k0.zw),
            pack2x16float(k1.xy), pack2x16float(k1.zw),
        );
        let v0 = af4(P.a[0].y + s_at);
        let v1 = af4(P.a[0].y + s_at + 1u);
        S[P.a[1].x + c_at] = vec4<u32>(
            pack2x16float(v0.xy), pack2x16float(v0.zw),
            pack2x16float(v1.xy), pack2x16float(v1.zw),
        );
    }
    if (P.a[2].z != 0u) {
        let id8 = P.a[2].y;
        if (idx < n * id8) {
            let t = idx / id8;
            let d8 = idx % id8;
            let s_at = idx * 2u;
            let ik0 = af4(P.a[0].z + s_at);
            let ik1 = af4(P.a[0].z + s_at + 1u);
            S[P.a[1].y + (pos0 + t) * id8 + d8] = vec4<u32>(
                pack2x16float(ik0.xy), pack2x16float(ik0.zw),
                pack2x16float(ik1.xy), pack2x16float(ik1.zw),
            );
        }
    }
}

// Indexer causal score: P.a[0] = (iq_f4, iw_f, ikc_w16, scores_u), P.a[1] = (pos0, n, cap, 0).
// Grid (ceil((pos0+n) / 8), n, 1), block 256 (8 keys/wg, 32 lanes/key).
@compute @workgroup_size(256)
fn dsa_iscore(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.y;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let p = wid.x * 8u + warp;
    let pos0 = P.a[1].x;
    let n = P.a[1].y;
    let valid = t < n && p <= pos0 + t;

    let id4 = ID >> 2u;
    let id8 = ID >> 3u;
    let iqt = P.a[0].x + t * NI * id4;
    let iwt = P.a[0].y + t * NI_S;

    var kv0 = vec4<f32>(0.0);
    var kv1 = vec4<f32>(0.0);
    if (valid && lane < id8) {
        let pk = S[P.a[0].z + p * id8 + lane];
        kv0 = vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y));
        kv1 = vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w));
    }

    var total = 0.0;
    for (var h = 0u; h < NI; h++) {
        var dot_v = 0.0;
        if (valid && lane < id8) {
            let qh = iqt + h * id4 + lane * 2u;
            dot_v = dot(af4(qh), kv0) + dot(af4(qh + 1u), kv1);
        }
        let dsum = warp_sum(lid, dot_v);
        if (valid && lane == 0u && dsum > 0.0) {
            total += af(iwt + h) * dsum;
        }
    }
    if (valid && lane == 0u) {
        U[P.a[0].w + t * P.a[1].z + p] = bitcast<u32>(total);
    }
}

// Sparse or dense causal MQA attention (NoPE, packed FP16 KV cache, FP32 online softmax).
// P.a[0] = (q_f4, o_f4, kc_w16, vc_w16), P.a[1] = (sel_pos_u, sel_cnt_u, pos0, n), P.a[2].x = has_ix.
// Grid (NH, n, 1), block 256. Uses 4x 64-lane parallel groups when HD/4 <= 64.
@compute @workgroup_size(256)
fn dsa_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    let t = wid.y;
    if (h >= NH || t >= P.a[1].w) { return; }
    let kv_h = h / (NH / KVH);
    let hd4 = HD >> 2u;
    let kv_stride8 = (KVH * HD) >> 3u;
    let kv_h4 = kv_h * hd4;
    let scale = inverseSqrt(f32(HD));
    let has_ix = P.a[2].x != 0u;
    let cnt = select(0u, U[P.a[1].y + t], has_ix);
    let len = select(P.a[1].z + t + 1u, cnt, cnt > 0u);
    let sel_base = P.a[1].x + t * ITOPK;
    let use_sel = cnt > 0u;

    if (hd4 <= 64u) {
        let grp = lid >> 6u;
        let gl = lid & 63u;
        let active_d = gl < hd4;
        let qv = select(vec4<f32>(0.0), af4(P.a[0].x + (t * NH + h) * hd4 + gl) * scale, active_d);
        var acc = vec4<f32>(0.0);
        var m = -1e30;
        var l = 0.0;
        let n_iter = (len + 3u) >> 2u;
        let d4 = kv_h4 + gl;

        for (var step = 0u; step < n_iter; step++) {
            let i = step * 4u + grp;
            let live = i < len;
            var kv = vec4<f32>(0.0);
            var v_off = 0u;
            if (live && active_d) {
                let p = select(i, U[sel_base + i], use_sel);
                let k_off = P.a[0].z + p * kv_stride8 + (d4 >> 1u);
                v_off = P.a[0].w + p * kv_stride8 + (d4 >> 1u);
                let pk = S[k_off];
                kv = select(
                    vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)),
                    vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w)),
                    (d4 & 1u) != 0u,
                );
            }
            var dot_v = 0.0;
            if (hd4 <= 32u) {
                dot_v = warp_sum(lid, select(0.0, dot(qv, kv), live && active_d));
            } else {
                let wdot = warp_sum(lid, select(0.0, dot(qv, kv), live && active_d));
                if ((lid & 31u) == 0u) { ws[lid >> 5u] = wdot; }
                workgroupBarrier();
                dot_v = ws[grp * 2u] + ws[grp * 2u + 1u];
                workgroupBarrier();
            }
            if (live) {
                let m_new = max(m, dot_v);
                let alpha = select(0.0, exp(m - m_new), l > 0.0);
                let w = exp(dot_v - m_new);
                m = m_new;
                l = l * alpha + w;
                if (active_d) {
                    let pv = S[v_off];
                    let vv = select(
                        vec4<f32>(unpack2x16float(pv.x), unpack2x16float(pv.y)),
                        vec4<f32>(unpack2x16float(pv.z), unpack2x16float(pv.w)),
                        (d4 & 1u) != 0u,
                    );
                    acc = acc * alpha + w * vv;
                }
            }
        }
        if (gl == 0u) {
            ssc[grp] = m;
            ssc[4u + grp] = l;
        }
        if (active_d) {
            x_sh[grp * 64u + gl] = acc;
        }
        workgroupBarrier();
        if (grp == 0u && active_d) {
            var mt = -1e30;
            for (var g = 0u; g < 4u; g++) {
                if (ssc[4u + g] > 0.0) { mt = max(mt, ssc[g]); }
            }
            var ltot = 0.0;
            var out = vec4<f32>(0.0);
            for (var g = 0u; g < 4u; g++) {
                let lg = ssc[4u + g];
                if (lg > 0.0) {
                    let wg = exp(ssc[g] - mt);
                    ltot += lg * wg;
                    out += wg * x_sh[g * 64u + gl];
                }
            }
            let inv_l = select(0.0, 1.0 / ltot, ltot > 0.0);
            aset4(P.a[0].y + (t * NH + h) * hd4 + gl, out * inv_l);
        }
        return;
    }

    let active_d = lid < hd4;
    let qv = select(vec4<f32>(0.0), af4(P.a[0].x + (t * NH + h) * hd4 + lid) * scale, active_d);
    var acc = vec4<f32>(0.0);
    var m = -1e30;
    var l = 0.0;

    for (var i = 0u; i < len; i++) {
        let p = select(i, U[sel_base + i], use_sel);
        let d4 = kv_h4 + lid;
        let k_off = P.a[0].z + p * kv_stride8 + (d4 >> 1u);
        let v_off = P.a[0].w + p * kv_stride8 + (d4 >> 1u);
        var kv = vec4<f32>(0.0);
        if (active_d) {
            let pk = S[k_off];
            kv = select(
                vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)),
                vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w)),
                (d4 & 1u) != 0u,
            );
        }
        let dot_v = bsum(lid, dot(qv, kv));
        let m_new = max(m, dot_v);
        let alpha = select(0.0, exp(m - m_new), i > 0u);
        let w = exp(dot_v - m_new);
        m = m_new;
        l = l * alpha + w;
        if (active_d) {
            let pv = S[v_off];
            let vv = select(
                vec4<f32>(unpack2x16float(pv.x), unpack2x16float(pv.y)),
                vec4<f32>(unpack2x16float(pv.z), unpack2x16float(pv.w)),
                (d4 & 1u) != 0u,
            );
            acc = acc * alpha + w * vv;
        }
    }
    let inv_l = select(0.0, 1.0 / l, l > 0.0);
    if (active_d) {
        aset4(P.a[0].y + (t * NH + h) * hd4 + lid, acc * inv_l);
    }
}

// Routed expert matvec (w1 + clamped_relu2 when `which == 0`, else w2).
// P.a[0] = (x_f4, y_f4, pidx_u, tab_u), P.a[1] = (which, n, clamp_bits, width_u: the layer's experts' neurons, at most INTER).
// Grid (max(INTER, LAT).div_ceil(8), n * TOPK, 1), block 256.
@compute @workgroup_size(256)
fn moe_exp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let pick_idx = wid.y;
    if (pick_idx >= P.a[1].y * TOPK) { return; }
    let which = P.a[1].x;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let row = wid.x * 8u + warp;

    let e = U[P.a[0].z + pick_idx];
    let width = U[P.a[1].w + e];
    let place = U[P.a[0].w + e];
    // Not on the card: the host computes this pick and writes its row of the output. No rows here rather than a return,
    // since barriers follow.
    let held = place != 0xFFFFFFFFu;
    let entry = select(0u, place, held);
    let rows = select(0u, select(LAT, width, which == 0u), held);
    let cols = select(width, LAT, which == 0u);
    let page = entry & 0xFFFFFu;
    let seg = (entry >> 20u) & 0xFFu;
    let k1 = (entry >> 28u) & 3u;
    let k2 = (entry >> 30u) & 3u;
    var b16 = page * 256u; // PAGE = 4096 bytes = 256 vec4s
    var kind = k1;
    if (which != 0u) {
        b16 += mat_words16(k1, width, LAT);
        kind = k2;
    }

    let tok = pick_idx / TOPK;
    let x4 = P.a[0].x + select(pick_idx * (INTER >> 2u), tok * (LAT >> 2u), which == 0u);
    // by the launch, not by the expert: a barrier follows
    let use_sh = select(INTER, LAT, which == 0u) <= 4096u;
    if (use_sh) {
        preload_x(seg, b16, rows, cols, kind, x4, lid);
        workgroupBarrier();
    }
    var a = 0.0;
    if (row < rows) {
        if (use_sh) {
            a = rdot_sh(seg, b16, rows, cols, kind, row, lane);
        } else {
            a = rdot(seg, b16, rows, cols, kind, row, lane, x4);
        }
    }
    let rsum = warp_sum(lid, a);
    if (lane == 0u) { ws[warp] = rsum; }
    workgroupBarrier();
    let r4 = wid.x * 8u + lid * 4u;
    if (lid < 2u && r4 < rows) {
        let b = lid * 4u;
        var t = vec4<f32>(ws[b], ws[b + 1u], ws[b + 2u], ws[b + 3u]);
        if (which == 0u) {
            let cs = fp(P.a[1].z);
            let c = cs * tanh(t / cs);
            let z = vec4<f32>(0.0);
            t = select(z, c * c, c > z);
        }
        aset4(P.a[0].y + pick_idx * (select(LAT, INTER, which == 0u) >> 2u) + (r4 >> 2u), t);
    }
}

// Combine expert outputs + RMSNorm (`routed_expert_norm`):
// P.a[0] = (y2_f4, pwt_u, norm_seg, norm_w16), P.a[1] = (out_f4, n, eps_bits, 0). Grid (n, 1), block 256.
@compute @workgroup_size(256)
fn moe_combine_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].y) { return; }
    if (lid < TOPK) { ssc[lid] = fp(U[P.a[0].y + t * TOPK + lid]); }
    workgroupBarrier();
    let lat4 = LAT >> 2u;
    let ob = P.a[1].x + t * lat4;
    var ss = 0.0;
    for (var i = lid; i < lat4; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var p = 0u; p < TOPK; p++) {
            acc += ssc[p] * af4(P.a[0].x + (t * TOPK + p) * lat4 + i);
        }
        aset4(ob + i, acc);
        ss += dot(acc, acc);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(LAT) + fp(P.a[1].z));
    for (var i = lid; i < lat4; i += 256u) {
        let nw = wf(P.a[0].z, P.a[0].w + i);
        aset4(ob + i, af4(ob + i) * inv * nw);
    }
}

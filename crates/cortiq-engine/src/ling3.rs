//! Ling-3.3-flash (`bailing_moe_v3_vl`, its text model `bailing_hybrid`) on the stack of [`crate::glm_loop`].
//!
//! * 63 of the 72 layers are Kimi delta attention (`linear_core::kda_step`, with the whole decay projection and no low rank):
//!   a state of 64 x 128 x 128 numbers a layer and the last three rows of its convolutions, whatever the conversation's length.
//! * Layers 7, 15, … are latent attention: MLA whose heads read the latents through `w_kc` and answer through `w_vc`, with a
//!   sigmoid gate a head, interleaved rotary pairs, and an index over blocks of four positions. A row reads the 512 best of
//!   the blocks that are complete at it, and all of its own.
//! * The experts are chosen in the four best of eight groups; the last layers bound the two factors of their SwiGLU.
//! * A picture's rows lie around its moment for the rotary: rows and columns are counted from its middle.

use crate::glm_loop::{Blocks, Cfg, Globals, Indexer, Keys, Layer, Mix, Picks, State, load_attn, load_layer, mat_of, mm, over, turn, vec_of};
use crate::linear_core::{KdaCfg, KdaOutGate, KdaWeights};
use crate::pool::Pool;
use cortiq_core::{CmfError, CmfModel, ModelArch};
use std::sync::{Arc, OnceLock};

pub const ARCH_NAME: &str = "bailing_hybrid";

fn err(s: impl Into<String>) -> CmfError {
    CmfError::Parse(format!("{ARCH_NAME}: {}", s.into()))
}

/// Which position (temporal, height, width) turns each rotary pair: height and width take turns, the moment has the last ones.
fn axes(section: &[usize; 3]) -> Vec<u8> {
    let [t, h, w] = *section;
    (0..h + w).map(|i| 1 + (i % 2) as u8).chain(std::iter::repeat_n(0, t)).collect()
}

fn load_delta(m: &Arc<CmfModel>, p: &str, lower: f32) -> Result<KdaWeights, CmfError> {
    let a = format!("{p}self_attn.");
    let w = |n: &str| mat_of(m, &format!("{a}{n}.weight"));
    let v = |n: &str| vec_of(m, &format!("{a}{n}"));
    Ok(KdaWeights {
        q_proj: w("q_proj")?,
        k_proj: w("k_proj")?,
        v_proj: w("v_proj")?,
        conv_q: v("q_conv1d.weight")?,
        conv_k: v("k_conv1d.weight")?,
        conv_v: v("v_conv1d.weight")?,
        f_a: w("f_proj")?,
        f_b: None,
        dt_bias: v("dt_bias")?,
        a_log: v("A_log")?,
        b_proj: w("b_proj")?,
        gate: KdaOutGate::Full(w("g_proj")?),
        o_norm: v("o_norm.weight")?,
        o_proj: w("o_proj")?,
        gate_lower_bound: Some(lower),
    })
}

pub fn load(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<(Globals, Vec<Layer>, Cfg, State), CmfError> {
    let prov = model.header.provenance.as_ref().and_then(|p| p.get(ARCH_NAME)).ok_or_else(|| err("the header has no provenance of its own"))?;
    let tc = prov.get("text_config").ok_or_else(|| err("the header has no text_config"))?;
    let u = |k: &str| tc.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| err(format!("text_config has no {k}")));
    let list = |k: &str| tc.get(k).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>());
    let n_layers = u("num_hidden_layers")?;
    let kinds = list("layer_group_size").filter(|k| k.len() == n_layers).ok_or_else(|| err("layer_group_size does not name every layer"))?;
    let limits = list("expert_swiglu_limit_list").filter(|l| l.len() == n_layers).ok_or_else(|| err("expert_swiglu_limit_list does not name every layer"))?;
    if list("share_expert_swiglu_limit_list").as_ref() != Some(&limits) {
        return Err(err("the shared experts have limits of their own"));
    }
    let (rope, theta) = (u("qk_rope_head_dim")?, tc.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(arch.rope_theta));
    let section = list("mrope_section").and_then(|s| <[f64; 3]>::try_from(s).ok()).map(|s| s.map(|x| x as usize)).ok_or_else(|| err("text_config has no mrope_section"))?;
    if section.iter().sum::<usize>() * 2 != rope || section[1] != section[2] {
        return Err(err(format!("mrope_section {section:?} for {rope} rotary channels")));
    }
    let experts = arch.moe.as_ref().map(|m| m.num_experts).ok_or_else(|| err("the header has no moe"))?;
    let groups = (u("n_group")?, u("topk_group")?);
    if experts != u("num_experts")? || !experts.is_multiple_of(groups.0.max(1)) || experts / groups.0.max(1) < 2 {
        return Err(err(format!("{experts} experts in {} groups", groups.0)));
    }
    let (block, topk) = (u("index_compress_ratio")?, u("index_topk")?);
    if block == 0 || !topk.is_multiple_of(block) {
        return Err(err(format!("an index of {topk} positions in blocks of {block}")));
    }
    let (nh, dim, eps) = (u("num_attention_heads")?, u("hidden_size")?, tc.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(arch.rms_norm_eps));
    let kda = KdaCfg { num_heads: nh, head_k_dim: u("head_dim")?, head_v_dim: u("head_dim")?, conv_kernel: u("short_conv_kernel_size")?, hidden_size: dim, rms_eps: eps };
    let cfg = Cfg {
        dim,
        vocab: u("vocab_size")?,
        nh,
        nope: u("qk_nope_head_dim")?,
        rope,
        v: u("v_head_dim")?,
        lora: u("kv_lora_rank")?,
        q_lora: u("q_lora_rank")?,
        eps,
        // no layer runs twice
        prelude: n_layers,
        region: 0,
        cycles: 1,
        window: 0,
        ix_nh: u("index_n_heads")?,
        ix_hd: u("index_head_dim")?,
        topk,
        block,
        experts,
        groups,
        top_k: u("num_experts_per_tok")?,
        route_scale: tc.get("routed_scaling_factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        inter: u("intermediate_size")?,
        moe_inter: u("moe_intermediate_size")?,
        axes: axes(&section),
        invf: (0..rope / 2).map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / rope as f32)).collect(),
        visits: (0..n_layers).map(|l| (l, 0)).collect(),
        kda: Some(kda),
    };
    let lower = tc.get("kda_lower_bound").and_then(|x| x.as_f64()).ok_or_else(|| err("text_config has no kda_lower_bound"))? as f32;
    let first_dense = u("first_k_dense_replace")?;
    let layers = (0..n_layers)
        .map(|i| {
            let p = format!("model.layers.{i}.");
            let mix = if kinds[i] == 0.0 { Mix::Latent(Box::new(load_attn(model, &p, true, true)?)) } else { Mix::Delta(Box::new(load_delta(model, &p, lower)?)) };
            load_layer(model, &p, mix, i < first_dense, experts, limits[i] as f32)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let globals = Globals {
        model: model.clone(),
        embed: mat_of(model, "model.embed_tokens.weight")?,
        lm_head: mat_of(model, "lm_head.weight")?,
        norm: vec_of(model, "model.norm.weight")?,
        gates: Vec::new(),
        mtp: None,
    };
    let state = State::new(&cfg, n_layers);
    Ok((globals, layers, cfg, state))
}

/// The indexer of a layer over `n` rows at `pos0`: what they add to the keys of their blocks joins `keys`, then each row picks
/// its positions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick(ix: &Indexer, b: &Blocks, cfg: &Cfg, xn: &[f32], qr: &[f32], n: usize, pos0: usize, cs: &[f32], keys: &mut Keys, pool: Option<&Pool>) -> Picks {
    let (nh, hd, dim, rope, each) = (cfg.ix_nh, cfg.ix_hd, cfg.dim, cfg.rope, cfg.block);
    let (k, g) = (mm(&ix.wk, xn, n, pool), mm(&b.gate, xn, n, pool));
    // a position's key, gate and angles
    let part = 2 * hd + rope;
    keys.parts.truncate(pos0 * part);
    for r in 0..n {
        keys.parts.extend_from_slice(&k[r * hd..(r + 1) * hd]);
        keys.parts.extend_from_slice(&g[r * hd..(r + 1) * hd]);
        keys.parts.extend_from_slice(&cs[r * rope..(r + 1) * rope]);
    }
    keys.keys.truncate(pos0 / each * hd);
    let mut mix = vec![0.0f32; hd];
    for at in pos0 / each..(pos0 + n) / each {
        let rows: Vec<&[f32]> = keys.parts[at * each * part..(at + 1) * each * part].chunks_exact(part).collect();
        for (c, m) in mix.iter_mut().enumerate() {
            let g: Vec<f32> = rows.iter().zip(b.ape.chunks_exact(hd)).map(|(r, a)| r[hd + c] + a[c]).collect();
            let top = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = g.iter().map(|g| (g - top).exp()).collect();
            *m = rows.iter().zip(&e).map(|(r, e)| r[c] * e).sum::<f32>() / e.iter().sum::<f32>();
        }
        let mut key = vec![0.0f32; hd];
        crate::nemochonk::layer_norm(&mix, &ix.kn_w, &ix.kn_b, 1e-6, &mut key);
        // the block stands where its first position does
        turn(&mut key[..rope], &rows[0][2 * hd..]);
        keys.keys.extend_from_slice(&key);
    }
    let most = cfg.topk / each;
    if (pos0 + n) / each <= most {
        return vec![None; n];
    }
    let mut q = mm(&ix.wq, qr, n, pool);
    for (i, q) in q.chunks_exact_mut(hd).enumerate() {
        turn(&mut q[..rope], &cs[i / nh * rope..(i / nh + 1) * rope]);
    }
    let keys = &keys.keys[..];
    let picks: Vec<OnceLock<Option<Vec<u32>>>> = (0..n).map(|_| OnceLock::new()).collect();
    over(pool, n, &|r| {
        let len = pos0 + r + 1;
        let blocks = len / each;
        if blocks <= most {
            let _ = picks[r].set(None);
            return;
        }
        let x = &xn[r * dim..(r + 1) * dim];
        let w: Vec<f32> = ix.wp.chunks_exact(dim).map(|w| crate::glm_loop::dot(w, x)).collect();
        let score: Vec<f32> = keys[..blocks * hd]
            .chunks_exact(hd)
            .map(|k| w.iter().zip(q[r * nh * hd..(r + 1) * nh * hd].chunks_exact(hd)).map(|(w, q)| w * crate::glm_loop::dot(q, k).max(0.0)).sum())
            .collect();
        let mut order: Vec<u32> = (0..blocks as u32).collect();
        order.select_nth_unstable_by(most - 1, |&a, &b| score[b as usize].total_cmp(&score[a as usize]).then(a.cmp(&b)));
        order.truncate(most);
        order.sort_unstable();
        let each = each as u32;
        let _ = picks[r].set(Some(order.iter().flat_map(|b| b * each..(b + 1) * each).chain(blocks as u32 * each..len as u32).collect()));
    });
    picks.into_iter().map(|p| p.into_inner().unwrap_or(None)).collect()
}

/// (temporal, height, width) of every position of a prompt of `n`; a picture is (first position, rows down, across). Its rows lie
/// around its moment, and the text goes on from the next one.
pub fn places(n: usize, pictures: &[(usize, usize, usize)]) -> Vec<[i32; 3]> {
    let mut out = Vec::with_capacity(n);
    let mut next = 0i32;
    for &(first, gh, gw) in pictures {
        while out.len() < first {
            out.push([next; 3]);
            next += 1;
        }
        let (gh, gw) = (gh as i32, gw as i32);
        for y in 0..gh {
            for x in 0..gw {
                out.push([next, next + y - (gh - 1) / 2, next + x - (gw - 1) / 2]);
            }
        }
        next += 1;
    }
    while out.len() < n {
        out.push([next; 3]);
        next += 1;
    }
    out
}

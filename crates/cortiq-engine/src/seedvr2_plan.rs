//! The SeedVR2 autoencoder half as the cards run it: the chain of
//! [`SvVaeOp`]s walked once into steps over two activation arrays.
//!
//! A step takes with it what it can do on the way: the norm in front of a
//! convolution and the upsampler's pixel shuffle are applied while the
//! convolution's operand is built, so neither writes an activation of its
//! own. A resnet's kept input is the array it already lies in, not a copy:
//! the branch goes on in the other one, and its second convolution, whose
//! width does not change, writes over its own input a band of rows at a time.
//! Two arrays are then enough where a copy a stage would take three, each as
//! large as the largest activation.

use crate::gpu::SvVaeOp;

/// The two halves of a weight: the matrix and its bias.
type Wb<'a> = (&'a [f32], &'a [f32]);

/// GroupNorm(32, affine) and the optional SiLU after it.
#[derive(Clone, Copy)]
pub(crate) struct SvNorm<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub silu: bool,
}

/// A 3x3 convolution `[oc][ic][9]` with what is folded into it.
#[derive(Clone, Copy)]
pub(crate) struct SvConv<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub ic: usize,
    pub oc: usize,
    /// The norm the operand goes through.
    pub norm: Option<SvNorm<'a>>,
    /// The upsampler in front: a 1x1 to `4 ic` channels and the 2x shuffle.
    pub up: Option<Wb<'a>>,
    /// Stride 2, one zero row and column on the far side.
    pub down: bool,
}

/// The mid block's attention over `c` channels.
#[derive(Clone, Copy)]
pub(crate) struct SvAttn<'a> {
    pub norm: SvNorm<'a>,
    pub q: Wb<'a>,
    pub k: Wb<'a>,
    pub v: Wb<'a>,
    pub o: Wb<'a>,
}

#[derive(Clone, Copy)]
pub(crate) enum SvWork<'a> {
    Conv(SvConv<'a>),
    /// A 1x1 convolution `[oc][ic]`.
    Point { w: &'a [f32], b: &'a [f32], oc: usize },
    /// `dst += src`, through a 1x1 convolution when the widths differ.
    Add { via: Option<Wb<'a>>, sc: usize },
    Attn(SvAttn<'a>),
}

/// One step: from array `src` (`c` channels at `h` x `w`) into array `dst`.
#[derive(Clone, Copy)]
pub(crate) struct SvStep<'a> {
    pub work: SvWork<'a>,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub src: usize,
    pub dst: usize,
}

pub(crate) struct SvProgram<'a> {
    pub steps: Vec<SvStep<'a>>,
    /// The values each array holds at its largest.
    pub arr: [usize; 2],
    /// The array, the channels and the size of the result.
    pub out: (usize, usize, usize, usize),
    /// The largest `h * w * c` and `h * w` an attention takes (0: none).
    pub attn: usize,
    pub attn_px: usize,
}

#[cfg_attr(not(all(target_os = "linux", feature = "cuda")), allow(dead_code))]
impl<'a> SvProgram<'a> {
    /// Every weight the steps read, with `(oc, ic)` for a 3x3 convolution's.
    pub(crate) fn weights(&self) -> Vec<(&'a [f32], Option<(usize, usize)>)> {
        let mut v = Vec::new();
        for s in &self.steps {
            let mut flat: Vec<&'a [f32]> = Vec::new();
            match &s.work {
                SvWork::Conv(k) => {
                    v.push((k.w, Some((k.oc, k.ic))));
                    flat.push(k.b);
                    flat.extend(k.norm.iter().flat_map(|n| [n.w, n.b]));
                    flat.extend(k.up.iter().flat_map(|u| [u.0, u.1]));
                }
                SvWork::Point { w, b, .. } => flat.extend([*w, *b]),
                SvWork::Add { via, .. } => flat.extend(via.iter().flat_map(|u| [u.0, u.1])),
                SvWork::Attn(a) => {
                    flat.extend([a.norm.w, a.norm.b]);
                    flat.extend([a.q, a.k, a.v, a.o].iter().flat_map(|u| [u.0, u.1]));
                }
            }
            v.extend(flat.into_iter().map(|w| (w, None)));
        }
        v
    }
}

fn err<T>(what: &str) -> Result<T, String> {
    Err(what.to_string())
}

/// `ops` over an input of `c0` channels at `h0` x `w0`, in array 0.
pub(crate) fn plan<'a>(ops: &[SvVaeOp<'a>], c0: usize, h0: usize, w0: usize) -> Result<SvProgram<'a>, String> {
    if ops.is_empty() || c0 == 0 || h0 == 0 || w0 == 0 {
        return err("no stages, or an empty input");
    }
    let (mut c, mut h, mut w) = (c0, h0, w0);
    let mut cur = 0usize;
    let mut arr = [c0 * h0 * w0, 0];
    let (mut attn, mut attn_px) = (0usize, 0usize);
    // the array and the width of a resnet's kept input
    let mut kept: Option<(usize, usize)> = None;
    let mut steps = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        let mut norm = None;
        let mut up = None;
        match &ops[i] {
            SvVaeOp::Gn { w: gw, b: gb, c: gc, silu } => {
                if *gc != c || gw.len() != c || gb.len() != c || !c.is_multiple_of(32) {
                    return err("a norm of the wrong shape");
                }
                norm = Some(SvNorm { w: gw, b: gb, silu: *silu });
                i += 1;
            }
            SvVaeOp::Upsample { w: uw, b: ub, c: uc } => {
                if *uc != c || uw.len() != 4 * c * c || ub.len() != 4 * c {
                    return err("an upsampler of the wrong shape");
                }
                up = Some((*uw, *ub));
                i += 1;
            }
            _ => {}
        }
        let Some(op) = ops.get(i) else { return err("a chain that ends before its convolution") };
        let folded = norm.is_some() || up.is_some();
        // a step that is not in place goes to the array it does not read; the
        // kept input stays where it is
        let away = 1 - cur;
        let taken = kept.is_some_and(|(a, _)| a == away);
        let (h1, w1) = (h, w);
        let c1 = c;
        let (work, dst) = match op {
            SvVaeOp::Conv { w: cw, b, ic, oc } | SvVaeOp::Down { w: cw, b, ic, oc } => {
                let down = matches!(op, SvVaeOp::Down { .. });
                if *ic != c || *oc == 0 || cw.len() != oc * ic * 9 || b.len() != *oc {
                    return err("a convolution of the wrong shape");
                }
                if taken && (down || up.is_some() || ic != oc) {
                    return err("a branch that changes its size twice");
                }
                if up.is_some() {
                    (h, w) = (2 * h, 2 * w);
                }
                if down {
                    if h < 2 || w < 2 || !h.is_multiple_of(2) || !w.is_multiple_of(2) || folded {
                        return err("a downsampler on an odd frame");
                    }
                    (h, w) = (h / 2, w / 2);
                }
                c = *oc;
                (SvWork::Conv(SvConv { w: cw, b, ic: *ic, oc: *oc, norm, up, down }), if taken { cur } else { away })
            }
            _ if folded => return err("a norm or an upsampler without its convolution"),
            SvVaeOp::Point { w: pw, b, ic, oc } => {
                if *ic != c || *oc == 0 || pw.len() != oc * ic || b.len() != *oc || taken {
                    return err("a 1x1 convolution of the wrong shape");
                }
                c = *oc;
                (SvWork::Point { w: pw, b, oc: *oc }, away)
            }
            SvVaeOp::Save => {
                kept = Some((cur, c));
                i += 1;
                continue;
            }
            SvVaeOp::Add { via } => {
                let Some((a, sc)) = kept.take() else { return err("an add without what it adds") };
                if a == cur {
                    return err("an add of an activation to itself");
                }
                match via {
                    None if sc != c => return err("an add of two widths"),
                    Some((vw, vb)) if vw.len() != sc * c || vb.len() != c => return err("a shortcut of the wrong shape"),
                    _ => {}
                }
                steps.push(SvStep { work: SvWork::Add { via: *via, sc }, c, h, w, src: a, dst: cur });
                i += 1;
                continue;
            }
            SvVaeOp::Attn { gn_w, gn_b, q, k, v, o, c: ac } => {
                if *ac != c || gn_w.len() != c || gn_b.len() != c || !c.is_multiple_of(32) || taken {
                    return err("an attention of the wrong width");
                }
                if [q, k, v, o].iter().any(|(pw, pb)| pw.len() != c * c || pb.len() != c) {
                    return err("an attention projection of the wrong shape");
                }
                attn = attn.max(c * h * w);
                attn_px = attn_px.max(h * w);
                let norm = SvNorm { w: gn_w, b: gn_b, silu: false };
                (SvWork::Attn(SvAttn { norm, q: *q, k: *k, v: *v, o: *o }), away)
            }
            SvVaeOp::Gn { .. } | SvVaeOp::Upsample { .. } => return err("two norms in a row"),
        };
        steps.push(SvStep { work, c: c1, h: h1, w: w1, src: cur, dst });
        cur = dst;
        arr[cur] = arr[cur].max(c * h * w);
        i += 1;
    }
    Ok(SvProgram { steps, arr, out: (cur, c, h, w), attn, attn_px })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wb(n: usize, b: usize) -> (Vec<f32>, Vec<f32>) {
        (vec![0.0; n], vec![0.0; b])
    }

    #[test]
    fn a_resnet_and_an_upsampler_take_two_arrays() {
        let (n4, n8) = (wb(32, 32), wb(64, 64));
        let (c1, c2, sc, up, uc) = (wb(32 * 64 * 9, 64), wb(64 * 64 * 9, 64), wb(32 * 64, 64), wb(4 * 64 * 64, 256), wb(64 * 64 * 9, 64));
        let ops = [
            SvVaeOp::Save,
            SvVaeOp::Gn { w: &n4.0, b: &n4.1, c: 32, silu: true },
            SvVaeOp::Conv { w: &c1.0, b: &c1.1, ic: 32, oc: 64 },
            SvVaeOp::Gn { w: &n8.0, b: &n8.1, c: 64, silu: true },
            SvVaeOp::Conv { w: &c2.0, b: &c2.1, ic: 64, oc: 64 },
            SvVaeOp::Add { via: Some((&sc.0, &sc.1)) },
            SvVaeOp::Upsample { w: &up.0, b: &up.1, c: 64 },
            SvVaeOp::Conv { w: &uc.0, b: &uc.1, ic: 64, oc: 64 },
        ];
        let p = plan(&ops, 32, 6, 10).unwrap();
        // the norms and the shuffle went into the convolutions
        assert_eq!(p.steps.len(), 4);
        let at: Vec<(usize, usize)> = p.steps.iter().map(|s| (s.src, s.dst)).collect();
        assert_eq!(at, [(0, 1), (1, 1), (0, 1), (1, 0)]);
        assert_eq!(p.out, (0, 64, 12, 20));
        assert_eq!(p.arr, [64 * 12 * 20, 64 * 6 * 10]);
        // and every weight is counted once
        let all: usize = [&n4, &n8, &c1, &c2, &sc, &up, &uc].iter().map(|w| w.0.len() + w.1.len()).sum();
        assert_eq!(p.weights().iter().map(|w| w.0.len()).sum::<usize>(), all);
        assert_eq!(p.weights().iter().filter(|w| w.1.is_some()).count(), 3);
        assert!(plan(&ops, 32, 0, 10).is_err());
    }

    #[test]
    fn a_wrong_shape_is_refused_before_anything_runs() {
        let (n, c) = (wb(32, 32), wb(32 * 32 * 9 - 1, 32));
        let bad = [SvVaeOp::Gn { w: &n.0, b: &n.1, c: 32, silu: true }, SvVaeOp::Conv { w: &c.0, b: &c.1, ic: 32, oc: 32 }];
        assert!(plan(&bad, 32, 4, 4).is_err());
        assert!(plan(&bad[..1], 32, 4, 4).is_err());
        assert!(plan(&[SvVaeOp::Add { via: None }], 32, 4, 4).is_err());
        let (q, h) = (wb(32 * 32, 32), wb(16 * 32, 32));
        // half of the attention's k is missing
        let at = SvVaeOp::Attn { gn_w: &n.0, gn_b: &n.1, q: (&q.0, &q.1), k: (&h.0, &h.1), v: (&q.0, &q.1), o: (&q.0, &q.1), c: 32 };
        assert!(plan(&[SvVaeOp::Save, at, SvVaeOp::Add { via: None }], 32, 4, 4).is_err());
    }
}

//! GLM-5.4 (`glm_loop`) on wgpu (Vulkan / DX12 / Metal), beside NemoChonk's stack, whose matrix kernels, layout of weights
//! and bank of experts it borrows (`crate::glm_loop` has the semantics, `gpu_cuda::hyb::glm_loop` the CUDA twin).
//!
//! A call of up to `CMF_GLM_ROWS` rows goes visit by visit. With every expert on the card a call is one submit; else a layer's
//! choice comes to the host with the rows it is for, the host computes the experts the card does not hold while the card is
//! at the others, and the busiest of the missed ones move in for the next call.
//!
//! Every state a later token reads is stored by position, so a sequence goes back by its position alone; but for Ling-3.3-flash's
//! delta layers, whose states [`delta`] keeps.

mod delta;

use super::super::host_mem;
use super::tiles::{BLOCKS, SHAPE, UNIT_ROWS};
use super::*;
use crate::glm_loop::{Attn, Cfg, Ffn, Globals, Glu, Layer, Media, Maps, Mix, Moe, No};
use crate::glm_loop_talks::{Card, HELD, Model, Move, SPARE, STEPS, Said, Seats, Stack, Step as Asked, between, holds as held};

const KERNELS: &str = include_str!("glm_loop.wgsl");
/// The feed-forward's factors in one: silu(g) u; with a limit the one at most that, the other within it and its negative.
const GATED: &str = "fn gated(g: vec4<f32>, u: vec4<f32>, lim: f32) -> vec4<f32> {
    let s = siluf4(g);
    if (lim > 0.0) { return min(s, vec4<f32>(lim)) * clamp(u, vec4<f32>(-lim), vec4<f32>(lim)); }
    return s * u;
}
";
/// Rows of a decode step: a token and its drafts.
const STEP: usize = crate::gpu::GLM_LOOP_STEP;
/// Keys an attention tile takes, positions an index workgroup scores (`KT`, `IT` in `glm_loop.wgsl`).
const KT: usize = 128;
const IT: usize = 32;
/// Rows whose attention goes at once.
const PARTS: usize = 64;

/// The kernels, the shared ones first.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum G {
    Mv,
    Mv4,
    Copy,
    Isel,
    Topk,
    ArgPart,
    ArgAll,
    Norm,
    Out,
    Gate,
    Silu,
    Move,
    Bank,
    Key,
    Iscore,
    Qlat,
    Attn,
    Merge,
    Exp,
    // what only some models have (`delta.rs`)
    Iblock,
    Iring,
    Ipick,
    Icount,
    Kfront,
    Kscan,
    Kring,
    Kout,
    // one codec each, with subgroups
    MvQ4,
    Mv4Q4,
    MvQ8,
    Mv4Q8,
    MvF32,
    UpQ4,
    UpQ2,
    DownQ4,
    DownQ2,
    // many rows at once (`tiles.rs`)
    Order,
    Mm,
    MupQ4,
    MupQ2,
    MdownQ4,
    MdownQ2,
}

const NAMES: [&str; 42] = [
    "mv", "mv4", "copy_rows", "dsa_isel", "moe_topk", "arg_part", "arg_all", "gl_norm", "gl_out", "gl_gate", "gl_silu", "gl_move", "gl_bank", "gl_key", "gl_iscore", "gl_qlat", "gl_attn", "gl_merge",
    "gl_exp", "gl_iblock", "gl_iring", "gl_ipick", "gl_icount", "gl_kfront", "gl_kscan", "gl_kring", "gl_kout", "mv_q4", "mv4_q4", "mv_q8", "mv4_q8", "mv_f32", "gl_up_q4", "gl_up_q2", "gl_down_q4", "gl_down_q2", "gl_order", "gl_mm", "gl_mup_q4", "gl_mup_q2", "gl_mdown_q4", "gl_mdown_q2",
];
/// The last ones, for cards with subgroups of 32.
const SG_NAMES: usize = 15;

/// The kernels a card and a model have use for.
fn used(k: usize, cfg: &Cfg, sg: bool) -> bool {
    if k >= NAMES.len() - SG_NAMES {
        return sg;
    }
    match k {
        k if (G::Iblock as usize..=G::Icount as usize).contains(&k) => cfg.block > 1,
        k if (G::Kfront as usize..=G::Kout as usize).contains(&k) => cfg.kda.is_some(),
        _ => true,
    }
}

fn env(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// A dispatch: its kernel, parameters and grid.
struct Go {
    k: G,
    p: [u32; PW],
    grid: [u32; 3],
}

fn go(k: G, rows: &[[u32; 4]], grid: [usize; 3]) -> Go {
    let Job { p, grid, .. } = job(K::Mv, rows, grid);
    Go { k, p, grid }
}

/// The products of `jobs`, by kernels of a codec's own where the card has them.
fn mvs(jobs: &[Mv], n: usize, sg: bool) -> impl Iterator<Item = Go> {
    mv_jobs(jobs, n, 1.0, sg).collect::<Vec<_>>().into_iter().map(|j| {
        let k = match j.k {
            K::Mv4 => G::Mv4,
            K::MvQ4 => G::MvQ4,
            K::Mv4Q4 => G::Mv4Q4,
            K::MvQ8 => G::MvQ8,
            K::Mv4Q8 => G::Mv4Q8,
            K::MvF32 => G::MvF32,
            _ => G::Mv,
        };
        Go { k, p: j.p, grid: j.grid }
    })
}

/// The products of `jobs` for `n` rows: from `d.many` rows on the q4tp ones go by tiles.
fn products(d: &Dev, jobs: &[Mv], n: usize, out: &mut Vec<Go>) {
    let tiled = |j: &Mv| n >= d.many && j.m.kind == 0;
    let [rows, toks] = d.dense;
    for j in jobs.iter().filter(|j| tiled(j)) {
        let (m, p) = (j.m, [j.x_f, j.xs_f as u32, j.y_f, j.ys_f as u32]);
        out.push(go(G::Mm, &[[m.at.seg, m.at.w, m.rows as u32, m.cols as u32], p, [n as u32, 0, 0, 0]], [m.rows.div_ceil(rows), n.div_ceil(toks), 1]));
    }
    let rest: Vec<Mv> = jobs.iter().filter(|j| !tiled(j)).copied().collect();
    if !rest.is_empty() {
        out.extend(mvs(&rest, n, d.sg));
    }
}

/// A pass of the picked experts of one codec, 4 rows a subgroup, as `expert_kernel` but gated: gate and up in one, or down.
fn expert(name: &str, up: bool, kind: u32) -> String {
    let (rows, cols, x0) = if up { ("INTER", "H", "(wid.y / TOPK) * H4") } else { ("H", "INTER", "wid.y * (INTER / 4u)") };
    let sums = row_sums(kind, 1, 4, 2);
    let mut s = format!(
        "@compute @workgroup_size(256)\n\
         fn {name}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         let place = U[P.a[0].w + U[P.a[0].z + wid.y]];\n\
         let rows = {rows};\nlet cols = {cols};\nlet base = (wid.x * 8u + (lid >> 5u)) * 4u;\n\
         if (place == FULL || base >= rows) {{ return; }}\n\
         let lane = lid & 31u;\nlet nt = 1u;\nlet seg = (place >> 20u) & 0xFFu;\n\
         let step = mat_words16((place >> 28u) & 3u, INTER, H);\nlet first = (place & 0xFFFFFu) * 256u;\n\
         let x0 = P.a[0].x + {x0};\nvar o = vec4<f32>();\n"
    );
    if up {
        s += &format!("{{\nlet b16 = first;\n{sums}o = t0;\n}}\n{{\nlet b16 = first + step;\n{sums}o = gated(o, t0, fp(P.a[1].x));\n}}\n");
    } else {
        s += &format!("{{\nlet b16 = first + 2u * step;\n{sums}o = t0;\n}}\n");
    }
    s + &format!("if (lane == 0u) {{ aset4(P.a[0].y + wid.y * ({rows} / 4u) + (base >> 2u), o); }}\n}}\n")
}

/// `seat`: 16-byte words of a conversation's state.
fn head(cfg: &Cfg, seat: usize, segs: usize, array: bool, sg: bool) -> String {
    let [kh, kv, kt] = cfg.kda.map_or([1, 64, 4], |k| [k.num_heads, k.head_v_dim, k.conv_kernel]);
    let maps = format!("const MAPS: bool = {};\n", cfg.block > 1);
    let text = frame(
        &[
            ("H", cfg.dim),
            ("NH", cfg.nh),
            ("NP", cfg.nope),
            ("RD", cfg.rope),
            ("VD", cfg.v),
            ("LR", cfg.lora),
            ("QL", cfg.q_lora),
            ("NI", cfg.ix_nh),
            ("NI_S", cfg.ix_nh.next_multiple_of(4)),
            ("ID", cfg.ix_hd),
            ("ITOPK", cfg.topk / cfg.block),
            ("BL", cfg.block),
            ("PICKS", cfg.reads()),
            ("XH", kh),
            ("XK", delta::XK),
            ("XV", kv),
            ("XT", kt),
            ("SEAT_W", seat),
            ("XG", cfg.groups.0),
            ("XGK", cfg.groups.1),
            ("INTER", cfg.moe_inter),
            ("NE", cfg.experts),
            ("NE_S", cfg.experts.next_multiple_of(4)),
            ("TOPK", cfg.top_k),
        ],
        segs,
        array,
        sg,
    );
    text + &maps + GATED
}

/// The module of the kernels on the matrix units.
fn unit_source(cfg: &Cfg, segs: usize, array: bool) -> String {
    // `A` is the matrix units' word there
    let head = head(cfg, 0, segs, array, true).replace("> A:", "> A_:").replace("(A[", "(A_[").replace("{ A[", "{ A_[").replace("= A[", "= A_[");
    super::tiles::UNITS.to_string() + &head + "const H4: u32 = H / 4u;\n" + &super::tiles::unit_kernels()
}

fn source(cfg: &Cfg, seat: usize, segs: usize, array: bool, sg: bool) -> String {
    let mut s = head(cfg, seat, segs, array, sg);
    // a thread's place in its subgroup, or in its 32 threads
    s += &if sg { KERNELS.to_string() } else { KERNELS.replace(", @builtin(subgroup_invocation_id) sid: u32) {//sid", ") {\n    let sid = lid & 31u;") };
    s += &format!("const SG: bool = {sg};\n");
    if delta::own(cfg) {
        s += &delta::source(sg);
    }
    if cfg.groups.1 < cfg.groups.0 {
        s = s.replace("//groups", " keep_groups(lid);");
    }
    // sums and maxima of 4 numbers at once: over a subgroup (32 threads), over the workgroup
    s += if sg {
        // 8 sums of a subgroup's threads at once: thread `sid` leaves with that of v[sid / 4], after 9 exchanges instead of 40
        "fn crossed(lid: u32, sid: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>, v4: vec4<f32>, v5: vec4<f32>, v6: vec4<f32>, v7: vec4<f32>) -> vec4<f32> {\n\
             let a = (sid & 16u) != 0u;\n\
             let b = (sid & 8u) != 0u;\n\
             let c = (sid & 4u) != 0u;\n\
             let a0 = select(v0, v4, a) + subgroupShuffleXor(select(v4, v0, a), 16u);\n\
             let a1 = select(v1, v5, a) + subgroupShuffleXor(select(v5, v1, a), 16u);\n\
             let a2 = select(v2, v6, a) + subgroupShuffleXor(select(v6, v2, a), 16u);\n\
             let a3 = select(v3, v7, a) + subgroupShuffleXor(select(v7, v3, a), 16u);\n\
             let b0 = select(a0, a2, b) + subgroupShuffleXor(select(a2, a0, b), 8u);\n\
             let b1 = select(a1, a3, b) + subgroupShuffleXor(select(a3, a1, b), 8u);\n\
             var t = select(b0, b1, c) + subgroupShuffleXor(select(b1, b0, c), 4u);\n\
             t += subgroupShuffleXor(t, 2u);\n\
             return t + subgroupShuffleXor(t, 1u);\n\
         }\n\
         fn warp_sum4(lid: u32, v: vec4<f32>) -> vec4<f32> { return subgroupAdd(v); }\n\
         fn bsum4(lid: u32, v: vec4<f32>) -> vec4<f32> {\n\
             let s = subgroupAdd(v);\n\
             if ((lid & 31u) == 0u) { ws4[lid >> 5u] = s; }\n\
             workgroupBarrier();\n\
             var t = ws4[0];\n\
             for (var i = 1u; i < 8u; i++) { t += ws4[i]; }\n\
             workgroupBarrier();\n\
             return t;\n\
         }\n\
         fn bmax4(lid: u32, v: vec4<f32>) -> vec4<f32> {\n\
             let s = subgroupMax(v);\n\
             if ((lid & 31u) == 0u) { ws4[lid >> 5u] = s; }\n\
             workgroupBarrier();\n\
             var t = ws4[0];\n\
             for (var i = 1u; i < 8u; i++) { t = max(t, ws4[i]); }\n\
             workgroupBarrier();\n\
             return t;\n\
         }\n"
    } else {
        "fn crossed(lid: u32, sid: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>, v4: vec4<f32>, v5: vec4<f32>, v6: vec4<f32>, v7: vec4<f32>) -> vec4<f32> {\n\
             let t0 = warp_sum4(lid, v0);\n\
             let t1 = warp_sum4(lid, v1);\n\
             let t2 = warp_sum4(lid, v2);\n\
             let t3 = warp_sum4(lid, v3);\n\
             let t4 = warp_sum4(lid, v4);\n\
             let t5 = warp_sum4(lid, v5);\n\
             let t6 = warp_sum4(lid, v6);\n\
             let t7 = warp_sum4(lid, v7);\n\
             let l = select(select(t0, t1, (sid & 4u) != 0u), select(t2, t3, (sid & 4u) != 0u), (sid & 8u) != 0u);\n\
             let h = select(select(t4, t5, (sid & 4u) != 0u), select(t6, t7, (sid & 4u) != 0u), (sid & 8u) != 0u);\n\
             return select(l, h, (sid & 16u) != 0u);\n\
         }\n\
         fn warp_sum4(lid: u32, v: vec4<f32>) -> vec4<f32> {\n\
             ws4[lid] = v;\n\
             workgroupBarrier();\n\
             for (var o = 16u; o > 0u; o >>= 1u) {\n\
                 if ((lid & 31u) < o) { ws4[lid] += ws4[lid + o]; }\n\
                 workgroupBarrier();\n\
             }\n\
             let t = ws4[lid & ~31u];\n\
             workgroupBarrier();\n\
             return t;\n\
         }\n\
         fn bsum4(lid: u32, v: vec4<f32>) -> vec4<f32> {\n\
             ws4[lid] = v;\n\
             workgroupBarrier();\n\
             for (var o = 128u; o > 0u; o >>= 1u) {\n\
                 if (lid < o) { ws4[lid] += ws4[lid + o]; }\n\
                 workgroupBarrier();\n\
             }\n\
             let t = ws4[0];\n\
             workgroupBarrier();\n\
             return t;\n\
         }\n\
         fn bmax4(lid: u32, v: vec4<f32>) -> vec4<f32> {\n\
             ws4[lid] = v;\n\
             workgroupBarrier();\n\
             for (var o = 128u; o > 0u; o >>= 1u) {\n\
                 if (lid < o) { ws4[lid] = max(ws4[lid], ws4[lid + o]); }\n\
                 workgroupBarrier();\n\
             }\n\
             let t = ws4[0];\n\
             workgroupBarrier();\n\
             return t;\n\
         }\n"
    };
    if sg {
        s += &super::tiles::kernels();
        for (name, up, kind) in [("gl_up_q4", true, 0), ("gl_up_q2", true, 1), ("gl_down_q4", false, 0), ("gl_down_q2", false, 1)] {
            s += &expert(name, up, kind);
        }
    }
    s
}

struct IdxD {
    wq: Mat,
    wk: Mat,
    wp: Mat,
    kn_w: At,
    kn_b: At,
    /// the index keys by position, in `S`
    keys: u32,
    blocks: Option<delta::BlockD>,
}

struct AttnD {
    qa: Mat,
    qn: At,
    qb: Mat,
    kva: Mat,
    kvn: At,
    /// kv_b's nibbles as the file has them, a scale a group of 32; heads' maps of their own as f16 rows
    kvb: [At; 2],
    o: Mat,
    ix: Option<IdxD>,
    /// what weighs the heads' values
    gate: Option<Mat>,
}

enum MixD {
    Latent(AttnD),
    Delta(delta::DeltaD),
}

struct MoeD {
    /// the layer's number among those with experts
    at: usize,
    gate: Mat,
    bias: At,
    shared: [Mat; 3],
    tab: u32,
    /// the experts' factors end there (0: nowhere)
    limit: f32,
}

enum FfnD {
    Dense([Mat; 3]),
    Moe(MoeD),
}

struct LayerD {
    in_norm: At,
    post_norm: At,
    mix: MixD,
    ffn: FfnD,
}

impl LayerD {
    fn latent(&self) -> Option<&AttnD> {
        if let MixD::Latent(a) = &self.mix { Some(a) } else { None }
    }

    fn index(&self) -> Option<&IdxD> {
        self.latent()?.ix.as_ref()
    }
}

struct MtpD {
    eh: Mat,
    enorm: At,
    hnorm: At,
    norm: At,
    layer: LayerD,
}

/// Working memory of a pass: vec4 offsets in `A`, words in `U`. One for a few rows, one for a prompt's, so that a step can
/// run between two layers of a prompt.
#[derive(Default)]
struct Room {
    rows: usize,
    /// by row: where its conversation's caches begin and its position there; the same for the draft layer
    cr: u32,
    mcr: u32,
    emb: u32,
    h: u32,
    start: u32,
    x: u32,
    ya: u32,
    q: u32,
    kv: u32,
    ik: u32,
    yq: u32,
    iq: u32,
    iw: u32,
    ql: u32,
    part: u32,
    o: u32,
    gate: u32,
    g: u32,
    u: u32,
    y1: u32,
    y2: u32,
    sh: u32,
    cs: u32,
    logits: u32,
    /// hidden rows after the output norm: of the position before the call, then of the call
    hid: u32,
    pair: u32,
    mh: u32,
    mcs: u32,
    scores: u32,
    /// the index's picks and their number, `chain` after `chain`
    picks: u32,
    counts: u32,
    pidx: u32,
    pwt: u32,
    /// the picks an expert after another, and where an expert's lie
    order: u32,
    spans: u32,
    arg_tmp: u32,
    arg: u32,
    own: delta::Desk,
}

/// What the draft layer needs of a conversation: the normed hidden rows of its last positions in `A`, (the first, how many),
/// and whom it has read as the token at a position: (position, token).
#[derive(Default)]
struct Talk {
    hid: u32,
    hid_at: Option<(usize, usize)>,
    read: Option<(usize, u32)>,
}

struct Dev {
    uid: u64,
    pipes: Vec<Option<wgpu::ComputePipeline>>,
    bg: [wgpu::BindGroup; 2],
    prm: wgpu::Buffer,
    a: wgpu::Buffer,
    s: wgpu::Buffer,
    u: wgpu::Buffer,
    segs: Vec<wgpu::Buffer>,
    stage: wgpu::Buffer,
    pick_stage: wgpu::Buffer,
    dma: Option<host_mem::SysBuf>,
    dma_half: bool,
    copies: Vec<(u64, usize, u64, u64)>,
    /// the host's rows on their way to `y2`
    y_stage: Option<host_mem::SysBuf>,
    y_copies: Vec<(u64, u64, u64)>,
    sg: bool,
    /// the codec of all the experts' gate and up, and of their down
    kinds: [Option<u32>; 2],
    layers: Vec<LayerD>,
    mtp: Option<MtpD>,
    norm: At,
    gates: Vec<(At, f32)>,
    head: Mat,
    bank: Bank,
    /// the memory of the pass that runs, and the other one
    room: Room,
    few: Room,
    /// keys and values by visit, in `S`, those of all conversations (FULL: a delta layer's); the draft layer's last
    banks: Vec<u32>,
    stands: delta::Stands,
    /// whose positions are where, and what else belongs to each of them
    seats: Seats,
    talks: Vec<Talk>,
    /// whose prompts are being read
    reading: Vec<u64>,
    rows: usize,
    /// from how many rows of a pass on the products go by tiles
    many: usize,
    /// weight rows and input rows of such a kernel's workgroup
    dense: [usize; 2],
    ctx: usize,
    jobs: Vec<Go>,
    last_sub: Option<wgpu::SubmissionIndex>,
    moves: Vec<(usize, usize, u32)>,
    evicted: Vec<(usize, usize)>,
    host_ix: Vec<usize>,
    prof: Option<Times>,
    /// ns waited for picks, at the host's experts; calls
    spent: [u64; 3],
}

/// `CMF_GLM_PROF=1`: the time of every kernel, by timestamps.
struct Times {
    q: wgpu::QuerySet,
    buf: wgpu::Buffer,
    stage: wgpu::Buffer,
    ms: [f64; NAMES.len()],
    calls: usize,
    inside: bool,
}

/// Dispatches of one submit at most.
const MOST: usize = 4096;

impl Times {
    fn new(c: &Ctx) -> Option<Self> {
        let has = c.device.features();
        if std::env::var("CMF_GLM_PROF").as_deref() != Ok("1") || !has.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let mk = |usage| c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gl-ts"), size: MOST as u64 * 16, usage, mapped_at_creation: false });
        Some(Self {
            q: c.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("gl-ts"), ty: wgpu::QueryType::Timestamp, count: 4096 }),
            buf: mk(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            stage: mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            ms: [0.0; NAMES.len()],
            calls: 0,
            inside: has.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
        })
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        crate::nemochonk_host::release_experts(self.uid);
    }
}

static CARD: Card<Dev> = Card::new();

fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<()> {
    let geom = cfg.dim % 32 == 0
        && (32..=512).contains(&cfg.lora)
        && cfg.lora.is_power_of_two()
        && cfg.rope % 8 == 0
        && (cfg.lora + cfg.rope) % 8 == 0
        && cfg.nh % 4 == 0
        && cfg.hd() % 4 == 0
        && cfg.nope % 4 == 0
        && cfg.v % 4 == 0
        && cfg.v <= 256
        && cfg.moe_inter % 4 == 0
        && cfg.nh * cfg.v % 32 == 0
        && cfg.q_lora % 32 == 0
        && cfg.ix_nh <= 32
        && cfg.ix_hd % 32 == 0
        && cfg.ix_nh * cfg.ix_hd <= 4096
        && cfg.rope <= cfg.ix_hd
        && cfg.experts <= 512
        && cfg.top_k <= 8
        && cfg.window % KT == 0
        && cfg.reads().div_ceil(KT) + cfg.window / KT <= 64
        && g.lm_head.rows() % 4 == 0
        && g.lm_head.rows() <= 256 * 4096;
    if !geom {
        return Err("a geometry outside the kernels'".into());
    }
    delta::admits(cfg, layers)?;
    for m in moes(g, layers) {
        if m.gate.len() != m.experts.len() * cfg.dim || m.experts.len() > cfg.experts {
            return Err(format!("a router of {} numbers for {} experts", m.gate.len(), m.experts.len()));
        }
        if m.experts.iter().any(|w| w[0].rows() != cfg.moe_inter || w.iter().any(|w| !matches!(mat_kind(w), Some(0 | 1 | 3))) || mat_kind(&w[0]) != mat_kind(&w[1])) {
            return Err("experts neither q4tp, q2tp nor q8_2f".into());
        }
    }
    Ok(())
}

fn moes<'a>(g: &'a Globals, layers: &'a [Layer]) -> Vec<&'a Moe> {
    let all = layers.iter().chain(g.mtp.iter().map(|m| &m.layer));
    all.filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m) } else { None }).collect()
}

/// `CMF_GLM_SPEC=0` or `CMF_MTP=0`: the draft layer stays off the card.
fn spec_on() -> bool {
    ["CMF_GLM_SPEC", "CMF_MTP"].iter().all(|k| std::env::var(k).as_deref() != Ok("0"))
}

fn glu(lay: &mut Lay, w: &Glu) -> Res<[Mat; 3]> {
    Ok([lay.qt(&w[0])?, lay.qt(&w[1])?, lay.qt(&w[2])?])
}

/// kv_b for the kernels that read it by head: its nibbles as they are, its scales out of their ladders.
fn kvb(lay: &mut Lay, t: &QTensor) -> Res<[At; 2]> {
    use cortiq_core::quant::{q4tp_code, q4tp_ladder, q4tp_sections};
    let (model, idx) = (t.model_arc().ok_or("a weight outside the file")?, t.model_idx().ok_or("a weight outside the file")?);
    if mat_kind(t) != Some(0) {
        return Err(format!("{} is not q4tp", model.tensors[idx].name));
    }
    let (rows, groups) = (t.rows(), t.cols() / 32);
    let b = model.entry_bytes(&model.tensors[idx]);
    let (params, codes, stride) = q4tp_sections(rows, t.cols());
    let mut sc = vec![0f32; rows * groups];
    for (r, sc) in sc.chunks_exact_mut(groups).enumerate() {
        let ladder = q4tp_ladder(&b[params..], r);
        for (g, s) in sc.iter_mut().enumerate() {
            *s = ladder[q4tp_code(&b[codes + r * stride..codes + (r + 1) * stride], g)];
        }
    }
    // the whole tensor goes up; its nibbles come first
    let at = lay.take(mat_bytes(0, rows, t.cols()))?;
    lay.tensor(at, 0, t)?;
    Ok([at, lay.data(sc)?])
}

fn attn(lay: &mut Lay, a: &Attn, cfg: &Cfg, ctx: usize, take_s: &mut dyn FnMut(usize) -> u32, own: &mut u32) -> Res<AttnD> {
    let maps = match &a.kvb {
        Maps::Joined(t) if cfg.block == 1 => kvb(lay, t)?,
        _ => [delta::maps(lay, a, cfg)?, At::default()],
    };
    let ix = match &a.ix {
        Some(i) => Some(IdxD {
            wq: lay.qt(&i.wq)?,
            wk: lay.qt(&i.wk)?,
            wp: lay.f32_mat(&i.wp, cfg.ix_nh, cfg.dim)?,
            kn_w: lay.vec(&i.kn_w)?,
            kn_b: lay.vec(&i.kn_b)?,
            keys: take_s(ctx * cfg.ix_hd / 8),
            blocks: i.blocks.as_ref().map(|b| delta::BlockD::new(lay, b, cfg, own)).transpose()?,
        }),
        None => None,
    };
    let gate = a.gate.as_ref().map(|g| lay.f32_mat(g, cfg.nh, cfg.dim)).transpose()?;
    Ok(AttnD { qa: lay.qt(&a.qa)?, qn: lay.vec(&a.qn)?, qb: lay.qt(&a.qb)?, kva: lay.qt(&a.kva)?, kvn: lay.vec(&a.kvn)?, kvb: maps, o: lay.qt(&a.o)?, ix, gate })
}

/// `own`: the words of a conversation's state that the layers before have taken.
fn layer(lay: &mut Lay, l: &Layer, cfg: &Cfg, ctx: usize, take_s: &mut dyn FnMut(usize) -> u32, own: &mut u32, count: &mut usize) -> Res<LayerD> {
    let mix = match &l.mix {
        Mix::Latent(a) => MixD::Latent(attn(lay, a, cfg, ctx, take_s, own)?),
        Mix::Delta(w) => MixD::Delta(delta::DeltaD::new(lay, w, cfg, own)?),
    };
    let ffn = match &l.ffn {
        Ffn::Dense(w) => FfnD::Dense(glu(lay, w)?),
        Ffn::Moe(m) => {
            // a layer with fewer experts than the widest one: the others are never chosen
            let (mut gate, mut bias) = (m.gate.clone(), m.bias.clone());
            gate.resize(cfg.experts * cfg.dim, 0.0);
            bias.resize(cfg.experts, -1e30);
            *count += 1;
            FfnD::Moe(MoeD { at: *count - 1, gate: lay.f32_mat(&gate, cfg.experts, cfg.dim)?, bias: lay.vec(&bias)?, shared: glu(lay, &m.shared)?, tab: 0, limit: m.limit })
        }
    };
    Ok(LayerD { in_norm: lay.vec(&l.in_norm)?, post_norm: lay.vec(&l.post_norm)?, mix, ffn })
}

#[allow(clippy::too_many_lines)]
/// The largest binding.
fn binding(c: &Ctx) -> u64 {
    let lim = c.device.limits();
    lim.max_storage_buffer_binding_size.min(lim.max_buffer_size).min(1 << 32) & !(PAGE - 1)
}

/// The positions of all conversations together: their caches are one binding.
fn positions(cap: u64, g: &Globals, layers: &[Layer], cfg: &Cfg) -> usize {
    let spec = g.mtp.is_some() && spec_on();
    let ixs = layers.iter().filter(|l| l.index().is_some()).count() + usize::from(spec);
    let banks = cfg.visits.iter().filter(|v| layers[v.0].latent().is_some()).count() + usize::from(spec);
    let one = (banks * (cfg.lora + cfg.rope) + ixs * cfg.ix_hd) * 2;
    ((cap.saturating_sub(delta::states(cfg, layers)) as usize / one) & !255).max(256)
}

pub(crate) fn window(g: &Globals, layers: &[Layer], cfg: &Cfg) -> usize {
    let ctx = crate::glm_loop::context();
    super::super::ctx().map_or(ctx, |c| ctx.min(positions(binding(c), g, layers, cfg)))
}

fn build(c: &Ctx, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    let t0 = std::time::Instant::now();
    admits(g, layers, cfg)?;
    let model = &g.model;
    let lim = c.device.limits();
    let cap = binding(c);
    let array = super::super::dsv4_global_moe_supported() && std::env::var("CMF_NC_SEGMENTS").as_deref() != Ok("switch");
    let max_segs = if array { (lim.max_binding_array_elements_per_shader_stage as usize).min(96) } else { (lim.max_storage_buffers_per_shader_stage as usize).saturating_sub(3).min(24) };
    let (dim, d) = (cfg.dim, cfg.lora + cfg.rope);
    let rows = env("CMF_GLM_ROWS").unwrap_or(256).clamp(STEP, 256);
    let spec = g.mtp.is_some() && spec_on();
    let talks = crate::glm_loop_talks::talks();
    let pool = crate::glm_loop_talks::pool(crate::glm_loop::context()).min(positions(cap, g, layers, cfg));
    let ctx = crate::glm_loop::context().min(pool);

    let mut s_words = 0u32;
    let mut take_s = |w16: usize| -> u32 {
        let o = s_words;
        s_words += w16 as u32;
        o
    };
    let mut lay = Lay { cap, seg: 0, off: 0, puts: Vec::new(), draft: false };
    let (mut count, mut own) = (0usize, take_s((delta::states(cfg, layers) / 16) as usize));
    let states = own;
    let mut dl = layers.iter().map(|l| layer(&mut lay, l, cfg, pool, &mut take_s, &mut own, &mut count)).collect::<Res<Vec<_>>>()?;
    let mut mtp = match g.mtp.as_ref().filter(|_| spec) {
        Some(m) => Some(MtpD {
            eh: lay.qt(&m.eh)?,
            enorm: lay.vec(&m.enorm)?,
            hnorm: lay.vec(&m.hnorm)?,
            norm: lay.vec(&m.norm)?,
            layer: layer(&mut lay, &m.layer, cfg, pool, &mut take_s, &mut own, &mut count)?,
        }),
        None => None,
    };
    let norm = lay.vec(&g.norm)?;
    let gates = g.gates.iter().map(|(w, b)| Ok((lay.vec(w)?, *b))).collect::<Res<Vec<_>>>()?;
    let head = lay.qt(&g.lm_head)?;
    let vocab = head.rows;
    let latent = cfg.visits.iter().map(|v| layers[v.0].latent().is_some()).chain(spec.then_some(true));
    let banks: Vec<u32> = latent.map(|l| if l { take_s(pool * d / 8) } else { FULL }).collect();
    let dense_segs = lay.seg as usize + 1;
    let dense_bytes = lay.seg as u64 * cap + lay.off;

    let (mut a4, mut u32s) = (0u32, 0u32);
    let mut take_a = |floats: usize| -> u32 {
        let o = a4;
        a4 += floats.div_ceil(4) as u32;
        o
    };
    let mut take_u = |words: usize| -> u32 {
        let o = u32s;
        u32s += words.next_multiple_of(4) as u32;
        o
    };
    let (nh, k, inter) = (cfg.nh, cfg.top_k, cfg.moe_inter);
    let tiles = cfg.reads().div_ceil(KT) + cfg.window.div_ceil(KT);
    let chains = 2 + (cfg.prelude..cfg.prelude + cfg.region).filter(|&l| layers[l].index().is_some()).count();
    let mut room_of = |rows: usize| {
        let extra = if spec { rows } else { 0 };
        Room {
            rows,
            cr: take_u(rows * 2),
            mcr: take_u(rows * 2),
            emb: take_a(rows * dim),
            h: take_a(rows * dim),
            start: take_a(rows * dim),
            x: take_a(rows * dim),
            ya: take_a(rows * dim),
            q: take_a(rows * cfg.q_lora),
            kv: take_a(rows * d),
            ik: take_a(rows * cfg.ix_hd),
            yq: take_a(rows * nh * cfg.hd()),
            iq: take_a(rows * cfg.ix_nh * cfg.ix_hd),
            iw: take_a(rows * cfg.ix_nh.next_multiple_of(4)),
            ql: take_a(rows * nh * d),
            part: take_a(rows.min(PARTS) * nh * tiles * (cfg.lora + 2)),
            o: take_a(rows * nh * cfg.v),
            gate: take_a(rows * cfg.experts.next_multiple_of(4)),
            g: take_a(rows * cfg.inter.max(inter)),
            u: take_a(rows * cfg.inter.max(inter)),
            y1: take_a(rows * k * inter),
            y2: take_a(rows * k * dim),
            sh: take_a(rows * dim),
            cs: take_a(rows * cfg.rope),
            logits: take_a(STEP * vocab),
            hid: take_a((extra + 1) * dim),
            pair: take_a(extra * 2 * dim),
            mh: take_a(extra * dim),
            mcs: take_a(cfg.rope),
            scores: take_u(rows * ctx.div_ceil(cfg.block)),
            picks: take_u(chains * rows * cfg.reads()),
            counts: take_u(chains * rows),
            pidx: take_u(rows * k),
            pwt: take_u(rows * k),
            order: take_u(rows * k),
            spans: take_u(2 * cfg.experts),
            arg_tmp: take_u(3 * vocab.div_ceil(4096)),
            arg: take_u(2),
            own: delta::Desk::new(cfg, rows, &mut take_a, &mut take_u),
        }
    };
    let (room, few) = (room_of(rows), room_of(STEP));
    let talks: Vec<Talk> = (0..delta::seats(cfg)).map(|_| Talk { hid: if spec { take_a(STEP * dim) } else { 0 }, ..Talk::default() }).collect();
    for l in dl.iter_mut().chain(mtp.iter_mut().map(|m| &mut m.layer)) {
        if let FfnD::Moe(m) = &mut l.ffn {
            m.tab = take_u(cfg.experts);
        }
    }

    // the experts' places take what is left
    let list = moes(g, layers);
    let list = &list[..count];
    let (mut ids, mut twin, mut need) = (Vec::new(), Vec::new(), Vec::new());
    let mut kinds = [None::<Option<u32>>; 2];
    for m in list {
        let (mut i, mut t, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for w in &m.experts {
            let of = |j: usize| w[j].model_idx().ok_or("an expert outside the file");
            let (k1, k2) = (mat_kind(&w[0]).unwrap(), mat_kind(&w[2]).unwrap());
            i.push((of(0)?, of(2)?, k1, k2));
            t.push(of(1)?);
            b.push((2 * mat_bytes(k1, inter, dim).next_multiple_of(16) + mat_bytes(k2, dim, inter)).next_multiple_of(PAGE));
            for (all, k) in kinds.iter_mut().zip([k1, k2]) {
                *all = Some(all.unwrap_or(Some(k)).filter(|&a| a == k));
            }
        }
        ids.push(i);
        twin.push(t);
        need.push(b);
    }
    let kinds = kinds.map(Option::flatten);
    let total: usize = need.iter().map(Vec::len).sum();
    let largest = need.iter().flatten().copied().max().ok_or("no experts")?;
    let (a_bytes, s_bytes, u_bytes) = (a4 as u64 * 16, s_words as u64 * 16, u32s as u64 * 4);
    if a_bytes.max(s_bytes).max(u_bytes) > cap || largest > cap {
        return Err(format!("a binding of {} MB is not enough", cap >> 20));
    }
    let budget = c.vram_budget.saturating_sub(c.resident.load(Ordering::Relaxed));
    let free = budget.saturating_sub(dense_bytes + a_bytes + s_bytes + u_bytes + (budget / 20).min(1 << 30));
    let most = env("CMF_GLM_SLOTS").unwrap_or(usize::MAX);
    let segs_left = max_segs.saturating_sub(dense_segs);
    let pack = |sizes: &mut dyn Iterator<Item = u64>| pack_slots(sizes.take(most), dense_segs, cap, free, segs_left);
    // the busiest first where a routing profile says so, else the layers in turn
    let path = std::env::var("CMF_GLM_PROFILE").map_or_else(|_| model.path.with_extension("profile"), std::path::PathBuf::from);
    let prof = crate::nemochonk_host::load_nc_profile(&path, count, cfg.experts);
    let mut warm: Vec<(u64, usize, usize)> = (0..cfg.experts).flat_map(|e| (0..count).map(move |l| (0, l, e))).filter(|&(_, l, e)| e < need[l].len()).collect();
    if let Some(p) = &prof {
        warm.iter_mut().for_each(|w| w.0 = p[w.1][w.2]);
        warm.sort_by_key(|w| std::cmp::Reverse(w.0));
    }
    let (slots, lens) = pack(&mut warm.iter().map(|&(_, l, e)| need[l][e]));
    let (n, all) = (slots.len(), slots.len() == total);
    if n == 0 {
        return Err(format!("no room for experts beside {:.1} GB", (dense_bytes + a_bytes + s_bytes) as f64 / 1e9));
    }
    let mut sizes = vec![cap; dense_segs];
    sizes[dense_segs - 1] = lay.off.max(256).next_multiple_of(256);
    sizes.extend(lens.iter().map(|l| l.next_multiple_of(256)));
    let mut bank = Bank {
        at: slots,
        largest,
        need,
        experts: ids,
        twin,
        width: list.iter().map(|m| vec![inter as u32; m.experts.len()]).collect(),
        slot_of: list.iter().map(|m| vec![FULL; m.experts.len()]).collect(),
        owner: vec![None; n],
        last: vec![0; n],
        tick: 0,
        all,
        loads: 0,
        hits: 0,
        freq: list.iter().map(|m| vec![0; m.experts.len()]).collect(),
        host: !all,
        rng: 0x9E37_79B9_7F4A_7C15,
        host_jobs: 0,
        loose: (0..n as u32).collect(),
        free: Default::default(),
    };

    let sg = c.device.features().contains(wgpu::Features::SUBGROUP) && c.bake_sg.is_some() && std::env::var("CMF_NC_SUBGROUP").as_deref() != Ok("0");
    let kernels: Vec<usize> = (0..NAMES.len()).filter(|&k| used(k, cfg, sg)).collect();
    let entries: Vec<&str> = kernels.iter().map(|&k| NAMES[k]).collect();
    // the kernels write their shared arrays before they read them: zeroing those first took half of the attention's time on an M4
    let options = wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: std::env::var("CMF_WGPU_NOZERO").as_deref() == Ok("0"), ..Default::default() };
    let (made, bgl) = pipelines(c, source(cfg, delta::seat_words(cfg, layers), sizes.len(), array, sg), &entries, sizes.len(), array, options.clone())?;
    let mut pipes: Vec<Option<wgpu::ComputePipeline>> = NAMES.iter().map(|_| None).collect();
    kernels.iter().zip(made).for_each(|(&k, p)| pipes[k] = Some(p));
    // a prompt's products on the matrix units, where the card has them
    let narrow = c.adapter_info.subgroup_min_size == 32 && c.adapter_info.subgroup_max_size == 32;
    let mut units = sg && narrow && super::super::coop_matrix_active() && std::env::var("CMF_GLM_UNITS").as_deref() != Ok("0");
    if units {
        match pipelines(c, unit_source(cfg, sizes.len(), array), &super::tiles::NAMES, sizes.len(), array, options) {
            Ok((v, _)) => {
                let at = NAMES.len() - v.len();
                pipes.truncate(at);
                pipes.extend(v.into_iter().map(Some));
            }
            Err(e) => {
                tracing::warn!("glm_loop on wgpu without the matrix units: {e}");
                units = false;
            }
        }
    }
    let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| c.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(256), usage, mapped_at_creation: false });
    let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let segs: Vec<wgpu::Buffer> = sizes.iter().map(|&s| mk("gl-w", s, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)).collect();
    let prm = mk("gl-prm", (MOST * PW * 4) as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let (a, s, u) = (mk("gl-a", a_bytes, rw), mk("gl-s", s_bytes, rw), mk("gl-u", u_bytes, rw));
    let read = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
    let stage = mk("gl-stage", (STEP * vocab * 4).max(rows * dim * 4) as u64, read);
    let pick_stage = mk("gl-pick", (rows * k * 4) as u64, read);

    // the dense weights
    let mut puts = Vec::new();
    for (seg, off, put) in lay.puts {
        match put {
            Put::Tensor(idx) | Put::Draft(idx) => puts.push((seg as usize, off, idx)),
            Put::Data(v) => c.queue.write_buffer(&segs[seg as usize], off, bytemuck::cast_slice(&v)),
        }
    }
    let file = std::fs::File::open(&model.path).ok();
    let ready = |idxs: Vec<usize>| {
        if let Some(file) = &file {
            crate::nemochonk_host::stage_tensors(model, file, &idxs);
        }
    };
    let settle = || {
        c.queue.submit(None);
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
    };
    for puts in puts.chunks(64) {
        ready(puts.iter().map(|p| p.2).collect());
        write_tensors(c, &segs, model, puts)?;
        settle();
    }
    // and the experts, in the file's order
    let mut jobs = Vec::new();
    let top = warm.first().map_or(1, |w| w.0.max(1));
    for (slot, &(uses, l, e)) in warm.iter().enumerate() {
        bank.freq[l][e] = if uses > 0 { (uses as f64 / top as f64 * 63.0).round() as u16 + 1 } else { 0 };
        if slot < n {
            bank.owner[slot] = Some((l as u32, e as u32));
            bank.slot_of[l][e] = slot as u32;
            jobs.push((l, e, slot as u32));
        }
    }
    jobs.sort_by_key(|&(l, e, _)| bank.experts[l][e].0);
    for some in jobs.chunks(64) {
        ready(bank.tensors(some));
        bank.fill(c, &segs, model, some, dim)?;
        settle();
    }
    bank.loads = 0;
    crate::nemochonk_host::release_experts(model.uid());
    if !all {
        let tensors = |&(_, l, e): &(u64, usize, usize)| bank.parts(l, e, dim).map(|p| p.1).collect::<Vec<_>>();
        let (here, away) = warm.split_at(n);
        crate::nemochonk_host::hold_tensors(model, &away.iter().flat_map(tensors).collect::<Vec<_>>(), &here.iter().rev().flat_map(tensors).collect::<Vec<_>>(), false);
        let held = crate::nemochonk_host::ExpertBytes::of(model);
        bank.loose = (0..n as u32).filter(|&s| bank.owner[s as usize].is_none_or(|(l, e)| held.spares(bank.experts[l as usize][e as usize].1))).collect();
    }
    for l in dl.iter().chain(mtp.iter().map(|m| &m.layer)) {
        if let FfnD::Moe(m) = &l.ffn {
            let mut tab = vec![FULL; cfg.experts];
            for (e, t) in tab.iter_mut().enumerate().take(bank.slot_of[m.at].len()) {
                let (s, (_, _, k1, k2)) = (bank.slot_of[m.at][e], bank.experts[m.at][e]);
                if s != FULL {
                    *t = bank.place(s, k1, k2);
                }
            }
            c.queue.write_buffer(&u, m.tab as u64 * 4, bytemuck::cast_slice(&tab));
        }
    }

    let whole = |b| wgpu::BindingResource::Buffer(wgpu::Buffer::as_entire_buffer_binding(b));
    let prm_at = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &prm, offset: 0, size: std::num::NonZeroU64::new((PW * 4) as u64) });
    let entry = |binding: usize, resource| wgpu::BindGroupEntry { binding: binding as u32, resource };
    let bg0 = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gl"), layout: &bgl[0], entries: &[entry(0, prm_at), entry(1, whole(&a)), entry(2, whole(&s)), entry(3, whole(&u))] });
    let views: Vec<_> = segs.iter().map(|b| b.as_entire_buffer_binding()).collect();
    let list: Vec<_> = if array { vec![entry(0, wgpu::BindingResource::BufferArray(&views))] } else { segs.iter().enumerate().map(|(i, b)| entry(i, whole(b))).collect() };
    let bg1 = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gl-w"), layout: &bgl[1], entries: &list });
    let sys = |bytes: u64| host_mem::sysmem_buffer(&c.device, bytes, false);
    let (dma, y_stage) = if all { (None, None) } else { (sys(256 << 20).or_else(|| sys(64 << 20)), sys((rows * k * dim * 4) as u64)) };
    settle();
    tracing::info!(
        "glm_loop on wgpu: {n} of {total} experts on the card ({:.1} MB each), {} conversations at once, {ctx} positions each and {pool} together, prompts by {rows} rows, drafts {}, ready in {:.0} s",
        largest as f64 / 1e6,
        crate::glm_loop_talks::talks(),
        if spec { "on" } else { "off" },
        t0.elapsed().as_secs_f64()
    );
    Ok(Dev {
        uid: model.uid(),
        pipes,
        bg: [bg0, bg1],
        prm,
        a,
        s,
        u,
        segs,
        stage,
        pick_stage,
        dma,
        dma_half: false,
        copies: Vec::new(),
        y_stage,
        y_copies: Vec::new(),
        sg,
        kinds,
        layers: dl,
        mtp,
        norm,
        gates,
        head,
        bank,
        room,
        few,
        banks,
        stands: delta::Stands::new(cfg, layers, states),
        seats: Seats::new(talks.len(), pool, ctx),
        talks,
        reading: Vec::new(),
        rows,
        many: if sg { env("CMF_GLM_MANY").unwrap_or(16).max(STEP + 1) } else { usize::MAX },
        dense: if units { [UNIT_ROWS, 16 * BLOCKS[0]] } else { [8 * SHAPE[1], SHAPE[0]] },
        ctx,
        jobs: Vec::new(),
        last_sub: None,
        moves: Vec::new(),
        evicted: Vec::new(),
        host_ix: Vec::new(),
        prof: Times::new(c),
        spent: [0; 3],
    })
}

/// The jobs so far in a submit, behind the copies that wait; `read`: (from `U`, bytes) into `pick_stage`, (from `A`, bytes)
/// into `stage`.
fn send(c: &Ctx, d: &mut Dev, read: [Option<(u64, u64)>; 2]) -> Res<()> {
    let jobs = std::mem::take(&mut d.jobs);
    if jobs.len() > MOST {
        return Err(format!("{} dispatches in a submit", jobs.len()));
    }
    if !jobs.is_empty() {
        let prm: Vec<u32> = jobs.iter().flat_map(|j| j.p).collect();
        c.queue.write_buffer(&d.prm, 0, bytemuck::cast_slice(&prm));
    }
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gl") });
    if let Some(dma) = &d.dma {
        for (from, seg, to, bytes) in d.copies.drain(..) {
            enc.copy_buffer_to_buffer(&dma.buffer, from, &d.segs[seg], to, bytes);
        }
    }
    if let Some(y) = &d.y_stage {
        for (from, to, bytes) in d.y_copies.drain(..) {
            enc.copy_buffer_to_buffer(&y.buffer, from, &d.a, to, bytes);
        }
    }
    let timed = d.prof.is_some() && jobs.len() <= 2048;
    // a card that cannot tell the time inside a pass gets a pass a dispatch
    if let Some(p) = d.prof.as_ref().filter(|p| timed && !p.inside) {
        for (i, j) in (0u32..).zip(&jobs) {
            let ts = wgpu::ComputePassTimestampWrites { query_set: &p.q, beginning_of_pass_write_index: Some(2 * i), end_of_pass_write_index: Some(2 * i + 1) };
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gl"), timestamp_writes: Some(ts) });
            pass.set_pipeline(d.pipes[j.k as usize].as_ref().ok_or("a kernel this model has not")?);
            pass.set_bind_group(0, &d.bg[0], &[i * PW as u32 * 4]);
            pass.set_bind_group(1, &d.bg[1], &[]);
            pass.dispatch_workgroups(j.grid[0], j.grid[1], j.grid[2]);
        }
    } else if !jobs.is_empty() {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gl"), timestamp_writes: None });
        pass.set_bind_group(1, &d.bg[1], &[]);
        for (i, j) in jobs.iter().enumerate() {
            pass.set_pipeline(d.pipes[j.k as usize].as_ref().ok_or("a kernel this model has not")?);
            pass.set_bind_group(0, &d.bg[0], &[(i * PW * 4) as u32]);
            if let Some(p) = d.prof.as_ref().filter(|_| timed) {
                pass.write_timestamp(&p.q, 2 * i as u32);
            }
            pass.dispatch_workgroups(j.grid[0], j.grid[1], j.grid[2]);
            if let Some(p) = d.prof.as_ref().filter(|_| timed) {
                pass.write_timestamp(&p.q, 2 * i as u32 + 1);
            }
        }
    }
    if let Some((from, bytes)) = read[0] {
        enc.copy_buffer_to_buffer(&d.u, from, &d.pick_stage, 0, bytes);
    }
    if let Some((from, bytes)) = read[1] {
        enc.copy_buffer_to_buffer(&d.a, from, &d.stage, 0, bytes);
    }
    let bytes = jobs.len() as u64 * 16;
    if let Some(p) = d.prof.as_ref().filter(|_| timed && bytes > 0) {
        enc.resolve_query_set(&p.q, 0..2 * jobs.len() as u32, &p.buf, 0);
        enc.copy_buffer_to_buffer(&p.buf, 0, &p.stage, 0, bytes);
    }
    d.last_sub = Some(c.queue.submit(Some(enc.finish())));
    if let Some(p) = d.prof.as_mut().filter(|_| timed && bytes > 0) {
        let sl = p.stage.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(view) = sl.get_mapped_range() {
            let ts: &[u64] = bytemuck::cast_slice(&view);
            for (j, t) in jobs.iter().zip(ts.chunks_exact(2)) {
                p.ms[j.k as usize] += t[1].saturating_sub(t[0]) as f64 * c.queue.get_timestamp_period() as f64 / 1e6;
            }
        }
        p.stage.unmap();
    }
    d.jobs = jobs;
    d.jobs.clear();
    Ok(())
}

/// Asks for the first `bytes` of `b`; an answer in the channel.
fn ask(b: &wgpu::Buffer, bytes: u64, tx: &std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>) {
    let tx = tx.clone();
    b.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
}

fn take<T: bytemuck::Pod>(b: &wgpu::Buffer, bytes: u64, to: &mut Vec<T>) -> Res<()> {
    to.clear();
    to.extend_from_slice(bytemuck::cast_slice(&b.slice(..bytes).get_mapped_range().map_err(|e| e.to_string())?));
    b.unmap();
    Ok(())
}

/// The experts the last calls decided to move, in a submit of their own, while the card is busy.
fn move_in(c: &Ctx, d: &mut Dev, model: &Arc<CmfModel>, dim: usize) -> Res<()> {
    let up = std::mem::take(&mut d.moves);
    if up.is_empty() {
        return Ok(());
    }
    let tabs: Vec<u32> = d.layers.iter().chain(d.mtp.iter().map(|m| &m.layer)).filter_map(|l| if let FfnD::Moe(m) = &l.ffn { Some(m.tab) } else { None }).collect();
    let put = |l: usize, e: usize, v: u32| c.queue.write_buffer(&d.u, (tabs[l] as usize + e) as u64 * 4, bytemuck::bytes_of(&v));
    d.evicted.drain(..).for_each(|(l, e)| put(l, e, FULL));
    let staged = d.dma.as_ref().is_some_and(|dma| {
        let half = dma.size() / 2;
        d.dma_half = !d.dma_half;
        let from = u64::from(d.dma_half) * half;
        d.bank.stage_dma(dma, from..from + half, model, &up, dim, &mut d.copies)
    });
    if !staged {
        d.copies.clear();
        d.bank.fill(c, &d.segs, model, &up, dim)?;
    }
    for &(l, e, s) in &up {
        let (_, _, k1, k2) = d.bank.experts[l][e];
        put(l, e, d.bank.place(s, k1, k2));
    }
    let jobs = std::mem::take(&mut d.jobs);
    send(c, d, [None; 2])?;
    d.jobs = jobs;
    Ok(())
}

/// A visit's caches and picks: its own bank, the first cycle's for a later one, the chain of picks, whether its index chooses.
#[derive(Clone, Copy)]
struct Reads {
    own: u32,
    first: Option<u32>,
    chain: usize,
    choose: bool,
}

/// Where the rows of a pass are: the stream, their angles, their places; the position behind the last of all.
#[derive(Clone, Copy)]
struct Pass {
    h: u32,
    cs: u32,
    cr: u32,
    end: usize,
    n: usize,
    /// conversations; whether a block of the index becomes complete
    talks: usize,
    whole: bool,
}

/// The rows of one conversation in a pass.
#[derive(Clone, Copy)]
struct Part {
    seat: usize,
    base: usize,
    pos0: usize,
    n: usize,
    /// which of the conversation's kept hidden rows is of the position before; None: it is not there
    before: Option<usize>,
    /// the draft layer has read the first row's token already, when it drafted from it
    read: bool,
}

const fn seg(a: At) -> [u32; 2] {
    [a.seg, a.w]
}

#[allow(clippy::too_many_arguments)]
fn norm_go(cfg: &Cfg, x: u32, xs: usize, out: u32, os: usize, dim: usize, n: usize, add: u32, w: At) -> Go {
    let [s, w] = seg(w);
    go(G::Norm, &[[x, xs as u32, out, os as u32], [dim as u32 / 4, n as u32, (cfg.eps as f32).to_bits(), add], [s, w, 0, 0]], [n, 1, 1])
}

/// A matrix, where its input rows lie and where its output rows go, both one after another.
type Term<'a> = (&'a Mat, u32, u32);

fn push(d: &Dev, list: &[Term], n: usize, out: &mut Vec<Go>) {
    let v: Vec<Mv> = list.iter().map(|&(m, x_f, y_f)| Mv { m, x_f, xs_f: m.cols / 4, y_f, ys_f: m.rows.next_multiple_of(4) / 4 }).collect();
    products(d, &v, n, out);
}

/// The attention of a pass from its normed rows in `x`: what it adds to the stream is left in `ya`.
fn attend(d: &Dev, cfg: &Cfg, a: &AttnD, at: &Pass, r: &Reads, out: &mut Vec<Go>) {
    let (m, n) = (&d.room, at.n);
    let (ql, dl, end) = (cfg.q_lora, cfg.lora + cfg.rope, at.end);
    let ix = a.ix.as_ref().filter(|_| r.choose);
    let choose = ix.filter(|_| end > cfg.reads());
    let mut first: Vec<Term> = vec![(&a.qa, m.x, m.q), (&a.kva, m.x, m.kv)];
    first.extend(a.gate.as_ref().map(|g| (g, m.x, m.own.hg)));
    if let Some(i) = ix {
        first.push((&i.wk, m.x, m.ik));
        first.extend(i.blocks.as_ref().map(|b| (&b.gate, m.x, m.own.ikg)));
        if choose.is_some() {
            first.push((&i.wp, m.x, m.iw));
        }
    }
    push(d, &first, n, out);
    out.push(norm_go(cfg, m.q, ql / 4, m.q, ql / 4, ql, n, FULL, a.qn));
    keys(d, cfg, a, at, r.own, ix.is_some(), out);
    let mut second: Vec<Term> = vec![(&a.qb, m.q, m.yq)];
    second.extend(choose.map(|i| (&i.wq, m.q, m.iq)));
    push(d, &second, n, out);
    let (picks, counts) = (m.picks + (r.chain * m.rows * cfg.reads()) as u32, m.counts + (r.chain * m.rows) as u32);
    let cap = d.ctx.div_ceil(cfg.block) as u32;
    if let Some(i) = choose {
        out.push(go(G::Iscore, &[[m.iq, m.iw * 4, i.keys, m.scores], [at.cr, cap, at.cs, 0]], [(end / cfg.block).div_ceil(IT), n, 1]));
    }
    if ix.is_some() {
        // while there are few positions it says so
        let (to, of) = if cfg.block > 1 { (m.own.blocks, m.own.kr) } else { (picks, at.cr) };
        out.push(go(G::Isel, &[[m.scores, to, counts, 0], [n as u32, cap, of, 1]], [n, 1, 1]));
        if cfg.block > 1 && choose.is_some() {
            out.push(go(G::Ipick, &[[m.own.blocks, picks, counts, at.cr]], [n, 1, 1]));
            out.push(go(G::Icount, &[[counts, n as u32, 0, 0]], [n.div_ceil(256), 1, 1]));
        }
    }
    let [nib, sc] = a.kvb;
    out.push(go(G::Qlat, &[[m.yq, nib.seg, nib.w, sc.seg], [sc.w, at.cs, m.ql, 0]], [cfg.nh, n, 1]));
    let scale = (cfg.hd() as f32).powf(-0.5).to_bits();
    // the tiles' sums are long: some rows at a time
    for r0 in (0..n).step_by(PARTS) {
        let (rows, row) = (PARTS.min(n - r0), r0 as u32);
        let wt = (end - (n - r0 - rows)).min(cfg.reads()).div_ceil(KT);
        let nt = wt + if r.first.is_some() { cfg.window / KT } else { 0 };
        out.push(go(
            G::Attn,
            &[[m.ql + row * (cfg.nh * dl / 4) as u32, r.first.unwrap_or(r.own), r.own, m.part], [picks + row * cfg.reads() as u32, counts + row, at.cr + 2 * row, nt as u32], [wt as u32, cfg.window as u32, scale, 0]],
            [cfg.nh / 4, rows, nt],
        ));
        let gate = a.gate.as_ref().map_or(FULL, |_| m.own.hg * 4 + row * cfg.nh as u32);
        out.push(go(G::Merge, &[[m.part, nib.seg, nib.w, sc.seg], [sc.w, m.o * 4 + row * (cfg.nh * cfg.v) as u32, nt as u32, gate]], [cfg.nh, rows, 1]));
    }
    push(d, &[(&a.o, m.o, m.ya)], n, out);
}

/// The rows' keys and values, with `index` the index's keys, from their products into the caches.
fn keys(d: &Dev, cfg: &Cfg, a: &AttnD, at: &Pass, own: u32, index: bool, out: &mut Vec<Go>) {
    let (m, n) = (&d.room, at.n);
    let [s, w] = seg(a.kvn);
    out.push(go(G::Bank, &[[m.kv, s, w, own], [at.cr, (cfg.eps as f32).to_bits(), at.cs, 0]], [n, 1, 1]));
    let Some(i) = a.ix.as_ref().filter(|_| index) else { return };
    if let Some(b) = &i.blocks {
        delta::blocks(m, i, b, at, out);
    } else {
        out.push(go(G::Key, &[[m.ik, i.kn_w.seg, i.kn_w.w, i.kn_b.seg], [i.kn_b.w, i.keys, at.cr, at.cs]], [n, 1, 1]));
    }
}

/// y = down (silu(gate x) * (up x)), the factors within `limit` where there is one.
fn glu_go(d: &Dev, w: &[Mat; 3], limit: f32, x: u32, y: u32, n: usize, out: &mut Vec<Go>) {
    let (m, inter, dim) = (&d.room, w[2].cols / 4, w[2].rows / 4);
    products(d, &[Mv { m: &w[0], x_f: x, xs_f: dim, y_f: m.g, ys_f: inter }, Mv { m: &w[1], x_f: x, xs_f: dim, y_f: m.u, ys_f: inter }], n, out);
    out.push(go(G::Silu, &[[m.g, m.u, m.g, (n * inter) as u32], [limit.to_bits(), 0, 0, 0]], [(n * inter).div_ceil(256), 1, 1]));
    products(d, &[Mv { m: &w[2], x_f: m.g, xs_f: inter, y_f: y, ys_f: dim }], n, out);
}

/// The feed-forward part of a pass from the rows in `x`; the stream after it goes on into the norm `next` and to `x`.
#[allow(clippy::too_many_arguments)]
fn ffn(c: &Ctx, d: &mut Dev, cfg: &Cfg, model: &Arc<CmfModel>, li: usize, moe: Option<&Moe>, at: &Pass, next: Option<At>, jobs: &mut Vec<Go>) -> Res<()> {
    let (dim, n, k) = (cfg.dim, at.n, cfg.top_k);
    let l = if li < d.layers.len() { &d.layers[li] } else { &d.mtp.as_ref().ok_or("no draft layer")?.layer };
    let m = &d.room;
    let (x_out, nw) = next.map_or((FULL, At::default()), |w| (m.x, w));
    let f = match &l.ffn {
        FfnD::Dense(w) => {
            glu_go(d, w, 0.0, m.x, m.sh, n, jobs);
            jobs.push(norm_go(cfg, at.h, dim / 4, x_out, dim / 4, dim, n, m.sh, nw));
            return Ok(());
        }
        FfnD::Moe(f) => f,
    };
    let (ml, nk, limit) = (f.at, n * k, f.limit.to_bits());
    jobs.extend(mvs(&[Mv { m: &f.gate, x_f: m.x, xs_f: dim / 4, y_f: m.gate, ys_f: cfg.experts.next_multiple_of(4) / 4 }], n, d.sg));
    jobs.push(go(G::Topk, &[[m.gate * 4, f.bias.seg, f.bias.w, m.pidx], [m.pwt, n as u32, cfg.route_scale.to_bits(), 1]], [n, 1, 1]));
    let last = go(G::Out, &[[at.h, m.y2, m.pwt, m.sh], [nw.seg, nw.w, x_out, 0], [(cfg.eps as f32).to_bits(), 0, 0, 0]], [n, 1, 1]);
    let mut own = Vec::new();
    let up = |kind: Option<u32>, q4: G, q2: G| match kind {
        Some(0) if d.sg => (q4, 32),
        Some(1) if d.sg => (q2, 32),
        _ => (G::Exp, 8),
    };
    let tiles = |kind: Option<u32>, q4: G, q2: G| [q4, q2].get(kind? as usize).copied();
    let ((ku, ru), (kd, rd)) = (up(d.kinds[0], G::UpQ4, G::UpQ2), up(d.kinds[1], G::DownQ4, G::DownQ2));
    let many = tiles(d.kinds[0], G::MupQ4, G::MupQ2).zip(tiles(d.kinds[1], G::MdownQ4, G::MdownQ2)).filter(|_| n >= d.many);
    if let Some((ku, kd)) = many {
        let grid = |rows: usize| [rows.div_ceil(d.dense[0]), cfg.experts, 1];
        own.push(go(G::Order, &[[m.pidx, nk as u32, m.order, m.spans]], [1, 1, 1]));
        own.push(go(ku, &[[m.x, m.y1, m.order, m.spans], [f.tab, limit, 0, 0]], grid(cfg.moe_inter)));
        own.push(go(kd, &[[m.y1, m.y2, m.order, m.spans], [f.tab, 0, 0, 0]], grid(dim)));
    } else {
        own.push(go(ku, &[[m.x, m.y1, m.pidx, f.tab], [limit, 0, 0, 0]], [cfg.moe_inter.div_ceil(ru), nk, 1]));
        own.push(go(kd, &[[m.y1, m.y2, m.pidx, f.tab], [0, 1, 0, 0]], [dim.div_ceil(rd), nk, 1]));
    }
    glu_go(d, &f.shared, f.limit, m.x, m.sh, n, &mut own);
    if d.bank.all {
        jobs.append(&mut own);
        jobs.push(last);
        return Ok(());
    }

    // the choice and its rows on their way to the host, and the card at its own experts meanwhile
    let (picks_at, x_at, y2) = (m.pidx as u64 * 4, m.x as u64 * 16, m.y2 as u64 * 16);
    let (pick_bytes, x_bytes) = ((nk * 4) as u64, (n * dim * 4) as u64);
    d.jobs = std::mem::take(jobs);
    send(c, d, [Some((picks_at, pick_bytes)), Some((x_at, x_bytes))])?;
    let (tx, rx) = std::sync::mpsc::channel();
    ask(&d.pick_stage, pick_bytes, &tx);
    ask(&d.stage, x_bytes, &tx);
    let rx = (rx, d.last_sub.clone());
    d.jobs = own;
    send(c, d, [None; 2])?;
    move_in(c, d, model, dim)?;
    let t0 = std::time::Instant::now();
    wait_map(c, &rx)?;
    wait_map(c, &rx)?;
    let (mut picks, mut x) = (Vec::<u32>::new(), Vec::<f32>::new());
    take(&d.pick_stage, pick_bytes, &mut picks)?;
    take(&d.stage, x_bytes, &mut x)?;
    let t1 = std::time::Instant::now();
    d.spent[0] += (t1 - t0).as_nanos() as u64;
    let room = d.dma.as_ref().map_or(usize::MAX, |s| (s.size() / 2 / d.bank.largest) as usize);
    let moves = if n > STEP { 16 } else { 4.min(n) }.min(room);
    d.moves = d.bank.admit_split(ml, &picks, moves, &mut d.host_ix, &mut d.evicted);
    if !d.host_ix.is_empty() {
        // sorted: an expert's rows go together
        d.host_ix.sort_unstable_by_key(|&i| (picks[i], i));
        let away: Vec<(usize, usize)> = d.host_ix.iter().map(|&i| (picks[i] as usize, i / k)).collect();
        let xs: Vec<&[f32]> = x.chunks_exact(dim).collect();
        let y = crate::glm_loop::host_experts(cfg, moe.ok_or("not a layer with experts on the host")?, &away, &xs)?;
        let bytes = dim as u64 * 4;
        for (j, (row, &i)) in (0u64..).zip(y.chunks_exact(dim).zip(&d.host_ix)) {
            let to = y2 + i as u64 * bytes;
            if d.y_stage.as_ref().is_some_and(|s| s.write(j * bytes, bytemuck::cast_slice(row))) {
                d.y_copies.push((j * bytes, to, bytes));
            } else {
                c.queue.write_buffer(&d.a, to, bytemuck::cast_slice(row));
            }
        }
        d.spent[1] += t1.elapsed().as_nanos() as u64;
    }
    *jobs = std::mem::take(&mut d.jobs);
    jobs.push(last);
    Ok(())
}

fn reads(d: &Dev, cfg: &Cfg, vi: usize, kept: &mut usize) -> Reads {
    let (li, cy) = cfg.visits[vi];
    let has = |l: usize| d.layers[l].index().is_some();
    // the picks of the region's `li`: of its last layer with an index, else what the prelude left
    let of = |li: usize| (cfg.prelude..=li).filter(|&l| has(l)).count();
    if cy > 0 {
        return Reads { own: d.banks[vi], first: Some(d.banks[li]), chain: of(li), choose: false };
    }
    if (cfg.prelude..cfg.prelude + cfg.region).contains(&li) {
        *kept = of(li);
    } else if has(li) {
        *kept = 0;
    }
    Reads { own: d.banks[vi], first: None, chain: *kept, choose: true }
}

fn copy(to: u32, from: u32, floats: usize) -> Go {
    go(G::Copy, &[[to, from, floats as u32 / 4, 0]], [(floats / 4).div_ceil(256), 1, 1])
}

/// Conversation `seq` with room for `end` positions; `keep`: who must not go for it. None: its caches are not here.
fn sit(c: &Ctx, d: &mut Dev, cfg: &Cfg, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Res<Option<usize>> {
    let took = d.seats.take(seq, fresh, end, keep);
    *HELD.lock().unwrap() = d.seats.held();
    let Some((seat, moved)) = took else { return Ok(None) };
    if fresh {
        (d.talks[seat].hid_at, d.talks[seat].read) = (None, None);
    }
    if let Some(Move { from, to, len }) = moved {
        let keys = d.layers.iter().chain(d.mtp.iter().map(|m| &m.layer)).filter_map(LayerD::index).map(|i| (i.keys, cfg.ix_hd / 8));
        // a copy must not read what it has written
        let step = if to < from { len.min(from - to) } else { len };
        for (p, row) in d.banks.iter().filter(|&&b| b != FULL).map(|&b| (b, (cfg.lora + cfg.rope) / 8)).chain(keys) {
            for i in (0..len).step_by(step.max(1)) {
                let n = step.min(len - i) * row;
                d.jobs.push(go(G::Move, &[[p + ((to + i) * row) as u32, p + ((from + i) * row) as u32, n as u32, 0]], [n.div_ceil(256), 1, 1]));
            }
        }
        send(c, d, [None; 2])?;
    }
    Ok(Some(seat))
}

fn part(d: &Dev, seat: usize, pos0: usize, n: usize, first: u32) -> Part {
    let t = &d.talks[seat];
    let before = t.hid_at.and_then(|(first, count)| pos0.checked_sub(first + 1).filter(|&r| r < count));
    Part { seat, base: d.seats.base(seat), pos0, n, before, read: t.read == Some((pos0, first)) }
}

/// The rows of `parts` on their way to the card.
fn lay(c: &Ctx, d: &Dev, cfg: &Cfg, parts: &[Part], rows: &[f32], cs: &[f32]) -> Res<Pass> {
    let m = &d.room;
    let of = |low: bool| -> Vec<u32> {
        let at = |p: &Part, i: usize| match (low, p.before) {
            (false, _) => (p.pos0 + i) as u32,
            // the draft layer keeps a token at the position before its own; without the hidden row before it, it does not
            (true, None) if i == 0 => FULL,
            _ => (p.pos0 + i) as u32 - 1,
        };
        parts.iter().flat_map(|p| (0..p.n).flat_map(move |i| [p.base as u32, at(p, i)])).collect()
    };
    c.queue.write_buffer(&d.a, m.emb as u64 * 16, bytemuck::cast_slice(rows));
    c.queue.write_buffer(&d.a, m.cs as u64 * 16, bytemuck::cast_slice(cs));
    c.queue.write_buffer(&d.u, m.cr as u64 * 4, bytemuck::cast_slice(&of(false)));
    c.queue.write_buffer(&d.u, m.mcr as u64 * 4, bytemuck::cast_slice(&of(true)));
    if delta::own(cfg) {
        m.own.tell(c, d, cfg, parts);
    }
    let end = parts.iter().map(|p| p.pos0 + p.n).max().ok_or("a pass of nobody")?;
    let whole = parts.iter().any(|p| (p.pos0 + p.n) / cfg.block > p.pos0 / cfg.block);
    Ok(Pass { h: m.h, cs: m.cs, cr: m.cr, end, n: parts.iter().map(|p| p.n).sum(), talks: parts.len(), whole })
}

/// The draft layer's input rows from the embeddings `e` and the hidden rows `h`, into its stream.
fn draft_in(d: &Dev, cfg: &Cfg, m: &MtpD, e: u32, h: u32, n: usize, out: &mut Vec<Go>) {
    let (r, dim) = (&d.room, cfg.dim);
    out.push(norm_go(cfg, e, dim / 4, r.pair, dim / 2, dim, n, FULL, m.enorm));
    out.push(norm_go(cfg, h, dim / 4, r.pair + dim as u32 / 4, dim / 2, dim, n, FULL, m.hnorm));
    products(d, &[Mv { m: &m.eh, x_f: r.pair, xs_f: dim / 2, y_f: r.mh, ys_f: dim / 4 }], n, out);
    out.push(norm_go(cfg, r.mh, dim / 4, r.x, dim / 4, dim, n, FULL, m.layer.in_norm));
}

/// After a pass: its last normed hidden rows are kept, and the draft layer reads the pass's tokens with the hidden rows
/// before them.
fn read_along(d: &mut Dev, cfg: &Cfg, at: &Pass, parts: &[Part], out: &mut Vec<Go>) {
    let Some(m) = &d.mtp else { return };
    let (r, dim, n) = (&d.room, cfg.dim, at.n);
    let row = |b: u32, i: usize| b + (i * dim / 4) as u32;
    out.push(copy(row(r.hid, 1), r.x, n * dim));
    let mut i = 0;
    for p in parts {
        let t = &mut d.talks[p.seat];
        if let Some(b) = p.before {
            out.push(copy(row(r.hid, i), row(t.hid, b), dim));
        }
        i += p.n;
        let k = p.n.min(STEP);
        out.push(copy(t.hid, row(r.x, i - k), k * dim));
        (t.hid_at, t.read) = (Some((p.pos0 + p.n - k, k)), None);
    }
    if parts.iter().all(|p| p.n == 1 && (p.read || p.before.is_none())) {
        return;
    }
    draft_in(d, cfg, m, r.emb, r.hid, n, out);
    let Some(a) = m.layer.latent() else { return };
    let mut list = vec![Mv { m: &a.kva, x_f: r.x, xs_f: dim / 4, y_f: r.kv, ys_f: a.kva.rows / 4 }];
    if let Some(i) = &a.ix {
        list.push(Mv { m: &i.wk, x_f: r.x, xs_f: dim / 4, y_f: r.ik, ys_f: i.wk.rows / 4 });
    }
    products(d, &list, n, out);
    // the angles of the rows' tokens; the bank a position before them
    let own = *d.banks.last().expect("a bank of the draft layer");
    keys(d, cfg, a, &Pass { cr: r.mcr, ..*at }, own, true, out);
}

/// The rows of `at`, laid in the room, through the whole stack: the logits of the rows `wants` (first, how many),
/// one after another.
fn run(c: &Ctx, d: &mut Dev, m: &Model, at: &Pass, parts: &[Part], wants: &[(usize, usize)]) -> Res<Vec<f32>> {
    let (cfg, n, dim, vocab) = (m.cfg, at.n, m.cfg.dim, d.head.rows);
    let (dim4, mut logits, w) = (dim / 4, Vec::new(), wants.iter().map(|w| w.1).sum::<usize>());
    let mut jobs = std::mem::take(&mut d.jobs);
    jobs.push(copy(d.room.h, d.room.emb, n * dim));
    jobs.push(norm_go(cfg, at.h, dim4, d.room.x, dim4, dim, n, FULL, d.layers[0].in_norm));
    let (mut kept, mut since) = (0, std::time::Instant::now());
    for (vi, &(li, cy)) in cfg.visits.iter().enumerate() {
        // whoever is being answered does not wait for the end of a prompt
        if n > STEP && STEPS.due(n) {
            d.jobs = std::mem::take(&mut jobs);
            send(c, d, [None; 2])?;
            // the experts this layer has just decided to bring are on their way before another pass asks for them
            move_in(c, d, &m.g.model, dim)?;
            between(d, m, &mut since);
            jobs = std::mem::take(&mut d.jobs);
        }
        if cfg.region > 0 && li == cfg.prelude && cy == 0 {
            jobs.push(copy(d.room.start, at.h, n * dim));
        }
        let l = &d.layers[li];
        match &l.mix {
            MixD::Latent(a) => attend(d, cfg, a, at, &reads(d, cfg, vi, &mut kept), &mut jobs),
            MixD::Delta(x) => delta::go_through(d, cfg, x, at, &mut jobs),
        }
        jobs.push(norm_go(cfg, at.h, dim4, d.room.x, dim4, dim, n, d.room.ya, l.post_norm));
        let next = cfg.visits.get(vi + 1).map_or(d.norm, |&(l, _)| d.layers[l].in_norm);
        let ends = cfg.region > 0 && li + 1 == cfg.prelude + cfg.region;
        let moe = if let Ffn::Moe(m) = &m.layers[li].ffn { Some(m) } else { None };
        ffn(c, d, cfg, &m.g.model, li, moe, at, (!ends).then_some(next), &mut jobs)?;
        if ends {
            let (wt, b) = d.gates[cy];
            let more = u32::from(cy + 1 < cfg.cycles);
            jobs.push(go(G::Gate, &[[at.h, d.room.start, wt.seg, wt.w], [b.to_bits(), more, next.seg, next.w], [d.room.x, (cfg.eps as f32).to_bits(), 0, 0]], [n, 1, 1]));
        }
    }
    let mut row = 0;
    for &(r, w) in wants.iter().filter(|w| w.1 > 0) {
        let (x, y) = (d.room.x + (r * dim4) as u32, d.room.logits + (row * vocab / 4) as u32);
        jobs.extend(mvs(&[Mv { m: &d.head, x_f: x, xs_f: dim4, y_f: y, ys_f: vocab / 4 }], w, d.sg));
        row += w;
    }
    // the logits first: the draft layer reads while they are drawn from
    let bytes = (w * vocab * 4) as u64;
    d.jobs = std::mem::take(&mut jobs);
    let from = d.room.logits as u64 * 16;
    send(c, d, [None, (w > 0).then_some((from, bytes))])?;
    let mut after = std::mem::take(&mut d.jobs);
    let (tx, rx) = std::sync::mpsc::channel();
    if w > 0 {
        ask(&d.stage, bytes, &tx);
    }
    let rx = (rx, d.last_sub.clone());
    read_along(d, cfg, at, parts, &mut after);
    d.jobs = after;
    send(c, d, [None; 2])?;
    move_in(c, d, &m.g.model, dim)?;
    if w > 0 {
        wait_map(c, &rx)?;
        take(&d.stage, bytes, &mut logits)?;
    } else {
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
    }
    d.spent[2] += 1;
    told(d, n);
    Ok(logits)
}

/// The rows of `batch` in one pass, a prompt's or a few.
fn together(c: &Ctx, d: &mut Dev, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
    let (cfg, vocab) = (m.cfg, d.head.rows);
    let keep: Vec<u64> = batch.iter().map(|b| b.1.seq).chain(d.reading.iter().copied()).collect();
    let (mut seats, mut whose, mut rows, mut cs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, (_, s)) in batch.iter().enumerate() {
        // one that has lost its seat meanwhile is told so, and reads its text again
        if let Some(seat) = sit(c, d, cfg, s.seq, s.pos0 == 0, s.end, &keep)? {
            if !d.stands.go(c, &d.s, seat, s.pos0) {
                // its keys alone are no use
                d.seats.leave(s.seq);
                *HELD.lock().unwrap() = d.seats.held();
                continue;
            }
            seats.push(seat);
            whose.push(i);
            rows.extend_from_slice(&s.rows);
            cs.extend_from_slice(&s.cs);
        }
    }
    let mut out: Vec<Said> = batch.iter().map(|_| Err(No::Seat)).collect();
    if seats.is_empty() {
        return Ok(out);
    }
    // where their caches begin, when all of them sit
    let parts: Vec<Part> = whose.iter().zip(seats).map(|(&i, seat)| (&batch[i].1, seat)).map(|(s, seat)| part(d, seat, s.pos0, s.n, s.first)).collect();
    let at = lay(c, d, cfg, &parts, &rows, &cs)?;
    let mut r = 0;
    let wants: Vec<(usize, usize)> = whose
        .iter()
        .map(|&i| {
            let s = &batch[i].1;
            r += s.n;
            (r - s.want, s.want)
        })
        .collect();
    let l = run(c, d, m, &at, &parts, &wants)?;
    for (&i, p) in whose.iter().zip(&parts) {
        d.stands.went(c, &d.s, p.seat, p.pos0 + p.n, batch[i].1.mark)?;
    }
    let mut told = 0;
    for (&i, &(_, w)) in whose.iter().zip(&wants) {
        out[i] = Ok(l[told * vocab..(told + w) * vocab].to_vec());
        told += w;
    }
    Ok(out)
}

/// `f` with the memory of a few rows in place of a prompt's.
fn few<T>(d: &mut Dev, f: impl FnOnce(&mut Dev) -> T) -> T {
    std::mem::swap(&mut d.room, &mut d.few);
    let v = f(d);
    std::mem::swap(&mut d.room, &mut d.few);
    v
}

impl Stack for Dev {
    const NAME: &'static str = "glm_loop on wgpu";

    fn build(m: &Model) -> Res<Self> {
        build(super::super::ctx().ok_or("no card")?, m.g, m.layers, m.cfg)
    }

    fn seats(&mut self) -> &mut Seats {
        &mut self.seats
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn steps(&mut self, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
        let c = super::super::ctx().ok_or("no card")?;
        few(self, |d| together(c, d, m, batch))
    }

    fn read(&mut self, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
        let c = super::super::ctx().ok_or("no card")?;
        self.reading = batch.iter().map(|b| b.1.seq).collect();
        let ran = together(c, self, m, batch);
        self.reading.clear();
        ran
    }

    fn uses(&self) -> [u64; 2] {
        [self.bank.hits + self.bank.host_jobs, self.bank.host_jobs]
    }

    fn rest(&mut self) {
        self.jobs.clear();
        self.y_copies.clear();
        let _ = super::super::ctx().map(|c| c.device.poll(wgpu::PollType::wait_indefinitely()));
    }
}

/// Every 32 calls with `CMF_GLM_PROF=1`, and after every block of a prompt: where a call's time went since the last line.
fn told(d: &mut Dev, n: usize) {
    let Some(p) = &mut d.prof else { return };
    p.calls += 1;
    if n > STEP || p.calls >= 32 {
        let calls = p.calls as f64;
        let mut v: Vec<(f64, &str)> = p.ms.iter().zip(NAMES).filter(|v| *v.0 > 0.0).map(|(ms, k)| (ms / calls, k)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        let list: Vec<String> = v.iter().map(|(ms, k)| format!("{k} {ms:.2}")).collect();
        tracing::info!("glm_loop on wgpu, {n} rows, ms a call over {} calls: {:.2} = {}; waited for picks {:.2}, host experts {:.2}", p.calls, v.iter().map(|v| v.0).sum::<f64>(), list.join(", "), d.spent[0] as f64 / 1e6 / d.spent[2] as f64, d.spent[1] as f64 / 1e6 / d.spent[2] as f64);
        (p.ms, p.calls, d.spent) = ([0.0; NAMES.len()], 0, [0; 3]);
    }
}

/// `ids` at `pos0` of sequence `seq`; the logits of the last `want` rows (at most [`STEP`]). False: the card has not run them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&Media>) -> Result<(), No> {
    if super::super::ctx().is_none() {
        return Err(No::Card);
    }
    CARD.forward(&Model { g, layers, cfg, pics }, seq, ids, pos0, want, logits)
}

/// What the draft layer expects after `token`, which stands at `pos` and has not been read: up to `k` tokens with their
/// chances, as long as `go_on` says so after each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draft(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, token: u32, pos: usize, k: usize, pics: Option<&Media>, mut go_on: impl FnMut(&[(u32, f32)]) -> bool) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    if pos == 0 {
        return out;
    }
    let moe = g.mtp.as_ref().and_then(|m| if let Ffn::Moe(m) = &m.layer.ffn { Some(m) } else { None });
    let ran = CARD.draft(&Model { g, layers, cfg, pics }, seq, |d| {
        let c = super::super::ctx().ok_or("no card")?;
        if d.mtp.is_none() || pos + k >= d.ctx {
            return Ok(());
        }
        let Some(seat) = sit(c, d, cfg, seq, false, pos + k, &[seq])? else { return Ok(()) };
        let p = part(d, seat, pos, 1, token);
        let Some(row) = p.before else { return Ok(()) };
        few(d, |d| {
            d.jobs.clear();
            d.jobs.push(copy(d.room.hid, d.talks[seat].hid + (row * cfg.dim / 4) as u32, cfg.dim));
            let mut now = token;
            for j in 0..k.min(STEP - 1) {
                let t = draft_step(c, d, g, cfg, now, pos, j, p.base, pics, moe)?;
                out.push(t);
                now = t.0;
                if !go_on(&out) {
                    break;
                }
            }
            Ok::<(), String>(())
        })?;
        d.talks[seat].read = out.first().map(|_| (pos, token));
        Ok(())
    });
    if !ran {
        out.clear();
    }
    out
}

/// One token of the draft layer: from `token` at `pos + j` and the hidden row before it (the stack's, then its own).
#[allow(clippy::too_many_arguments)]
fn draft_step(c: &Ctx, d: &mut Dev, g: &Globals, cfg: &Cfg, token: u32, pos: usize, j: usize, base: usize, pics: Option<&Media>, moe: Option<&Moe>) -> Res<(u32, f32)> {
    let (dim, dim4) = (cfg.dim, cfg.dim / 4);
    let mut jobs = std::mem::take(&mut d.jobs);
    let mut v = vec![0f32; dim + cfg.rope];
    g.embed.row_f32(token as usize, &mut v[..dim]);
    crate::glm_loop::turns(cfg, crate::glm_loop::place_of(pics, pos + j), &mut v[dim..]);
    c.queue.write_buffer(&d.a, d.room.emb as u64 * 16, bytemuck::cast_slice(&v[..dim]));
    c.queue.write_buffer(&d.a, d.room.mcs as u64 * 16, bytemuck::cast_slice(&v[dim..]));
    // its keys lie at the position of the hidden row
    c.queue.write_buffer(&d.u, d.room.mcr as u64 * 4, bytemuck::cast_slice(&[base as u32, (pos + j - 1) as u32]));
    let own = *d.banks.last().ok_or("no bank")?;
    let chain = 1 + (cfg.prelude..cfg.prelude + cfg.region).filter(|&l| d.layers[l].index().is_some()).count();
    let vocab = d.head.rows;
    let m = d.mtp.as_ref().ok_or("no draft layer")?;
    let at = Pass { h: d.room.mh, cs: d.room.mcs, cr: d.room.mcr, end: pos + j, n: 1, talks: 1, whole: false };
    // the first draft's hidden row is the stack's, the others' the layer's own, left in x
    draft_in(d, cfg, m, d.room.emb, if j == 0 { d.room.hid } else { d.room.x }, 1, &mut jobs);
    attend(d, cfg, m.layer.latent().ok_or("a draft layer without its keys")?, &at, &Reads { own, first: None, chain, choose: true }, &mut jobs);
    jobs.push(norm_go(cfg, at.h, dim4, d.room.x, dim4, dim, 1, d.room.ya, m.layer.post_norm));
    let next = m.norm;
    ffn(c, d, cfg, &g.model, d.layers.len(), moe, &at, Some(next), &mut jobs)?;
    let r = &d.room;
    jobs.extend(mvs(&[Mv { m: &d.head, x_f: r.x, xs_f: dim4, y_f: r.logits, ys_f: vocab / 4 }], 1, d.sg));
    let (parts, vocab4) = (vocab.div_ceil(4096), vocab as u32 / 4);
    let p = [[r.logits, r.arg_tmp, vocab4, r.arg], [parts as u32, 0, 0, 0]];
    jobs.push(go(G::ArgPart, &p, [parts, 1, 1]));
    jobs.push(go(G::ArgAll, &p, [1, 1, 1]));
    let from = r.arg as u64 * 4;
    d.jobs = jobs;
    send(c, d, [Some((from, 8)), None])?;
    let (tx, rx) = std::sync::mpsc::channel();
    ask(&d.pick_stage, 8, &tx);
    let rx = (rx, d.last_sub.clone());
    move_in(c, d, &g.model, dim)?;
    wait_map(c, &rx)?;
    let mut got = Vec::<u32>::new();
    take(&d.pick_stage, 8, &mut got)?;
    Ok((got[0], f32::from_bits(got[1])))
}

/// Whether the card has sequence `seq`'s caches.
pub(crate) fn holds(seq: u64) -> bool {
    held(seq)
}

/// Uses of experts, uses the host computed, experts brought since the start; places and experts.
pub(crate) fn stats() -> Option<([u64; 3], usize, usize)> {
    CARD.look(|d| ([d.bank.hits + d.bank.host_jobs, d.bank.host_jobs, d.bank.loads], d.bank.owner.len(), d.bank.experts.iter().map(Vec::len).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel's text parses and passes naga's rules, those of the matrix units too.
    #[test]
    fn the_shaders_hold() {
        let cfg = Cfg {
            dim: 6144,
            vocab: 154880,
            nh: 64,
            nope: 192,
            rope: 64,
            v: 256,
            lora: 512,
            q_lora: 2048,
            eps: 1e-5,
            prelude: 1,
            region: 1,
            cycles: 2,
            window: 128,
            ix_nh: 32,
            ix_hd: 128,
            topk: 2048,
            experts: 256,
            top_k: 8,
            route_scale: 2.5,
            inter: 12288,
            moe_inter: 2048,
            axes: vec![0; 32],
            invf: vec![1.0; 32],
            visits: vec![(0, 0), (1, 0), (1, 1)],
            block: 1,
            groups: (1, 1),
            kda: None,
        };
        // Ling-3.3-flash's
        let kda = crate::linear_core::KdaCfg { num_heads: 64, head_k_dim: 128, head_v_dim: 128, conv_kernel: 4, hidden_size: 4096, rms_eps: 1e-6 };
        let ling = Cfg { dim: 4096, nope: 128, v: 128, q_lora: 1536, block: 4, experts: 512, groups: (8, 4), moe_inter: 1280, kda: Some(kda), ..cfg.clone() };
        let texts = [&cfg, &ling].into_iter().flat_map(|c| [("base", source(c, 1000, 9, true, true)), ("no subgroups", source(c, 1000, 9, false, false)), ("matrix units", unit_source(c, 9, true))]);
        for (what, src) in texts {
            let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(&src)));
            let mut v = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all());
            v.validate(&m).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(&src)));
        }
    }
}

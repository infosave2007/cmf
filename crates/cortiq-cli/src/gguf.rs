//! Native GGUF → `.cmf` importer. Parses a GGUF file, dequantizes every common
//! ggml tensor type (F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0, and the K-quants
//! Q2_K–Q6_K + Q8_K — all faithful ports of ggml `dequantize_row_*`), maps ggml
//! tensor names to HF names, reconstructs a Hugging Face tokenizer.json from the
//! embedded ggml metadata, and writes a `.cmf`. No Python. A GGUF repo id can be
//! passed directly (the matching `.gguf` is downloaded). IQ4_NL / IQ4_XS (the
//! non-linear 4-bit codebook, used inside q2_k/q3_k mixes) are handled, and
//! STQ1_0 (Tencent's sparse-ternary 1.25-bit) is carried over EXACTLY as
//! `q1t`. Of the grid-codebook types IQ3_S (inside imatrix IQ4_XS mixes) is
//! handled; IQ3_XXS and IQ2_S (the
//! Strata/GSQ expert banks) are handled too; IQ1 and IQ2_XXS/IQ2_XS are not.
//! Qwen Image diffusion-transformer GGUFs use a separate component branch
//! which preserves source tensor names and stores the official image
//! transformer config instead of interpreting the file as an LLM.

use crate::convert::{self, Quant};
use crate::http_range::read_http_range;
use cortiq_core::format::{
    CmfHeader, CmfModel, CmfStreamWriter, TensorSpec, TokenizerBundle, CMF_VERSION,
};
use cortiq_core::quant::{f16_to_f32, f32_to_f16};
use cortiq_core::types::{LayerType, ModelArch, MoeConfig, NormStyle, QuantType, TensorDtype};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::ops::Deref;

// GGUF metadata value types.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STR: u32 = 8;
const T_ARR: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// llama.cpp's arch name for Spark-X2.5/2.6 (== the HF model_type).
const SPARK2_5: &str = "spark2_5";

// ggml tensor dtypes (ggml.h enum ids). All of these are dequantized natively.
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q4_0: u32 = 2;
const GGML_Q4_1: u32 = 3;
const GGML_Q5_0: u32 = 6;
const GGML_Q5_1: u32 = 7;
const GGML_Q8_0: u32 = 8;
const GGML_Q2_K: u32 = 10;
const GGML_Q3_K: u32 = 11;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;
const GGML_Q8_K: u32 = 15;
/// 3.0625 bpw grid codebook (`IQ3XXS_GRID`, gguf_iq.rs).
const GGML_IQ3_XXS: u32 = 18;
const GGML_IQ4_NL: u32 = 20;
/// 3.4375 bpw grid codebook (`IQ3S_GRID`), used in imatrix mixes.
const GGML_IQ3_S: u32 = 21;
/// 2.5625 bpw grid codebook (`IQ2S_GRID`, gguf_iq.rs).
const GGML_IQ2_S: u32 = 22;
const GGML_IQ4_XS: u32 = 23;
const GGML_BF16: u32 = 30;
/// Sparse ternary, 1.3125 bpw (Tencent AngelSlim "1.25-bit"; llama.cpp
/// PR #22836 — still OPEN, so upstream never assigned this number). Imported
/// EXACTLY as `q1t`, never requantized. Upstream gave 42 to `Q2_0` in July
/// 2026, so a file carrying 42 is one of the two — the payload size decides
/// (see `type42_is_stq1_0`).
const GGML_STQ1_0: u32 = 42;
/// ggml type 41 (upstream, 2026-04): 128-element blocks of `[f16 d][16B
/// bits]`, one bit per weight, the value `bit ? d : -d` — a binary 1-bit
/// format with a per-block scale (1.125 bits per weight).
const GGML_Q1_0: u32 = 41;
/// ggml type 42 (upstream, 2026-07): 64-element blocks of `[f16 d][16B]`,
/// two bits per weight, the code 00/01/10/11 = -1/0/+1/+2 (2.25 bits per
/// weight).
const GGML_Q2_0: u32 = 42;
/// Internal marker: the type number 42 resolved to the open-PR sparse
/// ternary (upstream calls it Q2_0). No ggml type uses 43.
const GGML_STQ1_0_LEGACY: u32 = 43;

/// STQ1_0 codebook: index `(sign << 4) | slot` → 4 packed 2-bit lanes
/// (−1 → 0b00, 0 → 0b01, +1 → 0b10; lane p at bits 2p..2p+1). Every group
/// has exactly one zero lane and three ±1 lanes.
const STQ1_0_CODEBOOK: [u8; 32] = [
    0xA9, 0x89, 0x29, 0x09, 0xA6, 0x86, 0x26, 0x06, 0x9A, 0x92, 0x1A, 0x12, 0x6A, 0x62, 0x4A, 0x42,
    0x01, 0x21, 0x81, 0xA1, 0x04, 0x24, 0x84, 0xA4, 0x10, 0x18, 0x90, 0x98, 0x40, 0x48, 0x60, 0x68,
];

/// Non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// A parsed GGUF metadata value (only the parts we need are typed richly).
#[derive(Clone)]
pub(crate) enum Val {
    U64(u64),
    I64(i64),
    F64(f64),
    Str(String),
    /// Array of strings (tokens / merges).
    StrArr(Vec<String>),
    /// Array of ints (token_type).
    IntArr(Vec<i64>),
    Other,
}

impl Val {
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Val::U64(v) => Some(*v),
            Val::I64(v) => Some(*v as u64),
            _ => None,
        }
    }
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Val::F64(v) => Some(*v),
            Val::U64(v) => Some(*v as f64),
            Val::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        if n > self.b.len().saturating_sub(self.p) {
            anyhow::bail!("gguf: truncated");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn gstr(&mut self) -> anyhow::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn scalar(&mut self, t: u32) -> anyhow::Result<Val> {
        Ok(match t {
            T_U8 | T_BOOL => Val::U64(self.take(1)?[0] as u64),
            T_I8 => Val::I64(self.take(1)?[0] as i8 as i64),
            T_U16 => Val::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            T_I16 => Val::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            T_U32 => Val::U64(self.u32()? as u64),
            T_I32 => Val::I64(i32::from_le_bytes(self.take(4)?.try_into().unwrap()) as i64),
            T_F32 => Val::F64(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            T_U64 => Val::U64(self.u64()?),
            T_I64 => Val::I64(i64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            T_F64 => Val::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            T_STR => Val::Str(self.gstr()?),
            other => anyhow::bail!("gguf: bad value type {other}"),
        })
    }
    fn value(&mut self, t: u32) -> anyhow::Result<Val> {
        if t != T_ARR {
            return self.scalar(t);
        }
        let et = self.u32()?;
        let n = usize::try_from(self.u64()?)?;
        if n > self.b.len().saturating_sub(self.p) {
            anyhow::bail!("gguf: truncated array");
        }
        if et == T_STR {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(self.gstr()?);
            }
            Ok(Val::StrArr(v))
        } else if matches!(
            et,
            T_U8 | T_I8 | T_U16 | T_I16 | T_U32 | T_I32 | T_U64 | T_I64 | T_BOOL
        ) {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(self.scalar(et)?.as_u64().map(|x| x as i64).unwrap_or(0));
            }
            Ok(Val::IntArr(v))
        } else {
            // arrays of floats etc. — consume and ignore
            for _ in 0..n {
                let _ = self.scalar(et)?;
            }
            Ok(Val::Other)
        }
    }
}

pub(crate) struct GgufTensor {
    pub(crate) name: String,
    pub(crate) dims: Vec<u64>, // ggml order (ne[0] fastest)
    pub(crate) ggml_type: u32,
    pub(crate) offset: u64, // relative to data section
}

pub(crate) enum GgufBytes {
    Mapped(memmap2::Mmap),
    Header(Vec<u8>),
}

impl Deref for GgufBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            Self::Header(b) => b,
        }
    }
}

pub(crate) struct Gguf {
    pub(crate) md: BTreeMap<String, Val>,
    pub(crate) tensors: Vec<GgufTensor>,
    /// The whole file, memory-mapped — a 20 GB+ MoE GGUF must not be
    /// slurped into RAM on a 24 GB machine.
    pub(crate) bytes: GgufBytes,
    pub(crate) data_start: usize,
    source_len: usize,
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

pub(crate) fn parse(path: &std::path::Path) -> anyhow::Result<Gguf> {
    let file = fs::File::open(path)?;
    // SAFETY: read-only map of a file we just opened.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    let source_len = bytes.len();
    parse_bytes(GgufBytes::Mapped(bytes), source_len)
}

fn parse_bytes(bytes: GgufBytes, source_len: usize) -> anyhow::Result<Gguf> {
    let mut c = Cursor { b: &bytes, p: 0 };
    if c.take(4)? != b"GGUF" {
        anyhow::bail!("not a GGUF file");
    }
    let ver = c.u32()?;
    anyhow::ensure!(matches!(ver, 2 | 3), "gguf: unsupported version {ver}");
    let n_tensors = usize::try_from(c.u64()?)?;
    let n_kv = usize::try_from(c.u64()?)?;
    anyhow::ensure!(
        n_tensors <= bytes.len() / 24 && n_kv <= bytes.len() / 12,
        "gguf: truncated directory"
    );
    let mut md = BTreeMap::new();
    for _ in 0..n_kv {
        let key = c.gstr()?;
        let t = c.u32()?;
        md.insert(key, c.value(t)?);
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = c.gstr()?;
        let nd = c.u32()? as usize;
        anyhow::ensure!(nd <= 8, "gguf: invalid tensor rank {nd}");
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.push(GgufTensor {
            name,
            dims,
            ggml_type,
            offset,
        });
    }
    let align = md
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32) as usize;
    anyhow::ensure!(
        align.is_power_of_two() && align <= 65536,
        "gguf: invalid alignment {align}"
    );
    let data_start = align_up(c.p, align);
    Ok(Gguf {
        md,
        tensors,
        bytes,
        data_start,
        source_len,
    })
}

/// Dequantize `n` elements of a ggml tensor into f32. Every codec below is a
/// faithful port of ggml's `dequantize_row_*` (ggml-quants.c); output order and
/// scale packing match byte-for-byte.
pub(crate) fn dequant(ggml_type: u32, raw: &[u8], n: usize) -> anyhow::Result<Vec<f32>> {
    Ok(match ggml_type {
        GGML_F32 => raw
            .chunks_exact(4)
            .take(n)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        GGML_F16 => raw
            .chunks_exact(2)
            .take(n)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        GGML_BF16 => dequant_bf16(raw, n),
        GGML_Q4_0 => dequant_q4_0(raw, n),
        GGML_Q4_1 => dequant_q4_1(raw, n),
        GGML_Q5_0 => dequant_q5_0(raw, n),
        GGML_Q5_1 => dequant_q5_1(raw, n),
        GGML_Q8_0 => dequant_q8_0(raw, n),
        GGML_Q2_K => dequant_q2_k(raw, n),
        GGML_Q3_K => dequant_q3_k(raw, n),
        GGML_Q4_K => dequant_q4_k(raw, n),
        GGML_Q5_K => dequant_q5_k(raw, n),
        GGML_Q6_K => dequant_q6_k(raw, n),
        GGML_Q8_K => dequant_q8_k(raw, n),
        GGML_IQ4_NL => dequant_iq4_nl(raw, n),
        GGML_IQ4_XS => dequant_iq4_xs(raw, n),
        GGML_IQ3_S => dequant_iq3_s(raw, n),
        GGML_IQ3_XXS => crate::gguf_iq::dequant_iq3_xxs(raw, n),
        GGML_IQ2_S => crate::gguf_iq::dequant_iq2_s(raw, n),
        GGML_STQ1_0_LEGACY => dequant_stq1_0(raw, n),
        GGML_Q1_0 => dequant_q1_0(raw, n),
        GGML_Q2_0 => dequant_q2_0(raw, n),
        other => anyhow::bail!(
            "ggml tensor type {other} not supported by the native importer (supported: F32, F16, BF16, \
             Q4_0/1, Q5_0/1, Q8_0, Q2_K..Q6_K, Q8_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, Q1_0, Q2_0, STQ1_0; the IQ1 and IQ2_XXS/IQ2_XS grid codebooks are not)"
        ),
    })
}

/// On-disk byte length of `n` elements for a given ggml type.
pub(crate) fn nbytes(ggml_type: u32, n: usize) -> anyhow::Result<usize> {
    let blk = |elems: usize, bytes: usize| n.div_ceil(elems) * bytes;
    Ok(match ggml_type {
        GGML_F32 => n * 4,
        GGML_F16 | GGML_BF16 => n * 2,
        GGML_Q4_0 => blk(32, 18),
        GGML_Q4_1 => blk(32, 20),
        GGML_Q5_0 => blk(32, 22),
        GGML_Q5_1 => blk(32, 24),
        GGML_Q8_0 => blk(32, 34),
        GGML_Q2_K => blk(256, 84),
        GGML_Q3_K => blk(256, 110),
        GGML_Q4_K => blk(256, 144),
        GGML_Q5_K => blk(256, 176),
        GGML_Q6_K => blk(256, 210),
        GGML_Q8_K => blk(256, 292),
        GGML_IQ4_NL => blk(32, 18),
        GGML_IQ4_XS => blk(256, 136),
        GGML_IQ3_S => blk(256, 110),
        GGML_IQ3_XXS => blk(256, 98),
        GGML_IQ2_S => blk(256, 82),
        GGML_STQ1_0_LEGACY => blk(256, 42),
        GGML_Q1_0 => blk(128, 18),
        GGML_Q2_0 => blk(64, 18),
        other => anyhow::bail!("ggml type {other} unsupported by the native importer"),
    })
}

// block_stq1_0 (42 bytes, 256 elems): [qs[32]: 4-bit slot per 4-lane group]
// [sign[8]: 1 bit per group][d: f16]. The 4 lanes of group g (g in 0..64)
// sit at stride 16 inside a 64-weight chunk: x[c·64 + (g % 16) + p·16],
// c = g / 16, p = 0..4. Faithful port of ggml `dequantize_row_stq1_0`.
/// Q1_0 (ggml type 41): 128 elements per block, `[f16 d][16B bits]`, the
/// value is `bit ? d : -d` (the bit is the low bit of its byte).
fn dequant_q1_0(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for i in 0..n.div_ceil(128) {
        let b = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..128 {
            let idx = i * 128 + j;
            if idx >= n {
                break;
            }
            let bit = (b[2 + j / 8] >> (j % 8)) & 1;
            out[idx] = if bit == 1 { d } else { -d };
        }
    }
    out
}

/// Q2_0 (ggml type 42): 64 elements per block, `[f16 d][16B]`, two bits per
/// weight, the code 00/01/10/11 = -1/0/+1/+2 (times the block scale).
fn dequant_q2_0(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for i in 0..n.div_ceil(64) {
        let b = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..64 {
            let idx = i * 64 + j;
            if idx >= n {
                break;
            }
            let q = (b[2 + j / 4] >> (2 * (j % 4))) & 0x03;
            out[idx] = (q as i32 - 1) as f32 * d;
        }
    }
    out
}

/// The sparse-ternary format of the OPEN upstream PR #22836 (42 B per 256
/// elements) and the upstream Q2_0 (18 B per 64) both claim the type number
/// 42, and the two block sizes differ: the file's own data extent tells which
/// one it is. Upstream's own meaning (Q2_0) wins a tie.
fn type42_is_stq1_0(g: &Gguf) -> bool {
    // the data section's size under each reading of the type number 42
    let (mut stq, mut q2) = (0usize, 0usize);
    for t in &g.tensors {
        let n: usize = t.dims.iter().map(|&d| d as usize).product();
        let (a, b) = if t.ggml_type == GGML_Q2_0 {
            (n.div_ceil(256) * 42, n.div_ceil(64) * 18)
        } else {
            match nbytes(t.ggml_type, n) {
                Ok(x) => (x, x),
                Err(_) => continue,
            }
        };
        stq += a;
        q2 += b;
    }
    let data = g.source_len.saturating_sub(g.data_start);
    // the layout whose data extent matches the file's is the file's
    data.abs_diff(stq) < data.abs_diff(q2)
}

/// The type as it must be decoded: 42 is either the open-PR sparse ternary or
/// upstream's Q2_0, and the file's own data extent decides which.
pub(crate) fn resolve_type(g: &Gguf, ty: u32) -> u32 {
    if ty == GGML_Q2_0 && type42_is_stq1_0(g) {
        GGML_STQ1_0_LEGACY
    } else {
        ty
    }
}

/// Pack dequantized Q1_0 values into the CMF `q1` base EXACTLY: per 32-group
/// `[f16 scale][4B bits]`, the scale is the group's max |v| (the source
/// block's own scale — every value in the group is ±d) and the bit is the
/// sign. The values survive the import bit for bit; the body grows from 1.125
/// to 1.5 bits per weight (the `q1` base is per 32, the source per 128).
fn encode_q1_exact(vals: &[f32], out_dim: usize, in_dim: usize) -> Vec<u8> {
    const GROUP: usize = 32;
    let n_groups = vals.len().div_ceil(GROUP);
    let mut out = Vec::with_capacity(n_groups * 6);
    for g in 0..n_groups {
        let grp = &vals[g * GROUP..((g + 1) * GROUP).min(vals.len())];
        let s = grp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        out.extend_from_slice(&f32_to_f16(s).to_le_bytes());
        for j in 0..GROUP / 8 {
            let mut byte = 0u8;
            for k in 0..8 {
                let idx = g * GROUP + j * 8 + k;
                if idx < vals.len() && vals[idx] >= 0.0 {
                    byte |= 1 << k;
                }
            }
            out.push(byte);
        }
    }
    let _ = out_dim;
    out
}

fn dequant_stq1_0(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    let nb = n.div_ceil(256);
    for i in 0..nb {
        let b = &raw[i * 42..(i + 1) * 42];
        let (qs, sign) = (&b[0..32], &b[32..40]);
        let d = f16_to_f32(u16::from_le_bytes([b[40], b[41]]));
        for g in 0..64 {
            let code = (qs[g / 2] >> (4 * (g & 1))) & 0x0F;
            let s = (sign[g / 8] >> (g % 8)) & 1;
            let qpack = STQ1_0_CODEBOOK[((s as usize) << 4) | code as usize];
            let (chunk, gloc) = (g / 16, g % 16);
            for p in 0..4 {
                let q = (qpack >> (2 * p)) & 0x3;
                let j = i * 256 + chunk * 64 + gloc + p * 16;
                if j < n {
                    out[j] = (q as f32 - 1.0) * d;
                }
            }
        }
    }
    out
}

// BF16: contiguous 2-byte little-endian bfloat16 (top 16 bits of an f32).
fn dequant_bf16(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for (j, o) in out.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]) as u32;
        *o = f32::from_bits(bits << 16);
    }
    out
}

// block_q8_0 (34 bytes, 32 elems): [d: f16 LE][qs[32]: i8]
fn dequant_q8_0(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for blk in raw.chunks_exact(34) {
        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..34] {
            out.push(q as i8 as f32 * scale);
        }
    }
    out.truncate(n);
    out
}

// block_q4_0 (18 bytes, 32 elems): [d: f16 LE][qs[16]: u8]; low nibble -> j, high -> j+16, minus 8.
fn dequant_q4_0(raw: &[u8], n: usize) -> Vec<f32> {
    const QK: usize = 32;
    const BB: usize = 18;
    let nb = n.div_ceil(QK);
    let mut out = vec![0.0f32; nb * QK];
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..2 + QK / 2];
        for j in 0..QK / 2 {
            out[i * QK + j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
            out[i * QK + j + QK / 2] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
        }
    }
    out.truncate(n);
    out
}

// block_q4_1 (20 bytes, 32 elems): [d: f16 LE][m: f16 LE][qs[16]: u8]; value = nibble*d + m (unsigned).
fn dequant_q4_1(raw: &[u8], n: usize) -> Vec<f32> {
    const QK: usize = 32;
    const BB: usize = 20;
    let nb = n.div_ceil(QK);
    let mut out = vec![0.0f32; nb * QK];
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let qs = &b[4..4 + QK / 2];
        for j in 0..QK / 2 {
            out[i * QK + j] = (qs[j] & 0x0F) as f32 * d + m;
            out[i * QK + j + QK / 2] = (qs[j] >> 4) as f32 * d + m;
        }
    }
    out.truncate(n);
    out
}

// block_q5_0 (22 bytes, 32 elems): [d: f16 LE][qh[4]: u32 LE][qs[16]: u8]; 5th bit from qh, minus 16.
fn dequant_q5_0(raw: &[u8], n: usize) -> Vec<f32> {
    const QK: usize = 32;
    const BB: usize = 22;
    let nb = n.div_ceil(QK);
    let mut out = vec![0.0f32; nb * QK];
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..6 + QK / 2];
        for j in 0..QK / 2 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = (((qs[j] & 0x0F) | xh_0) as i32) - 16;
            let x1 = (((qs[j] >> 4) | xh_1) as i32) - 16;
            out[i * QK + j] = x0 as f32 * d;
            out[i * QK + j + QK / 2] = x1 as f32 * d;
        }
    }
    out.truncate(n);
    out
}

// block_q5_1 (24 bytes, 32 elems): [d: f16 LE][m: f16 LE][qh[4]: u32 LE][qs[16]: u8]; value = (nibble|xh)*d + m.
fn dequant_q5_1(raw: &[u8], n: usize) -> Vec<f32> {
    const QK: usize = 32;
    const BB: usize = 24;
    let nb = n.div_ceil(QK);
    let mut out = vec![0.0f32; nb * QK];
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = &b[8..8 + QK / 2];
        for j in 0..QK / 2 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((qs[j] & 0x0F) | xh_0) as f32;
            let x1 = ((qs[j] >> 4) | xh_1) as f32;
            out[i * QK + j] = x0 * d + m;
            out[i * QK + j + QK / 2] = x1 * d + m;
        }
    }
    out.truncate(n);
    out
}

// block_q2_K (84 bytes, 256 elems): scales[16], qs[64], d(f16), dmin(f16).
fn dequant_q2_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 84;
    let nb = n.div_ceil(QK_K);
    let mut y: Vec<f32> = Vec::with_capacity(nb * QK_K);
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
        let min = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut nn = 0usize;
        while nn < QK_K {
            let mut shift = 0u32;
            for _ in 0..4 {
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    let q = ((qs[q_off + l] >> shift) & 3) as f32;
                    y.push(dl * q - ml);
                }
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    let q = ((qs[q_off + 16 + l] >> shift) & 3) as f32;
                    y.push(dl * q - ml);
                }
                shift += 2;
            }
            q_off += 32;
            nn += 128;
        }
    }
    y.truncate(n);
    y
}

// block_q3_K (110 bytes, 256 elems): hmask[32], qs[64], scales[12], d(f16).
fn dequant_q3_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 110;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let nb = n.div_ceil(QK_K);
    let mut y: Vec<f32> = Vec::with_capacity(nb * QK_K);
    for i in 0..nb {
        let b = &raw[i * BB..i * BB + BB];
        let hm = &b[0..32];
        let qs = &b[32..96];
        let d_all = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));

        // Unpack the 16 six-bit scales via ggml's aux[4] uint32 shuffle.
        let a0 = u32::from_le_bytes([b[96], b[97], b[98], b[99]]);
        let a1 = u32::from_le_bytes([b[100], b[101], b[102], b[103]]);
        let tmp = u32::from_le_bytes([b[104], b[105], b[106], b[107]]);
        let na0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
        let na1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let na2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        let na3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        let mut sb = [0u8; 16];
        sb[0..4].copy_from_slice(&na0.to_le_bytes());
        sb[4..8].copy_from_slice(&na1.to_le_bytes());
        sb[8..12].copy_from_slice(&na2.to_le_bytes());
        sb[12..16].copy_from_slice(&na3.to_le_bytes());
        let scales: [i8; 16] = std::array::from_fn(|k| sb[k] as i8);

        let mut m: u8 = 1;
        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut nn = 0usize;
        while nn < QK_K {
            let mut shift = 0u32;
            for _ in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let low = ((qs[q_off + l] >> shift) & 3) as i32;
                    let high = if (hm[l] & m) != 0 { 0 } else { 4 };
                    y.push(dl * (low - high) as f32);
                }
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let low = ((qs[q_off + 16 + l] >> shift) & 3) as i32;
                    let high = if (hm[16 + l] & m) != 0 { 0 } else { 4 };
                    y.push(dl * (low - high) as f32);
                }
                shift += 2;
                m <<= 1;
            }
            q_off += 32;
            nn += 128;
        }
    }
    y.truncate(n);
    y
}

// 6-bit scale/min unpack — faithful port of ggml get_scale_min_k4 (shared by Q4_K/Q5_K).
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

// block_q4_K (144 bytes, 256 elems): d(f16), dmin(f16), scales[12], qs[128].
fn dequant_q4_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 144;
    let nb = n.div_ceil(QK_K);
    let mut out: Vec<f32> = Vec::with_capacity(nb * QK_K);
    for i in 0..nb {
        let base = i * BB;
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let scales = &raw[base + 4..base + 16];
        let qs = &raw[base + 16..base + 144];
        let mut is = 0usize;
        let mut q_off = 0usize;
        for _ in 0..4 {
            let (sc1, m1u) = get_scale_min_k4(is, scales);
            let (sc2, m2u) = get_scale_min_k4(is + 1, scales);
            let (d1, m1) = (d * sc1 as f32, dmin * m1u as f32);
            let (d2, m2) = (d * sc2 as f32, dmin * m2u as f32);
            for l in 0..32 {
                out.push(d1 * (qs[q_off + l] & 0xF) as f32 - m1);
            }
            for l in 0..32 {
                out.push(d2 * (qs[q_off + l] >> 4) as f32 - m2);
            }
            q_off += 32;
            is += 2;
        }
    }
    out.truncate(n);
    out
}

// block_q5_K (176 bytes, 256 elems): d(f16), dmin(f16), scales[12], qh[32], qs[128].
fn dequant_q5_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 176;
    let nb = n.div_ceil(QK_K);
    let mut out: Vec<f32> = Vec::with_capacity(nb * QK_K);
    for i in 0..nb {
        let base = i * BB;
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let scales = &raw[base + 4..base + 16];
        let qh = &raw[base + 16..base + 48];
        let ql = &raw[base + 48..base + 176];
        let mut is = 0usize;
        let mut ql_off = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for _ in 0..4 {
            let (sc1, m1u) = get_scale_min_k4(is, scales);
            let (sc2, m2u) = get_scale_min_k4(is + 1, scales);
            let (d1, m1) = (d * sc1 as f32, dmin * m1u as f32);
            let (d2, m2) = (d * sc2 as f32, dmin * m2u as f32);
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16u32 } else { 0 };
                out.push(d1 * ((ql[ql_off + l] & 0xF) as u32 + hi) as f32 - m1);
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16u32 } else { 0 };
                out.push(d2 * ((ql[ql_off + l] >> 4) as u32 + hi) as f32 - m2);
            }
            ql_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    out.truncate(n);
    out
}

// block_q6_K (210 bytes, 256 elems): ql[128], qh[64], scales[16] (i8), d(f16).
fn dequant_q6_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 210;
    let nb = n.div_ceil(QK_K);
    let mut out = vec![0.0f32; nb * QK_K];
    for i in 0..nb {
        let base = i * BB;
        let ql = &raw[base..base + 128];
        let qh = &raw[base + 128..base + 192];
        let sc = &raw[base + 192..base + 208];
        let d = f16_to_f32(u16::from_le_bytes([raw[base + 208], raw[base + 209]]));
        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            let y_off = i * QK_K + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let ql0 = ql[ql_off + l] as i32;
                let ql32 = ql[ql_off + l + 32] as i32;
                let qhb = qh[qh_off + l] as i32;
                let q1 = ((ql0 & 0xF) | ((qhb & 3) << 4)) - 32;
                let q2 = ((ql32 & 0xF) | (((qhb >> 2) & 3) << 4)) - 32;
                let q3 = ((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) - 32;
                let q4 = ((ql32 >> 4) | (((qhb >> 6) & 3) << 4)) - 32;
                out[y_off + l] = d * (sc[sc_off + is] as i8 as i32 * q1) as f32;
                out[y_off + l + 32] = d * (sc[sc_off + is + 2] as i8 as i32 * q2) as f32;
                out[y_off + l + 64] = d * (sc[sc_off + is + 4] as i8 as i32 * q3) as f32;
                out[y_off + l + 96] = d * (sc[sc_off + is + 6] as i8 as i32 * q4) as f32;
            }
        }
    }
    out.truncate(n);
    out
}

// block_q8_K (292 bytes, 256 elems): d(f32), qs[256] (i8), bsums[16] (i16, unused for dequant).
fn dequant_q8_k(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 292;
    let nb = n.div_ceil(QK_K);
    let mut out = vec![0.0f32; nb * QK_K];
    for i in 0..nb {
        let base = i * BB;
        let d = f32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
        let qs = &raw[base + 4..base + 4 + QK_K];
        for j in 0..QK_K {
            out[i * QK_K + j] = d * qs[j] as i8 as f32;
        }
    }
    out.truncate(n);
    out
}

// block_iq4_nl (18 bytes, 32 elems): d(f16), qs[16]; nibble indexes the non-linear
// codebook. Low nibble -> j, high nibble -> j+16 (same interleave as Q4_0).
fn dequant_iq4_nl(raw: &[u8], n: usize) -> Vec<f32> {
    const QK: usize = 32;
    const BB: usize = 18;
    let nb = n.div_ceil(QK);
    let mut out = vec![0.0f32; nb * QK];
    for i in 0..nb {
        let base = i * BB;
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qs = &raw[base + 2..base + 18];
        for j in 0..QK / 2 {
            out[i * QK + j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            out[i * QK + j + QK / 2] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
    out.truncate(n);
    out
}

// block_iq4_xs (136 bytes, 256 elems): d(f16), scales_h(u16), scales_l[4], qs[128].
// 8 sub-blocks of 32; per-sub-block 6-bit scale (ls-32) from scales_l/scales_h.
fn dequant_iq4_xs(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 136;
    let nb = n.div_ceil(QK_K);
    let mut out = vec![0.0f32; nb * QK_K];
    for i in 0..nb {
        let base = i * BB;
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let scales_h = u16::from_le_bytes([raw[base + 2], raw[base + 3]]);
        let scales_l = &raw[base + 4..base + 8];
        let qs = &raw[base + 8..base + 136];
        for ib in 0..QK_K / 32 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let q_off = ib * 16;
            let y_off = i * QK_K + ib * 32;
            for j in 0..16 {
                out[y_off + j] = dl * KVALUES_IQ4NL[(qs[q_off + j] & 0xf) as usize] as f32;
                out[y_off + j + 16] = dl * KVALUES_IQ4NL[(qs[q_off + j] >> 4) as usize] as f32;
            }
        }
    }
    out.truncate(n);
    out
}

// block_iq3_s (110 bytes, 256 elems): d(f16), qs[64], qh[8], signs[32],
// scales[4]. Pairs of 32-element sub-blocks share one scale byte (low and
// high nibble: d·(1+2·s)); each 8 weights take two 9-bit grid indices (qs
// plus one qh bit) into `IQ3S_GRID` and one sign byte. Faithful port of ggml
// `dequantize_row_iq3_s`.
fn dequant_iq3_s(raw: &[u8], n: usize) -> Vec<f32> {
    const QK_K: usize = 256;
    const BB: usize = 110;
    let nb = n.div_ceil(QK_K);
    let mut out = vec![0.0f32; nb * QK_K];
    for i in 0..nb {
        let base = i * BB;
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qs_all = &raw[base + 2..base + 66];
        let qh_all = &raw[base + 66..base + 74];
        let signs_all = &raw[base + 74..base + 106];
        let scales = &raw[base + 106..base + 110];
        let mut y = i * QK_K;
        let (mut q, mut h, mut s) = (0usize, 0usize, 0usize);
        for ib32 in (0..QK_K / 32).step_by(2) {
            let sc = scales[ib32 / 2];
            for (half, db) in [
                d * (1 + 2 * (sc & 0xf) as i32) as f32,
                d * (1 + 2 * (sc >> 4) as i32) as f32,
            ]
            .into_iter()
            .enumerate()
            {
                let qh = qh_all[h + half] as u32;
                for l in 0..4 {
                    let g1 = IQ3S_GRID
                        [(qs_all[q + 2 * l] as u32 | ((qh << (8 - 2 * l)) & 256)) as usize];
                    let g2 = IQ3S_GRID
                        [(qs_all[q + 2 * l + 1] as u32 | ((qh << (7 - 2 * l)) & 256)) as usize];
                    let sg = signs_all[s + l];
                    for j in 0..4 {
                        let m1 = ((g1 >> (8 * j)) & 0xff) as f32;
                        let m2 = ((g2 >> (8 * j)) & 0xff) as f32;
                        out[y + j] = if sg & (1 << j) != 0 { -db * m1 } else { db * m1 };
                        out[y + j + 4] = if sg & (1 << (j + 4)) != 0 { -db * m2 } else { db * m2 };
                    }
                    y += 8;
                }
                q += 8;
                s += 4;
            }
            h += 2;
        }
    }
    out.truncate(n);
    out
}

/// ggml `iq3s_grid`: 512 entries of four 8-bit grid magnitudes (byte j = lane j).
const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

/// Split a fused `self_attn.qkv_proj.weight` (`q + 2·kv` rows) into the
/// canonical q/k/v projections — a pure row slice, no value changes.
fn split_qkv(
    name: &str,
    shape: &[usize],
    vals: &[f32],
    q: usize,
    kv: usize,
) -> anyhow::Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    anyhow::ensure!(
        shape.len() == 2,
        "fused '{name}': expected 2-D, got {shape:?}"
    );
    let (rows, cols) = (shape[0], shape[1]);
    anyhow::ensure!(
        q + 2 * kv == rows,
        "'{name}': {rows} rows != q({q}) + 2·kv({kv})"
    );
    Ok(
        [("q_proj", 0, q), ("k_proj", q, kv), ("v_proj", q + kv, kv)]
            .into_iter()
            .map(|(part, r0, nr)| {
                (
                    name.replace("qkv_proj", part),
                    vec![nr, cols],
                    vals[r0 * cols..(r0 + nr) * cols].to_vec(),
                )
            })
            .collect(),
    )
}

/// The MTP (nextn) block of a qwen35 GGUF. llama.cpp appends it after the
/// trunk as `blk.{N}` (N = trunk layers, counted in `block_count`, with
/// `{arch}.nextn_predict_layers` saying how many): the ordinary layer
/// tensors plus `nextn.{eh_proj,enorm,hnorm,shared_head_norm}`. The engine
/// reads the same block as `model.mtp.*` (`mtp.fc` / `pre_fc_norm_*` /
/// `mtp.norm` of the HF checkpoint). The shared embedding and head copies,
/// when a file carries them, are dropped: the loader shares the trunk's.
fn map_mtp_name(trunk_layers: usize, idx: usize, suffix: &str) -> Option<String> {
    let k = idx.checked_sub(trunk_layers)?;
    if let Some(n) = suffix.strip_prefix("nextn.") {
        if k != 0 {
            return None;
        }
        let mapped = match n {
            "eh_proj.weight" => "eh_proj.weight",
            "enorm.weight" => "enorm.weight",
            "hnorm.weight" => "hnorm.weight",
            "shared_head_norm.weight" => "norm.weight",
            _ => return None,
        };
        return Some(format!("model.mtp.{mapped}"));
    }
    Some(format!("model.mtp.layers.{k}.{}", map_suffix(suffix)?))
}

/// ggml tensor name → HF name (`None` = skip, e.g. rope freqs).
/// `mtp_from`: the first `blk.*` index that belongs to the MTP block (qwen35).
fn map_name(arch: &str, g: &str, mtp_from: Option<usize>) -> Option<String> {
    // Gemma-4 (llama.cpp arch name == HF model_type) names its globals
    // differently and uses the four-norm sandwich; the generic mapping
    // below is the llama-family one.
    let is_g4 = arch == "gemma4";
    match g {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        // Gemma-4 E-series per-layer-input (PLE) globals.
        "per_layer_token_embd.weight" if is_g4 => {
            return Some("model.embed_tokens_per_layer.weight".into())
        }
        "per_layer_model_proj.weight" if is_g4 => {
            return Some("model.per_layer_model_projection.weight".into())
        }
        "per_layer_proj_norm.weight" if is_g4 => {
            return Some("model.per_layer_projection_norm.weight".into())
        }
        // Deliberately unmapped on every arch: the full layers'
        // proportional-RoPE freq mask rides in the header
        // (`global_partial_rotary_factor`), not as a tensor.
        "rope_freqs.weight" => return None,
        _ => {}
    }
    let rest = g.strip_prefix("blk.")?;
    let (idx, suffix) = rest.split_once('.')?;
    if let (Some(base), Ok(i)) = (mtp_from, idx.parse::<usize>()) {
        if i >= base {
            return map_mtp_name(base, i, suffix);
        }
    }
    let mapped: &str = if is_g4 {
        // Gemma-4: pre-FFN norm is llama.cpp's `ffn_norm`, the post-FFN
        // norm is `post_ffw_norm`, and the PLE/output-scale tensors carry
        // their own spellings (HF `layer_scalar` is a bare buffer).
        match suffix {
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "inp_gate.weight" => "per_layer_input_gate.weight",
            "proj.weight" => "per_layer_projection.weight",
            "post_norm.weight" => "post_per_layer_input_norm.weight",
            "layer_output_scale.weight" => "layer_scalar",
            other => map_suffix(other)?,
        }
    } else if arch == SPARK2_5 {
        // Spark-X2.5/2.6: llama.cpp keeps the fused Q/K/V of
        // `q_k_v_proj` (split into q/k/v at import) and spells the
        // head-wise sigmoid gate `attn_gate` — the generic table would
        // send both to the GDN names.
        match suffix {
            "attn_qkv.weight" => "self_attn.qkv_proj.weight",
            "attn_gate.weight" => "self_attn.g_proj.weight",
            other => map_suffix(other)?,
        }
    } else {
        map_suffix(suffix)?
    };
    Some(format!("model.layers.{idx}.{mapped}"))
}

/// The llama-family (llama/mistral/qwen2-class) blk.* suffix table.
fn map_suffix(suffix: &str) -> Option<&'static str> {
    Some(match suffix {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        // ── qwen35moe (KAT-Coder / Qwen3.6-MoE class): GDN hybrid ──
        // llama.cpp pre-splits the fused HF projections; names map 1:1
        // onto the engine's linear_attn.* / mlp.* layout. The routed
        // expert tensors (ffn_*_exps) are 3-D and handled separately.
        "post_attention_norm.weight" => "post_attention_layernorm.weight",
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
        "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
        "ssm_a" => "linear_attn.A_log",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
        "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
        _ => return None,
    })
}

fn arch_from_md(
    gguf: &Gguf,
    md: &BTreeMap<String, Val>,
    tensors: &[GgufTensor],
) -> anyhow::Result<ModelArch> {
    let arch = md
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen2")
        .to_string();
    let g = |k: &str| md.get(&format!("{arch}.{k}"));
    let gu = |k: &str| g(k).and_then(|v| v.as_u64()).map(|x| x as usize);
    let gf = |k: &str| g(k).and_then(|v| v.as_f64());
    let n_blocks = gu("block_count").ok_or_else(|| anyhow::anyhow!("gguf: no block_count"))?;
    // qwen35 GGUFs with an MTP head count it in block_count (see
    // `map_mtp_name`); the trunk is what precedes it.
    let n_nextn = if arch.starts_with("qwen35") {
        gu("nextn_predict_layers").unwrap_or(0)
    } else {
        0
    };
    let n_layers = n_blocks.checked_sub(n_nextn).filter(|&n| n > 0).ok_or_else(|| {
        anyhow::anyhow!("gguf: nextn_predict_layers {n_nextn} >= block_count {n_blocks}")
    })?;
    let hidden =
        gu("embedding_length").ok_or_else(|| anyhow::anyhow!("gguf: no embedding_length"))?;
    let n_heads =
        gu("attention.head_count").ok_or_else(|| anyhow::anyhow!("gguf: no head_count"))?;
    let vocab = md
        .get("tokenizer.ggml.tokens")
        .and_then(|v| {
            if let Val::StrArr(a) = v {
                Some(a.len())
            } else {
                None
            }
        })
        .unwrap_or(0);
    let is_q35 = arch.starts_with("qwen35");
    let is_gemma2 = arch == "gemma2";
    let is_gemma4 = arch == "gemma4";
    // llama.cpp spells Tencent's dense family `hunyuan-dense`; the engine
    // keys the RoPE-then-norm attention order on the HF model_type.
    let is_hunyuan_dense = arch == "hunyuan-dense";
    let is_spark = arch == SPARK2_5;
    // Gemma-4 went back to plain x̂·w (Gemma3nRMSNorm lineage) — only
    // gemma-2/3 keep the zero-centered x̂·(1+w) style.
    let norm_style = if (arch.contains("gemma") && !is_gemma4) || is_q35 {
        // qwen3.5 / qwen3.6 use zero-centered x̂·(1+w) norms.
        NormStyle::Gemma
    } else {
        NormStyle::Qwen
    };
    // qwen35moe (GDN hybrid + MoE): the attention/linear schedule comes
    // from tensor PRESENCE (full-attention layers carry attn_q, GDN
    // layers carry attn_qkv + ssm_*) — more robust than trusting the
    // full_attention_interval semantics.
    let mut g4_period: Option<usize> = None;
    let layer_types = if is_q35 {
        (0..n_layers)
            .map(|i| {
                if tensors
                    .iter()
                    .any(|t| t.name == format!("blk.{i}.attn_q.weight"))
                {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect()
    } else if is_gemma4 {
        // Per-layer sliding schedule from the bool array
        // `attention.sliding_window_pattern` (true = sliding), folded
        // into the period the runtime models (full layers at every
        // p-th position); irregular schedules are refused, not guessed.
        let Some(Val::IntArr(pat)) = g("attention.sliding_window_pattern") else {
            anyhow::bail!("{arch}: missing attention.sliding_window_pattern");
        };
        if pat.len() != n_layers {
            anyhow::bail!(
                "{arch}: attention.sliding_window_pattern has {} entries, expected {n_layers}",
                pat.len()
            );
        }
        let fulls: Vec<usize> = pat
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s == 0)
            .map(|(i, _)| i)
            .collect();
        let p = fulls.first().map(|f| f + 1).unwrap_or(0);
        if p == 0
            || fulls.iter().enumerate().any(|(k, &i)| i != p * (k + 1) - 1)
            || (n_layers / p) != fulls.len()
        {
            anyhow::bail!("{arch}: irregular full/sliding layer schedule not supported");
        }
        g4_period = Some(p);
        pat.iter()
            .map(|&s| {
                if s != 0 {
                    LayerType::SlidingAttention
                } else {
                    LayerType::FullAttention
                }
            })
            .collect()
    } else if is_spark {
        // Spark: an explicit per-layer schedule (true = sliding), the
        // same layer_types the safetensors converter reads from config.
        let Some(Val::IntArr(pat)) = g("attention.sliding_window_pattern") else {
            anyhow::bail!("{arch}: missing attention.sliding_window_pattern");
        };
        if pat.len() != n_layers {
            anyhow::bail!(
                "{arch}: attention.sliding_window_pattern has {} entries, expected {n_layers}",
                pat.len()
            );
        }
        pat.iter()
            .map(|&s| {
                if s != 0 {
                    LayerType::SlidingAttention
                } else {
                    LayerType::FullAttention
                }
            })
            .collect()
    } else {
        vec![LayerType::FullAttention; n_layers]
    };
    let head_dim = if is_gemma4 {
        // Base geometry = the sliding layers; the full layers ride
        // `attention.key_length` as global_head_dim in the header.
        gu("attention.key_length_swa")
            .or(gu("attention.key_length"))
            .unwrap_or(hidden / n_heads.max(1))
    } else {
        gu("attention.key_length").unwrap_or(hidden / n_heads.max(1))
    };
    let moe = if is_q35 {
        gu("expert_count").filter(|&n| n > 0).map(|ne| MoeConfig {
            num_experts: ne,
            top_k: gu("expert_used_count").unwrap_or(8),
            moe_intermediate_size: gu("expert_feed_forward_length").unwrap_or(0),
            // Qwen3.5/3.6 renormalize the top-k softmax weights.
            norm_topk_prob: true,
            shared_expert_intermediate_size: gu("expert_shared_feed_forward_length"),
            router_sigmoid: false,
            routed_scaling_factor: None,
            router_resonance: false,
        })
    } else {
        None
    };
    // GDN geometry (qwen35moe): key heads = ssm.group_count at
    // state_size dims each; value heads = inner_size / state_size.
    let ssm_state = gu("ssm.state_size");
    let ssm_vheads = match (gu("ssm.inner_size"), ssm_state) {
        (Some(inner), Some(st)) if st > 0 => Some(inner / st),
        _ => None,
    };
    // Gemma-4 E-series: PLE + shared-KV ride the `g3n` config block
    // (altup/laurel zeroed — gemma4 has neither; the loader keys the
    // dedicated g4e stack on arch_name).
    let ple_dim = gu("embedding_length_per_layer_input").unwrap_or(0);
    let kv_shared = gu("attention.shared_kv_layers").unwrap_or(0);
    if is_gemma4 && (ple_dim > 0) != (kv_shared > 0) {
        anyhow::bail!(
            "{arch}: E-series needs both embedding_length_per_layer_input and \
             attention.shared_kv_layers (got ple_dim={ple_dim}, shared_kv_layers={kv_shared})"
        );
    }
    let g3n_cfg = (is_gemma4 && ple_dim > 0).then(|| cortiq_core::G3nConfig {
        altup_num_inputs: 0,
        laurel_rank: 0,
        ple_dim,
        ple_vocab: vocab,
        num_kv_shared_layers: kv_shared,
        activation_sparsity: Vec::new(),
    });
    // Proportional partial rotary of the full layers, read from the
    // rope_freqs frequency mask: nonzero slots are the rotating
    // frequencies, so prf = 2·nonzero/ghd (0.25 on E4B = 64 of 256).
    let g4_global_prf: Option<f32> = if is_gemma4 {
        let ghd = gu("attention.key_length").unwrap_or(0);
        let t = tensors
            .iter()
            .find(|t| t.name == "rope_freqs.weight")
            .ok_or_else(|| anyhow::anyhow!("{arch}: missing rope_freqs.weight (proportional RoPE)"))?;
        let numel: usize = t.dims.iter().map(|&d| d as usize).product();
        if t.ggml_type != 0 {
            anyhow::bail!("{arch}: rope_freqs.weight is not F32");
        }
        let start = gguf.data_start + usize::try_from(t.offset)?;
        let end = start + numel * 4;
        let raw = gguf
            .bytes
            .get(start..end)
            .ok_or_else(|| anyhow::anyhow!("{arch}: rope_freqs.weight data out of range"))?;
        let nz = raw
            .chunks_exact(4)
            .filter(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0.0)
            .count();
        if ghd == 0 || nz == 0 || nz * 2 > ghd {
            anyhow::bail!("{arch}: implausible rope_freqs mask ({nz} rotating of {ghd} dims)");
        }
        Some(2.0 * nz as f32 / ghd as f32)
    } else {
        None
    };
    // The MTP head rides along when the file carries its projection; one
    // block, sharing the trunk's embedding and output head (Qwen3.5/3.8).
    let mtp = (is_q35
        && n_nextn > 0
        && tensors
            .iter()
            .any(|t| t.name == format!("blk.{n_layers}.nextn.eh_proj.weight")))
    .then(|| cortiq_core::MtpConfig {
        num_layers: n_nextn,
        ffn_intermediate_sizes: None,
        share_lm_head: true,
        share_embed: true,
    });
    Ok(ModelArch {
        // Dense qwen35 is the `qwen3_5` the safetensors converter writes;
        // only the expert-bearing file is `qwen3_5_moe`.
        arch_name: if is_q35 && moe.is_some() {
            "qwen3_5_moe".into()
        } else if is_q35 {
            "qwen3_5".into()
        } else if is_hunyuan_dense {
            "hunyuan_v1_dense".into()
        } else {
            arch.clone()
        },
        hidden_size: hidden,
        intermediate_size: gu("feed_forward_length").unwrap_or(0),
        num_layers: n_layers,
        num_attention_heads: n_heads,
        num_kv_heads: gu("attention.head_count_kv").unwrap_or(n_heads),
        head_dim,
        vocab_size: vocab,
        layer_types,
        rms_norm_eps: g("attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6),
        norm_style,
        rope_theta: g("rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0),
        // No separate output head in the file = tied embeddings.
        tie_word_embeddings: !tensors.iter().any(|t| t.name == "output.weight"),
        partial_rotary_factor: if is_gemma4 {
            gu("rope.dimension_count_swa")
                .map(|rd| rd as f32 / head_dim as f32)
                .unwrap_or(1.0)
        } else {
            match gu("rope.dimension_count") {
                Some(rd) if head_dim > 0 && rd < head_dim => rd as f32 / head_dim as f32,
                _ => 1.0,
            }
        },
        yarn: None,
        attention_heads_per_layer: None,
        mtp,
        moe,
        qwen4_exp: None,
        glm5_next: None,
        block_diffusion: None,
        dory: None,
        dory2: None,
        deepseek_v41: None,
        anchor_core: None,
        linear_core: if is_q35 {
            Some(cortiq_core::types::LinearCoreConfig {
                kind: "gated_delta_net".into(),
                num_heads: ssm_vheads.unwrap_or(0),
                nphase: None,
                value_head_dim: ssm_state.unwrap_or(0),
                phase_delta_layers: None,
            })
        } else {
            None
        },
        head_clusters: None,
        max_position_embeddings: gu("context_length").unwrap_or(32_768),
        linear_conv_kernel_dim: gu("ssm.conv_kernel"),
        linear_num_key_heads: gu("ssm.group_count"),
        linear_num_value_heads: ssm_vheads,
        linear_key_head_dim: ssm_state,
        linear_value_head_dim: ssm_state,
        hidden_act: if is_gemma4 {
            // config.hidden_activation = gelu_pytorch_tanh.
            "gelu_tanh".into()
        } else if is_spark {
            // config.hidden_act = gelu, the exact erf form.
            "gelu".into()
        } else {
            "silu".into()
        },
        // Gemma scales embeddings by √hidden (llama.cpp build_inp_embd
        // and HF Gemma4TextScaledWordEmbedding agree).
        embed_multiplier: if is_gemma4 { (hidden as f32).sqrt() } else { 1.0 },
        // Gemma-4 attends with scale 1.0 (q-norm carries it).
        query_pre_attn_scalar: if is_gemma4 { Some(1.0) } else { None },
        sliding_window: if is_gemma2 || is_gemma4 || is_spark {
            gu("attention.sliding_window")
        } else {
            None
        },
        sliding_window_pattern: if is_gemma2 {
            Some(2)
        } else if is_gemma4 {
            g4_period
        } else {
            None
        },
        rope_local_base_freq: if is_gemma4 || is_spark {
            gf("rope.freq_base_swa")
        } else {
            None
        },
        // Spark's sliding layers carry their own rotary width (the full
        // layers' rides `rope.dimension_count` above).
        local_partial_rotary_factor: if is_spark && head_dim > 0 {
            gu("rope.dimension_count_swa").map(|rd| rd as f32 / head_dim as f32)
        } else {
            None
        },
        global_head_dim: if is_gemma4 {
            gu("attention.key_length").filter(|&v| v > 0)
        } else {
            None
        },
        num_global_kv_heads: if is_gemma4 {
            gu("attention.head_count_kv").or(Some(n_heads))
        } else {
            None
        },
        global_partial_rotary_factor: g4_global_prf,
        final_logit_softcapping: gf("final_logit_softcapping"),
        attn_logit_softcapping: gf("attn_logit_softcapping").map(|v| v),
        mla: None,
        activation_situ_beta: None,
        no_rope_layers: None,
        attention_sink: false,
        activation_situ_linear_beta: None,
        ffn_clamp: None,
        // Gemma-4's v_norm is scale-less x̂ (with_scale=False).
        attn_v_norm: is_gemma4,
        qk_norm_after_rope: is_hunyuan_dense,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: g3n_cfg,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    })
}

/// Reconstruct a HF byte-level-BPE tokenizer.json + chat bundle from ggml metadata.
fn tokenizer(md: &BTreeMap<String, Val>) -> (Option<Vec<u8>>, TokenizerBundle) {
    let empty = TokenizerBundle {
        chat_template: None,
        eos_token_ids: Vec::new(),
        bos_token_id: None,
        pad_token_id: None,
    };
    let tokens = match md.get("tokenizer.ggml.tokens") {
        Some(Val::StrArr(a)) => a,
        _ => return (None, empty),
    };
    let types: &[i64] = match md.get("tokenizer.ggml.token_type") {
        Some(Val::IntArr(a)) => a,
        _ => &[],
    };
    let merges = match md.get("tokenizer.ggml.merges") {
        Some(Val::StrArr(a)) => a.clone(),
        _ => Vec::new(),
    };
    // vocab: token -> id
    let vocab: serde_json::Map<String, serde_json::Value> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), serde_json::json!(i)))
        .collect();
    // added/special tokens: ggml token_type CONTROL(3) / USER_DEFINED(4).
    let added: Vec<serde_json::Value> = tokens
        .iter()
        .enumerate()
        .filter(|(i, _)| matches!(types.get(*i).copied(), Some(3) | Some(4)))
        .map(|(i, t)| {
            serde_json::json!({
                "id": i, "content": t, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        })
        .collect();
    let byte_level = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
    });
    // Spark-X2.5/2.6 split digits in runs of 1–3, isolate CJK and then
    // words before the byte-level step: the vendor tokenizer.json chain,
    // which plain GPT-2 ByteLevel would tokenize differently.
    let pre_tokenizer = match md.get("tokenizer.ggml.pre").and_then(Val::as_str) {
        Some(SPARK2_5) => serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                { "type": "Split", "pattern": { "Regex": "\\p{N}{1,3}" },
                  "behavior": "Isolated", "invert": false },
                { "type": "Split", "pattern": { "Regex": "[一-龥぀-ゟ゠-ヿ]+" },
                  "behavior": "Isolated", "invert": false },
                { "type": "Split", "pattern": { "Regex":
                    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+" },
                  "behavior": "Isolated", "invert": false },
                { "type": "Digits", "individual_digits": true },
                { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false }
            ]
        }),
        _ => byte_level,
    };
    let tj = serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges
        }
    });
    let eos = md
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);
    let bos = md
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);
    let pad = md
        .get("tokenizer.ggml.padding_token_id")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);
    let bundle = TokenizerBundle {
        chat_template: md
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str().map(String::from)),
        eos_token_ids: eos.into_iter().collect(),
        bos_token_id: bos,
        pad_token_id: pad,
    };
    (Some(serde_json::to_vec(&tj).unwrap()), bundle)
}

/// Import a GGUF file into a `.cmf` (quantized with `quant`).
/// Resolve a GGUF source spec to a local path: a local file, an HF repo id
/// (auto-pick the best `.gguf`), or `owner/repo/path/file.gguf`.
fn resolve_gguf_source(spec: &str, token: Option<&str>) -> anyhow::Result<std::path::PathBuf> {
    let p = std::path::Path::new(spec);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    let segs: Vec<&str> = spec.trim_matches('/').split('/').collect();
    if spec.to_lowercase().ends_with(".gguf") && segs.len() >= 3 {
        // owner/repo/<file...>.gguf — a specific file inside a repo.
        let repo = format!("{}/{}", segs[0], segs[1]);
        let file = segs[2..].join("/");
        eprintln!("downloading {file} from {repo}…");
        return convert::hf_fetch_file(&repo, &file, token);
    }
    if convert::looks_like_repo(spec) {
        let files = convert::hf_repo_files(spec, token);
        let ggufs: Vec<&String> = files
            .iter()
            .filter(|f| f.to_lowercase().ends_with(".gguf"))
            .collect();
        if ggufs.is_empty() {
            anyhow::bail!("'{spec}': the HF repo has no .gguf files");
        }
        let pick = pick_gguf(&ggufs);
        eprintln!(
            "selected {pick} from {spec} ({} .gguf files available)",
            ggufs.len()
        );
        return convert::hf_fetch_file(spec, pick, token);
    }
    anyhow::bail!(
        "'{spec}': not a local .gguf file, an HF repo id (owner/name), or owner/name/file.gguf"
    )
}

/// Pick the highest-fidelity natively-supported `.gguf` from a repo's file list.
/// (IQ* codebook types are skipped — the importer does not decode them.)
fn pick_gguf<'a>(files: &[&'a String]) -> &'a str {
    const PREF: &[&str] = &[
        "q8_0", "bf16", "f16", "fp16", "q6_k", "q5_k", "q5_1", "q5_0", "q4_k", "q4_1", "q4_0",
        "q3_k", "q2_k",
    ];
    for key in PREF {
        if let Some(f) = files
            .iter()
            .find(|f| f.to_lowercase().contains(key) && !f.to_lowercase().contains("iq"))
        {
            return f.as_str();
        }
    }
    // Fall back to the first non-IQ file, else the very first.
    files
        .iter()
        .find(|f| !f.to_lowercase().contains("iq"))
        .unwrap_or(&files[0])
        .as_str()
}

pub(crate) fn quant_type_for(quant: Quant) -> QuantType {
    match quant {
        Quant::Q8Row => QuantType::Q8Row,
        Quant::Q8_2f => QuantType::Q8_2f,
        Quant::Q4Block => QuantType::Q4Block,
        Quant::F16 => QuantType::F16,
        Quant::Vbit => QuantType::Vbit,
        Quant::Q4Tiled
        | Quant::Q4TiledP
        | Quant::Q2TiledP
        | Quant::Q2TiledPAffine
        | Quant::Mxfp4
        | Quant::Fp4
        | Quant::Nvfp4 => QuantType::Q4Block,
        Quant::Q1 | Quant::Q1p | Quant::Q1s | Quant::Q1t => QuantType::Vbit,
    }
}

struct QwenImageGeometry {
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    in_channels: usize,
    joint_attention_dim: usize,
    out_channels: usize,
}

fn qwen_image_named_shape(tensors: &[GgufTensor], name: &str) -> anyhow::Result<Vec<usize>> {
    let tensor = tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| anyhow::anyhow!("qwen_image GGUF is missing required tensor '{name}'"))?;
    Ok(qwen_image_shape(tensor)?.0)
}

fn qwen_image_geometry(tensors: &[GgufTensor]) -> anyhow::Result<QwenImageGeometry> {
    let hidden_shape = qwen_image_named_shape(tensors, "img_in.bias")?;
    if hidden_shape.len() != 1 {
        anyhow::bail!("qwen_image img_in.bias must be 1-D, got {hidden_shape:?}");
    }
    let hidden_size = hidden_shape[0];

    let img_in = qwen_image_named_shape(tensors, "img_in.weight")?;
    if img_in.len() != 2 || img_in[0] != hidden_size {
        anyhow::bail!(
            "qwen_image img_in.weight must have framework shape [{hidden_size}, in_channels], got {img_in:?}"
        );
    }
    let in_channels = img_in[1];

    let txt_in = qwen_image_named_shape(tensors, "txt_in.weight")?;
    if txt_in.len() != 2 || txt_in[0] != hidden_size {
        anyhow::bail!(
            "qwen_image txt_in.weight must have framework shape [{hidden_size}, joint_attention_dim], got {txt_in:?}"
        );
    }
    let joint_attention_dim = txt_in[1];

    let proj_out = qwen_image_named_shape(tensors, "proj_out.weight")?;
    const PATCH_SIZE: usize = 2;
    let patch_area = PATCH_SIZE * PATCH_SIZE;
    if proj_out.len() != 2 || proj_out[1] != hidden_size || proj_out[0] % patch_area != 0 {
        anyhow::bail!(
            "qwen_image proj_out.weight must have framework shape [out_channels*{}, {hidden_size}], got {proj_out:?}",
            patch_area
        );
    }
    let out_channels = proj_out[0] / patch_area;

    let mut layer_ids = BTreeMap::new();
    for tensor in tensors {
        let Some(rest) = tensor.name.strip_prefix("transformer_blocks.") else {
            continue;
        };
        let Some(raw_id) = rest.split('.').next() else {
            continue;
        };
        if let Ok(id) = raw_id.parse::<usize>() {
            layer_ids.insert(id, ());
        }
    }
    let Some(&last_layer) = layer_ids.keys().next_back() else {
        anyhow::bail!("qwen_image GGUF has no transformer_blocks.* tensors");
    };
    for id in 0..=last_layer {
        if !layer_ids.contains_key(&id) {
            anyhow::bail!("qwen_image transformer block ids are not contiguous at {id}");
        }
    }
    let num_layers = last_layer + 1;
    let first_block = 0;
    let norm_q = qwen_image_named_shape(
        tensors,
        &format!("transformer_blocks.{first_block}.attn.norm_q.weight"),
    )?;
    if norm_q.len() != 1 {
        anyhow::bail!("qwen_image attention norm_q must be 1-D, got {norm_q:?}");
    }
    let head_dim = norm_q[0];
    // Qwen Image's three RoPE axes are [16, 56, 56], so the canonical head
    // dimension is 128. Read it from the tensor but reject a different family
    // rather than writing a file whose static RoPE contract is false.
    if head_dim != 128 {
        anyhow::bail!(
            "qwen_image attention head dimension {head_dim} is unsupported; expected the canonical 128"
        );
    }
    if hidden_size % head_dim != 0 {
        anyhow::bail!(
            "qwen_image hidden size {hidden_size} is not divisible by head dimension {head_dim}"
        );
    }
    let num_attention_heads = hidden_size / head_dim;

    let img_mlp = qwen_image_named_shape(
        tensors,
        &format!("transformer_blocks.{first_block}.img_mlp.net.0.proj.weight"),
    )?;
    if img_mlp.len() != 2 || img_mlp[1] != hidden_size {
        anyhow::bail!(
            "qwen_image image MLP projection must have framework shape [intermediate_size, {hidden_size}], got {img_mlp:?}"
        );
    }
    let intermediate_size = img_mlp[0];

    Ok(QwenImageGeometry {
        hidden_size,
        intermediate_size,
        num_layers,
        num_attention_heads,
        head_dim,
        in_channels,
        joint_attention_dim,
        out_channels,
    })
}

fn qwen_image_config(geometry: &QwenImageGeometry) -> serde_json::Value {
    // The transformer component's official diffusers config. Geometry that is
    // represented by tensors is derived above; patching and the three RoPE
    // axes are the canonical Qwen Image family contract.
    serde_json::json!({
        "_class_name": "QwenImageTransformer2DModel",
        "_diffusers_version": "0.36.0.dev0",
        "attention_head_dim": geometry.head_dim,
        "axes_dims_rope": [16, 56, 56],
        "guidance_embeds": false,
        "in_channels": geometry.in_channels,
        "joint_attention_dim": geometry.joint_attention_dim,
        "num_attention_heads": geometry.num_attention_heads,
        "num_layers": geometry.num_layers,
        "out_channels": geometry.out_channels,
        "patch_size": 2
    })
}

/// Qwen Image's rank-2 matrices use the existing two-field Q8 codec when the
/// user requests the ordinary Q8 profile.  Per-row Q8 is unusually sensitive
/// to the low-energy modulation rows in this diffusion transformer; Q8_2f
/// preserves the requested Q8 size class while retaining input-channel scale
/// information.  The caller still handles 1-D quantized tensors separately.
fn qwen_image_effective_quant(quant: Quant) -> Quant {
    match quant {
        Quant::Q8Row => Quant::Q8_2f,
        other => other,
    }
}

fn qwen_image_arch(geometry: &QwenImageGeometry) -> ModelArch {
    ModelArch {
        arch_name: "qwen_image".into(),
        hidden_size: geometry.hidden_size,
        intermediate_size: geometry.intermediate_size,
        num_layers: geometry.num_layers,
        num_attention_heads: geometry.num_attention_heads,
        num_kv_heads: geometry.num_attention_heads,
        head_dim: geometry.head_dim,
        vocab_size: 0,
        layer_types: vec![LayerType::FullAttention; geometry.num_layers],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 10_000.0,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
        yarn: None,
        attention_heads_per_layer: None,
        // Qwen Image's MLPs use GELU with the PyTorch tanh approximation.
        hidden_act: "gelu_tanh".into(),
        embed_multiplier: 1.0,
        query_pre_attn_scalar: None,
        sliding_window: None,
        sliding_window_pattern: None,
        rope_local_base_freq: None,
        local_partial_rotary_factor: None,
        global_head_dim: None,
        num_global_kv_heads: None,
        global_partial_rotary_factor: None,
        final_logit_softcapping: None,
        attn_logit_softcapping: None,
        mla: None,
        activation_situ_beta: None,
        no_rope_layers: None,
        attention_sink: false,
        activation_situ_linear_beta: None,
        ffn_clamp: None,
        attn_v_norm: false,
        qk_norm_after_rope: false,
        mtp: None,
        moe: None,
        qwen4_exp: None,
        glm5_next: None,
        block_diffusion: None,
        dory: None,
        dory2: None,
        deepseek_v41: None,
        anchor_core: None,
        linear_core: None,
        head_clusters: None,
        max_position_embeddings: 0,
        linear_conv_kernel_dim: None,
        linear_num_key_heads: None,
        linear_num_value_heads: None,
        linear_key_head_dim: None,
        linear_value_head_dim: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        g3n: None,
        kda_gate_lower_bound: None,
        num_loops: 1,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    }
}

fn qwen_image_range(
    g: &Gguf,
    t: &GgufTensor,
    numel: usize,
) -> anyhow::Result<std::ops::Range<usize>> {
    let nb = nbytes(t.ggml_type, numel)?;
    let offset = usize::try_from(t.offset)
        .map_err(|_| anyhow::anyhow!("gguf tensor '{}': offset overflows usize", t.name))?;
    let start = g
        .data_start
        .checked_add(offset)
        .ok_or_else(|| anyhow::anyhow!("gguf tensor '{}': data offset overflows", t.name))?;
    let end = start
        .checked_add(nb)
        .ok_or_else(|| anyhow::anyhow!("gguf tensor '{}': data range overflows", t.name))?;
    if end > g.source_len {
        anyhow::bail!(
            "gguf tensor '{}' is truncated: needs bytes [{start}, {end}), file has {}",
            t.name,
            g.source_len
        );
    }
    Ok(start..end)
}

fn qwen_image_raw<'a>(g: &'a Gguf, t: &GgufTensor, numel: usize) -> anyhow::Result<&'a [u8]> {
    let range = qwen_image_range(g, t, numel)?;
    g.bytes
        .get(range)
        .ok_or_else(|| anyhow::anyhow!("gguf: tensor data not mapped"))
}

pub(crate) fn qwen_image_temp_path(output: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stem = output
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.cmf");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..32u32 {
        let candidate = parent.join(format!(
            ".{stem}.qwen-image-{}-{nonce}-{attempt}.partial",
            std::process::id()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!(
        "could not allocate a unique temporary CMF beside {}",
        output.display()
    )
}

pub(crate) fn qwen_image_sync_parent(path: &std::path::Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        fs::File::open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn qwen_image_shape(t: &GgufTensor) -> anyhow::Result<(Vec<usize>, usize)> {
    if t.dims.is_empty() || t.dims.len() > 2 {
        anyhow::bail!(
            "qwen_image tensor '{}' has unsupported rank {}; only 1-D and 2-D tensors are supported",
            t.name,
            t.dims.len()
        );
    }
    let shape: Vec<usize> = t
        .dims
        .iter()
        .rev()
        .map(|&d| {
            if d == 0 {
                return Err(anyhow::anyhow!(
                    "qwen_image tensor '{}' has a zero dimension",
                    t.name
                ));
            }
            usize::try_from(d).map_err(|_| {
                anyhow::anyhow!(
                    "qwen_image tensor '{}': dimension {d} overflows usize",
                    t.name
                )
            })
        })
        .collect::<anyhow::Result<_>>()?;
    let numel = shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d).ok_or_else(|| {
            anyhow::anyhow!("qwen_image tensor '{}': shape product overflows", t.name)
        })
    })?;
    Ok((shape, numel))
}

/// Import the Qwen Image diffusion transformer component. GGUF stores matrix
/// dimensions in ggml order (the fastest dimension first), so CMF receives
/// the reversed, framework-facing shape while retaining the source name.
/// Quantized tensors are decoded and re-encoded one at a time through the
/// existing native codecs; CmfStreamWriter keeps the 16.8 GB input plus output
/// bounded without a temporary whole-model copy.
fn run_import_qwen_image(
    g: &Gguf,
    source: &std::path::Path,
    source_spec: &str,
    quant: Quant,
    output: &str,
    progress: impl FnMut(f32),
) -> anyhow::Result<()> {
    run_import_qwen_image_with_reader(
        g,
        source,
        source_spec,
        quant,
        output,
        progress,
        |_, t, numel| Ok(Cow::Borrowed(qwen_image_raw(g, t, numel)?)),
    )
}

fn run_import_qwen_image_with_reader<'a>(
    g: &Gguf,
    source: &std::path::Path,
    source_spec: &str,
    quant: Quant,
    output: &str,
    mut progress: impl FnMut(f32),
    mut read: impl FnMut(usize, &GgufTensor, usize) -> anyhow::Result<Cow<'a, [u8]>>,
) -> anyhow::Result<()> {
    if g.tensors.is_empty() {
        anyhow::bail!("qwen_image GGUF has no tensors");
    }
    let output_quant = qwen_image_effective_quant(quant);
    let geometry = qwen_image_geometry(&g.tensors)?;
    let config = serde_json::to_vec(&qwen_image_config(&geometry))?;
    // Validate the complete directory before creating the output. A malformed
    // or unsupported source therefore cannot leave a partial CMF that looks
    // resumable or valid to a later caller.
    let mut seen = BTreeMap::new();
    if g.tensors.iter().any(|t| t.name == "image.config_json") {
        anyhow::bail!("qwen_image source already contains reserved tensor 'image.config_json'");
    }
    for t in &g.tensors {
        if seen.insert(&t.name, ()).is_some() {
            anyhow::bail!("qwen_image GGUF contains duplicate tensor '{}'", t.name);
        }
        let (_, numel) = qwen_image_shape(t)?;
        if !matches!(
            t.ggml_type,
            GGML_F32
                | GGML_F16
                | GGML_BF16
                | GGML_Q4_0
                | GGML_Q4_1
                | GGML_Q5_0
                | GGML_Q5_1
                | GGML_Q8_0
                | GGML_Q2_K
                | GGML_Q3_K
                | GGML_Q4_K
                | GGML_Q5_K
                | GGML_Q6_K
                | GGML_Q8_K
                | GGML_IQ4_NL
                | GGML_IQ4_XS
        ) {
            anyhow::bail!(
                "qwen_image tensor '{}' uses ggml type {} with no native dequantizer",
                t.name,
                t.ggml_type
            );
        }
        let _ = qwen_image_range(g, t, numel)?;
    }
    let total = g.tensors.len() + 1;
    let avg_name = g
        .tensors
        .iter()
        .map(|t| t.name.len())
        .sum::<usize>()
        .checked_div(g.tensors.len().max(1))
        .unwrap_or(64)
        .max(32);
    let gap = CmfStreamWriter::head_reserve_for(total, avg_name);
    let output_path = std::path::Path::new(output);
    let temp_path = qwen_image_temp_path(output_path)?;
    let conversion: anyhow::Result<()> = (|| {
        let mut writer = CmfStreamWriter::new(&temp_path, gap)
            .map_err(|e| anyhow::anyhow!("create streamed CMF {output}: {e}"))?;
        writer
            .push(
                "image.config_json",
                TensorDtype::U8,
                &[config.len()],
                &config,
            )
            .map_err(|e| anyhow::anyhow!("write image config: {e}"))?;
        progress(1.0 / total as f32);

        for (idx, t) in g.tensors.iter().enumerate() {
            let (shape, numel) = qwen_image_shape(t)?;
            let raw = read(idx, t, numel)?;
            let (dtype, data) = match t.ggml_type {
                // Controls and root matrices in the real Qwen Image GGUF use
                // these native dtypes; retain their bytes exactly.
                GGML_F32 => (TensorDtype::F32, raw.to_vec()),
                GGML_F16 => (TensorDtype::F16, raw.to_vec()),
                GGML_BF16 => (TensorDtype::Bf16, raw.to_vec()),
                // Every other type already supported by dequant() follows the
                // ordinary CMF requantization path, including Q4/Q5/Q6/Q8 K
                // blocks and IQ4 codebooks.
                _ => {
                    let vals = dequant(t.ggml_type, &raw, numel)?;
                    if shape.len() == 2 {
                        convert::quantize_2d(output_quant, &vals, shape[0], shape[1])
                    } else {
                        (TensorDtype::F16, convert::encode_f16(&vals))
                    }
                }
            };
            writer
                .push(&t.name, dtype, &shape, &data)
                .map_err(|e| anyhow::anyhow!("write qwen_image tensor '{}': {e}", t.name))?;
            progress((idx + 2) as f32 / total as f32);
        }

        let arch = qwen_image_arch(&geometry);
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: quant_type_for(output_quant),
            provenance: Some(serde_json::json!({
                "tool": "cortiq import-gguf",
                "source": source_spec,
                "source_path": source.display().to_string(),
                "source_arch": "qwen_image",
                "model_kind": "image",
                "component": "transformer",
                "component_class": "QwenImageTransformer2DModel",
                "pipeline_family": "Qwen Image",
                "artifact_scope": "transformer_only",
                "runnable_image_pipeline": false,
                "tensor_name_policy": "source_names_unchanged",
                "source_tensor_count": g.tensors.len(),
                "source_quantization_version": g
                    .md
                    .get("general.quantization_version")
                    .and_then(|v| v.as_u64()),
                "source_file_type": g
                    .md
                    .get("general.file_type")
                    .and_then(|v| v.as_u64()),
                "requested_quant": convert::quant_name(quant),
                "output_quant": convert::quant_name(output_quant),
                "external_components": {
                    "text_encoder": "Qwen2.5-VL family",
                    "tokenizer": "Qwen2 tokenizer/processor",
                    "vae": "AutoencoderKLQwenImage",
                    "scheduler": "FlowMatch Euler"
                }
            })),
            // The transformer GGUF has no tokenizer metadata. An image
            // component must not acquire a fabricated text tokenizer section.
            tokenizer_config: None,
            section_hashes: None,
            skills: Vec::new(),
            shard: None,
            calibration: None,
            routing: None,
            genome: None,
            lineage: Vec::new(),
            router: None,
            segments: Vec::new(),
        };
        writer
            .finish(&header, None, None)
            .map_err(|e| anyhow::anyhow!("finish streamed CMF {output}: {e}"))?;
        Ok(())
    })();
    if let Err(err) = conversion {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&temp_path, output_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(anyhow::anyhow!(
            "atomically install streamed CMF {output}: {err}"
        ));
    }
    qwen_image_sync_parent(output_path)?;
    progress(1.0);
    Ok(())
}

fn run_import_qwen_image_url(
    url: &str,
    quant: Quant,
    output: &str,
    token: Option<&str>,
    progress: impl FnMut(f32),
) -> anyhow::Result<()> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let mut header_size = 1024 * 1024;
    let g = loop {
        let (header, total) = read_http_range(&agent, url, token, 0, header_size, None)?;
        match parse_bytes(GgufBytes::Header(header), total) {
            Ok(g) => break g,
            Err(e)
                if e.to_string().contains("truncated")
                    && header_size < 16 * 1024 * 1024
                    && header_size < total =>
            {
                header_size *= 2;
            }
            Err(e) => return Err(e),
        }
    };
    anyhow::ensure!(
        g.md.get("general.architecture").and_then(Val::as_str) == Some("qwen_image"),
        "streaming URL import currently requires a Qwen Image GGUF; download other architectures before import"
    );
    let ranges: Vec<_> = g
        .tensors
        .iter()
        .map(|t| {
            let (_, n) = qwen_image_shape(t)?;
            qwen_image_range(&g, t, n)
        })
        .collect::<anyhow::Result<_>>()?;
    eprintln!(
        "Streaming {} tensors from {} bytes; up to 8 concurrent range requests",
        g.tensors.len(),
        g.source_len
    );
    crate::http_range::with_http_ranges(&agent, url, token, g.source_len, ranges, |read| {
        run_import_qwen_image_with_reader(
            &g,
            std::path::Path::new(url),
            url,
            quant,
            output,
            progress,
            |_, _, _| read().map(Cow::Owned),
        )
    })
}

/// A qwen4exp (Qwen3.8-Flash-Next) GGUF → `.cmf`, the header and every
/// tensor's codec taken from `template` (see `gguf_qwen4`).
pub fn run_import_gguf_template(
    gguf: &str,
    output: &str,
    template: &str,
    experts_quant: Option<&str>,
    alloc: Option<&str>,
    hf_token: Option<&str>,
) -> anyhow::Result<()> {
    let path = resolve_gguf_source(gguf, hf_token)?;
    let g = parse(&path)?;
    let arch = g.md.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
    anyhow::ensure!(arch == "qwen4exp", "--template imports qwen4exp GGUFs; '{}' is '{arch}'", path.display());
    let xq = experts_quant.map(convert::parse_quant).transpose()?;
    crate::gguf_qwen4::run(g, &path, template, xq, alloc, output)
}

pub fn run_import_gguf(
    gguf: &str,
    quant: &str,
    output: &str,
    hf_token: Option<&str>,
    tokenizer_dir: Option<&str>,
    mut progress: impl FnMut(f32),
) -> anyhow::Result<()> {
    let quant = convert::parse_quant(quant)?;
    if gguf.starts_with("https://") || gguf.starts_with("http://") {
        return run_import_qwen_image_url(gguf, quant, output, hf_token, progress);
    }
    // Source: a local .gguf, an HF repo id (auto-pick a .gguf), or owner/repo/file.gguf.
    let path = resolve_gguf_source(gguf, hf_token)?;
    let g = parse(&path)?;

    // Qwen Image is a diffusion transformer component, not an LLM. It has no
    // block_count metadata and must bypass the generic tokenizer/LLM mapper.
    if g.md
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .is_some_and(|arch| arch == "qwen_image")
    {
        return run_import_qwen_image(&g, &path, gguf, quant, output, progress);
    }

    if g.md.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp") {
        anyhow::bail!(
            "'{}' is a qwen4exp (Qwen3.8-Flash-Next) GGUF: its import is template-driven — pass \
             --template with a Qwen3.8-Flash-Next .cmf (any quantization)",
            path.display()
        );
    }
    let arch = arch_from_md(&g, &g.md, &g.tensors)?;
    let is_llama = arch.arch_name == "llama";
    let is_q35 = arch.arch_name == "qwen3_5_moe" || arch.arch_name == "qwen3_5";
    // qwen35: where the MTP block starts (the trunk's layer count), so its
    // `blk.N.*` tensors land under `model.mtp.*`, not as a 65th layer.
    let mtp_from = (is_q35 && arch.mtp.is_some()).then_some(arch.num_layers);
    let mut unshifted_norms: Vec<String> = Vec::new();

    // Honest guard: the native GGUF importer maps standard transformer tensors
    // plus the qwen35moe GDN-hybrid layout. Any OTHER SSM family (Mamba,
    // plain qwen3_next) would silently lose its mixer tensors — refuse it
    // clearly instead of writing a broken model; the safetensors path works.
    if !is_q35 {
        if let Some(t) = g.tensors.iter().find(|t| t.name.contains("ssm")) {
            anyhow::bail!(
                "GGUF '{}' is a linear-attention / SSM hybrid (e.g. tensor '{}') — the native \
                 GGUF importer handles standard transformer layouts and qwen35moe only. Convert \
                 the model's safetensors repo with `cortiq convert` instead (GatedDeltaNet is \
                 supported there).",
                path.display(),
                t.name
            );
        }
    }

    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_kv_heads;

    let total = g.tensors.len().max(1);
    let mut tensors: Vec<TensorSpec> = Vec::with_capacity(total);
    for (idx, t) in g.tensors.iter().enumerate() {
        progress((idx + 1) as f32 / total as f32);
        // qwen35moe routed experts: one 3-D [n_exp, out, in] tensor per
        // projection — split into the per-expert 2-D matrices the engine
        // loads (`mlp.experts.E.{gate,up,down}_proj`).
        if is_q35 && t.dims.len() == 3 {
            let proj = if t.name.ends_with("ffn_gate_exps.weight") {
                Some("gate_proj")
            } else if t.name.ends_with("ffn_up_exps.weight") {
                Some("up_proj")
            } else if t.name.ends_with("ffn_down_exps.weight") {
                Some("down_proj")
            } else {
                None
            };
            if let (Some(proj), Some(layer)) = (
                proj,
                t.name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .map(String::from),
            ) {
                let numel: usize = t.dims.iter().map(|&d| d as usize).product();
                let ty = resolve_type(&g, t.ggml_type);
                let nb = nbytes(ty, numel)?;
                let raw = &g.bytes
                    [g.data_start + t.offset as usize..g.data_start + t.offset as usize + nb];
                let vals = dequant(ty, raw, numel)?;
                let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
                let (nexp, out, inn) = (shape[0], shape[1], shape[2]);
                for e in 0..nexp {
                    let sl = &vals[e * out * inn..(e + 1) * out * inn];
                    let (dt, data) = convert::quantize_2d(quant, sl, out, inn);
                    tensors.push(TensorSpec {
                        name: format!("model.layers.{layer}.mlp.experts.{e}.{proj}.weight"),
                        dtype: dt,
                        shape: vec![out, inn],
                        data,
                    });
                }
                continue;
            }
        }
        let Some(name) = map_name(&arch.arch_name, &t.name, mtp_from) else {
            continue;
        };
        // The generic table sends attn_qkv/attn_gate to the GDN names; on
        // any other arch that is a fused attention layout the importer does
        // not know, and the file would fail at load with a missing q_proj.
        if !is_q35 && name.contains(".linear_attn.") {
            anyhow::bail!(
                "GGUF '{}' ({}) stores a fused attention tensor '{}' that the native GGUF \
                 importer does not map for this architecture. Convert the model's safetensors \
                 repo with `cortiq convert` instead.",
                path.display(),
                arch.arch_name,
                t.name
            );
        }
        let numel: usize = t.dims.iter().map(|&d| d as usize).product();
        let ty = resolve_type(&g, t.ggml_type);
        let nb = nbytes(ty, numel)?;
        let raw = &g.bytes[g.data_start + t.offset as usize..g.data_start + t.offset as usize + nb];
        let mut vals = dequant(ty, raw, numel)?;
        // HF shape = ggml dims reversed (ne[0] is fastest / the input dim).
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();

        // llama.cpp permutes q/k weights for its rope; undo it for HF layout.
        if is_llama && shape.len() == 2 {
            if name.ends_with("self_attn.q_proj.weight") {
                vals = unpermute(&vals, shape[0], shape[1], n_heads);
            } else if name.ends_with("self_attn.k_proj.weight") {
                vals = unpermute(&vals, shape[0], shape[1], n_kv);
            }
        }

        if is_q35 {
            // Undo llama.cpp's tiled V-head order on every V-indexed
            // tensor (see v_head_untile). Geometry from the arch: nk
            // K groups, nv V heads of dv dims, dk key dims.
            let nk = arch.linear_num_key_heads.unwrap_or(0);
            let nv = arch.linear_num_value_heads.unwrap_or(0);
            let dk = arch.linear_key_head_dim.unwrap_or(0);
            let dv = arch.linear_value_head_dim.unwrap_or(0);
            if nk > 0 && nv > nk {
                let hid = *shape.last().unwrap_or(&0);
                if name.ends_with("linear_attn.in_proj_qkv.weight") {
                    let voff = 2 * nk * dk * hid;
                    v_head_untile(&mut vals[voff..], nv, dv * hid, nk);
                } else if name.ends_with("linear_attn.in_proj_z.weight") {
                    v_head_untile(&mut vals, nv, dv * hid, nk);
                } else if name.ends_with("linear_attn.in_proj_a.weight")
                    || name.ends_with("linear_attn.in_proj_b.weight")
                {
                    v_head_untile(&mut vals, nv, hid, nk);
                } else if name.ends_with("linear_attn.A_log")
                    || name.ends_with("linear_attn.dt_bias")
                {
                    v_head_untile(&mut vals, nv, 1, nk);
                } else if name.ends_with("linear_attn.conv1d.weight") {
                    // channels [2·nk·dk | nv·dv], k taps each — untile
                    // the V channel blocks.
                    let k = *shape.last().unwrap_or(&1);
                    let coff = 2 * nk * dk * k;
                    v_head_untile(&mut vals[coff..], nv, dv * k, nk);
                } else if name.ends_with("linear_attn.out_proj.weight") {
                    // input columns are V-head-indexed.
                    v_head_untile_cols(&mut vals, shape[0], nv, dv, nk);
                }
            }
            // llama.cpp bakes the zero-centered (1+w) shift into the RMS
            // norm weights of gemma-style models; the engine adds the 1
            // itself. Detect by magnitude (shifted weights sit near 1,
            // raw near 0) so either convention imports right. The GDN
            // gated norm (linear_attn.norm) is EXCLUDED on both sides:
            // llama.cpp stores it raw, and its weights initialize at 1 —
            // the magnitude heuristic would mangle them (found the hard
            // way: it was the one broken tensor in the layer diff).
            // The MTP block's norms (`model.mtp.{enorm,hnorm,norm}` and its
            // layer's) get the same +1 from llama.cpp's `*norm.weight` rule.
            if name.ends_with("layernorm.weight")
                || name.ends_with("_norm.weight")
                || name == "model.norm.weight"
                || (name.starts_with("model.mtp.") && name.ends_with("norm.weight"))
            {
                let mean = vals.iter().sum::<f32>() / vals.len().max(1) as f32;
                if mean > 0.5 {
                    for v in vals.iter_mut() {
                        *v -= 1.0;
                    }
                } else {
                    unshifted_norms.push(name.clone());
                }
            }
            // llama.cpp stores GDN decay as -exp(A_log) (the Mamba
            // convention); the engine wants raw A_log. All-negative
            // values mean the transform was applied.
            if name.ends_with("linear_attn.A_log") && vals.iter().all(|&v| v < 0.0) {
                for v in vals.iter_mut() {
                    *v = (-*v).ln();
                }
            }
        }

        // Spark's fused Q/K/V: a pure row split into the canonical q/k/v
        // the loader reads (the safetensors converter does the same).
        let parts = if name.ends_with("self_attn.qkv_proj.weight") {
            split_qkv(
                &name,
                &shape,
                &vals,
                n_heads * arch.head_dim,
                n_kv * arch.head_dim,
            )?
        } else {
            vec![(name, shape, vals)]
        };
        for (name, shape, vals) in parts {
            let numel = vals.len();
            // Precision-critical small tensors ride as raw f32: the GDN a/b
            // projections, the depthwise conv taps and the MoE routers (a
            // bit-flip there is costly — same policy as the safetensors
            // converter).
            let keep_f32 = (is_q35
                && (name.ends_with("mlp.gate.weight")
                    || name.contains("linear_attn.in_proj_a")
                    || name.contains("linear_attn.in_proj_b")
                    || name.contains("conv1d")
                    || name.ends_with("shared_expert_gate.weight")))
                || name.ends_with("layer_scalar");
            // The shared-expert sigmoid gate is a 1-output Linear — the
            // engine loads it as a matrix, so carry it as [1, hidden].
            let shape = if name.ends_with("shared_expert_gate.weight") && shape.len() == 1 {
                vec![1, shape[0]]
            } else {
                shape
            };
            // Spark's head-wise sigmoid gate stays float (f16), as in
            // `cortiq convert`.
            let keep_f16 = name.ends_with("self_attn.g_proj.weight");
            let two_d = shape.len() == 2 && numel >= 32 && !keep_f32 && !keep_f16;
            let (dt, data) = if two_d && ty == GGML_Q1_0 && shape[1] % 128 == 0 {
                // Q1_0 source: carry the values over exactly into the `q1` base
                // (the per-128 source scale becomes four per-32 groups with the
                // same scale, so no weight changes).
                (TensorDtype::Q1, encode_q1_exact(&vals, shape[0], shape[1]))
            } else if two_d && ty == GGML_Q1_0 {
                // A row that is not a multiple of the source's 128-element block
                // cannot be re-packed into the per-32 `q1` base without changing a
                // weight: fall back to the requested profile and say so.
                eprintln!(
                    "  note: '{}' is Q1_0 with a row of {} elements (not a multiple of 128) — the \
                     1-bit values are kept, but the tensor is re-encoded into the requested profile",
                    name, shape[1]
                );
                (convert::quantize_2d(quant, &vals, shape[0], shape[1]))
            } else if two_d && ty == GGML_STQ1_0_LEGACY {
                // Sparse-ternary source: re-encode exactly as q1t, whatever the
                // requested profile — requantizing trained ternary weights can
                // only lose.
                (
                    TensorDtype::Q1T,
                    convert::encode_q1t_exact(&vals, shape[0], shape[1])?,
                )
            } else if two_d {
                // A ternary profile on a NON-ternary tensor (the token table of
                // a STQ1_0 file) would be post-training quantization, never the
                // intent of `--quant q1t` on such a file — keep it at q8_2f.
                let q = if quant == Quant::Q1t {
                    Quant::Q8_2f
                } else {
                    quant
                };
                convert::quantize_2d(q, &vals, shape[0], shape[1])
            } else if keep_f32 {
                (
                    TensorDtype::F32,
                    vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            } else {
                (TensorDtype::F16, convert::encode_f16(&vals))
            };
            tensors.push(TensorSpec {
                name,
                dtype: dt,
                shape,
                data,
            });
        }
    }

    if !unshifted_norms.is_empty() {
        // llama.cpp always stores qwen35 norms as 1+w; a weight that does not
        // look shifted is kept as stored, and said, never silently guessed.
        eprintln!(
            "  note: {} norm tensor(s) look unshifted (mean <= 0.5), kept as stored, e.g. '{}'",
            unshifted_norms.len(),
            unshifted_norms[0]
        );
    }
    if let Some(m) = &arch.mtp {
        let n = tensors
            .iter()
            .filter(|t| t.name.starts_with("model.mtp."))
            .count();
        anyhow::ensure!(
            tensors.iter().any(|t| t.name == "model.mtp.layers.0.self_attn.q_proj.weight")
                && tensors.iter().any(|t| t.name == "model.mtp.norm.weight"),
            "GGUF '{}': nextn_predict_layers = {} but the MTP block is incomplete ({n} tensors)",
            path.display(),
            m.num_layers
        );
        eprintln!(
            "  MTP head: {} block(s) from blk.{} ({n} tensors)",
            m.num_layers, arch.num_layers
        );
    }
    let (vocab, bundle) = tokenizer(&g.md);
    // `--tokenizer-dir`: embed the vendor's HF tokenizer.json verbatim instead
    // of the byte-level BPE reconstructed from ggml metadata. Required when
    // the pre-tokenizer is not plain ByteLevel — HunYuan splits digits in
    // runs of 1–3 and isolates CJK before the byte-level step, which the
    // reconstruction cannot express.
    let (vocab, bundle) = match tokenizer_dir {
        Some(dir) => {
            let dir = std::path::Path::new(dir);
            let tj = fs::read(dir.join("tokenizer.json")).map_err(|e| {
                anyhow::anyhow!("--tokenizer-dir {}: tokenizer.json: {e}", dir.display())
            })?;
            let tok_cfg: serde_json::Value = fs::read(dir.join("tokenizer_config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(serde_json::Value::Null);
            let chat_template = fs::read_to_string(dir.join("chat_template.jinja"))
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    tok_cfg
                        .get("chat_template")
                        .and_then(|v| v.as_str().map(String::from))
                })
                .or_else(|| bundle.chat_template.clone());
            eprintln!(
                "  tokenizer: {} (HF tokenizer.json, {} bytes; chat template {})",
                dir.display(),
                tj.len(),
                if chat_template.is_some() { "present" } else { "absent" }
            );
            (
                Some(tj),
                TokenizerBundle {
                    chat_template,
                    ..bundle
                },
            )
        }
        None => (vocab, bundle),
    };
    let quant_type = match quant {
        Quant::Q8Row => QuantType::Q8Row,
        Quant::Q8_2f => QuantType::Q8_2f,
        Quant::Q4Block => QuantType::Q4Block,
        Quant::F16 => QuantType::F16,
        Quant::Vbit => QuantType::Vbit,
        Quant::Q4Tiled
        | Quant::Q4TiledP
        | Quant::Q2TiledP
        | Quant::Q2TiledPAffine
        | Quant::Mxfp4
        | Quant::Fp4
        | Quant::Nvfp4 => QuantType::Q4Block,
        Quant::Q1 | Quant::Q1p | Quant::Q1s | Quant::Q1t => QuantType::Vbit,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type,
        provenance: Some(serde_json::json!({ "tool": "cortiq import-gguf", "source": gguf })),
        tokenizer_config: Some(bundle),
        section_hashes: None,
        skills: Vec::new(),
        shard: None,
        calibration: None,
        routing: None,
        genome: None,
        lineage: Vec::new(),
        router: None,
        segments: Vec::new(),
    };
    CmfModel::write(output, &header, &tensors, None, vocab.as_deref())
        .map_err(|e| anyhow::anyhow!("write {output}: {e}"))?;
    progress(1.0);
    Ok(())
}

/// llama.cpp stores qwen35moe V-head-indexed blocks in "tiled" order
/// (v-within-group major: block v·nk + g); the HF layout the engine
/// runs is grouped by K head (block g·r + v). Pure block permutation.
pub(crate) fn v_head_untile(vals: &mut [f32], nblk: usize, blk: usize, nk: usize) {
    if nk == 0 || nblk % nk != 0 || vals.len() != nblk * blk {
        return;
    }
    let r = nblk / nk;
    let src = vals.to_vec();
    for g in 0..nk {
        for v in 0..r {
            let dst = (g * r + v) * blk;
            let s = (v * nk + g) * blk;
            vals[dst..dst + blk].copy_from_slice(&src[s..s + blk]);
        }
    }
}

/// The same untile applied to COLUMN blocks of every row (out_proj's
/// input dimension is V-head-indexed).
pub(crate) fn v_head_untile_cols(vals: &mut [f32], rows: usize, nblk: usize, blk: usize, nk: usize) {
    if nk == 0 || nblk % nk != 0 || vals.len() != rows * nblk * blk {
        return;
    }
    let r = nblk / nk;
    let stride = nblk * blk;
    let src = vals.to_vec();
    for row in 0..rows {
        for g in 0..nk {
            for v in 0..r {
                let dst = row * stride + (g * r + v) * blk;
                let s = row * stride + (v * nk + g) * blk;
                vals[dst..dst + blk].copy_from_slice(&src[s..s + blk]);
            }
        }
    }
}

/// Undo llama.cpp's q/k rope permutation: rows are interleaved (d/2, 2) → (2, d/2).
fn unpermute(vals: &[f32], out_dim: usize, in_dim: usize, n_heads: usize) -> Vec<f32> {
    if n_heads == 0 || out_dim % n_heads != 0 {
        return vals.to_vec();
    }
    let hd = out_dim / n_heads; // head dim
    if hd % 2 != 0 {
        return vals.to_vec();
    }
    let half = hd / 2;
    let mut out = vec![0f32; vals.len()];
    for h in 0..n_heads {
        for r in 0..hd {
            // permuted row r ← original row: interleave halves
            let src_r = if r < half { r * 2 } else { (r - half) * 2 + 1 };
            let dst = (h * hd + r) * in_dim;
            let srco = (h * hd + src_r) * in_dim;
            out[dst..dst + in_dim].copy_from_slice(&vals[srco..srco + in_dim]);
        }
    }
    out
}

#[cfg(test)]
mod dequant_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread::JoinHandle;

    /// tiled block v·nk+g → grouped g·r+v, and the column variant.
    #[test]
    fn v_head_untile_roundtrip() {
        let (nk, r, blk) = (3usize, 2usize, 4usize);
        let nv = nk * r;
        // grouped ground truth: block id = g·r+v encoded in the values
        let grouped: Vec<f32> = (0..nv * blk).map(|i| (i / blk) as f32).collect();
        // build the tiled layout llama.cpp stores
        let mut tiled = vec![0f32; nv * blk];
        for g in 0..nk {
            for v in 0..r {
                let t = (v * nk + g) * blk;
                let s = (g * r + v) * blk;
                tiled[t..t + blk].copy_from_slice(&grouped[s..s + blk]);
            }
        }
        let mut got = tiled.clone();
        v_head_untile(&mut got, nv, blk, nk);
        assert_eq!(got, grouped);

        // column variant: 2 rows of the same block structure
        let rows = 2usize;
        let mut tiled2 = Vec::new();
        for _ in 0..rows {
            tiled2.extend_from_slice(&tiled);
        }
        let mut got2 = tiled2.clone();
        v_head_untile_cols(&mut got2, rows, nv, blk, nk);
        for row in 0..rows {
            assert_eq!(&got2[row * nv * blk..(row + 1) * nv * blk], &grouped[..]);
        }
    }
    fn unhex(h: &str) -> Vec<u8> {
        (0..h.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
            .collect()
    }
    #[test]
    fn q6k_matches_ggml_reference() {
        // A real blk.0.ffn_down block from Qwen2.5-0.5B-Instruct q6_k.gguf.
        let raw = unhex(
            "277930fb06d815ad9bed79c397dd1c7a10f175bd78508d65a71ebb10484afc7187ec41365560eff0fc04dee1790a59b6168bb16da04dc9126a1092d41793bbe4fef1c110260a98efde182bc43d8ba932f61201521b56897d1d6f33265ea1f9afd84a1093dd31cbecfbb73ac8397e4a084eab57fe90da90d431fdce0b6ff67e07aa61a8896a964b59611565505695a6ac865b67a46da544ad4961b94322a25c4049d69204276592554aa96a56599296299ac66b964ad651e9e9b415a6a628d52531dabc1b91ce6c4b503bd580adaaca262b81",
        );
        assert_eq!(raw.len(), 210);
        let out = dequant_q6_k(&raw, 256);
        let expect: &[(usize, f32)] = &[
            (0, -0.006113),
            (1, 0.006113),
            (2, 0.027945),
            (3, 0.004366),
            (4, -0.00524),
            (5, -0.006986),
            (6, -0.018339),
            (7, 0.00262),
            (32, 0.008483),
            (64, 0.003956),
            (96, -0.015398),
            (127, 0.002673),
        ];
        for &(i, e) in expect {
            assert!(
                (out[i] - e).abs() < 2e-4,
                "idx {i}: got {} want {}",
                out[i],
                e
            );
        }
    }

    #[test]
    fn q4k_matches_ggml_reference() {
        // Real blk.11.ffn_down block from Qwen2.5-0.5B q4_k_m.gguf (max err vs fp16 = 7e-4).
        let raw = unhex(
            "72016409bafff4f3beffe2f58d5554628a96507978a697c576bb2d98d59693c0a756bf48ed5889a9e6ac0996cc74db3841c402c583f596c7865b6495dc90c7628442475e3b6570a44396e922b0e1b87083f6499396d2844a747f596892629433c95b593770fd9196846b850159d3b3b8cb87d56697488005d44bf48ff9dbf5c8b795d877680ca876ca5981a742a139a8",
        );
        assert_eq!(raw.len(), 144);
        let out = dequant_q4_k(&raw, 256);
        for &(i, e) in &[
            (0usize, 0.002592f32),
            (1, -0.002525),
            (2, -0.0102),
            (31, 3.3e-5),
            (32, 0.000751),
            (64, -0.004447),
            (128, -0.003603),
            (200, -0.004132),
            (255, 0.002143),
        ] {
            assert!(
                (out[i] - e).abs() < 2e-4,
                "q4k idx {i}: got {} want {}",
                out[i],
                e
            );
        }
    }

    #[test]
    fn q5k_matches_ggml_reference() {
        // Real blk.11.ffn_down block from Qwen2.5-0.5B q5_k_m.gguf (max err vs fp16 = 3e-4).
        let raw = unhex(
            "ab008d09bdfff4f7bffee2f26f482846e3aa902ba12aaa1e885791dbeecaaac2ba90d7054771a32be25bad821baa6ff1164cc104f16e3eacfe974c41db3e47906fbe8fa1ebb22363fd5a025ea908c8718278058bf6fc2d700ca8b92baa218fb4097580af68bae14a762db43460b261e127fd93253bb32784f8ffb2d123d3295781b6a17ee0fb322d08c70a02b2a67670760d99cb3d7f001a9886f71ee2a5ea806e19a0fdc0075fec83a1015e74525140",
        );
        assert_eq!(raw.len(), 176);
        let out = dequant_q5_k(&raw, 256);
        for &(i, e) in &[
            (0usize, 0.003006f32),
            (1, -0.003211),
            (2, -0.01005),
            (31, -0.000102),
            (32, 0.000413),
            (64, -0.004699),
            (128, -0.003084),
            (200, -0.003904),
            (255, 0.002199),
        ] {
            assert!(
                (out[i] - e).abs() < 2e-4,
                "q5k idx {i}: got {} want {}",
                out[i],
                e
            );
        }
    }

    #[test]
    fn iq3s_matches_ggml_reference() {
        // Real block 7 of blk.0.ffn_up from OrcaCyber-Nano-1.0 Mix-15.7G
        // (an imatrix IQ4_XS mix); reference values from gguf-py's numpy
        // `dequantize`, an implementation independent of this port.
        let raw = unhex(
            "260471d1f1e7ac45f22810918d800d3dc46ca476cd84470d3623f5af0c5b896ab7a75e76406349f0cc7577ef29424739d67bb379752a6f7a2e1cfbeabc3e6670623929c921b92192307544b909bf7c7111c7f68543ad12610cb0655c4d0ce0515769576e23be203278e08ccbcfae",
        );
        assert_eq!(raw.len(), 110);
        assert_eq!(nbytes(GGML_IQ3_S, 256).unwrap(), 110);
        let out = dequant_iq3_s(&raw, 256);
        for &(i, e) in &[
            (0usize, 0.001582503f32),
            (1, 0.00474751),
            (2, -0.007912517),
            (3, 0.01424253),
            (4, 0.007912517),
            (7, 0.007912517),
            (8, -0.01424253),
            (31, -0.001582503),
            (32, 0.003228307),
            (63, -0.00968492),
            (64, 0.004367709),
            (100, -0.00474751),
            (128, -0.001962304),
            (200, 0.02753556),
            (255, -0.001329303),
        ] {
            assert!(
                (out[i] - e).abs() < 1e-7,
                "iq3_s idx {i}: got {} want {}",
                out[i],
                e
            );
        }
        let maxabs = out.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((maxabs - 0.029434562).abs() < 1e-7, "max |w| {maxabs}");
    }

    fn put_gstr(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn test_qwen_image_gguf() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        // The payloads use the same GGML ids and block layout as the real
        // Qwen Image file: F32 controls, BF16 root matrices, and quantized
        // projection weights. The K blocks are deliberately nonzero so the
        // output check exercises dequantization rather than only shape paths.
        let f32_bias: Vec<u8> = (0..256usize)
            .flat_map(|i| (i as f32 * 0.25 - 0.5).to_le_bytes())
            .collect();
        let img_in_weight: Vec<u8> = (0..(256usize * 64))
            .flat_map(|i| {
                let bits = (0x3f80u16).wrapping_add((i as u16) & 7);
                bits.to_le_bytes()
            })
            .collect();
        let txt_in_weight: Vec<u8> = (0..(256usize * 3584))
            .flat_map(|i| {
                let bits = (0x3f80u16).wrapping_add((i as u16) & 7);
                bits.to_le_bytes()
            })
            .collect();
        let proj_out_weight: Vec<u8> = (0..(64usize * 256))
            .flat_map(|i| {
                let bits = (0x3f80u16).wrapping_add((i as u16) & 7);
                bits.to_le_bytes()
            })
            .collect();
        let mut q6 = vec![0u8; 1024 * 210]; // [1024, 256] in CMF after dim reversal
        for block in q6.chunks_exact_mut(210) {
            block[0] = 0x0f;
            block[32] = 0xf0;
            block[192] = 1; // first sub-scale
            block[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        }
        let mut q4 = vec![0u8; 2048 * 18]; // [256, 256] in CMF after dim reversal
        for block in q4.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
            block[2..].fill(0x88); // centered zero nibbles
        }
        let norm: Vec<u8> = (0..128usize).flat_map(|_| (1.0f32).to_le_bytes()).collect();
        let defs = vec![
            ("img_in.bias", vec![256u64], GGML_F32, f32_bias.clone()),
            (
                "img_in.weight",
                vec![64, 256],
                GGML_BF16,
                img_in_weight.clone(),
            ),
            ("txt_in.weight", vec![3584, 256], GGML_BF16, txt_in_weight),
            ("proj_out.weight", vec![256, 64], GGML_BF16, proj_out_weight),
            (
                "transformer_blocks.0.img_mlp.net.0.proj.weight",
                vec![256, 1024],
                GGML_Q6_K,
                q6.clone(),
            ),
            (
                "transformer_blocks.0.attn.to_q.weight",
                vec![256, 256],
                GGML_Q4_0,
                q4,
            ),
            (
                "transformer_blocks.0.attn.norm_q.weight",
                vec![128],
                GGML_F32,
                norm,
            ),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(defs.len() as u64).to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        put_gstr(&mut out, "general.architecture");
        out.extend_from_slice(&T_STR.to_le_bytes());
        put_gstr(&mut out, "qwen_image");
        put_gstr(&mut out, "general.quantization_version");
        out.extend_from_slice(&T_U32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        put_gstr(&mut out, "general.file_type");
        out.extend_from_slice(&T_U32.to_le_bytes());
        out.extend_from_slice(&18u32.to_le_bytes());
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(defs.len());
        for (name, dims, ggml_type, data) in &defs {
            rel = align_up(rel, 32);
            offsets.push(rel);
            put_gstr(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel += data.len();
        }
        let data_start = align_up(out.len(), 32);
        out.resize(data_start, 0);
        for ((_, _, _, data), &offset) in defs.iter().zip(&offsets) {
            let start = data_start + offset;
            if out.len() < start {
                out.resize(start, 0);
            }
            out.extend_from_slice(data);
        }
        (out, q6, f32_bias, img_in_weight)
    }

    /// The whole path: a GGUF carrying a Q1_0 tensor (type 41) imports, and
    /// the weights arrive unchanged in the `q1` base.
    #[test]
    fn q1_0_gguf_imports_and_keeps_every_weight() {
        // 128 elements per block, scale 0.5, the sign bits of a fixed pattern
        let d = 0.5f32;
        let n = 128usize;
        let mut q1_0 = vec![0u8; 18];
        for j in 0..n {
            if j % 5 == 0 {
                q1_0[2 + j / 8] |= 1 << (j % 8);
            }
        }
        q1_0[0..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(d).to_le_bytes());
        let f16 = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| cortiq_core::quant::f32_to_f16(*x).to_le_bytes())
                .collect()
        };
        let emb: Vec<f32> = (0..128 * 128).map(|i| (i as f32) * 0.001).collect();
        let defs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![128, 128], GGML_F16, f16(&emb)),
            (
                "blk.0.ffn_gate.weight",
                vec![128, 128],
                GGML_Q1_0,
                q1_0.repeat(128),
            ),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(defs.len() as u64).to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        put_gstr(&mut out, "general.architecture");
        out.extend_from_slice(&T_STR.to_le_bytes());
        put_gstr(&mut out, "llama");
        put_gstr(&mut out, "llama.block_count");
        out.extend_from_slice(&T_U32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        put_gstr(&mut out, "llama.embedding_length");
        out.extend_from_slice(&T_U32.to_le_bytes());
        out.extend_from_slice(&128u32.to_le_bytes());
        put_gstr(&mut out, "llama.attention.head_count");
        out.extend_from_slice(&T_U32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(defs.len());
        for (name, dims, ggml_type, data) in &defs {
            rel = align_up(rel, 32);
            offsets.push(rel);
            put_gstr(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel += data.len();
        }
        let data_start = align_up(out.len(), 32);
        out.resize(data_start, 0);
        for ((_, _, _, data), &offset) in defs.iter().zip(&offsets) {
            let start = data_start + offset;
            if out.len() < start {
                out.resize(start, 0);
            }
            out.extend_from_slice(data);
        }
        let id = format!(
            "cortiq-q1-0-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let src = std::env::temp_dir().join(format!("{id}.gguf"));
        let dst = std::env::temp_dir().join(format!("{id}.cmf"));
        std::fs::write(&src, &out).unwrap();
        run_import_gguf(
            src.to_str().unwrap(),
            "q8",
            dst.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .unwrap();
        let model = cortiq_core::CmfModel::open(&dst).unwrap();
        assert!(model.verify().is_empty());
        let slot = model
            .tensor_index("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            model.tensors[slot].dtype,
            cortiq_core::types::TensorDtype::Q1,
            "a Q1_0 source must land in the q1 base"
        );
        let bytes = model.entry_bytes(&model.tensors[slot]);
        let mut got = vec![0.0f32; 128 * 128];
        cortiq_core::quant::dequant_q1(bytes, &mut got);
        // every weight is ±0.5 with the source's sign pattern
        for (i, v) in got.iter().enumerate() {
            // the source repeats the same 128-element block
            let expect = if (i % 128) % 5 == 0 { d } else { -d };
            assert_eq!(*v, expect, "weight {i} changed");
        }
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    /// A dense qwen35 GGUF with llama.cpp's MTP block (`blk.N` after the
    /// trunk, `nextn.*` projections): the trunk keeps N layers, the block
    /// lands under `model.mtp.*` with its norms unshifted like the trunk's,
    /// and the shared embedding copy is not carried.
    #[test]
    fn qwen35_gguf_mtp_block_maps_to_model_mtp() {
        let h = 128usize;
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f16 = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| cortiq_core::quant::f32_to_f16(*x).to_le_bytes())
                .collect()
        };
        let mat = |o: usize, i: usize| -> Vec<f32> {
            (0..o * i).map(|k| ((k % 17) as f32 - 8.0) * 0.01).collect()
        };
        // Stored norms are 1+w (llama.cpp's qwen35 rule); w = 0.25 here.
        let norm = f32b(&vec![1.25f32; h]);
        let hu = h as u64;
        let mut defs: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let mut put = |n: String, dims: Vec<u64>, ty: u32, data: Vec<u8>| {
            defs.push((n, dims, ty, data));
        };
        put("token_embd.weight".into(), vec![hu, 256], GGML_F16, f16(&mat(256, h)));
        put("output_norm.weight".into(), vec![hu], GGML_F32, norm.clone());
        put("output.weight".into(), vec![hu, 256], GGML_F16, f16(&mat(256, h)));
        for b in 0..2 {
            for (s, o) in [
                ("attn_q", 2 * h),
                ("attn_k", h),
                ("attn_v", h),
                ("ffn_gate", h),
                ("ffn_up", h),
            ] {
                let w = f16(&mat(o, h));
                put(format!("blk.{b}.{s}.weight"), vec![hu, o as u64], GGML_F16, w);
            }
            for s in ["attn_output", "ffn_down"] {
                let w = f16(&mat(h, h));
                put(format!("blk.{b}.{s}.weight"), vec![hu, hu], GGML_F16, w);
            }
            for s in ["attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm"] {
                put(format!("blk.{b}.{s}.weight"), vec![hu], GGML_F32, norm.clone());
            }
        }
        let eh = f16(&mat(h, 2 * h));
        put("blk.1.nextn.eh_proj.weight".into(), vec![2 * hu, hu], GGML_F16, eh);
        for s in ["enorm", "hnorm", "shared_head_norm"] {
            put(format!("blk.1.nextn.{s}.weight"), vec![hu], GGML_F32, norm.clone());
        }
        let emb = f16(&mat(256, h));
        put("blk.1.nextn.embed_tokens.weight".into(), vec![hu, 256], GGML_F16, emb);
        let kv_u32 = [
            ("qwen35.block_count", 2u32),
            ("qwen35.embedding_length", h as u32),
            ("qwen35.attention.head_count", 2),
            ("qwen35.attention.head_count_kv", 1),
            ("qwen35.attention.key_length", 64),
            ("qwen35.feed_forward_length", h as u32),
            ("qwen35.nextn_predict_layers", 1),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(defs.len() as u64).to_le_bytes());
        out.extend_from_slice(&(1 + kv_u32.len() as u64).to_le_bytes());
        put_gstr(&mut out, "general.architecture");
        out.extend_from_slice(&T_STR.to_le_bytes());
        put_gstr(&mut out, "qwen35");
        for (k, v) in kv_u32 {
            put_gstr(&mut out, k);
            out.extend_from_slice(&T_U32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(defs.len());
        for (name, dims, ggml_type, data) in &defs {
            rel = align_up(rel, 32);
            offsets.push(rel);
            put_gstr(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel += data.len();
        }
        let data_start = align_up(out.len(), 32);
        out.resize(data_start, 0);
        for ((_, _, _, data), &offset) in defs.iter().zip(&offsets) {
            let start = data_start + offset;
            if out.len() < start {
                out.resize(start, 0);
            }
            out.extend_from_slice(data);
        }
        let id = format!(
            "cortiq-q35-mtp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let src = std::env::temp_dir().join(format!("{id}.gguf"));
        let dst = std::env::temp_dir().join(format!("{id}.cmf"));
        std::fs::write(&src, &out).unwrap();
        let (s_path, d_path) = (src.to_str().unwrap(), dst.to_str().unwrap());
        run_import_gguf(s_path, "q8", d_path, None, None, |_| {}).unwrap();
        let model = cortiq_core::CmfModel::open(&dst).unwrap();
        assert!(model.verify().is_empty());
        let arch = &model.header.arch;
        assert_eq!(arch.arch_name, "qwen3_5");
        assert_eq!(arch.num_layers, 1, "the MTP block is not a trunk layer");
        assert_eq!(arch.layer_types.len(), 1);
        let mtp = arch.mtp.as_ref().expect("header declares the MTP head");
        assert_eq!(mtp.num_layers, 1);
        assert!(mtp.share_embed && mtp.share_lm_head);
        let names: Vec<&str> = model.tensors.iter().map(|t| t.name.as_str()).collect();
        assert!(!names.iter().any(|n| n.starts_with("model.layers.1.")));
        assert!(!names
            .iter()
            .any(|n| n.contains("embed_tokens") && n.starts_with("model.mtp.")));
        for n in [
            "model.mtp.eh_proj.weight",
            "model.mtp.enorm.weight",
            "model.mtp.hnorm.weight",
            "model.mtp.norm.weight",
            "model.mtp.layers.0.input_layernorm.weight",
            "model.mtp.layers.0.post_attention_layernorm.weight",
            "model.mtp.layers.0.self_attn.q_proj.weight",
            "model.mtp.layers.0.self_attn.q_norm.weight",
            "model.mtp.layers.0.mlp.down_proj.weight",
        ] {
            assert!(names.contains(&n), "missing {n}");
        }
        let eh = &model.tensors[model.tensor_index("model.mtp.eh_proj.weight").unwrap()];
        assert_eq!(eh.shape, vec![h, 2 * h]);
        // Every norm, trunk and MTP alike, is back to the raw w = 0.25.
        for n in [
            "model.mtp.enorm.weight",
            "model.mtp.norm.weight",
            "model.layers.0.input_layernorm.weight",
        ] {
            let t = &model.tensors[model.tensor_index(n).unwrap()];
            let b = model.entry_bytes(t);
            let v = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            assert!((v - 0.25).abs() < 1e-3, "{n}: {v}");
        }
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn qwen_image_import_preserves_controls_and_requantizes_q6k() {
        let (gguf_bytes, q6_raw, f32_bias, img_in_weight) = test_qwen_image_gguf();
        let id = format!(
            "cortiq-qwen-image-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let src = std::env::temp_dir().join(format!("{id}.gguf"));
        let out = std::env::temp_dir().join(format!("{id}.cmf"));
        std::fs::write(&src, gguf_bytes).unwrap();
        run_import_gguf(
            src.to_str().unwrap(),
            "q8",
            out.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .unwrap();

        let model = cortiq_core::CmfModel::open(&out).unwrap();
        let errors = model.verify();
        assert!(errors.is_empty(), "CMF verification errors: {errors:?}");
        assert_eq!(model.tensors.len(), 8); // seven source tensors + config
        assert_eq!(model.header.arch.arch_name, "qwen_image");
        assert_eq!(model.header.arch.hidden_size, 256);
        assert_eq!(model.header.arch.intermediate_size, 1024);
        assert_eq!(model.header.arch.num_layers, 1);
        assert_eq!(model.header.arch.num_attention_heads, 2);
        assert_eq!(model.header.arch.head_dim, 128);
        assert_eq!(model.header.arch.rms_norm_eps, 1e-6);
        assert_eq!(model.header.arch.hidden_act, "gelu_tanh");
        let provenance = model.header.provenance.as_ref().unwrap();
        assert_eq!(provenance["model_kind"], "image");
        assert_eq!(provenance["component"], "transformer");
        assert_eq!(provenance["artifact_scope"], "transformer_only");
        assert_eq!(provenance["runnable_image_pipeline"], false);
        assert_eq!(provenance["tensor_name_policy"], "source_names_unchanged");
        assert_eq!(provenance["source_tensor_count"], 7);
        assert_eq!(provenance["requested_quant"], "q8");
        assert_eq!(provenance["output_quant"], "q8_2f");
        assert_eq!(model.header.quant_type, QuantType::Q8_2f);

        let config = model.tensor("image.config_json").unwrap();
        assert_eq!(config.dtype, TensorDtype::U8);
        let config_json: serde_json::Value =
            serde_json::from_slice(model.entry_bytes(config)).unwrap();
        assert_eq!(config_json["_class_name"], "QwenImageTransformer2DModel");
        assert_eq!(
            config_json["axes_dims_rope"],
            serde_json::json!([16, 56, 56])
        );
        assert_eq!(config_json["attention_head_dim"], 128);
        assert_eq!(config_json["num_attention_heads"], 2);
        assert_eq!(config_json["num_layers"], 1);
        assert_eq!(config_json["in_channels"], 64);
        assert_eq!(config_json["joint_attention_dim"], 3584);
        assert_eq!(config_json["out_channels"], 16);

        let bias = model.tensor("img_in.bias").unwrap();
        assert_eq!(bias.dtype, TensorDtype::F32);
        assert_eq!(bias.shape, vec![256]);
        let bias_bytes = model.entry_bytes(bias);
        assert_eq!(bias_bytes, f32_bias.as_slice());

        let root_weight = model.tensor("img_in.weight").unwrap();
        assert_eq!(root_weight.dtype, TensorDtype::Bf16);
        assert_eq!(root_weight.shape, vec![256, 64]);
        assert_eq!(root_weight.n_elems(), 256 * 64);
        assert_eq!(model.entry_bytes(root_weight), img_in_weight.as_slice());

        let txt_weight = model.tensor("txt_in.weight").unwrap();
        assert_eq!(txt_weight.dtype, TensorDtype::Bf16);
        assert_eq!(txt_weight.shape, vec![256, 3584]);

        let proj_out = model.tensor("proj_out.weight").unwrap();
        assert_eq!(proj_out.dtype, TensorDtype::Bf16);
        assert_eq!(proj_out.shape, vec![64, 256]);

        let q6 = model
            .tensor("transformer_blocks.0.img_mlp.net.0.proj.weight")
            .unwrap();
        assert_eq!(q6.dtype, TensorDtype::Q8_2f);
        assert_eq!(q6.shape, vec![1024, 256]);
        let mut decoded = vec![0.0f32; q6.n_elems()];
        cortiq_core::quant::dequant_tensor(q6, model.entry_bytes(q6), &mut decoded).unwrap();
        let expected = dequant_q6_k(&q6_raw, q6.n_elems());
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(decoded.iter().any(|v| v.abs() > 1.0));
        let max_err = decoded
            .iter()
            .zip(expected)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.25, "Q6_K→Q8_2F max error {max_err}");

        let q4 = model
            .tensor("transformer_blocks.0.attn.to_q.weight")
            .unwrap();
        assert_eq!(q4.dtype, TensorDtype::Q8_2f);
        assert_eq!(q4.shape, vec![256, 256]);
        let mut q4_decoded = vec![0.0f32; q4.n_elems()];
        cortiq_core::quant::dequant_tensor(q4, model.entry_bytes(q4), &mut q4_decoded).unwrap();
        assert!(q4_decoded.iter().all(|v| v.is_finite()));

        drop(model);
        let _ = std::fs::remove_file(src);
        let _ = std::fs::remove_file(out);
    }

    #[test]
    fn qwen_image_import_is_atomic_for_alias_and_failure() {
        let (gguf_bytes, _, _, _) = test_qwen_image_gguf();
        let id = format!(
            "cortiq-qwen-image-atomic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let source = std::env::temp_dir().join(format!("{id}.gguf"));
        std::fs::write(&source, &gguf_bytes).unwrap();
        // The output aliases the mmap'ed input. The temporary sibling and
        // final rename keep the input mapping valid until all source reads are
        // complete, then atomically install the CMF in its place.
        run_import_gguf(
            source.to_str().unwrap(),
            "q8",
            source.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .unwrap();
        let model = cortiq_core::CmfModel::open(&source).unwrap();
        assert!(model.verify().is_empty());
        assert_eq!(model.header.arch.hidden_size, 256);
        drop(model);

        // A pre-existing output survives a malformed source: preflight fails
        // before any temporary writer is created.
        let bad_source = std::env::temp_dir().join(format!("{id}.bad.gguf"));
        let bad_output = std::env::temp_dir().join(format!("{id}.old.cmf"));
        let mut truncated = gguf_bytes;
        truncated.truncate(truncated.len().saturating_sub(1));
        std::fs::write(&bad_source, truncated).unwrap();
        std::fs::write(&bad_output, b"previous-valid-artifact").unwrap();
        assert!(run_import_gguf(
            bad_source.to_str().unwrap(),
            "q8",
            bad_output.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .is_err());
        assert_eq!(
            std::fs::read(&bad_output).unwrap(),
            b"previous-valid-artifact"
        );

        let _ = std::fs::remove_file(source);
        let _ = std::fs::remove_file(bad_source);
        let _ = std::fs::remove_file(bad_output);
    }

    #[derive(Clone, Copy)]
    enum HttpReply {
        Normal,
        Status200,
        BadContentRange,
        TruncatedData,
    }

    fn serve_gguf(
        source: Arc<Vec<u8>>,
        reply: HttpReply,
        expected_requests: usize,
    ) -> (String, JoinHandle<anyhow::Result<()>>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!(
            "http://127.0.0.1:{}/qwen.gguf",
            listener.local_addr().unwrap().port()
        );
        let handle = std::thread::spawn(move || {
            for request_no in 0..expected_requests {
                let (mut stream, _) = listener.accept()?;
                let mut request = Vec::new();
                let mut buf = [0u8; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = stream
                        .read(&mut buf)
                        .map_err(|e| anyhow::anyhow!("request {request_no} read: {e}"))?;
                    anyhow::ensure!(n > 0, "truncated test HTTP request");
                    request.extend_from_slice(&buf[..n]);
                    anyhow::ensure!(request.len() <= 64 * 1024, "test HTTP request too large");
                }
                let request = String::from_utf8_lossy(&request);
                let range = request.lines().find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    (key.eq_ignore_ascii_case("range")).then_some(value.trim().to_owned())
                });
                let (start, mut end) = range
                    .as_deref()
                    .and_then(|s| s.strip_prefix("bytes="))
                    .and_then(|s| s.split_once('-'))
                    .map(|(start, end)| {
                        (
                            start.parse::<usize>().unwrap(),
                            end.parse::<usize>().unwrap(),
                        )
                    })
                    .unwrap();
                end = end.min(source.len() - 1);
                anyhow::ensure!(start <= end && end < source.len(), "invalid test range");
                if matches!(reply, HttpReply::Status200) && request_no == 0 {
                    let body = &source[start..=end];
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .map_err(|e| anyhow::anyhow!("request {request_no} header: {e}"))?;
                    write_test_body(&mut stream, body, request_no)?;
                    continue;
                }
                let mut body = source[start..=end].to_vec();
                if matches!(reply, HttpReply::TruncatedData) && request_no > 0 {
                    body.pop();
                }
                let content_range =
                    if matches!(reply, HttpReply::BadContentRange) && request_no == 0 {
                        format!("bytes 1-{end}/{}", source.len())
                    } else {
                        format!("bytes {start}-{end}/{}", source.len())
                    };
                write!(
                    stream,
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: {content_range}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .map_err(|e| anyhow::anyhow!("request {request_no} header: {e}"))?;
                write_test_body(&mut stream, &body, request_no)?;
            }
            Ok(())
        });
        (url, handle)
    }

    fn write_test_body(
        stream: &mut TcpStream,
        body: &[u8],
        request_no: usize,
    ) -> anyhow::Result<()> {
        match stream.write_all(body) {
            Ok(()) => Ok(()),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::BrokenPipe
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                ) =>
            {
                Ok(())
            }
            Err(error) => Err(anyhow::anyhow!("request {request_no} body: {error}")),
        }
    }

    fn assert_qwen_payloads_equal(local: &cortiq_core::CmfModel, remote: &cortiq_core::CmfModel) {
        assert_eq!(
            serde_json::to_value(&local.header.arch).unwrap(),
            serde_json::to_value(&remote.header.arch).unwrap()
        );
        assert_eq!(local.header.quant_type, remote.header.quant_type);
        assert_eq!(local.tensors.len(), remote.tensors.len());
        for (left, right) in local.tensors.iter().zip(&remote.tensors) {
            assert_eq!(
                (&left.name, left.dtype, &left.shape),
                (&right.name, right.dtype, &right.shape)
            );
            assert_eq!(
                local.entry_bytes(left),
                remote.entry_bytes(right),
                "{}",
                left.name
            );
        }
        assert_eq!(
            local.tensor_bytes("image.config_json").unwrap(),
            remote.tensor_bytes("image.config_json").unwrap()
        );
    }

    #[test]
    fn qwen_image_url_import_matches_local_and_keeps_output_on_range_failures() {
        let (gguf_bytes, _, _, _) = test_qwen_image_gguf();
        let id = format!(
            "cortiq-qwen-image-url-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let source = std::env::temp_dir().join(format!("{id}.gguf"));
        let local_out = std::env::temp_dir().join(format!("{id}.local.cmf"));
        let remote_out = std::env::temp_dir().join(format!("{id}.remote.cmf"));
        std::fs::write(&source, &gguf_bytes).unwrap();
        run_import_gguf(
            source.to_str().unwrap(),
            "q8",
            local_out.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .unwrap();
        let (url, server) = serve_gguf(Arc::new(gguf_bytes.clone()), HttpReply::Normal, 8);
        run_import_gguf(&url, "q8", remote_out.to_str().unwrap(), None, None, |_| {}).unwrap();
        server.join().unwrap().unwrap();
        let local = cortiq_core::CmfModel::open(&local_out).unwrap();
        let remote = cortiq_core::CmfModel::open(&remote_out).unwrap();
        assert_qwen_payloads_equal(&local, &remote);
        drop((local, remote));

        let preserved = b"previous-valid-output";
        for (suffix, reply) in [
            ("status", HttpReply::Status200),
            ("content-range", HttpReply::BadContentRange),
            ("truncated", HttpReply::TruncatedData),
        ] {
            let output = std::env::temp_dir().join(format!("{id}.{suffix}.cmf"));
            std::fs::write(&output, preserved).unwrap();
            let requests = if matches!(reply, HttpReply::TruncatedData) {
                8
            } else {
                1
            };
            let (url, server) = serve_gguf(Arc::new(gguf_bytes.clone()), reply, requests);
            assert!(run_import_gguf(&url, "q8", output.to_str().unwrap(), None, None, |_| {}).is_err());
            server.join().unwrap().unwrap();
            assert_eq!(std::fs::read(&output).unwrap(), preserved);
            let _ = std::fs::remove_file(output);
        }

        let _ = std::fs::remove_file(source);
        let _ = std::fs::remove_file(local_out);
        let _ = std::fs::remove_file(remote_out);
    }
}

#[cfg(test)]
mod stq1_0_tests {
    use super::*;

    /// Port of ggml `quantize_row_stq1_0_ref` (the encoder half of PR #22836),
    /// driven by the codebook's inverse so the test does not share the
    /// decoder's bit plumbing.
    fn quantize_stq1_0_ref(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % 256, 0);
        let mut out = Vec::new();
        for blk in x.chunks(256) {
            let mut qs = [0u8; 32];
            let mut sign = [0u8; 8];
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            for g in 0..64 {
                let (chunk, gloc) = (g / 16, g % 16);
                let lane = |p: usize| blk[chunk * 64 + gloc + p * 16];
                let mut zero_pos = 0;
                let mut min_abs = lane(0).abs();
                for p in 1..4 {
                    if lane(p).abs() < min_abs {
                        min_abs = lane(p).abs();
                        zero_pos = p;
                    }
                }
                let mut qpack = 0u8;
                for p in 0..4 {
                    let l = if p == zero_pos {
                        1
                    } else if lane(p) < 0.0 {
                        0
                    } else {
                        2
                    };
                    qpack |= l << (2 * p);
                }
                let idx = STQ1_0_CODEBOOK
                    .iter()
                    .position(|&b| b == qpack)
                    .expect("every one-zero pattern is in the codebook");
                let (s, code) = ((idx >> 4) as u8, (idx & 0x0F) as u8);
                qs[g / 2] |= code << (4 * (g & 1));
                sign[g / 8] |= s << (g % 8);
            }
            out.extend_from_slice(&qs);
            out.extend_from_slice(&sign);
            out.extend_from_slice(&cortiq_core::quant::f32_to_f16(amax).to_le_bytes());
        }
        out
    }

    /// Q1_0 (ggml type 41): 128 elements per block, `[f16 d][16B bits]`,
    /// the value `bit ? d : -d`, the bit the low bit of its byte.
    #[test]
    fn q1_0_decodes_sign_bits_against_the_block_scale() {
        let mut raw = vec![0u8; 18];
        raw[2] = 0b0000_0101; // elements 0 and 2 are positive
        raw[3] = 0b0000_0001; // element 8 is positive
        raw[0..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.25).to_le_bytes());
        let y = dequant_q1_0(&raw, 128);
        assert_eq!(y[0], 0.25);
        assert_eq!(y[1], -0.25);
        assert_eq!(y[2], 0.25);
        assert_eq!(y[3], -0.25);
        assert_eq!(y[8], 0.25);
        assert_eq!(y[9], -0.25);
        assert_eq!(y[127], -0.25);
        assert_eq!(nbytes(GGML_Q1_0, 128).unwrap(), 18);
        assert_eq!(nbytes(GGML_Q1_0, 129).unwrap(), 36);
    }

    /// The Q1_0 values survive the import into the `q1` base unchanged: the
    /// per-128 source scale becomes four per-32 groups with the same scale, so
    /// no weight moves.
    #[test]
    fn q1_0_carries_into_the_q1_base_without_changing_a_weight() {
        let mut raw = vec![0u8; 18];
        for j in 0..128 {
            if j % 3 == 0 {
                raw[2 + j / 8] |= 1 << (j % 8);
            }
        }
        raw[0..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.75).to_le_bytes());
        let vals = dequant_q1_0(&raw, 128);
        let packed = encode_q1_exact(&vals, 1, 128);
        let mut back = vec![0.0f32; 128];
        cortiq_core::quant::dequant_q1(&packed, &mut back);
        assert_eq!(back, vals, "the Q1_0 -> q1 carry-over must be exact");
        // the body grows from 1.125 to 1.5 bits per weight — and stays exact
        assert_eq!(packed.len(), 4 * 6);
    }

    /// Q2_0 (ggml type 42): 64 elements per block, `[f16 d][16B]`, two bits
    /// per weight, the code 00/01/10/11 = -1/0/+1/+2.
    #[test]
    fn q2_0_decodes_the_four_levels() {
        let mut raw = vec![0u8; 18];
        raw[2] = 0b00_01_10_11; // four elements, all four levels (LSB first)
        raw[0..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(2.0).to_le_bytes());
        let y = dequant_q2_0(&raw, 64);
        // the code 00/01/10/11 = -1/0/+1/+2, low bits first
        assert_eq!(&y[0..4], &[4.0, 2.0, 0.0, -2.0]);
        assert_eq!(nbytes(GGML_Q2_0, 64).unwrap(), 18);
        assert_eq!(nbytes(GGML_Q2_0, 65).unwrap(), 36);
    }

    /// The two layouts that claim the type number 42 differ in block size, so
    /// the file's own data extent says which one it is.
    #[test]
    fn type_42_is_resolved_by_the_data_extent() {
        // a 256-element tensor: sparse-ternary 42 B, Q2_0 72 B
        let mk = |bytes: usize| Gguf {
            md: BTreeMap::new(),
            tensors: vec![GgufTensor {
                name: "blk.0.attn_q.weight".to_string(),
                dims: vec![256, 1],
                ggml_type: GGML_Q2_0,
                offset: 0,
            }],
            bytes: GgufBytes::Header(Vec::new()),
            data_start: 0,
            source_len: bytes,
        };
        assert!(type42_is_stq1_0(&mk(42)));
        assert!(!type42_is_stq1_0(&mk(72)));
        // the type-42 tensor is not the last one: the rule reads the whole
        // data section, not the end of one tensor
        let mut g = mk(72);
        g.tensors.push(GgufTensor {
            name: "blk.0.attn_q.weight".to_string(),
            dims: vec![64, 1],
            ggml_type: GGML_F16,
            offset: 72,
        });
        g.source_len = 72 + 64 * 2;
        assert!(!type42_is_stq1_0(&g));
    }

    #[test]
    fn stq1_0_decodes_the_documented_patterns() {
        // Block: d = 0.5; group 0 = slot 0 / sign 0 → lanes (0,+1,+1,+1) = 0xA9;
        // group 1 = slot 3 / sign 1 → 0xA1 = 10 10 00 01 → (0,-1,+1,+1).
        let mut raw = vec![0u8; 42];
        raw[0] = 0x00 | (0x3 << 4);
        raw[32] = 0b10; // sign bit of group 1
        raw[40..42].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.5).to_le_bytes());
        let y = dequant_stq1_0(&raw, 256);
        assert_eq!(&[y[0], y[16], y[32], y[48]], &[0.0, 0.5, 0.5, 0.5]);
        assert_eq!(&[y[1], y[17], y[33], y[49]], &[0.0, -0.5, 0.5, 0.5]);
        // untouched groups (slot 0, sign 0) also decode to (0,+d,+d,+d)
        assert_eq!(&[y[2], y[18], y[34], y[50]], &[0.0, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn stq1_0_roundtrip_keeps_the_3_of_4_structure() {
        let x: Vec<f32> = (0..512)
            .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let raw = quantize_stq1_0_ref(&x);
        assert_eq!(raw.len(), nbytes(GGML_STQ1_0_LEGACY, 512).unwrap());
        let y = dequant_stq1_0(&raw, 512);
        for (b, blk) in x.chunks(256).enumerate() {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = f16_to_f32(cortiq_core::quant::f32_to_f16(amax));
            for g in 0..64 {
                let (chunk, gloc) = (g / 16, g % 16);
                let idx: Vec<usize> = (0..4).map(|p| chunk * 64 + gloc + p * 16).collect();
                let zeros = idx.iter().filter(|&&j| y[b * 256 + j] == 0.0).count();
                assert_eq!(zeros, 1, "exactly one zero lane per group");
                for &j in &idx {
                    let v = y[b * 256 + j];
                    if v != 0.0 {
                        assert_eq!(v.abs(), d);
                        assert_eq!(v.is_sign_negative(), blk[j] < 0.0);
                    }
                }
            }
        }
        // …and the exact q1t re-encode reproduces the decoded values bit for bit.
        let enc = convert::encode_q1t_exact(&y, 2, 256).unwrap();
        let mut back = vec![0f32; 512];
        cortiq_core::quant::dequant_q1t(&enc, 2, 256, &mut back);
        assert_eq!(back, y);
    }
}

#[cfg(test)]
mod spark_tests {
    use super::*;

    const HIDDEN: usize = 64;
    const HEADS: usize = 4;
    const KV: usize = 2;
    const HEAD_DIM: usize = 16;
    const FF: usize = 128;
    const VOCAB: usize = 32;

    fn put_gstr(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    enum Kv {
        U32(u32),
        F32(f32),
        Str(&'static str),
        Bools(Vec<bool>),
        Strs(Vec<String>),
    }

    /// A two-layer Spark GGUF as llama.cpp's `Spark2_5Model` writes it:
    /// fused `attn_qkv`, head-wise `attn_gate`, an explicit bool sliding
    /// schedule and the two rope profiles. F32 payloads with distinct
    /// values, so a row-split mistake shows up as a value mismatch.
    fn spark_gguf() -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let arch = |k: &str| format!("{SPARK2_5}.{k}");
        let md: Vec<(String, Kv)> = vec![
            ("general.architecture".into(), Kv::Str(SPARK2_5)),
            (arch("block_count"), Kv::U32(2)),
            (arch("context_length"), Kv::U32(4096)),
            (arch("embedding_length"), Kv::U32(HIDDEN as u32)),
            (arch("feed_forward_length"), Kv::U32(FF as u32)),
            (arch("attention.head_count"), Kv::U32(HEADS as u32)),
            (arch("attention.head_count_kv"), Kv::U32(KV as u32)),
            (arch("attention.key_length"), Kv::U32(HEAD_DIM as u32)),
            (arch("attention.value_length"), Kv::U32(HEAD_DIM as u32)),
            (arch("attention.layer_norm_rms_epsilon"), Kv::F32(1e-6)),
            (arch("attention.sliding_window"), Kv::U32(512)),
            (
                arch("attention.sliding_window_pattern"),
                Kv::Bools(vec![true, false]),
            ),
            (arch("rope.freq_base"), Kv::F32(5_000_000.0)),
            (arch("rope.freq_base_swa"), Kv::F32(10_000.0)),
            (arch("rope.dimension_count"), Kv::U32((HEAD_DIM / 4) as u32)),
            (arch("rope.dimension_count_swa"), Kv::U32(HEAD_DIM as u32)),
            ("tokenizer.ggml.model".into(), Kv::Str("gpt2")),
            ("tokenizer.ggml.pre".into(), Kv::Str(SPARK2_5)),
            (
                "tokenizer.ggml.tokens".into(),
                Kv::Strs((0..VOCAB).map(|i| format!("t{i}")).collect()),
            ),
        ];
        let f32s = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 31 + seed * 17) % 97) as f32 * 0.01 - 0.48)
                .collect()
        };
        let qkv_rows = (HEADS + 2 * KV) * HEAD_DIM;
        let qkv0 = f32s(qkv_rows * HIDDEN, 3);
        let gate0 = f32s(HEADS * HIDDEN, 5);
        // ggml dims are [ne0 = input, ne1 = output].
        let mut defs: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight".into(),
                vec![HIDDEN as u64, VOCAB as u64],
                f32s(HIDDEN * VOCAB, 1),
            ),
            (
                "output_norm.weight".into(),
                vec![HIDDEN as u64],
                vec![1.0; HIDDEN],
            ),
        ];
        for l in 0..2 {
            let b = |s: &str| format!("blk.{l}.{s}");
            let (qkv, gate) = if l == 0 {
                (qkv0.clone(), gate0.clone())
            } else {
                (f32s(qkv_rows * HIDDEN, 7), f32s(HEADS * HIDDEN, 9))
            };
            defs.extend([
                (
                    b("attn_norm.weight"),
                    vec![HIDDEN as u64],
                    vec![1.0; HIDDEN],
                ),
                (
                    b("attn_qkv.weight"),
                    vec![HIDDEN as u64, qkv_rows as u64],
                    qkv,
                ),
                (
                    b("attn_gate.weight"),
                    vec![HIDDEN as u64, HEADS as u64],
                    gate,
                ),
                (
                    b("attn_output.weight"),
                    vec![(HEADS * HEAD_DIM) as u64, HIDDEN as u64],
                    f32s(HEADS * HEAD_DIM * HIDDEN, 11),
                ),
                (b("ffn_norm.weight"), vec![HIDDEN as u64], vec![1.0; HIDDEN]),
                (
                    b("ffn_gate.weight"),
                    vec![HIDDEN as u64, FF as u64],
                    f32s(HIDDEN * FF, 13),
                ),
                (
                    b("ffn_up.weight"),
                    vec![HIDDEN as u64, FF as u64],
                    f32s(HIDDEN * FF, 15),
                ),
                (
                    b("ffn_down.weight"),
                    vec![FF as u64, HIDDEN as u64],
                    f32s(FF * HIDDEN, 17),
                ),
            ]);
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(defs.len() as u64).to_le_bytes());
        out.extend_from_slice(&(md.len() as u64).to_le_bytes());
        for (key, v) in &md {
            put_gstr(&mut out, key);
            match v {
                Kv::U32(x) => {
                    out.extend_from_slice(&T_U32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Kv::F32(x) => {
                    out.extend_from_slice(&T_F32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Kv::Str(s) => {
                    out.extend_from_slice(&T_STR.to_le_bytes());
                    put_gstr(&mut out, s);
                }
                Kv::Bools(a) => {
                    out.extend_from_slice(&T_ARR.to_le_bytes());
                    out.extend_from_slice(&T_BOOL.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    out.extend(a.iter().map(|&b| b as u8));
                }
                Kv::Strs(a) => {
                    out.extend_from_slice(&T_ARR.to_le_bytes());
                    out.extend_from_slice(&T_STR.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for s in a {
                        put_gstr(&mut out, s);
                    }
                }
            }
        }
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(defs.len());
        for (name, dims, data) in &defs {
            rel = align_up(rel, 32);
            offsets.push(rel);
            put_gstr(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&GGML_F32.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel += data.len() * 4;
        }
        let data_start = align_up(out.len(), 32);
        out.resize(data_start, 0);
        for ((_, _, data), &offset) in defs.iter().zip(&offsets) {
            out.resize(data_start + offset, 0);
            out.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        }
        (out, qkv0, gate0)
    }

    fn f16_vals(model: &cortiq_core::CmfModel, name: &str) -> Vec<f32> {
        let t = model.tensor(name).unwrap();
        assert_eq!(t.dtype, TensorDtype::F16, "{name}");
        model
            .entry_bytes(t)
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }

    /// GitHub #73: a Spark GGUF imported "successfully" and then failed to
    /// load with `self_attn.q_proj.weight not found` — the fused attention
    /// went to the GDN names and every layer was declared full attention.
    #[test]
    fn spark_gguf_imports_loads_and_runs() {
        let (gguf, qkv0, gate0) = spark_gguf();
        let id = format!(
            "cortiq-spark-gguf-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let src = std::env::temp_dir().join(format!("{id}.gguf"));
        let dst = std::env::temp_dir().join(format!("{id}.cmf"));
        std::fs::write(&src, &gguf).unwrap();
        run_import_gguf(
            src.to_str().unwrap(),
            "f16",
            dst.to_str().unwrap(),
            None,
            None,
            |_| {},
        )
        .unwrap();
        let model = std::sync::Arc::new(cortiq_core::CmfModel::open(&dst).unwrap());
        assert!(
            model.verify().is_empty(),
            "CMF verify: {:?}",
            model.verify()
        );

        // The header the safetensors converter writes for Spark-X2.6.
        let a = model.arch();
        assert_eq!(a.arch_name, SPARK2_5);
        assert_eq!(
            a.layer_types,
            vec![LayerType::SlidingAttention, LayerType::FullAttention]
        );
        assert_eq!(a.sliding_window, Some(512));
        assert_eq!(a.sliding_window_pattern, None);
        assert_eq!(a.rope_theta, 5_000_000.0);
        assert_eq!(a.rope_local_base_freq, Some(10_000.0));
        assert_eq!(a.partial_rotary_factor, 0.25);
        assert_eq!(a.local_partial_rotary_factor, Some(1.0));
        assert_eq!(a.hidden_act, "gelu");
        assert_eq!(a.norm_style, NormStyle::Qwen);
        assert!(a.tie_word_embeddings);
        assert!(a.linear_core.is_none());

        // q/k/v are row slices of the fused tensor, values unchanged.
        let (q, kv) = (HEADS * HEAD_DIM, KV * HEAD_DIM);
        for (part, r0, nr) in [("q_proj", 0, q), ("k_proj", q, kv), ("v_proj", q + kv, kv)] {
            let name = format!("model.layers.0.self_attn.{part}.weight");
            assert_eq!(model.tensor(&name).unwrap().shape, vec![nr, HIDDEN]);
            let got = f16_vals(&model, &name);
            let want = &qkv0[r0 * HIDDEN..(r0 + nr) * HIDDEN];
            assert!(
                got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-3),
                "{name} is not rows {r0}..{} of attn_qkv",
                r0 + nr
            );
        }
        let gate = f16_vals(&model, "model.layers.0.self_attn.g_proj.weight");
        assert_eq!(
            model
                .tensor("model.layers.0.self_attn.g_proj.weight")
                .unwrap()
                .shape,
            vec![HEADS, HIDDEN]
        );
        assert!(gate.iter().zip(&gate0).all(|(g, w)| (g - w).abs() <= 1e-3));
        assert!(model
            .tensors
            .iter()
            .all(|t| !t.name.contains("linear_attn")));

        let mut pipeline = cortiq_engine::Pipeline::from_model(
            &model,
            cortiq_engine::sampler::SamplerConfig::default(),
        )
        .unwrap();
        assert_eq!(pipeline.sliding_layers, Some(vec![true, false]));
        assert_eq!(pipeline.rope_base, 5_000_000.0);
        assert_eq!(pipeline.rotary_dim, HEAD_DIM / 4);
        assert_eq!(pipeline.rotary_dim_local, Some(HEAD_DIM));
        let logits = pipeline.forward_ids(&[0, 1, 2], None).unwrap();
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));

        drop(pipeline);
        drop(model);
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    /// The reconstructed tokenizer carries Spark's pre-tokenizer chain
    /// (digits 1–3, CJK runs, words), not plain GPT-2 ByteLevel.
    #[test]
    fn spark_gguf_tokenizer_keeps_the_vendor_pre_tokenizer() {
        let (gguf, _, _) = spark_gguf();
        let id = format!("cortiq-spark-tok-{}", std::process::id());
        let src = std::env::temp_dir().join(format!("{id}.gguf"));
        std::fs::write(&src, &gguf).unwrap();
        let g = parse(&src).unwrap();
        let (tj, _) = tokenizer(&g.md);
        let tj: serde_json::Value = serde_json::from_slice(&tj.unwrap()).unwrap();
        let pre = &tj["pre_tokenizer"];
        assert_eq!(pre["type"], "Sequence");
        let stages = pre["pretokenizers"].as_array().unwrap();
        assert_eq!(stages[0]["pattern"]["Regex"], "\\p{N}{1,3}");
        assert_eq!(stages[1]["pattern"]["Regex"], "[一-龥぀-ゟ゠-ヿ]+");
        assert_eq!(stages.last().unwrap()["type"], "ByteLevel");
        let _ = std::fs::remove_file(&src);
    }
}

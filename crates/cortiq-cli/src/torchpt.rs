//! Read the tensors of a PyTorch `torch.save` zip checkpoint without Python.
//!
//! A `.pt` file of the zip format holds `<dir>/data.pkl` (a pickle of plain
//! containers whose tensors are `torch._utils._rebuild_tensor_v2` calls on
//! persistent storages) and one raw little-endian `<dir>/data/<key>` entry per
//! storage. Only what a `state_dict` checkpoint needs is understood: the
//! pickle opcodes of protocols 2–4 for dicts, lists, tuples, strings,
//! numbers, `collections.OrderedDict`, the storage classes and the tensor
//! rebuild function. Nothing is executed: any other global is an error.
//! Entries must be stored uncompressed (what `torch.save` writes).

use anyhow::{Context, anyhow, bail, ensure};
use std::collections::HashMap;

/// A pickled value, as far as checkpoints need.
#[derive(Clone, Debug)]
pub enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Val>),
    Tuple(Vec<Val>),
    Dict(Vec<(Val, Val)>),
    Global(String),
    /// A persistent storage reference: (storage class, key, element count).
    Storage { class: String, key: String, numel: usize },
    Tensor(Tensor),
    Mark,
}

/// A tensor view of a storage.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub class: String,
    pub key: String,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

/// The bytes of the whole archive: read into memory or mapped.
enum Backing {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Backing::Owned(v) => v,
            Backing::Mapped(m) => m,
        }
    }
}

/// One checkpoint: its pickle root and the raw storages.
pub struct Checkpoint {
    pub root: Val,
    data: Backing,
    storages: HashMap<String, std::ops::Range<usize>>,
}

impl Checkpoint {
    pub fn open(path: &std::path::Path) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        Self::from_backing(path, Backing::Owned(bytes))
    }

    /// As `open`, the archive mapped instead of read: a multi-gigabyte
    /// checkpoint costs no copy, and the storages are slices of the map.
    pub fn open_mapped(path: &std::path::Path) -> anyhow::Result<Self> {
        let f = std::fs::File::open(path).with_context(|| path.display().to_string())?;
        // SAFETY: a read-only map of a file this process does not change.
        let m = unsafe { memmap2::Mmap::map(&f) }.with_context(|| path.display().to_string())?;
        Self::from_backing(path, Backing::Mapped(m))
    }

    fn from_backing(path: &std::path::Path, data: Backing) -> anyhow::Result<Self> {
        let bytes = data.bytes();
        let entries = zip_entries(bytes).with_context(|| format!("{}: not a torch zip checkpoint", path.display()))?;
        let pkl = entries
            .iter()
            .find(|(n, _)| n.ends_with("/data.pkl") || n == "data.pkl")
            .ok_or_else(|| anyhow!("{}: no data.pkl", path.display()))?;
        let prefix = pkl.0.strip_suffix("data.pkl").unwrap_or("").to_string();
        let root = unpickle(&bytes[pkl.1.clone()])?;
        let mut storages = HashMap::new();
        for (name, range) in entries {
            if let Some(key) = name.strip_prefix(&format!("{prefix}data/")) {
                storages.insert(key.to_string(), range);
            }
        }
        Ok(Self { root, data, storages })
    }

    fn storage(&self, key: &str) -> anyhow::Result<&[u8]> {
        let r = self.storages.get(key).ok_or_else(|| anyhow!("missing storage {key}"))?;
        Ok(&self.data.bytes()[r.clone()])
    }

    /// The bytes of one element of a storage class.
    pub fn elem_size(class: &str) -> anyhow::Result<usize> {
        Ok(match class {
            "FloatStorage" => 4,
            "HalfStorage" | "BFloat16Storage" => 2,
            "DoubleStorage" | "LongStorage" => 8,
            "IntStorage" => 4,
            "ByteStorage" | "CharStorage" | "BoolStorage" => 1,
            c => bail!("storage class {c} not understood"),
        })
    }

    /// A tensor's elements as row-major little-endian bytes: borrowed when
    /// the view is already contiguous, gathered otherwise.
    pub fn bytes(&self, t: &Tensor) -> anyhow::Result<std::borrow::Cow<'_, [u8]>> {
        let es = Self::elem_size(&t.class)?;
        let raw = self.storage(&t.key)?;
        let numel: usize = t.shape.iter().product();
        let nd = t.shape.len();
        let mut contiguous = true;
        let mut want = 1usize;
        for d in (0..nd).rev() {
            if t.shape[d] != 1 && t.stride[d] != want {
                contiguous = false;
            }
            want *= t.shape[d];
        }
        if contiguous {
            let lo = t.offset * es;
            return Ok(std::borrow::Cow::Borrowed(
                raw.get(lo..lo + numel * es).ok_or_else(|| anyhow!("storage {} too short", t.key))?,
            ));
        }
        let mut out = Vec::with_capacity(numel * es);
        let mut idx = vec![0usize; nd];
        for _ in 0..numel {
            let off = t.offset + idx.iter().zip(&t.stride).map(|(i, s)| i * s).sum::<usize>();
            out.extend_from_slice(raw.get(off * es..off * es + es).ok_or_else(|| anyhow!("storage {} too short", t.key))?);
            for d in (0..nd).rev() {
                idx[d] += 1;
                if idx[d] < t.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Ok(std::borrow::Cow::Owned(out))
    }

    /// The `(name, tensor)` pairs of a dict value (an OrderedDict state dict).
    pub fn tensors(v: &Val) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        if let Val::Dict(items) = v {
            for (k, v) in items {
                if let (Val::Str(k), Val::Tensor(t)) = (k, v) {
                    out.push((k.clone(), t.clone()));
                }
            }
        }
        out
    }

    /// A key of a dict value.
    pub fn get<'a>(v: &'a Val, key: &str) -> Option<&'a Val> {
        match v {
            Val::Dict(items) => items.iter().find(|(k, _)| matches!(k, Val::Str(s) if s == key)).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A float tensor as row-major f32 values, strides applied.
    pub fn f32(&self, t: &Tensor) -> anyhow::Result<Vec<f32>> {
        ensure!(t.class == "FloatStorage", "tensor of {} is not f32", t.class);
        let raw = self.storage(&t.key)?;
        let numel: usize = t.shape.iter().product();
        let mut out = Vec::with_capacity(numel);
        let nd = t.shape.len();
        let mut idx = vec![0usize; nd];
        for _ in 0..numel {
            let off = t.offset + idx.iter().zip(&t.stride).map(|(i, s)| i * s).sum::<usize>();
            let b = raw.get(off * 4..off * 4 + 4).ok_or_else(|| anyhow!("storage {} too short", t.key))?;
            out.push(f32::from_le_bytes(b.try_into().unwrap()));
            for d in (0..nd).rev() {
                idx[d] += 1;
                if idx[d] < t.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Ok(out)
    }
}

/// The stored (uncompressed) entries of a zip archive, by the central directory.
fn zip_entries(b: &[u8]) -> anyhow::Result<Vec<(String, std::ops::Range<usize>)>> {
    let u16le = |o: usize| -> anyhow::Result<usize> {
        Ok(u16::from_le_bytes(b.get(o..o + 2).ok_or_else(|| anyhow!("truncated zip"))?.try_into().unwrap()) as usize)
    };
    let u32le = |o: usize| -> anyhow::Result<usize> {
        Ok(u32::from_le_bytes(b.get(o..o + 4).ok_or_else(|| anyhow!("truncated zip"))?.try_into().unwrap()) as usize)
    };
    let u64le = |o: usize| -> anyhow::Result<usize> {
        Ok(u64::from_le_bytes(b.get(o..o + 8).ok_or_else(|| anyhow!("truncated zip"))?.try_into().unwrap()) as usize)
    };
    // End of central directory: the last "PK\x05\x06".
    let eocd = (0..b.len().saturating_sub(21)).rev().find(|&i| b[i..i + 4] == [0x50, 0x4b, 5, 6]).ok_or_else(|| anyhow!("no end of central directory"))?;
    let mut count = u16le(eocd + 10)?;
    let mut cd = u32le(eocd + 16)?;
    if count == 0xffff || cd == 0xffff_ffff {
        // zip64: the locator sits 20 bytes before the EOCD.
        let loc = eocd.checked_sub(20).ok_or_else(|| anyhow!("bad zip64 locator"))?;
        ensure!(b[loc..loc + 4] == [0x50, 0x4b, 6, 7], "bad zip64 locator");
        let z = u64le(loc + 8)?;
        ensure!(b.get(z..z + 4) == Some(&[0x50, 0x4b, 6, 6][..]), "bad zip64 end record");
        count = u64le(z + 32)?;
        cd = u64le(z + 48)?;
    }
    let mut out = Vec::with_capacity(count);
    let mut p = cd;
    for _ in 0..count {
        ensure!(b.get(p..p + 4) == Some(&[0x50, 0x4b, 1, 2][..]), "bad central directory entry");
        let method = u16le(p + 10)?;
        let mut csize = u32le(p + 20)?;
        let mut usize_ = u32le(p + 24)?;
        let nlen = u16le(p + 28)?;
        let elen = u16le(p + 30)?;
        let clen = u16le(p + 32)?;
        let mut local = u32le(p + 42)?;
        let name = String::from_utf8_lossy(&b[p + 46..p + 46 + nlen]).into_owned();
        // zip64 extra field (id 1): the 0xffffffff fields in order.
        let mut e = p + 46 + nlen;
        let eend = e + elen;
        while e + 4 <= eend {
            let id = u16le(e)?;
            let sz = u16le(e + 2)?;
            if id == 1 {
                let mut q = e + 4;
                if usize_ == 0xffff_ffff {
                    usize_ = u64le(q)?;
                    q += 8;
                }
                if csize == 0xffff_ffff {
                    csize = u64le(q)?;
                    q += 8;
                }
                if local == 0xffff_ffff {
                    local = u64le(q)?;
                }
            }
            e += 4 + sz;
        }
        ensure!(method == 0, "{name}: compressed zip entry (method {method})");
        ensure!(b.get(local..local + 4) == Some(&[0x50, 0x4b, 3, 4][..]), "{name}: bad local header");
        let data = local + 30 + u16le(local + 26)? + u16le(local + 28)?;
        ensure!(data + csize <= b.len(), "{name}: truncated");
        out.push((name, data..data + csize));
        p += 46 + nlen + elen + clen;
    }
    Ok(out)
}

/// `_rebuild_tensor_v2(storage, offset, size, stride, ...)` as a tensor view.
fn rebuild_tensor(a: &[Val]) -> anyhow::Result<Val> {
    let (class, key) = match a.first() {
        Some(Val::Storage { class, key, .. }) => (class.clone(), key.clone()),
        _ => bail!("tensor rebuild without a storage"),
    };
    let int = |v: &Val| match v {
        Val::Int(n) => Ok(*n as usize),
        _ => Err(anyhow!("tensor rebuild: non-int")),
    };
    let ints = |v: Option<&Val>| -> anyhow::Result<Vec<usize>> {
        match v {
            Some(Val::Tuple(t)) => t.iter().map(int).collect(),
            _ => bail!("tensor rebuild: no size/stride tuple"),
        }
    };
    let offset = int(a.get(1).ok_or_else(|| anyhow!("no offset"))?)?;
    let shape = ints(a.get(2))?;
    let stride = ints(a.get(3))?;
    Ok(Val::Tensor(Tensor { class, key, offset, shape, stride }))
}

/// Run the pickle machine over `b` (protocols 2–4, checkpoint subset).
fn unpickle(b: &[u8]) -> anyhow::Result<Val> {
    let mut stack: Vec<Val> = Vec::new();
    let mut memo: HashMap<usize, Val> = HashMap::new();
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> anyhow::Result<&[u8]> {
        let s = b.get(*p..*p + n).ok_or_else(|| anyhow!("truncated pickle"))?;
        *p += n;
        Ok(s)
    };
    fn pop_mark(stack: &mut Vec<Val>) -> anyhow::Result<Vec<Val>> {
        let m = stack.iter().rposition(|v| matches!(v, Val::Mark)).ok_or_else(|| anyhow!("pickle: no mark"))?;
        let items = stack.split_off(m + 1);
        stack.pop();
        Ok(items)
    }
    fn pop(stack: &mut Vec<Val>) -> anyhow::Result<Val> {
        stack.pop().ok_or_else(|| anyhow!("pickle: stack underflow"))
    }
    loop {
        let op = take(&mut p, 1)?[0];
        match op {
            0x80 => {
                take(&mut p, 1)?;
            } // PROTO
            0x95 => {
                take(&mut p, 8)?;
            } // FRAME
            b'}' => stack.push(Val::Dict(Vec::new())),
            b']' => stack.push(Val::List(Vec::new())),
            b')' => stack.push(Val::Tuple(Vec::new())),
            b'(' => stack.push(Val::Mark),
            b'N' => stack.push(Val::None),
            0x88 => stack.push(Val::Bool(true)),
            0x89 => stack.push(Val::Bool(false)),
            b'K' => {
                let v = take(&mut p, 1)?[0] as i64;
                stack.push(Val::Int(v));
            }
            b'M' => {
                let s = take(&mut p, 2)?;
                stack.push(Val::Int(u16::from_le_bytes([s[0], s[1]]) as i64));
            }
            b'J' => {
                let s = take(&mut p, 4)?;
                stack.push(Val::Int(i32::from_le_bytes(s.try_into().unwrap()) as i64));
            }
            0x8a => {
                // LONG1
                let n = take(&mut p, 1)?[0] as usize;
                let s = take(&mut p, n)?;
                let mut v: i64 = 0;
                for (i, &c) in s.iter().enumerate().take(8) {
                    v |= (c as i64) << (8 * i);
                }
                if n > 0 && n < 8 && s[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(Val::Int(v));
            }
            b'G' => {
                let s = take(&mut p, 8)?;
                stack.push(Val::Float(f64::from_be_bytes(s.try_into().unwrap())));
            }
            b'X' => {
                let n = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
                stack.push(Val::Str(String::from_utf8_lossy(take(&mut p, n)?).into_owned()));
            }
            0x8c => {
                // SHORT_BINUNICODE
                let n = take(&mut p, 1)?[0] as usize;
                stack.push(Val::Str(String::from_utf8_lossy(take(&mut p, n)?).into_owned()));
            }
            b'C' => {
                let n = take(&mut p, 1)?[0] as usize;
                stack.push(Val::Bytes(take(&mut p, n)?.to_vec()));
            }
            b'B' => {
                let n = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
                stack.push(Val::Bytes(take(&mut p, n)?.to_vec()));
            }
            b'c' => {
                // GLOBAL "module\nname\n"
                let rest = &b[p..];
                let l1 = rest.iter().position(|&c| c == b'\n').ok_or_else(|| anyhow!("bad GLOBAL"))?;
                let l2 = rest[l1 + 1..].iter().position(|&c| c == b'\n').ok_or_else(|| anyhow!("bad GLOBAL"))?;
                let module = String::from_utf8_lossy(&rest[..l1]).into_owned();
                let name = String::from_utf8_lossy(&rest[l1 + 1..l1 + 1 + l2]).into_owned();
                p += l1 + l2 + 2;
                stack.push(Val::Global(format!("{module}.{name}")));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module, name) {
                    (Val::Str(m), Val::Str(n)) => stack.push(Val::Global(format!("{m}.{n}"))),
                    _ => bail!("bad STACK_GLOBAL"),
                }
            }
            b'q' => {
                let i = take(&mut p, 1)?[0] as usize;
                memo.insert(i, stack.last().cloned().ok_or_else(|| anyhow!("memo of empty stack"))?);
            }
            b'r' => {
                let i = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
                memo.insert(i, stack.last().cloned().ok_or_else(|| anyhow!("memo of empty stack"))?);
            }
            0x94 => {
                // MEMOIZE
                let i = memo.len();
                memo.insert(i, stack.last().cloned().ok_or_else(|| anyhow!("memo of empty stack"))?);
            }
            b'h' => {
                let i = take(&mut p, 1)?[0] as usize;
                stack.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("memo {i} missing"))?);
            }
            b'j' => {
                let i = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
                stack.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("memo {i} missing"))?);
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Val::Tuple(items));
            }
            0x85 => {
                let a = pop(&mut stack)?;
                stack.push(Val::Tuple(vec![a]));
            }
            0x86 => {
                let b2 = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Val::Tuple(vec![a, b2]));
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b2 = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Val::Tuple(vec![a, b2, c]));
            }
            b'a' => {
                let v = pop(&mut stack)?;
                match stack.last_mut() {
                    Some(Val::List(l)) => l.push(v),
                    _ => bail!("APPEND to a non-list"),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                match stack.last_mut() {
                    Some(Val::List(l)) => l.extend(items),
                    _ => bail!("APPENDS to a non-list"),
                }
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                match stack.last_mut() {
                    Some(Val::Dict(d)) => d.push((k, v)),
                    _ => bail!("SETITEM on a non-dict"),
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                match stack.last_mut() {
                    Some(Val::Dict(d)) => {
                        for kv in items.chunks(2) {
                            if kv.len() == 2 {
                                d.push((kv[0].clone(), kv[1].clone()));
                            }
                        }
                    }
                    _ => bail!("SETITEMS on a non-dict"),
                }
            }
            b'Q' => {
                // BINPERSID: ('storage', class, key, location, numel)
                let pid = pop(&mut stack)?;
                let Val::Tuple(t) = pid else { bail!("bad persistent id") };
                ensure!(t.len() >= 5, "short persistent id");
                let class = match &t[1] {
                    Val::Global(g) => g.rsplit('.').next().unwrap_or("").to_string(),
                    _ => bail!("persistent id without a storage class"),
                };
                let key = match &t[2] {
                    Val::Str(s) => s.clone(),
                    _ => bail!("persistent id without a key"),
                };
                let numel = match &t[4] {
                    Val::Int(n) => *n as usize,
                    _ => 0,
                };
                stack.push(Val::Storage { class, key, numel });
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let f = pop(&mut stack)?;
                let Val::Global(g) = f else { bail!("REDUCE of a non-global") };
                let Val::Tuple(a) = args else { bail!("REDUCE without a tuple") };
                match g.as_str() {
                    "collections.OrderedDict" => stack.push(Val::Dict(Vec::new())),
                    "torch._utils._rebuild_tensor_v2" | "torch._utils._rebuild_tensor" => {
                        stack.push(rebuild_tensor(&a)?);
                    }
                    // torch.save of an nn.Parameter (torch.hub weights): the
                    // tensor's own rebuild call, whose arguments are the third item.
                    "torch._tensor._rebuild_from_type_v2" => match (a.first(), a.get(2)) {
                        (Some(Val::Global(f)), Some(Val::Tuple(inner)))
                            if f == "torch._utils._rebuild_tensor_v2" || f == "torch._utils._rebuild_tensor" =>
                        {
                            stack.push(rebuild_tensor(inner)?);
                        }
                        _ => bail!("pickle calls {g} on something other than a tensor"),
                    },
                    _ => bail!("pickle calls {g}: not a plain checkpoint"),
                }
            }
            b'b' => {
                // BUILD: state for an object; OrderedDict/tensor state is ignored.
                pop(&mut stack)?;
            }
            b'.' => return pop(&mut stack),
            _ => bail!("pickle opcode 0x{op:02x} at {} not supported", p - 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpickles_containers_and_numbers() {
        // pickle.dumps({"a": [1, 300, -2, 2.5], "b": (True, None)}, protocol=2)
        let b: &[u8] = b"\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01]q\x02(K\x01M,\x01J\xfe\xff\xff\xffG@\x04\x00\x00\x00\x00\x00\x00eX\x01\x00\x00\x00bq\x03\x88N\x86q\x04u.";
        let v = unpickle(b).unwrap();
        let a = Checkpoint::get(&v, "a").unwrap();
        match a {
            Val::List(l) => {
                assert!(matches!(l[0], Val::Int(1)));
                assert!(matches!(l[1], Val::Int(300)));
                assert!(matches!(l[2], Val::Int(-2)));
                assert!(matches!(l[3], Val::Float(x) if x == 2.5));
            }
            _ => panic!("not a list"),
        }
        assert!(matches!(Checkpoint::get(&v, "b"), Some(Val::Tuple(t)) if t.len() == 2));
    }

    #[test]
    fn rejects_arbitrary_globals() {
        let b: &[u8] = b"\x80\x02cos\nsystem\nq\x00X\x02\x00\x00\x00lsq\x01\x85q\x02Rq\x03.";
        assert!(unpickle(b).is_err());
    }
}

//! The vocabulary head in two steps, for drafts (`qwen4_head.cu`).
//!
//! A draft wants the few largest logits of a row, and the q8_2f head is read whole for them: 201 MB over the 98 304
//! frequent ids, 509 MB over all of them. Here a copy of 2.5 bits a weight is read instead (63 and 159 MB), its best 64
//! ids are counted again from the q8_2f rows, and the record has the form `q4_df_tk_merge` leaves. On 800 rows of
//! Qwen4-35B-A3B's MTP head the first id was always the full pass's, the first eight in 99.9 % of the places. What is
//! drafted is checked by the verify window, so the answer does not depend on it.

use super::*;

/// Parts of a scan's row for the first choice (each holds ids from the whole vocabulary), and what a part hands on.
const PARTS: usize = 64;
const PART_TOP: usize = 16;
/// Ids a block of the scan covers, the most values a part may hold, the ids counted again.
const SCAN_ROWS: usize = 128;
const PART_MAX: usize = 4096;
const PICKED: usize = 64;

/// The ids most text is made of (`draft_vocab`), the first of every scan (`SC_PREFIX`).
pub(super) const PREFIX: usize = 98304;

/// The ids a draft chooses among: the first `rows` places of the head's copy, those from `PREFIX` on `jump` places further
/// (the frequent ids and a script's, `Scripts`). With no `jump` and no copy the first `rows` ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Ids {
    pub rows: usize,
    pub jump: usize,
}

impl Ids {
    /// How many ids, from the first on, hold all of these: what a pass over the head itself reads.
    pub(super) fn plain(&self, vocab: usize) -> usize {
        if self.jump > 0 { vocab } else { self.rows }
    }
}

/// The tokens past `PREFIX` by script. Text that is not in Latin letters is made of them, but of one script's at a time:
/// of Qwen4's 150 016 tokens there 18 064 are Cyrillic, 56 625 Han. A scan of the frequent ids and one script's reads half
/// of the head's copy or less.
struct Scripts {
    of: Vec<u8>,
    /// A script's first place and its count.
    at: [(usize, usize); SCRIPTS],
}

const SCRIPTS: usize = 8;

/// The script of a token's text: 1 Cyrillic, 2 Hangul, 3 Hebrew and Arabic, 4 those of India and south-east Asia, 5 Greek, 6 Han and
/// kana, 7 any other, 0 Latin letters and signs alone.
fn script_of(text: &str) -> u8 {
    text.chars()
        .map(|c| match c as u32 {
            0x400..0x530 => 1,
            0x1100..0x1200 | 0xAC00..0xD7B0 => 2,
            0x590..0x780 => 3,
            0x900..0x1000 | 0x1780..0x1800 => 4,
            0x370..0x400 => 5,
            0x2E80..0xA000 | 0xF900..0xFB00 | 0xFF00..0xFFF0 | 0x20000..0x32000 => 6,
            0..0x250 => 0,
            _ => 7,
        })
        .max_by_key(|&s| if s == 0 { 0 } else { 8 - s })
        .unwrap_or(0)
}

/// The script of every id of a byte-level `tokenizer.json`; None where it is not one.
fn scripts_of(json: &[u8], rows: usize) -> Option<Vec<u8>> {
    let tok: serde_json::Value = serde_json::from_slice(json).ok()?;
    let vocab = tok.get("model")?.get("vocab")?.as_object()?;
    // a byte stands as the character of its number where that prints, the others follow from 256 on
    let prints = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut byte_of = std::collections::HashMap::new();
    let mut next = 256u32;
    for b in 0..256u32 {
        let c = if prints(b) { b } else { next };
        next += u32::from(!prints(b));
        byte_of.insert(char::from_u32(c)?, b as u8);
    }
    let mut of = vec![0u8; rows];
    for (t, id) in vocab {
        let id = id.as_u64()? as usize;
        if id < rows {
            let bytes: Option<Vec<u8>> = t.chars().map(|c| byte_of.get(&c).copied()).collect();
            of[id] = script_of(&String::from_utf8_lossy(&bytes?).replace('\u{FFFD}', ""));
        }
    }
    Some(of)
}

impl Scripts {
    /// The scripts, and the id at every place: the frequent ids at their own, the others script by script.
    fn new(of: Vec<u8>) -> (Self, Vec<u32>) {
        let mut place: Vec<u32> = (0..of.len() as u32).collect();
        let tail = PREFIX.min(place.len());
        // (Latin and signs last: they are never asked for alone)
        place[tail..].sort_by_key(|&id| (of[id as usize] + SCRIPTS as u8 - 1) % SCRIPTS as u8);
        let mut at = [(0, 0); SCRIPTS];
        for (p, &id) in place.iter().enumerate().skip(tail) {
            let a = &mut at[of[id as usize] as usize];
            *a = (if a.1 == 0 { p } else { a.0 }, a.1 + 1);
        }
        (Self { of, at }, place)
    }

    /// The ids for text that goes on from the tokens `recent`, more of which lie past `PREFIX` than frequent text has: with
    /// one script's when nearly all of those are its.
    fn ids(&self, recent: &[u32]) -> Option<Ids> {
        let v = self.of.len();
        let mut n = [0usize; SCRIPTS];
        // (the chat template's special tokens sit at the top and are not text)
        recent.iter().map(|&t| t as usize).filter(|t| (PREFIX..v.saturating_sub(1024)).contains(t)).for_each(|t| n[self.of[t] as usize] += 1);
        let (s, &most) = n.iter().enumerate().max_by_key(|x| x.1)?;
        let others = n.iter().sum::<usize>() - most;
        if recent.len() < 16 || s == 0 || others * 25 > recent.len() {
            return None;
        }
        let (first, len) = self.at[s];
        let len = len.next_multiple_of(SCAN_ROWS).min(v - PREFIX);
        let first = first.min(v - len);
        Some(Ids { rows: PREFIX + len, jump: first - PREFIX })
    }
}

/// The kernels: the copy, the inputs, the scan, a part's best, the exact count.
pub(super) struct ScanFuncs {
    pack: cs::CUfunction,
    x: cs::CUfunction,
    scan: cs::CUfunction,
    part: cs::CUfunction,
    pick: cs::CUfunction,
}

impl ScanFuncs {
    /// None without BF16 tensor cores or with `CMF_QWEN_HEAD_SCAN=0`. Default
    /// to the draft scan on Blackwell, SM 8.6 and L4. Other Ada cards
    /// have very different bandwidth; don't opt them in on L4 measurements.
    pub(super) fn load(c: &Ctx, get: impl Fn(&str) -> Res<cs::CUfunction>) -> Res<Option<Self>> {
        let scan = if arch_num(c) == 86 || c.name == "NVIDIA L4" {
            tc_switch_86("CMF_QWEN_HEAD_SCAN")
        } else {
            tc_switch("CMF_QWEN_HEAD_SCAN")
        };
        if !scan || arch_num(c) < 80 {
            return Ok(None);
        }
        Ok(Some(Self { pack: get("q4_sc_pack2")?, x: get("q4_sc_x")?, scan: get("q4_sc_scan2")?, part: get("q4_sc_part")?, pick: get("q4_sc_pick")? }))
    }
}

/// The small copy of a head on the card, and the scratch of a scan.
pub(super) struct HeadScan {
    codes: Buf,
    scales: Buf,
    /// The id at every place, and the head's row scales by places.
    place: Buf,
    rs: Buf,
    scripts: Option<Scripts>,
    xh: Buf,
    cand: Buf,
}

impl Build {
    /// The copy of the head `lm`, by the scripts of the model file's tokens (`vocab`, its `tokenizer.json`); None where a
    /// scan does not apply, or the card has no room for it.
    pub(super) fn head_scan(&mut self, lm: &DevMat, vocab: Option<&[u8]>) -> Option<HeadScan> {
        let f = self.q.sm.scan.as_ref()?;
        let fits = lm.kind == 7 && lm.cols.is_multiple_of(256) && lm.cols <= 2048 && lm.rows.is_multiple_of(SCAN_ROWS) && lm.rows <= PARTS * PART_MAX;
        if !fits {
            return None;
        }
        let held = self.held;
        let blocks16 = lm.rows * (lm.cols / 16);
        // Only automatic selection asks for a script. A fixed draft vocabulary
        // is a prefix in original token-id order, even when larger than PREFIX.
        let of = vocab.filter(|_| lm.rows > PREFIX && draft_vocab(&[], lm.rows).is_none()).and_then(|v| scripts_of(v, lm.rows));
        let (scripts, place) = match of.map(Scripts::new) {
            Some((s, p)) => (Some(s), p),
            None => (None, (0..lm.rows as u32).collect()),
        };
        let made = (|| -> Res<HeadScan> {
            let mut rs = vec![0f32; lm.rows];
            unsafe { cu::memcpy_dtoh_sync(rs.as_mut_slice(), lm.aux0()) }.map_err(derr)?;
            let rs: Vec<f32> = place.iter().map(|&id| rs[id as usize]).collect();
            let h = HeadScan {
                place: Buf::from_slice(&place)?,
                rs: Buf::from_slice(&rs)?,
                scripts,
                codes: self.buf(blocks16 * 4)?,
                scales: self.buf(blocks16)?,
                xh: self.buf(SMALL_ROWS * lm.cols * 2)?,
                cand: self.buf(SMALL_ROWS * PARTS * 2 * PART_TOP * 4)?,
            };
            self.held += (h.place.bytes + h.rs.bytes) as u64;
            let n = blocks16.div_ceil(256);
            let wide = n.min(65535);
            go!(self.c, f.pack, (wide as u32, n.div_ceil(wide) as u32), 256;
                lm.w.ptr, lm.aux1(), h.codes.ptr, h.scales.ptr, h.place.ptr, lm.rows as i32, lm.cols as i32);
            self.c.sync()?;
            Ok(h)
        })();
        made.map_err(|e| eprintln!("qwen4 cuda: drafts read the whole head: {e}")).ok().or_else(|| {
            self.held = held;
            None
        })
    }
}

impl Core {
    /// Whether `head_best` reads the head `lm` in two steps over `ids`.
    pub(super) fn head_scans(&self, lm: &DevMat, ids: Ids) -> bool {
        self.q.sm.scan.is_some() && self.scan.is_some() && lm.kind == 7 && ids.rows + ids.jump <= lm.rows && ids.rows.is_multiple_of(SCAN_ROWS)
    }

    /// The ids a draft chooses among after the tokens `recent`: `draft_vocab`'s, or where that is all of them those of the
    /// text's script when the head has its copy.
    pub(super) fn draft_ids(&self, recent: &[u32]) -> Ids {
        let v = self.d.vocab;
        match draft_vocab(recent, v) {
            Some(n) if n > 0 && n < v => Ids { rows: n, jump: 0 },
            Some(_) => Ids { rows: v, jump: 0 },
            None => self.scan.as_ref().and_then(|h| h.scripts.as_ref()).and_then(|s| s.ids(recent)).unwrap_or(Ids { rows: v, jump: 0 }),
        }
    }

    /// The `k` largest logits over the `ids` of the head `lm` for `n` rows at `x` (`stride` floats apart), a
    /// record `[ids; k][logits; k][0]` a row at `rec`. `false`: no scan here, nothing was launched. Goes through `s.out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn head_best(&self, lm: &DevMat, x: u64, stride: usize, n: usize, ids: Ids, k: usize, rec: u64) -> Res<bool> {
        let (c, s) = (self.c, &self.s);
        let (Some(f), Some(h)) = (self.q.sm.scan.as_ref(), self.scan.as_ref()) else { return Ok(false) };
        if n > SMALL_ROWS || k > PICKED || !self.head_scans(lm, ids) {
            return Ok(false);
        }
        let (cols, col, rows, jump) = (lm.cols, lm.aux1(), ids.rows, ids.jump as i32);
        go!(c, f.x, (cols.div_ceil(1024) as u32, n as u32), 256; x, col, h.xh.ptr, cols as i32, stride as i32);
        go!(c, f.scan, ((rows / SCAN_ROWS) as u32, 1), 256;
            h.codes.ptr, h.scales.ptr, h.rs.ptr, h.xh.ptr, s.out.ptr, rows as i32, cols as i32, n as i32, PARTS as i32, jump);
        go!(c, f.part, (PARTS as u32, n as u32), 256; s.out.ptr, h.cand.ptr, rows as i32, PARTS as i32, PART_TOP as i32);
        go!(c, f.pick, (n as u32, 1), 256;
            h.cand.ptr, lm.w.ptr, lm.aux0(), col, x, rec, h.place.ptr, PARTS as i32, PART_TOP as i32, (rows / PARTS) as i32, cols as i32, stride as i32, k as i32, jump);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_scanned_with_its_script() {
        let json = r#"{"model": {"vocab": {"hi": 0, "\u0120\u00d0\u00b4\u00d0\u00b0": 98305, "\u00e4\u00bd\u0142": 98304, "\u00d0\u00bd\u00d0\u00b5": 99000}}}"#;
        let v = PREFIX + 4 * SCAN_ROWS + 1024;
        let of = scripts_of(json.as_bytes(), v).unwrap();
        assert_eq!((of[0], of[98304], of[98305], of[99000]), (0, 6, 1, 1));
        let (s, place) = Scripts::new(of);
        let mut all = place.clone();
        all.sort_unstable();
        assert!(all.iter().enumerate().all(|(i, &id)| i == id as usize), "a place an id");
        assert!(place[..PREFIX].iter().enumerate().all(|(i, &id)| i == id as usize));
        let held = |ids: Ids, id: u32| (0..ids.rows).any(|r| place[if r < PREFIX { r } else { r + ids.jump }] == id);
        // Russian: the frequent ids and the Cyrillic ones
        let mut text = vec![98305u32; 20];
        text.extend([5; 30]);
        let ids = s.ids(&text).unwrap();
        assert_eq!(ids.rows, PREFIX + SCAN_ROWS);
        assert!(held(ids, 98305) && held(ids, 99000));
        // two scripts side by side, and Latin words from the tail: no one script holds them
        text.extend([98304; 5]);
        assert_eq!(s.ids(&text), None);
        assert_eq!(s.ids(&[98310; 40]), None);
        assert_eq!(s.ids(&[98305; 8]), None, "too little text to tell");
    }
}

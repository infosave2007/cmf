//! Live inputs to the R97 field. Use the backbone, never a tool response
//! or the average φ used to pick a skill: here each word needs its own rows.
use anyhow::{Result, ensure};
use unicode_categories::UnicodeCategories;

const WIDTH: usize = 768;
const LAYER: usize = 7;

// Byte ranges of Python's \w+(?:[.-]\w+)*. Do not lowercase or normalize:
// the BPE offsets refer to exactly the same UTF-8 string.
pub(crate) fn spans(text: &str) -> Vec<(usize, usize)> {
    let word = |c: char| c == '_' || c.is_letter() || c.is_number();
    let mut chars = text.char_indices().peekable();
    let mut out = Vec::new();
    while let Some((start, c)) = chars.next() {
        if !word(c) {
            continue;
        }
        let mut end = start + c.len_utf8();
        while let Some(&(i, c)) = chars.peek() {
            if word(c) {
                end = i + c.len_utf8();
                chars.next();
            } else if matches!(c, '.' | '-') {
                chars.next();
                if !chars.peek().is_some_and(|&(_, next)| word(next)) {
                    break;
                }
            } else {
                break;
            }
        }
        out.push((start, end));
    }
    out
}

fn rms(row: &mut [f32]) -> Result<()> {
    // RMS = 1, not unit length; the field centers the decoded words later.
    let scale = (WIDTH as f32 / row.iter().map(|x| x * x).sum::<f32>()).sqrt();
    ensure!(scale.is_finite() && scale > 0., "invalid field row");
    for x in row {
        *x *= scale;
    }
    Ok(())
}

fn pack(rows: &mut [f32], tokens: &[(usize, usize)], words: &[(usize, usize)]) -> Result<Vec<u8>> {
    ensure!(rows.len() == tokens.len() * WIDTH, "bad field dimensions");
    for row in rows.chunks_exact_mut(WIDTH) {
        rms(row)?;
    }
    let mut out = Vec::with_capacity(4 + words.len() * (4 + WIDTH));
    out.extend((words.len() as u32).to_le_bytes());
    let mut v = [0f32; WIDTH];
    for &(a, b) in words {
        // Include every token intersecting the word, including split UTF-8
        // characters and tokens which also carry surrounding punctuation.
        let i = tokens.partition_point(|&(_, hi)| hi <= a);
        let j = tokens.partition_point(|&(lo, _)| lo < b);
        ensure!(i < j, "unmapped field word");
        v.fill(0.);
        for row in rows[i * WIDTH..j * WIDTH].chunks_exact(WIDTH) {
            for (sum, x) in v.iter_mut().zip(row) {
                *sum += x;
            }
        }
        for (sum, last) in v.iter_mut().zip(&rows[(j - 1) * WIDTH..j * WIDTH]) {
            *sum = (*sum / (j - i) as f32 + last) * 0.5;
        }
        rms(&mut v)?;
        let gain = v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.;
        ensure!(gain > 0. && gain < 1., "invalid field gain");
        out.extend(gain.to_le_bytes());
        out.extend(v.iter().map(|x| (x / gain).round() as i8 as u8));
    }
    Ok(out)
}

/// Longest question the field reads.
const MAX_BYTES: usize = 2048;
const MAX_WORDS: usize = 64;
const MAX_TOKENS: usize = 240;

/// Whether the question is short enough for [`packet`].
pub fn fits(p: &crate::Pipeline, text: &str) -> bool {
    text.len() <= MAX_BYTES
        && spans(text).len() <= MAX_WORDS
        && p.tokenizer.encode_plain(text).len() <= MAX_TOKENS
}

/// Extract one R97 packet: count (u32 LE), then gain (f32 LE) and 768
/// signed bytes per word. Run on a dedicated base pipeline: like a φ probe,
/// this starts at position zero and discards sequence state after use.
pub fn packet(p: &mut crate::Pipeline, text: &str) -> Result<Vec<u8>> {
    ensure!(
        p.hidden_size == WIDTH && p.num_layers == 16 && p.active_skill().is_none(),
        "field needs the unoverlaid Embryo-340M backbone"
    );
    ensure!(
        text.len() <= MAX_BYTES && !text.contains(['<', '>', '\r', '\n', '\0']),
        "expected a single plain-text field query"
    );
    let words = spans(text);
    ensure!(
        (1..=MAX_WORDS).contains(&words.len()),
        "expected 1..{MAX_WORDS} words"
    );
    let q = p.tokenizer.encode_plain(text);
    ensure!(
        (1..=MAX_TOKENS).contains(&q.len()),
        "expected 1..{MAX_TOKENS} tokens"
    );
    let mut offsets = Vec::with_capacity(q.len());
    let mut pos = 0;
    for &id in &q {
        let bytes = p.tokenizer.token_bytes(id);
        let end = pos + bytes.len();
        ensure!(
            !bytes.is_empty() && text.as_bytes().get(pos..end) == Some(bytes.as_slice()),
            "field tokenizer mismatch at byte {pos}"
        );
        offsets.push((pos, end));
        pos = end;
    }
    ensure!(pos == text.len(), "incomplete field tokenization");
    let spec =
        crate::router::cmf_im_v1_phi_spec(&p.tokenizer, LAYER).map_err(anyhow::Error::msg)?;
    let (ids, span) = crate::router::phi_span_ids(&spec, &q);
    ensure!(
        span.end <= p.kv_cache.max_seq_len,
        "field context too short"
    );

    // R97 was calibrated on CPU. Do not switch the rest of the app's
    // backend. The assistant suffix cannot affect these causal rows.
    drop(p.take_probe_prefix());
    p.reset_session();
    let rows = crate::gpu::cpu_scope(|| -> Result<Vec<f32>> {
        let mut all = Vec::with_capacity(span.end * WIDTH);
        let chunk = p.prefill_chunk().max(1);
        for (i, ids) in ids[..span.end].chunks(chunk).enumerate() {
            let batch = p
                .prefill_span_ids(ids, i * chunk, LAYER, None)
                .map_err(anyhow::Error::msg)?;
            ensure!(batch.len() == ids.len() * WIDTH, "incomplete field prefill");
            all.extend(batch);
        }
        Ok(all)
    });
    p.reset_session();
    let mut rows = rows?;
    pack(&mut rows[span.start * WIDTH..], &offsets, &words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_word_ranges() {
        let text = "Что в A_1, 3.14, /диск-12? x--y. e\u{301}";
        let got: Vec<_> = spans(text).iter().map(|&(a, b)| &text[a..b]).collect();
        assert_eq!(got, ["Что", "в", "A_1", "3.14", "диск-12", "x", "y", "e"]);
    }

    #[test]
    fn intersecting_tokens_rms_mean_and_last() {
        let mut rows = vec![0.; WIDTH * 2];
        rows[0] = 10.;
        rows[WIDTH + 1] = -1.;
        let bytes = pack(&mut rows, &[(0, 2), (2, 6)], &[(1, 5)]).unwrap();
        assert_eq!(bytes.len(), WIDTH + 8);
        assert_eq!(&bytes[..4], &1u32.to_le_bytes());
        let gain = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert!((gain - (WIDTH as f32 / 10.).sqrt() * 3. / 127.).abs() < 1e-6);
        assert_eq!(&bytes[8..10], &[42, (-127i8) as u8]);
        assert!(bytes[10..].iter().all(|&x| x == 0));
    }

    #[test]
    fn rejects_bad_rows() {
        for x in [0., f32::NAN, f32::INFINITY] {
            assert!(pack(&mut [x; WIDTH], &[(0, 1)], &[(0, 1)]).is_err());
        }
    }
}

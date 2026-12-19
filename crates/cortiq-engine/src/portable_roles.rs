//! Quantity and operation heads for live text inference and fixed replay.
//! The live path never accesses examples or archived feature packets.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const N: usize = 864;
const ROW_BYTES: usize = 2 * N;
const ROWS: usize = 80;
const DECISIONS: &str = "d8cf8c50f48633268952a2b005e6a984f3b95fd353114d36b08e9a7629b78dbc";
pub(crate) type Weights = Box<[[f32; N]; 10]>;

pub(crate) fn asset(value: &Value, key: &str, len: usize, digest: &str) -> Result<Vec<u8>> {
    let encoded = value
        .get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing {key}"))?;
    ensure!(encoded.len() == 4 * len.div_ceil(3), "wrong size: {key}");
    let data = STANDARD.decode(encoded)?;
    ensure!(
        data.len() == len && format!("{:x}", Sha256::digest(&data)) == digest,
        "modified {key}"
    );
    Ok(data)
}

// The pinned files each contain one task, rank 8, one 10×864 target,
// and 7512 little-endian f32s after the length-prefixed JSON header.
fn weights(data: &[u8]) -> Result<Weights> {
    let (prefix, body) = data.split_at_checked(8).context("short FCD file")?;
    let len = usize::try_from(u64::from_le_bytes(prefix.try_into()?))?;
    let (header, payload) = body.split_at_checked(len).context("short FCD header")?;
    let h: Value = serde_json::from_slice(header)?;
    ensure!(
        h["format"] == "cmf-embryo-fcd-v1"
            && h["r"] == 8
            && h["k"] == 8
            && h["tasks"] == 1
            && h["targets"] == json!([{"name":"hermes.phi7.unit92","off":0,"rows":10,"cols":N}])
            && payload.len() == 7512 * 4,
        "unexpected FCD shape"
    );
    let values: Vec<_> = payload
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let (u, rest) = values.split_at(10 * 8);
    let (v, rest) = rest.split_at(8 * N);
    let (s, task) = rest.split_at(8 * 8 * 8);

    // Materialise all rows of U @ (S contracted with task) @ V.
    // Keep scalar f32 reduction order identical to the reference.
    let m: [f32; 64] = std::array::from_fn(|i| (0..8).map(|j| s[8 * i + j] * task[j]).sum());
    Ok(Box::new(std::array::from_fn(|row| {
        let proj: [f32; 8] =
            std::array::from_fn(|b| (0..8).map(|a| u[row * 8 + a] * m[a * 8 + b]).sum());
        std::array::from_fn(|col| (0..8).map(|b| proj[b] * v[b * N + col]).sum())
    })))
}

fn logits(w: &Weights, packet: &[u8]) -> Result<[f32; 10]> {
    ensure!(packet.len() == ROW_BYTES, "bad feature row length");
    let q: [i16; N] =
        std::array::from_fn(|i| i16::from_le_bytes([packet[2 * i], packet[2 * i + 1]]));
    ensure!(
        q[0] == 4096 && q.iter().all(|x| x.unsigned_abs() <= 20480),
        "bad Q12 feature"
    );
    let x = q.map(|x| f32::from(x) / 4096.0);
    Ok(std::array::from_fn(|i| {
        w[i].iter().zip(&x).map(|(a, b)| a * b).sum()
    }))
}

fn winner<const K: usize>(scores: [f64; K], labels: [&'static str; K]) -> Option<&'static str> {
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut winners = labels.into_iter().zip(scores).filter(|(_, x)| *x == best);
    let (winner, _) = winners.next()?;
    winners.next().is_none().then_some(winner)
}

pub(crate) type Pair = [Weights; 2];
pub(crate) fn roles(value: &Value) -> Result<Pair> {
    let w17 = weights(&asset(
        value,
        "unit17-0.fcd",
        30293,
        "b8c14526be98cfc6d9ea277940a05f423f03e026477fcedc32a3aa326ef9a05c",
    )?)?;
    let w18 = weights(&asset(
        value,
        "unit18-0.fcd",
        30293,
        "72da41a6181f1d77f58f85d2e8f2ac4f461c6cb23d4ccebfbf5cbe7c888ecfdf",
    )?)?;

    Ok([w17, w18])
}

pub(crate) fn operations(value: &Value) -> Result<Pair> {
    Ok([
        weights(&asset(
            value,
            "contrast17.fcd",
            30293,
            "a22a09e19b7bc2a750ec10e199982266d343ea919bc5fba774af0bf7ad5358a5",
        )?)?,
        weights(&asset(
            value,
            "contrast18.fcd",
            30293,
            "8b36a92e1b180cbad7c7dce1a87887201bc02e4736f4d80baddd6dd867258f5f",
        )?)?,
    ])
}

pub(crate) fn votes(pair: &Pair, packet: &[u8], op: bool) -> Result<[Option<&'static str>; 3]> {
    let a = logits(&pair[0], packet)?.map(f64::from);
    let b = logits(&pair[1], packet)?.map(f64::from);
    let joint = std::array::from_fn(|i| a[i] + b[i]);
    let choose = |s: [f64; 10]| {
        if op {
            winner(
                std::array::from_fn(|i| s[i]),
                ["sum", "min", "max", "argmin", "argmax", "other"],
            )
        } else {
            winner(
                std::array::from_fn(|i| s[i + 6]),
                ["a", "b", "mul", "other"],
            )
        }
    };
    Ok([choose(joint), choose(a), choose(b)])
}

pub fn replay(value: &Value) -> Result<Value> {
    let heads = roles(value)?;
    let inputs = asset(
        value,
        "features.q12",
        ROWS * ROW_BYTES,
        "d30a1705380d016e5ad0da21ffd11f2e1a2047c41fc447cd9777c4cbf33f9811",
    )?;
    let mut votes = Vec::with_capacity(ROWS);
    for row in inputs.chunks_exact(ROW_BYTES) {
        votes.push(self::votes(&heads, row, false)?);
    }
    let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&votes)?));
    ensure!(digest == DECISIONS, "quantity decisions diverged: {digest}");

    // Load labels only after scoring. Compare every decision, not just accuracy.
    let examples: Vec<Value> = serde_json::from_slice(&asset(
        value,
        "examples.json",
        28067,
        "a59ec3a87555d6dec62796fde027748ab62369d754d0a36402cefc767dd46c66",
    )?)?;
    ensure!(examples.len() == votes.len(), "quantity labels misaligned");
    let mut correct = [0usize; 3];
    for (row, vote) in examples.iter().zip(&votes) {
        let expected = row["expected"].as_str().context("missing quantity label")?;
        for (n, choice) in correct.iter_mut().zip(vote) {
            *n += usize::from(*choice == Some(expected));
        }
    }
    Ok(json!({
        "mode":"fixed_features_topic_given", "total":votes.len(), "correct":correct[0],
        "seed_correct":&correct[1..], "seed_agreement":votes.iter().filter(|v| v[1]==v[2]).count(),
        "decisions":votes.len()*3, "decisions_sha256":digest
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_corrupt_and_oversized_assets() {
        assert!(replay(&Value::Null).is_err());
        assert!(asset(&json!({"x":"AA=="}), "x", 1, "bad hash").is_err());
        assert!(asset(&json!({"x":"AAAAAA=="}), "x", 1, "").is_err());
        assert!(weights(&u64::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn invalid_packet_and_ties() {
        let w = Box::new([[0f32; N]; 10]);
        let choose = |s| winner(s, ["a", "b", "mul", "other"]);
        let mut row = [0u8; ROW_BYTES];
        assert!(logits(&w, &[]).is_err());
        assert!(logits(&w, &row).is_err());
        row[..2].copy_from_slice(&4096i16.to_le_bytes());
        assert_eq!(logits(&w, &row).unwrap(), [0.; 10]);
        row[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
        assert!(logits(&w, &row).is_err());
        assert_eq!(choose([2., 3., 4., 1.]), Some("mul"));
        assert_eq!(choose([0., 3., 0., 3.]), None);
    }
}

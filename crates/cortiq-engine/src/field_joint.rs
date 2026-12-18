//! R61 joint operation/operand scores for the live field projection.
//! The two single-task FCDs consume *uncentered* quantized word activations,
//! before the field projector subtracts its mean and normalizes each word.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const H: usize = 768;
const COLS: usize = H + 1; // Last column is the bias.
const N: usize = 28;
const R: usize = 20;
const K: usize = 8;
const FACTORS: usize = N * R + R * COLS + R * R * K + K;
const TEMPERATURE: f32 = 0.75;

pub(crate) struct Joint([Vec<f32>; 2]);

impl Joint {
    /// In seed order (17, 18). Both slices are embedded CMF assets.
    pub(crate) fn load(a: &[u8], b: &[u8]) -> Result<Self> {
        Ok(Self([weights(a)?, weights(b)?]))
    }

    /// Packet: LE word count, then one LE f32 scale and 768 signed codes per word.
    pub(crate) fn score(&self, packet: &[u8]) -> Result<[[f64; 32]; 2]> {
        let (prefix, words) = packet.split_at_checked(4).context("short R61 frame")?;
        let count = u32::from_le_bytes(prefix.try_into()?) as usize;
        ensure!(
            (1..=64).contains(&count) && words.len() == count * (4 + H),
            "invalid R61 word count"
        );
        let mut rows = Vec::with_capacity(count);
        for word in words.as_chunks::<{ 4 + H }>().0 {
            let scale = f32::from_le_bytes(word[..4].try_into()?);
            ensure!(
                0.0 < scale && scale < 1.0 && !word[4..].contains(&128),
                "invalid R61 word quantization"
            );
            let x = std::array::from_fn(|i| f32::from(word[4 + i] as i8) * scale);
            let power = x.iter().map(|v| v * v).sum::<f32>() / H as f32;
            ensure!((power - 1.).abs() < 0.05, "invalid R61 word power");
            rows.push(self.0.each_ref().map(|w| logits(w, &x)));
        }
        let scores: [[f32; 32]; 2] = std::array::from_fn(|seed| {
            // Log-mean-exp pools positive and negative evidence independently.
            let pooled: [f32; N] = std::array::from_fn(|j| {
                let values = rows.iter().map(|row| row[seed][j]);
                let peak = values.clone().fold(f32::NEG_INFINITY, f32::max);
                let total = values
                    .map(|v| ((v - peak) / TEMPERATURE).exp())
                    .sum::<f32>();
                peak + TEMPERATURE * (total / count as f32).ln()
            });
            collapse(pooled)
        });
        ensure!(
            scores.iter().flatten().all(|v| v.abs() < 2000.),
            "invalid R61 scores"
        );
        // R61 handed scores to the f64 field projector as decimal JSON.
        // Direct widening instead can change a margin at a Q12 rounding tie.
        Ok(serde_json::from_slice(&serde_json::to_vec(&scores)?)?)
    }
}

// U @ (S contracted with task) @ V, with zero base. Bound all dimensions
// before allocating and match cortiq-embryo's scalar f32 reduction order.
fn weights(data: &[u8]) -> Result<Vec<f32>> {
    let (prefix, body) = data.split_at_checked(8).context("short R61 FCD")?;
    let len = usize::try_from(u64::from_le_bytes(prefix.try_into()?))?;
    ensure!(
        len <= 4096 && body.len() == len + FACTORS * 4,
        "invalid R61 FCD length"
    );
    let (header, payload) = body.split_at(len);
    let h: Value = serde_json::from_slice(header)?;
    ensure!(
        h["format"] == "cmf-embryo-fcd-v1"
            && h["r"] == R
            && h["k"] == K
            && h["tasks"] == 1
            && h["targets"]
                == json!([{"name":"hermes.phi7.contract61","off":0,"rows":N,"cols":COLS}]),
        "unexpected R61 FCD shape"
    );
    let values: Vec<_> = payload
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite R61 factors"
    );
    let (u, rest) = values.split_at(N * R);
    let (v, rest) = rest.split_at(R * COLS);
    let (s, task) = rest.split_at(R * R * K);
    let m: [f32; R * R] = std::array::from_fn(|i| (0..K).map(|j| s[i * K + j] * task[j]).sum());
    let mut w = vec![0.; N * COLS];
    for (row, dst) in w.as_chunks_mut::<COLS>().0.iter_mut().enumerate() {
        for (b, src) in v.as_chunks::<COLS>().0.iter().enumerate() {
            let p: f32 = (0..R).map(|a| u[row * R + a] * m[a * R + b]).sum();
            for (x, y) in dst.iter_mut().zip(src) {
                *x += p * y;
            }
        }
    }
    ensure!(w.iter().all(|v| v.abs() < 100.), "invalid R61 weights");
    Ok(w)
}

fn logits(weights: &[f32], x: &[f32; H]) -> [f32; N] {
    // The original scorer accumulates in eight lanes, then adds the bias.
    std::array::from_fn(|j| {
        let row = &weights[j * COLS..(j + 1) * COLS];
        let mut lanes = [0.; 8];
        for (a, b) in x.as_chunks::<8>().0.iter().zip(row.as_chunks::<8>().0) {
            for k in 0..8 {
                lanes[k] += a[k] * b[k];
            }
        }
        row[H] + lanes.iter().sum::<f32>()
    })
}

fn collapse(pooled: [f32; N]) -> [f32; 32] {
    // Six operations × five roles, then count × {order, equality}.
    let evidence = |i: usize| pooled[i] - pooled[i + N / 2];
    std::array::from_fn(|k| {
        let (op, arg) = if k < 30 {
            (k / 5, 7 + k % 5)
        } else {
            (6, 12 + k - 30)
        };
        evidence(op) + evidence(arg)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_factor(channel: usize) -> Vec<u8> {
        let meta = json!({
            "format": "cmf-embryo-fcd-v1", "r": 20, "k": 8, "tasks": 1,
            "targets": [{"name":"hermes.phi7.contract61","off":0,"rows":28,"cols":769}]
        });
        let header = serde_json::to_vec(&meta).unwrap();
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        let mut factors = vec![0f32; FACTORS];
        factors[channel * R] = 1.; // U
        factors[N * R] = 2.; // V: first feature
        factors[N * R + H] = 1.; // V: bias
        factors[N * R + R * COLS] = 1.; // S
        factors[FACTORS - K] = 1.; // task
        data.extend(factors.into_iter().flat_map(f32::to_le_bytes));
        data
    }

    fn packet(codes: &[i8]) -> Vec<u8> {
        let mut data = (codes.len() as u32).to_le_bytes().to_vec();
        for &code in codes {
            data.extend(0.5f32.to_le_bytes());
            data.extend([code as u8; H]);
        }
        data
    }

    #[test]
    fn signed_evidence_and_count_roles() -> Result<()> {
        // Positive operation 1, and negative evidence for count/equality.
        let joint = Joint::load(&single_factor(1), &single_factor(27))?;
        let [a, b] = joint.score(&packet(&[2]))?;
        assert_eq!(
            a,
            std::array::from_fn(|i| if (5..10).contains(&i) { 3. } else { 0. })
        );
        assert_eq!(b, std::array::from_fn(|i| if i == 31 { -3. } else { 0. }));
        let [a, b] = joint.score(&packet(&[-2, 2]))?;
        let expected = 3. + 0.75 * ((1. + (-4f64 / 0.75).exp()) / 2.).ln();
        assert!((a[5] - expected).abs() < 1e-6);
        assert_eq!(a[5], -b[31]);
        Ok(())
    }

    #[test]
    fn rejects_invalid_factors_and_frames() -> Result<()> {
        assert!(weights(&u64::MAX.to_le_bytes()).is_err());
        let mut blob = single_factor(0);
        let joint = Joint::load(&blob, &blob)?;
        let start = blob.len() - 4;
        blob[start..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(weights(&blob).is_err());
        assert!(weights(&blob[..start]).is_err());
        for bad in [packet(&[]), packet(&[0]), packet(&[-128]), packet(&[2; 65])] {
            assert!(joint.score(&bad).is_err());
        }
        let mut trailing = packet(&[2]);
        trailing.push(1);
        assert!(joint.score(&trailing).is_err());
        Ok(())
    }
}

//! Portable R95 operation and R97 role projections. Input words
//! are dequantized but not yet centered. No question IDs or cached features.
use anyhow::{Context, Result, ensure};

const DIM: usize = 768;
const WIDTH: usize = 864;
type Frame = Vec<Vec<f64>>;

/// Decode one R59 packet (little-endian word count, then Q8 rows).
/// The containing archive's record index is not part of the packet.
pub fn decode(packet: &[u8]) -> Result<Vec<Vec<f32>>> {
    let (header, rows) = packet
        .split_first_chunk::<4>()
        .context("short field packet")?;
    let n = u32::from_le_bytes(*header) as usize;
    ensure!(
        (1..=64).contains(&n) && rows.len() == n * (4 + DIM),
        "invalid field packet size"
    );
    rows.as_chunks::<{ 4 + DIM }>()
        .0
        .iter()
        .map(|bytes| {
            let (raw, codes) = bytes.split_first_chunk::<4>().context("short field row")?;
            let scale = f32::from_le_bytes(*raw);
            ensure!(
                scale > 0. && scale < 1. && !codes.contains(&128),
                "invalid field quantization"
            );
            let row: Vec<_> = codes.iter().map(|&x| f32::from(x as i8) * scale).collect();
            check_word(&row)?;
            Ok(row)
        })
        .collect()
}

fn check_word(row: &[f32]) -> Result<()> {
    ensure!(row.len() == DIM, "invalid field word width");
    let power = sum(row.iter().map(|&x| f64::from(x).powi(2))) / DIM as f64;
    ensure!((power - 1.).abs() <= 0.05, "invalid field word scale");
    Ok(())
}

/// R61: two seeds, each with 6 operations × 5 arguments followed by
/// the two count arguments. Compare each axis value to its strongest rival.
pub fn margins(joint: &[[f64; 32]; 2]) -> Result<[f64; 28]> {
    fn lse(values: &[f64]) -> f64 {
        let peak = max(values);
        peak + sum(values.iter().map(|x| (x - peak).exp())).ln()
    }
    let mut result = [0.; 28];
    for (row, out) in joint.iter().zip(result.as_chunks_mut::<14>().0) {
        ensure!(row.iter().all(|x| x.abs() < 2000.), "invalid R61 score");
        let ops: [f64; 7] = std::array::from_fn(|i| lse(&row[5 * i..(5 * i + 5).min(32)]));
        let args: [f64; 7] = std::array::from_fn(|i| {
            if i < 5 {
                let column: [f64; 6] = std::array::from_fn(|k| row[5 * k + i]);
                lse(&column)
            } else {
                row[30 + i - 5]
            }
        });
        for (values, dest) in [ops, args].iter().zip(out.as_chunks_mut::<7>().0) {
            for (i, &score) in values.iter().enumerate() {
                let rival = max(&values[..i]).max(max(&values[i + 1..]));
                dest[i] = ((score - rival) / 12.).tanh();
            }
        }
    }
    Ok(result)
}

fn max(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

// Compensated summation for pooling, weighted means and softmax.
fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let mut total: f64 = 0.;
    let mut carry = 0.;
    for x in xs {
        let next = total + x;
        carry += if total.abs() >= x.abs() {
            (total - next) + x
        } else {
            (x - next) + total
        };
        total = next;
    }
    total + carry
}

// Preserve the projection's reduction order, in particular for glossary ties.
fn reduce([a, b, c, d, e, f, g, h]: [f64; 8]) -> f64 {
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

fn mean(xs: &[f64]) -> f64 {
    let mut lanes = [0.; 8];
    let (groups, remainder) = xs.as_chunks::<8>();
    for group in groups {
        for (lane, x) in lanes.iter_mut().zip(group) {
            *lane += x;
        }
    }
    remainder.iter().fold(reduce(lanes), |s, x| s + x) / xs.len() as f64
}

fn unit(mut row: Vec<f64>, minimum: f64) -> Result<Vec<f64>> {
    let mut blocks = [0.; 8];
    for (block, values) in blocks.iter_mut().zip(row.as_chunks::<96>().0) {
        let mut lanes = [0.; 8];
        for (i, x) in values.iter().enumerate() {
            lanes[i % 8] += x * x;
        }
        *block = reduce(lanes);
    }
    let norm = reduce(blocks).sqrt();
    ensure!(norm.is_finite() && norm > minimum, "degenerate field frame");
    for x in &mut row {
        *x /= norm;
    }
    Ok(row)
}

pub(crate) fn frame(words: &[Vec<f32>], center: &[f32], limit: usize) -> Result<Frame> {
    ensure!(
        (1..=limit).contains(&words.len()),
        "invalid field word count"
    );
    words
        .iter()
        .map(|row| {
            check_word(row)?;
            unit(
                row.iter()
                    .zip(center)
                    .map(|(&x, &mu)| f64::from(x) - f64::from(mu))
                    .collect(),
                1e-8,
            )
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum(a.iter().zip(b).map(|(x, y)| x * y))
}

fn min(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

fn precise_mean(xs: &[f64]) -> f64 {
    sum(xs.iter().copied()) / xs.len() as f64
}

fn softmax(xs: &[f64], scale: f64) -> Vec<f64> {
    let peak = max(xs);
    let mut weights: Vec<_> = xs.iter().map(|v| (scale * (v - peak)).exp()).collect();
    let mass = sum(weights.iter().copied());
    for w in &mut weights {
        *w /= mass;
    }
    weights
}

fn cumulative(a: &[f64], b: &[f64]) -> f64 {
    let mut prefix = 0.;
    sum(a.iter().zip(b).map(|(h, k)| {
        prefix += k;
        h * prefix
    }))
}

#[derive(Clone, Copy)]
enum Projection {
    Contrast,
    Field,
}

struct Glossary {
    fields: [Frame; 4],
    sims: [Frame; 4],
    peaks: [Vec<f64>; 4],
    coverage: f64,
}

impl Glossary {
    fn new(
        q: &Frame,
        labels: &[Vec<Vec<f32>>; 4],
        center: &[f32],
        kind: Projection,
    ) -> Result<Self> {
        let [entity, a, b, mul] = labels;
        let fields = [
            frame(entity, center, 12)?,
            frame(a, center, 12)?,
            frame(b, center, 12)?,
            frame(mul, center, 12)?,
        ];
        let sims: [Frame; 4] = fields.each_ref().map(|field| {
            q.iter()
                .map(|x| field.iter().map(|y| dot(x, y)).collect())
                .collect()
        });
        let peaks: [Vec<f64>; 4] = sims
            .each_ref()
            .map(|s| s.iter().map(|row| max(row)).collect());
        let best_per_field = peaks.each_ref().map(|p| max(p));
        let best_per_word: Vec<_> = (0..q.len())
            .map(|i| max(&peaks.each_ref().map(|p| p[i])))
            .collect();
        let coverage = match kind {
            Projection::Field => mean(&best_per_field) + mean(&best_per_word),
            Projection::Contrast => precise_mean(&best_per_field) + precise_mean(&best_per_word),
        };
        Ok(Self {
            fields,
            sims,
            peaks,
            coverage,
        })
    }

    // Discount matches that other fields of the same tool also explain.
    fn distinct(&self, own: usize, rivals: &[usize], discount: f64) -> Vec<f64> {
        let shared: Vec<_> = self.fields[own]
            .iter()
            .map(|x| {
                rivals
                    .iter()
                    .flat_map(|&r| &self.fields[r])
                    .map(|y| dot(x, y))
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        self.sims[own]
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&shared)
                    .map(|(v, s)| v - discount * s)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    }

    // The original R94 contrast head uses the same pooled query, but
    // measures the rate relative to other columns rather than all nouns.
    fn shape(&self, out: &mut Vec<f64>) {
        let [entity, a, b, mul] = &self.peaks;
        let n = entity.len();
        let rate = self.distinct(2, &[0, 1, 3], 1.);
        let adj: Vec<_> = (0..n).map(|i| b[i] - a[i].max(mul[i])).collect();
        let peaks = [entity, a, mul, &rate, &adj];
        let positions: Vec<_> = (0..n)
            .map(|i| (2 * i) as f64 / (n - 1).max(1) as f64 - 1.)
            .collect();
        let focus = peaks.map(|x| softmax(x, 14.));
        for (x, f) in peaks.into_iter().zip(&focus) {
            let peak = max(x);
            let avg = precise_mean(x);
            let var = sum(x.iter().map(|v| (v - avg).powi(2))) / n as f64;
            out.extend([
                avg,
                peak,
                var.sqrt(),
                dot(f, &positions),
                dot(f, x),
                (6. * (peak - avg)).tanh(),
                // Equal title words are exact ties: use the same portable dot
                // product for single- and multi-word fields (unlike GEMV/GEMM).
                x.iter().filter(|&&v| v > 0.).count() as f64 / n as f64,
                sum(x.iter().map(|v| v.abs())) / n as f64,
            ]);
        }
        for (i, j) in [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4)] {
            let (u, v) = (peaks[i], peaks[j]);
            let delta: Vec<_> = u.iter().zip(v).map(|(x, y)| x - y).collect();
            let (high, low) = (max(&delta), min(&delta));
            out.extend([
                (10. * (max(u) - max(v))).tanh(),
                (10. * (high + low)).tanh(),
                high.max(-low),
            ]);
        }
        for sim in &self.sims {
            let reverse: Vec<_> = (0..sim[0].len())
                .map(|i| {
                    sim.iter()
                        .map(|row| row[i])
                        .fold(f64::NEG_INFINITY, f64::max)
                })
                .collect();
            out.extend([precise_mean(&reverse), min(&reverse)]);
        }
        for (i, j) in [(1, 2), (2, 3)] {
            let (x, y) = (&focus[i], &focus[j]);
            out.extend([cumulative(x, y) - cumulative(y, x), dot(x, y)]);
        }
    }

    // Exactly 67 profile coordinates in the order used in R96 training.
    fn profile(&self, out: &mut Vec<f64>) {
        let [entity, a, b, mul] = &self.peaks;
        let n = entity.len();
        let ca = (0..n).map(|i| a[i] - mul[i].max(entity[i])).collect();
        let cm = (0..n).map(|i| mul[i] - a[i].max(entity[i])).collect();
        let cb = (0..n)
            .map(|i| b[i] - entity[i].max(a[i]).max(mul[i]))
            .collect();
        let groups = [
            self.distinct(1, &[0, 3], 0.65),
            self.distinct(3, &[0, 1], 0.65),
            self.distinct(2, &[0, 1, 3], 0.65),
            ca,
            cm,
            cb,
        ];
        let focus = groups.each_ref().map(|xs| softmax(xs, 12.));
        let positions: Vec<_> = (0..n).map(|i| i as f64 / (n - 1).max(1) as f64).collect();
        for (x, h) in groups.iter().zip(&focus) {
            let hi = max(x);
            let avg = mean(x);
            out.extend([
                hi,
                avg,
                dot(h, x),
                dot(h, &positions),
                (6. * hi).tanh(),
                (8. * (hi - avg - 0.2)).tanh(),
            ]);
        }
        for (i, j) in [(0, 1), (0, 2), (1, 2), (3, 4), (5, 3)] {
            let (x, y, u, v) = (&groups[i], &groups[j], &focus[i], &focus[j]);
            out.extend([
                (6. * (max(x) - max(y))).tanh(),
                cumulative(u, v) - cumulative(v, u),
                dot(u, v),
                sum((0..n).map(|k| u[k] * (x[k] - y[k]))),
            ]);
        }
        for u in &focus[..2] {
            for offset in [-2, -1, 1, 2] {
                out.push(sum(u.iter().enumerate().filter_map(|(i, h)| {
                    let k = i.checked_add_signed(offset)?;
                    groups[5].get(k).map(|x| h * x)
                })));
            }
        }
        for (i, j) in [(3, 4), (3, 5), (4, 5)] {
            out.push((7. * (max(&groups[i]) - max(&groups[j]))).tanh());
        }
    }
}

/// Score one whole bilingual schema. Keep a separate noun anchor so that
/// a ubiquitous rate word ("per") cannot on its own establish relevance.
pub fn affinity(
    words: &[Vec<f32>],
    labels: &[[Vec<Vec<f32>>; 4]; 2],
    center: &[f32],
) -> Result<(f64, f64)> {
    ensure!(center.len() == DIM, "invalid field center");
    let q = frame(words, center, 64)?;
    let ru = Glossary::new(&q, &labels[0], center, Projection::Field)?;
    let en = Glossary::new(&q, &labels[1], center, Projection::Field)?;
    let g = if en.coverage > ru.coverage { en } else { ru };
    let anchor = max(&[max(&g.peaks[0]), max(&g.peaks[1]), max(&g.peaks[3])]);
    Ok((g.coverage, anchor))
}

/// Project live query words using RU then EN labels (entity, a, b, mul)
/// and both seeds' R61 margins. Returns 864 signed Q12 coordinates.
pub fn project(
    words: &[Vec<f32>],
    margins: &[f64],
    labels: &[[Vec<Vec<f32>>; 4]; 2],
    center: &[f32],
) -> Result<Vec<i16>> {
    encode(words, margins, labels, center, Projection::Field)
}

/// Project the same inputs for the R95 operation and argument heads.
pub fn contrast(
    words: &[Vec<f32>],
    margins: &[f64],
    labels: &[[Vec<Vec<f32>>; 4]; 2],
    center: &[f32],
) -> Result<Vec<i16>> {
    encode(words, margins, labels, center, Projection::Contrast)
}

fn encode(
    words: &[Vec<f32>],
    margins: &[f64],
    labels: &[[Vec<Vec<f32>>; 4]; 2],
    center: &[f32],
    kind: Projection,
) -> Result<Vec<i16>> {
    ensure!(
        center.len() == DIM && center.iter().all(|x| x.is_finite()),
        "invalid field center"
    );
    ensure!(
        margins.len() == 28 && margins.iter().all(|x| x.abs() <= 1.),
        "invalid R61 margins"
    );
    let q = frame(words, center, 64)?;
    let ru = Glossary::new(&q, &labels[0], center, kind)?;
    let en = Glossary::new(&q, &labels[1], center, kind)?;
    let glossary = if en.coverage > ru.coverage { en } else { ru };
    let [entity, a, _, mul] = &glossary.peaks;
    let weights: Vec<_> = (0..q.len())
        .map(|i| {
            let noun = entity[i].max(a[i]).max(mul[i]);
            0.25 + 1. / (1. + (12. * (noun - 0.45)).exp())
        })
        .collect();

    let pooled = unit(
        (0..DIM).map(|i| sum(q.iter().map(|r| r[i]))).collect(),
        1e-10,
    )?;
    let context = unit(
        (0..DIM)
            .map(|i| sum(q.iter().zip(&weights).map(|(r, w)| r[i] * w)))
            .collect(),
        1e-10,
    )?;
    let mut values = Vec::with_capacity(WIDTH);
    values.push(1.);
    values.extend(pooled.iter().zip(context).map(|(x, y)| 2. * (x + y)));
    values.extend_from_slice(margins);
    match kind {
        Projection::Field => glossary.profile(&mut values),
        Projection::Contrast => glossary.shape(&mut values),
    }
    ensure!(
        values.len() == WIDTH && values.iter().all(|x| x.abs() <= 5.),
        "invalid field vector"
    );
    Ok(values
        .into_iter()
        .map(|x| (x * 4096.).round_ties_even() as i16)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(axes: &[usize]) -> Vec<u8> {
        let mut bytes = (axes.len() as u32).to_le_bytes().to_vec();
        for axis in axes {
            bytes.extend(0.5f32.to_le_bytes());
            bytes.extend((0..DIM).map(|i| if i & (1 << axis) == 0 { 2 } else { 254 }));
        }
        bytes
    }

    #[test]
    fn reference_projection() {
        // Synthetic orthogonal words; expected coordinates from the R97
        // reference with zero center. Swap languages to also check selection.
        let words = decode(&packet(&[0, 1, 4, 2])).unwrap();
        let mut labels = std::array::from_fn(|lang| {
            std::array::from_fn(|i| decode(&packet(&[lang * 5 + i])).unwrap())
        });
        let scores = std::array::from_fn(|i| i as f64);
        let m = margins(&[scores, scores.map(|x| 31. - x)]).unwrap();
        let got = project(&words, &m, &labels, &[0.; DIM]).unwrap();
        assert_eq!(got.len(), WIDTH);
        assert_eq!(got[0], 4096);
        let block = [
            1084, 705, 705, 327, 378, 0, 0, -378, 1084, 705, 705, 327, 378, 0, 0, -378, 378, 0, 0,
            -378, -327, -705, -705, -1084, 378, 0, 0, -378, -327, -705, -705, -1084,
        ];
        for chunk in got[1..769].as_chunks::<32>().0 {
            assert_eq!(chunk, &block);
        }
        assert_eq!(
            &got[769..797],
            [
                -4004, -3887, -3631, -3099, -2116, -630, 630, -1891, -1612, -1315, -1001, -674,
                -341, 341, 1614, -1614, -2795, -3475, -3814, -3971, -4042, 341, -341, -676, -1003,
                -1317, -4041, -4050
            ]
        );
        assert_eq!(
            &got[797..],
            [
                4096, 1024, 4096, 1365, 4096, 4095, 0, 0, 0, 2048, 0, -3775, 4096, 1024, 4096,
                4096, 4096, 4095, 4096, 0, 4096, 1365, 4096, 4096, 0, -2048, 0, 3413, 0, 4029,
                4096, -1024, 4096, 4096, 4096, 4096, 4096, -1024, 1024, 4096, 0, -4096, 0, 4096,
                -4096, -3072, 1024, -1024, 4096, -4096, 0, 8192, 0, 4096, 0, 4096, 0, -4096, 0,
                4096, -2048, -2048, 0, 1024, 4096, 0, -4096
            ]
        );
        let old = contrast(&words, &m, &labels, &[0.; DIM]).unwrap();
        assert_eq!(&old[..797], &got[..797]);
        assert_eq!(
            &old[797..],
            [
                1024, 4096, 1774, -4096, 4096, 4095, 1024, 1024, 1024, 4096, 1774, -1365, 4096,
                4095, 1024, 1024, 0, 0, 0, 0, 0, 0, 0, 0, 1024, 4096, 1774, 4096, 4096, 4095, 1024,
                1024, 0, 4096, 2896, 4096, 4096, 4096, 1024, 2048, 4096, 4096, 4096, 0, 0, 4096,
                -4096, -4096, 4096, 0, 4096, 8192, -4096, 0, 4096, 4096, 4096, 4096, 4096, 4096,
                4096, 0, 0, -1024, 1024, -3072, 1024
            ]
        );
        labels.swap(0, 1);
        assert_eq!(got, project(&words, &m, &labels, &[0.; DIM]).unwrap());
    }

    #[test]
    fn rejects_malformed_inputs() {
        let mut bytes = packet(&[0]);
        assert!(decode(&[]).is_err());
        assert!(decode(&bytes[0..bytes.len() - 1]).is_err());
        assert!(decode(&u32::MAX.to_le_bytes()).is_err());
        bytes[8] = 128;
        assert!(decode(&bytes).is_err());
        bytes[8] = 2;
        bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode(&bytes).is_err());
        assert!(margins(&[[f64::NAN; 32]; 2]).is_err());
        let bad = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        let words = decode(&packet(&[0])).unwrap();
        assert!(project(&words, &[0.; 28], &bad, &[0.; DIM]).is_err());
        assert!(project(&words, &[0.; 28], &bad, &[0.; DIM - 1]).is_err());
        assert!(project(&words, &[0.; 27], &bad, &[0.; DIM]).is_err());
    }
}

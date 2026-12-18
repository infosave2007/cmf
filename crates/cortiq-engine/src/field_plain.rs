//! Does every word belong to a plain question about the whole table?
//!
//! A condition the table tool cannot apply ("electric vans", "in the first
//! two shops") always adds a word. A list of forbidden words cannot be
//! complete, so the check runs the other way: each word must be explained
//! by the topic's schema, by a word its confirmed lessons used, or by the
//! bank of carrier words of plain questions, compared as layer 7
//! activations. One unexplained word stops the call.
use crate::{field_guard as guard, field_project::frame, field_words::spans};
use anyhow::{Result, ensure};
use std::collections::HashSet;

const DIM: usize = 768;
/// Carrier words of a topic left out of the bank score at least 0.64 in 99 %
/// of plain questions.
const EXPLAINED: f64 = 0.45;

pub(crate) struct Plain(Vec<Vec<f64>>);

impl Plain {
    /// Rows of one f32 gain and 768 signed bytes, already centered.
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let (rows, rest) = bytes.as_chunks::<{ 4 + DIM }>();
        ensure!(!rows.is_empty() && rest.is_empty(), "invalid word bank");
        rows.iter()
            .map(|row| {
                let v: Vec<_> = row[4..].iter().map(|&x| f64::from(x as i8)).collect();
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                ensure!(norm > 0., "empty word bank row");
                Ok(v.into_iter().map(|x| x / norm).collect())
            })
            .collect::<Result<_>>()
            .map(Self)
    }

    /// The words of `text` nothing explains, in order. `rows` are its word
    /// vectors, `known` the stems of the schema and of accepted lessons, and
    /// the lesson words themselves.
    pub fn unexplained(
        &self,
        text: &str,
        rows: &[Vec<f32>],
        labels: &[[Vec<Vec<f32>>; 4]; 2],
        center: &[f32],
        known: &HashSet<String>,
    ) -> Result<Vec<String>> {
        let spans = spans(text);
        ensure!(spans.len() == rows.len(), "word count mismatch");
        let rows = frame(rows, center, 64)?;
        let labels = labels
            .iter()
            .flatten()
            .map(|l| frame(l, center, 12))
            .collect::<Result<Vec<_>>>()?;
        let mut out = Vec::new();
        for (&(a, b), row) in spans.iter().zip(&rows) {
            let word = text[a..b].to_lowercase();
            let stems = guard::tokens(&word);
            if known.contains(&word) || !stems.is_empty() && stems.iter().all(|s| known.contains(s))
            {
                continue;
            }
            let near = self
                .0
                .iter()
                .chain(labels.iter().flatten())
                .any(|v| v.iter().zip(row).map(|(x, y)| x * y).sum::<f64>() >= EXPLAINED);
            if !near && !out.contains(&word) {
                out.push(word);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(i: usize) -> Vec<f32> {
        let mut v = vec![0.; DIM];
        v[i] = (DIM as f32).sqrt();
        v
    }

    #[test]
    fn only_explained_words_pass() {
        let mut bytes = 1f32.to_le_bytes().to_vec();
        bytes.extend((0..DIM).map(|i| if i == 0 { 127 } else { 0 }));
        let bank = Plain::read(&bytes).unwrap();
        // Labels sit on axis 1, carriers on axis 0, everything else is new.
        let labels = [0, 1].map(|_| [0, 1, 2, 3].map(|_| vec![axis(1)]));
        let center = vec![0.; DIM];
        let known = HashSet::from(["van".to_owned(), "by".to_owned()]);
        let ask = |text: &str, axes: &[usize]| {
            let rows: Vec<_> = axes.iter().map(|&i| axis(i)).collect();
            bank.unexplained(text, &rows, &labels, &center, &known)
        };
        assert!(
            ask("Which company has vans", &[0, 1, 0, 5])
                .unwrap()
                .is_empty()
        );
        assert_eq!(ask("has Electric vans", &[0, 7, 5]).unwrap(), ["electric"]);
        assert!(ask("By company", &[9, 1]).unwrap().is_empty());
        assert_eq!(ask("of company of", &[9, 1, 9]).unwrap(), ["of"]);
        assert!(ask("has vans", &[0]).is_err());
        assert!(Plain::read(&bytes[1..]).is_err() && Plain::read(&[]).is_err());
    }
}

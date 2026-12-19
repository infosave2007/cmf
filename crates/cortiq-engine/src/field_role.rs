//! The DTG-MA role skill: which quantity does a table question ask about?
//!
//! A soft mask over the FFN neurons of every layer (the shared FFN and each
//! expert), one gain in (0, 1] per neuron. A gain scales a column of
//! `down_proj`, and the q8_2f format already keeps one factor per column, so
//! the skill runs on the backbone's own codes: no second copy of the weights,
//! nothing to load per request. The factors are put back after every question;
//! the backbone itself never changes. An f16 matrix has no such factor, so a
//! mapped one takes it beside its weights for the length of a question.
//!
//! The skill reads the schema's labels and the question and answers with one
//! letter. It never sees table values.
use crate::{
    Pipeline,
    field::{Labels, Schema},
    pipeline::{FfnKind, HostPrefix},
    qtensor::QTensor,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Mutex, PoisonError},
};

const LAYERS: usize = 16;
const EXPERTS: usize = 4;
const INTER: usize = 1536;
const GAINS: usize = LAYERS * (1 + EXPERTS) * INTER;
/// f16, little-endian: layer, then shared FFN and experts 0..4, then neuron.
pub(crate) const BYTES: usize = 2 * GAINS;
/// Longest frame the skill was trained on.
const MAX_IDS: usize = 128;
/// `A`, the first of the four answer letters, in the byte range of the vocabulary.
const FIRST: usize = 65;
/// Topics whose labels stay processed between questions, about 17 MB each.
const KEPT: usize = 4;

pub(crate) struct RoleSkill {
    gains: Vec<f32>,
    /// The state after a topic's labels, most recent first. The labels are two
    /// thirds of the prompt and the same for every question of the topic.
    kept: Mutex<Vec<HostPrefix>>,
}

/// The skill's answer. `p` is the share of the best role among the three,
/// `other` the share of "none of them" among all four letters.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct RoleVote {
    pub role: &'static str,
    pub p: f32,
    pub other: f32,
}

impl RoleVote {
    pub(crate) fn new(scores: [f32; 4]) -> Result<Self> {
        ensure!(scores.iter().all(|x| x.is_finite()), "bad role scores");
        let top = scores.iter().copied().fold(f32::MIN, f32::max);
        let e = scores.map(|x| (x - top).exp());
        let three = e[0] + e[1] + e[2];
        let best = (0..3).max_by(|&i, &j| e[i].total_cmp(&e[j])).unwrap();
        Ok(Self {
            role: ["a", "b", "mul"][best],
            p: if three > 0. { e[best] / three } else { 0. },
            other: e[3] / (three + e[3]),
        })
    }
}

/// The text the skill was trained on: the labels, then the question.
fn frame(schema: &Schema, question: &str) -> (String, String) {
    let ru = question
        .chars()
        .any(|c| matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё'));
    let Labels { entity, a, b, mul } = if ru { &schema.ru } else { &schema.en };
    let (all, other) = if ru {
        ("все", "другое")
    } else {
        ("all", "other")
    };
    let labels = format!("{entity}\nA: {a}\nB: {b}\nC: {all} {mul}\nD: {other}");
    let text = format!("{labels}\n{question}");
    (labels, text)
}

impl RoleSkill {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() == BYTES, "wrong size of the role skill");
        let gains: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| cortiq_core::quant::f16_to_f32(u16::from_le_bytes(*b)))
            .collect();
        ensure!(
            gains.iter().all(|g| *g > 0. && *g <= 1.),
            "a gain is outside (0, 1]"
        );
        Ok(Self {
            gains,
            kept: Mutex::default(),
        })
    }

    /// `None` when the question does not fit the frame the skill knows.
    pub fn vote(
        &self,
        p: &mut Pipeline,
        schema: &Schema,
        question: &str,
    ) -> Result<Option<RoleVote>> {
        ensure!(
            p.num_layers == LAYERS && p.active_skill().is_none(),
            "the role skill needs the unoverlaid Embryo-340M backbone"
        );
        let (labels, text) = frame(schema, question);
        ensure!(
            !text.contains(['<', '>']) && !question.contains(['\n', '\r']),
            "reserved text in a question"
        );
        let head = p.tokenizer.encode("<|im_start|>user\n");
        let mut ids = head.clone();
        ids.extend(p.tokenizer.encode_plain(&text));
        ids.extend(p.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));
        if ids.len() > MAX_IDS {
            return Ok(None);
        }
        // The last token of the labels may merge with what follows them.
        let mut start = head;
        start.extend(p.tokenizer.encode_plain(&labels));
        start.pop();
        let plain = self.put_on(p)?;
        let run = catch_unwind(AssertUnwindSafe(|| {
            crate::gpu::cpu_scope(|| self.logits(p, &start, &ids))
        }));
        // Back to the plain backbone before anything can return or unwind.
        for (d, old) in downs(p)?.into_iter().zip(plain) {
            d.set_columns(old);
        }
        p.reset_session();
        let logits = run
            .unwrap_or_else(|e| resume_unwind(e))
            .map_err(anyhow::Error::msg)?;
        let s = logits.get(FIRST..FIRST + 4).context("short logits")?;
        RoleVote::new([s[0], s[1], s[2], s[3]]).map(Some)
    }

    /// Next-token logits of `ids` with the skill on. `start` is what every
    /// question of this topic begins with: computed once, then continued.
    fn logits(&self, p: &mut Pipeline, start: &[u32], ids: &[u32]) -> Result<Vec<f32>, String> {
        if !ids.starts_with(start) {
            return p.prompt_next_logits(ids, None);
        }
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        match kept.iter().position(|k| k.ids() == start) {
            Some(i) => kept[..=i].rotate_right(1),
            None => match p.host_prefix(start)? {
                Some(new) => {
                    kept.insert(0, new);
                    kept.truncate(KEPT);
                }
                None => return p.prompt_next_logits(ids, None),
            },
        }
        p.next_logits_after(&kept[0], ids)
    }

    /// Scale every `down_proj` column; returns the columns as they were.
    fn put_on(&self, p: &mut Pipeline) -> Result<Vec<Vec<f32>>> {
        let downs = downs(p)?;
        ensure!(
            downs
                .iter()
                .all(|d| d.cols() == INTER && d.columns().is_some()),
            "the role skill needs q8_2f or mapped f16 feed-forward weights"
        );
        Ok(downs
            .into_iter()
            .zip(self.gains.as_chunks::<INTER>().0)
            .map(|(d, g)| {
                let old = d.columns().unwrap_or_default().to_vec();
                // f16 weights have no factors of their own: the skill's alone.
                d.set_columns(match old.is_empty() {
                    true => g.to_vec(),
                    false => old.iter().zip(g).map(|(c, g)| c * g).collect(),
                });
                old
            })
            .collect())
    }
}

/// `down_proj` of every layer: the shared FFN, then the experts.
fn downs(p: &mut Pipeline) -> Result<Vec<&mut QTensor>> {
    let mut out = Vec::with_capacity(LAYERS * (1 + EXPERTS));
    for layer in &mut p.weights.layers {
        let FfnKind::Moe(m) = &mut layer.ffn else {
            anyhow::bail!("expected a mixture layer");
        };
        let (shared, gate) = m.shared.as_mut().context("no shared FFN")?;
        ensure!(
            gate.is_none() && m.experts.len() == EXPERTS,
            "unexpected mixture layout"
        );
        for d in std::iter::once(shared).chain(&mut m.experts) {
            ensure!(
                d.down_t.is_none() && d.segs.is_empty(),
                "unexpected feed-forward layout"
            );
            out.push(&mut d.down_proj);
        }
    }
    ensure!(
        out.len() == LAYERS * (1 + EXPERTS),
        "unexpected layer count"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_of_three_roles_and_of_other() {
        let v = RoleVote::new([0., 3., 1., 3.]).unwrap();
        assert_eq!(v.role, "b");
        assert!(v.p > 0.8 && v.p < 0.9 && v.other > 0.4 && v.other < 0.5);
        // "other" far ahead of all three: the shares stay finite.
        let v = RoleVote::new([-200., -210., -220., 5.]).unwrap();
        assert!(v.other > 0.99 && v.p.is_finite());
        assert!(RoleVote::new([f32::NAN, 0., 0., 0.]).is_err());
    }

    #[test]
    fn rejects_a_damaged_skill() {
        let one = cortiq_core::quant::f32_to_f16(1.).to_le_bytes();
        let good: Vec<u8> = (0..GAINS).flat_map(|_| one).collect();
        assert!(RoleSkill::read(&good).is_ok());
        assert!(RoleSkill::read(&good[2..]).is_err());
        let mut bad = good;
        bad[..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(1.5).to_le_bytes());
        assert!(RoleSkill::read(&bad).is_err());
    }

    #[test]
    fn the_frame_follows_the_language_of_the_question() {
        let labels = |entity: &str, a: &str, b: &str, mul: &str| Labels {
            entity: entity.into(),
            a: a.into(),
            b: b.into(),
            mul: mul.into(),
        };
        let s = Schema {
            project: "p".into(),
            topic: "t".into(),
            a: "rows".into(),
            b: "seats".into(),
            ru: labels("театр", "ряды", "места в одном ряду", "места"),
            en: labels("theatre", "rows", "seats per row", "seats"),
        };
        assert_eq!(
            frame(&s, "How many seats?").1,
            "theatre\nA: rows\nB: seats per row\nC: all seats\nD: other\nHow many seats?"
        );
        assert_eq!(
            frame(&s, "Сколько мест?").1,
            "театр\nA: ряды\nB: места в одном ряду\nC: все места\nD: другое\nСколько мест?"
        );
    }
}

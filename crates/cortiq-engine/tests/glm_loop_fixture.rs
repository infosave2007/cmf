//! GLM-5.4 (`glm_loop`) against its reference: `fixtures/glm_loop/tiny.safetensors` is a small random model of the
//! reference code (transformers PR 52355: nine layers, four of them run twice, sparse attention past eight positions, a
//! window of six), with its answers for a text and for a picture's positions and embeddings.

#[path = "common/ref_fixture.rs"]
mod ref_fixture;

use cortiq_engine::glm_loop::{self, Media};
use cortiq_engine::glm_loop_vision::{Tower, places};
use ref_fixture::{Tiny, ids, off};
use serde_json::Value;

fn tiny() -> Tiny {
    ref_fixture::tiny("glm_loop", "glm_loop")
}

#[test]
fn a_text_answers_as_the_reference() {
    let mut t = tiny();
    let (ids, want) = (ids(&t.raw["case.text.ids"]), t.raw["case.text.logits"].f32());
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, None);
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

#[test]
fn a_prompt_and_its_answer_read_as_one_text() {
    let mut t = tiny();
    let (ids, want) = (ids(&t.raw["case.text.ids"]), t.raw["case.text.logits"].f32());
    let row = |i: usize| &want[i * t.cfg.vocab..(i + 1) * t.cfg.vocab];
    let mut lg = Vec::new();
    // a prompt past the sparse and the window limits, then a token at a time
    assert_eq!(glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[..17], 0, None, &mut lg, None), 17);
    assert!(off(&lg, row(16)) < 1e-3);
    for i in 17..ids.len() {
        glm_loop::forward_token(&t.g, &t.layers, &t.cfg, &mut t.st, ids[i], i, None, &mut lg, true, None);
        assert!(off(&lg, row(i)) < 1e-3, "token {i}: {}", off(&lg, row(i)));
    }
    // the next turn parts with the last one at token 12 and is read on from there
    let mut turn = ids[..25].to_vec();
    turn[12] += 1;
    assert_eq!(glm_loop::cached_prefix(&mut t.st, &turn), 12);
    assert_eq!(glm_loop::cached_prefix(&mut t.st, &ids[..20]), 19);
    glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[12..20], 12, None, &mut lg, None);
    assert!(off(&lg, row(19)) < 1e-3);
}

#[test]
fn the_tower_sees_as_the_reference() {
    let t = tiny();
    let c = |k: &str| &t.raw[&format!("case.image.{k}")];
    let grid = c("grid").i32();
    let got = Tower::load(&t.model).unwrap().forward(&c("pixels").f32(), grid[1] as usize, grid[2] as usize);
    assert!(off(&got, &c("features").f32()) < 1e-3, "{}", off(&got, &c("features").f32()));
    let (at, first) = (c("positions").i32(), ids(c("ids")).iter().position(|&x| x == 300).unwrap());
    let n = at.len() / 3;
    assert_eq!(places(n, &[(first, 2, 3)]), (0..n).map(|i| [at[i], at[n + i], at[2 * n + i]]).collect::<Vec<_>>());
}

#[test]
fn a_picture_takes_its_grid_positions() {
    let mut t = tiny();
    let c = |k: &str| &t.raw[&format!("case.image.{k}")];
    let (ids, want, at) = (ids(c("ids")), c("logits").f32(), c("positions").i32());
    let n = ids.len();
    let first = ids.iter().position(|&x| x == 300).unwrap();
    let media = Media { spans: vec![(first, 6)], rows: c("features").f32(), places: (0..n - 5).map(|i| [at[i], at[n + i], at[2 * n + i]]).collect(), centred: false };
    // the text goes on from the end of the picture
    for i in 0..n {
        assert_eq!(media.place(i), [at[i], at[n + i], at[2 * n + i]], "position {i}");
    }
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, Some(&media));
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

/// Tools, thoughts, tool answers out of order or without ids: every dialog as transformers renders it.
#[test]
fn the_chat_template_renders_as_transformers() {
    let wrong = ref_fixture::renders(include_str!("fixtures/glm_loop/chat_template.jinja"), include_str!("fixtures/glm_loop/chat_renders.json"));
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

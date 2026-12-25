//! Ling-3.3-flash (`ling3`) against its reference: `fixtures/ling3/tiny.safetensors` is a small random model of the release's own
//! code (eight layers, two of them latent, an index of four blocks of four positions, experts chosen in two groups of four,
//! SwiGLU bounds in the last two layers), with its answers for a text and for a picture.

#[path = "common/ref_fixture.rs"]
mod ref_fixture;

use cortiq_engine::glm_loop::{self, Media};
use cortiq_engine::ling3::places;
use ref_fixture::{Raw, Tiny, ids, off};

fn tiny() -> Tiny {
    ref_fixture::tiny("ling3", "bailing_hybrid")
}

fn text(t: &Tiny) -> (Vec<u32>, Vec<f32>) {
    (ids(&t.raw["case.text.ids"]), t.raw["case.text.logits"].f32())
}

#[test]
fn a_text_answers_as_the_reference() {
    let mut t = tiny();
    let (ids, want) = text(&t);
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, None);
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

#[test]
fn a_prompt_and_its_answer_read_as_one_text() {
    let mut t = tiny();
    let (ids, want) = text(&t);
    let row = |i: usize| &want[i * t.cfg.vocab..(i + 1) * t.cfg.vocab];
    let mut lg = Vec::new();
    // a prompt that ends inside a block, past where the index begins to choose, then a token at a time
    assert_eq!(glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[..27], 0, None, &mut lg, None), 27);
    assert!(off(&lg, row(26)) < 1e-3);
    for i in 27..ids.len() {
        glm_loop::forward_token(&t.g, &t.layers, &t.cfg, &mut t.st, ids[i], i, None, &mut lg, true, None);
        assert!(off(&lg, row(i)) < 1e-3, "token {i}: {}", off(&lg, row(i)));
    }
    // a state cannot go back on the host: the conversation is read again up to where it parts
    assert_eq!(glm_loop::cached_prefix(&mut t.st, &ids[..20]), 0);
    glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[12..20], 12, None, &mut lg, None);
    assert!(off(&lg, row(19)) < 1e-3);
}

#[test]
fn a_picture_takes_its_positions() {
    let mut t = tiny();
    let c = |k: &str| -> &Raw { &t.raw[&format!("case.image.{k}")] };
    let (ids, want, at) = (ids(c("ids")), c("logits").f32(), c("positions").i32());
    let n = ids.len();
    let first = ids.iter().position(|&x| x == 300).unwrap();
    let grid = c("grid").i32();
    let (down, across) = (grid[1] as usize / 2, grid[2] as usize / 2);
    let positions: Vec<[i32; 3]> = (0..n).map(|i| [at[i], at[n + i], at[2 * n + i]]).collect();
    assert_eq!(places(n, &[(first, down, across)]), positions);
    let media = Media { spans: vec![(first, down * across)], rows: c("features").f32(), places: positions[..n - 9].to_vec(), centred: true };
    // the text goes on from the picture's moment
    for (i, p) in positions.iter().enumerate() {
        assert_eq!(media.place(i), *p, "position {i}");
    }
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, Some(&media));
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

#[test]
fn the_tower_sees_as_the_reference() {
    let t = tiny();
    let c = |k: &str| -> &Raw { &t.raw[&format!("case.image.{k}")] };
    let (grid, want) = (c("grid").i32(), c("features").f32());
    let tower = cortiq_engine::ling3_vision::Tower::load(&t.model).unwrap();
    let (got, down, across) = tower.forward(&c("pixels").f32(), grid[1] as usize, grid[2] as usize);
    assert_eq!((down, across), (2, 6));
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

#[test]
fn the_chat_template_renders_as_transformers() {
    let wrong = ref_fixture::renders(include_str!("fixtures/ling3/chat_template.jinja"), include_str!("fixtures/ling3/chat_renders.json"));
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

//! The Qwen4 open series' chat template (Qwen/Qwen4-35B-A3B
//! `tokenizer-compat/chat_template.jinja` @ c06f0c19, Apache-2.0, verbatim in
//! `fixtures/qwen4_chat_template.jinja`) rendered through the file's own
//! template path.
//!
//! Upstream defines `enable_thinking=False` as `reasoning_effort="off"` and
//! raises on any other pairing ("Conflicting thinking settings"). A direct
//! answer used to send the generic `low` budget, so the render failed and the
//! caller quietly fell back to plain ChatML without the effort line — a
//! prompt shape the model was not trained on.

use cortiq_engine::tokenizer::Tokenizer;

fn tok() -> Tokenizer {
    let mut t = Tokenizer::byte_level();
    t.chat_template = Some(include_str!("fixtures/qwen4_chat_template.jinja").to_string());
    t
}

const USER: &str = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n";

fn pair() -> Vec<(String, String)> {
    vec![("user".to_string(), "What is 2+2?".to_string())]
}

#[test]
fn default_effort_is_high_and_the_think_block_stays_open() {
    let text = tok().render_chat_opts(&pair(), None).expect("renders");
    assert_eq!(
        text,
        format!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n{USER}<|im_start|>assistant\n<think>"
        )
    );
}

#[test]
fn a_direct_answer_renders_effort_off_not_a_chatml_fallback() {
    let want = format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n{USER}<|im_start|>assistant\n<think></think>"
    );
    let t = tok();
    assert_eq!(t.render_chat_opts(&pair(), Some(false)).as_deref(), Some(want.as_str()));
    let msgs = vec![serde_json::json!({"role": "user", "content": "What is 2+2?"})];
    assert_eq!(t.render_chat_json(&msgs, None, Some(false)).as_deref(), Some(want.as_str()));
    // tools present: the fallible path the server uses must not error either
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}}
    })];
    assert!(t.try_apply_chat_template_json(&msgs, Some(&tools), Some(false)).is_ok());
}

#[test]
fn an_explicit_effort_passes_through() {
    let msgs = vec![serde_json::json!({"role": "user", "content": "What is 2+2?"})];
    let text = tok()
        .render_chat_json_with_reasoning_effort(&msgs, None, None, Some("low"))
        .expect("renders");
    assert!(text.starts_with("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"));
    assert!(text.ends_with("<|im_start|>assistant\n<think>"));
}

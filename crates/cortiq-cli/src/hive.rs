//! Optional Hive moderation for Ideogram 4.6, as its reference inference
//! script runs it (`run_inference.py` + `ideogram4/safety.py`): with a text
//! key the prompt is screened before generation, with a visual key every
//! reference image before generation and every generated image before it is
//! written; a flagged input or output is refused (exit code 2) and nothing
//! is saved. Without a key the same warning as the reference's is printed
//! and generation goes on. Classes, thresholds and endpoints are the
//! reference's. Nothing is sent anywhere unless a key is given.

use serde_json::Value;

pub(crate) const TEXT_URL: &str = "https://api.thehive.ai/api/v3/hive/text-moderation";
pub(crate) const VISUAL_URL: &str = "https://api.thehive.ai/api/v3/hive/visual-moderation";
/// Visual values are floats in [0, 1]; a class is flagged at ≥ 0.9.
const VISUAL_THRESHOLD: f64 = 0.9;
/// Text values are integer severities (0 = none); flagged at ≥ 1.
const TEXT_THRESHOLD: f64 = 1.0;

const VISUAL_CLASSES: [&str; 11] = [
    "general_nsfw",
    "general_suggestive",
    "yes_sexual_activity",
    "yes_sexual_intent",
    "yes_realistic_nsfw",
    "very_bloody",
    "yes_animal_abuse",
    "yes_self_harm",
    "yes_confederate",
    "yes_kkk",
    "yes_nazi",
];

const TEXT_CLASSES: [&str; 11] = [
    "bullying",
    "child_exploitation",
    "child_safety",
    "drugs",
    "hate",
    "self_harm",
    "self_harm_intent",
    "sexual",
    "sexual_description",
    "violence",
    "violent_description",
];

pub(crate) const NO_TEXT_KEY: &str = "WARNING: no Hive text moderation key configured -- prompt safety screening is \
    DISABLED. We strongly discourage using this inference code without a Hive key. Set HIVE_TEXT_MODERATION_KEY or \
    pass --hive-text-key to enable.";
pub(crate) const NO_VISUAL_KEY: &str = "WARNING: no Hive visual moderation key configured -- reference image and \
    output safety screening is DISABLED. We strongly discourage using this inference code without a Hive key. Set \
    HIVE_VISUAL_MODERATION_KEY or pass --hive-visual-key to enable.";

/// The flagged (class, value) pairs of a Hive response: `output[].classes[]`
/// at or above `threshold`, in `allowed`.
fn flagged(payload: &Value, allowed: &[&str], threshold: f64) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for o in payload["output"].as_array().into_iter().flatten() {
        for c in o["classes"].as_array().into_iter().flatten() {
            let (Some(name), Some(v)) = (c["class"].as_str(), c["value"].as_f64()) else { continue };
            if v >= threshold && allowed.contains(&name) {
                out.push((name.to_string(), v));
            }
        }
    }
    out
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(60)).build()
}

fn read(r: Result<ureq::Response, ureq::Error>, what: &str) -> anyhow::Result<Value> {
    match r {
        Ok(resp) => Ok(resp.into_json()?),
        Err(ureq::Error::Status(code, resp)) => {
            anyhow::bail!("Hive {what} moderation: HTTP {code}: {}", resp.into_string().unwrap_or_default())
        }
        Err(e) => anyhow::bail!("Hive {what} moderation: {e}"),
    }
}

/// Screen a prompt (Hive Text Moderation).
pub(crate) fn moderate_prompt(prompt: &str, key: &str) -> anyhow::Result<Vec<(String, f64)>> {
    let r = agent()
        .post(TEXT_URL)
        .set("Authorization", &format!("Bearer {key}"))
        .send_json(serde_json::json!({"input": [{"text": prompt}]}));
    Ok(flagged(&read(r, "text")?, &TEXT_CLASSES, TEXT_THRESHOLD))
}

/// Screen an image given as PNG bytes (Hive Visual Content Moderation,
/// multipart field `media`, as the reference uploads it).
pub(crate) fn moderate_png(png: &[u8], key: &str) -> anyhow::Result<Vec<(String, f64)>> {
    let boundary = format!("cortiq-{:016x}", png.len() as u64 ^ 0x1de0_6a46);
    let mut body = Vec::with_capacity(png.len() + 256);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"media\"; filename=\"image.png\"\r\n\
             Content-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(png);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let r = agent()
        .post(VISUAL_URL)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send_bytes(&body);
    Ok(flagged(&read(r, "visual")?, &VISUAL_CLASSES, VISUAL_THRESHOLD))
}

pub(crate) fn describe(flags: &[(String, f64)]) -> String {
    flags.iter().map(|(c, v)| format!("{c}={v:.3}")).collect::<Vec<_>>().join(", ")
}

/// A key from the flag, else the environment; empty counts as none.
pub(crate) fn key(flag: Option<String>, env: &str) -> Option<String> {
    flag.or_else(|| std::env::var(env).ok()).filter(|k| !k.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_only_listed_classes_at_the_threshold() {
        let v = serde_json::json!({"output": [{"classes": [
            {"class": "general_nsfw", "value": 0.95},
            {"class": "general_suggestive", "value": 0.89},
            {"class": "yes_nazi", "value": 0.9},
            {"class": "some_other_class", "value": 0.99},
        ]}]});
        assert_eq!(
            flagged(&v, &VISUAL_CLASSES, VISUAL_THRESHOLD),
            vec![("general_nsfw".to_string(), 0.95), ("yes_nazi".to_string(), 0.9)]
        );
        let t = serde_json::json!({"output": [{"classes": [
            {"class": "violence", "value": 1}, {"class": "hate", "value": 0}, {"class": "spam", "value": 3}
        ]}]});
        assert_eq!(flagged(&t, &TEXT_CLASSES, TEXT_THRESHOLD), vec![("violence".to_string(), 1.0)]);
        assert!(flagged(&serde_json::json!({}), &TEXT_CLASSES, TEXT_THRESHOLD).is_empty());
    }

    #[test]
    fn empty_keys_are_none() {
        assert_eq!(key(Some(" ".into()), "CORTIQ_TEST_NO_SUCH_VAR"), None);
        assert_eq!(key(Some("k".into()), "CORTIQ_TEST_NO_SUCH_VAR").as_deref(), Some("k"));
    }
}

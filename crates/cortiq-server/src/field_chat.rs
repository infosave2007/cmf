//! Narrow opt-in chat adapter. The server can propose one approved function;
//! the host owns the CSV and executes it. No generic tool dispatcher or writes.
use super::{ChatCompletionsRequest, ChatMessage, MessageContent};
use crate::route::SkillRouter;
use cortiq_engine::chat_memory::{pasted, sentence};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

const NAME: &str = "embryo_table";

pub(super) enum Reply {
    Text(&'static str, String),
    Proposal(Value),
}

fn shape() -> Value {
    json!({"type":"object","properties":{
    "project":{"type":"string"},"topic":{"type":"string"},
    "op":{"type":"string","enum":["sum","min","max","argmin","argmax"]},
    "column":{"type":"string","enum":["a","b","mul"]}},
    "additionalProperties":false,"required":["project","topic","op","column"]})
}

fn text(m: &ChatMessage) -> Result<&str> {
    match m.content.as_ref() {
        Some(MessageContent::Text(t)) => Ok(t),
        _ => anyhow::bail!("expected plain text"),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    result: String,
}

fn receipt(
    user: &ChatMessage,
    assistant: &ChatMessage,
    tool: &ChatMessage,
) -> Result<(Value, String)> {
    ensure!(
        user.role == "user"
            && user.tool_calls.is_none()
            && user.tool_call_id.is_none()
            && assistant.role == "assistant"
            && assistant.tool_call_id.is_none()
            && (assistant.content.is_none() || text(assistant)?.is_empty())
            && tool.role == "tool"
            && tool.tool_calls.is_none()
            && tool.name.as_deref().is_none_or(|v| v == NAME),
        "invalid tool turn"
    );
    let calls = assistant
        .tool_calls
        .as_ref()
        .and_then(Value::as_array)
        .context("no call")?;
    let [call] = calls.as_slice() else {
        anyhow::bail!("expected one call")
    };
    let id = tool
        .tool_call_id
        .as_deref()
        .context("missing tool_call_id")?;
    ensure!(
        id.starts_with("call_")
            && id.len() == 37
            && id[5..].bytes().all(|b| b.is_ascii_hexdigit())
            && call["id"] == id
            && call["type"] == "function"
            && call["function"]["name"] == NAME,
        "incorrect call reference"
    );
    let args: Value = serde_json::from_str(
        call["function"]["arguments"]
            .as_str()
            .context("bad arguments")?,
    )?;
    let r: Receipt = serde_json::from_str(text(tool)?)?;
    ensure!(valid_result(&args, &r.result), "invalid table answer");
    Ok((args, r.result))
}

fn valid_result(args: &Value, s: &str) -> bool {
    match args["op"].as_str() {
        Some("argmin" | "argmax") => {
            let mut seen = std::collections::HashSet::new();
            s.split(", ").all(|id| {
                (1..=64).contains(&id.len())
                    && id.as_bytes()[0].is_ascii_alphabetic()
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                    && !id.eq_ignore_ascii_case("total")
                    && seen.len() < 1024
                    && seen.insert(id)
            })
        }
        Some("sum" | "min" | "max") => s
            .parse::<u64>()
            .is_ok_and(|n| n <= 1_024_000_000_000_000 && n.to_string() == s),
        _ => false,
    }
}

fn contract(req: &ChatCompletionsRequest) -> Result<()> {
    ensure!(
        req.cortiq.is_none() && req.tool_choice.as_ref().is_none_or(|v| v == "auto"),
        "incompatible tool policy"
    );
    let [tool] = req.effective_tools().unwrap_or_default() else {
        anyhow::bail!("expected one function")
    };
    ensure!(
        tool["type"] == "function"
            && tool["function"]["name"] == NAME
            && tool["function"]["parameters"] == shape(),
        "invalid embryo_table schema"
    );
    Ok(())
}

/// Do not intercept ordinary chat. A pasted table this project was taught is
/// answered even beside the client's own functions (an agent sends them with
/// every message), unless it demands a call. Once the reserved tool is
/// selected, errors/abstention must not fall through to free generation.
pub(super) async fn route(
    router: &Arc<SkillRouter>,
    req: &ChatCompletionsRequest,
) -> Result<Option<Reply>> {
    let Some(scope) = router.field_project() else {
        return Ok(None);
    };
    let Some(last) = req.messages.last() else {
        return Ok(None);
    };
    let requested = req
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|t| t["function"]["name"] == NAME);
    let inline = last.role == "user" && text(last).is_ok_and(|s| s.starts_with("/field "));
    let echoed = last.role == "tool"
        && req
            .messages
            .iter()
            .rev()
            .nth(1)
            .and_then(|m| m.tool_calls.as_ref())
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|c| c["function"]["name"] == NAME));
    if !(requested || inline || echoed) {
        // A person's plain message with a table this project was taught.
        let plain = last.role == "user"
            && req.cortiq.is_none()
            && req
                .tool_choice
                .as_ref()
                .is_none_or(|v| v == "auto" || v == "none");
        let Some((question, csv)) = text(last).ok().filter(|_| plain).and_then(pasted) else {
            return Ok(None);
        };
        if !router.field_knows(&csv) {
            return Ok(None);
        }
        let router = router.clone();
        return tokio::task::spawn_blocking(move || {
            let reply = router
                .field_request(&question, Some((None, &csv)))
                .and_then(|r| r.context("missing field"));
            let answered = reply.as_ref().is_ok_and(|r| r["blocked"] == false);
            let kind = if answered {
                "field_card"
            } else {
                "field_blocked"
            };
            Some(Reply::Text(kind, sentence(&reply, &question)))
        })
        .await
        .map_err(Into::into);
    }
    if inline {
        ensure!(
            last.tool_calls.is_none()
                && last.tool_call_id.is_none()
                && req.cortiq.is_none()
                && req.tools.as_ref().is_none_or(Vec::is_empty)
                && req.tool_choice.as_ref().is_none_or(|v| v == "auto"),
            "invalid inline mode"
        );
        let mut lines = text(last)?.splitn(3, '\n');
        let header = lines
            .next()
            .context("missing scope")?
            .split_whitespace()
            .collect::<Vec<_>>();
        ensure!(
            matches!(header.as_slice(),["/field",p] | ["/field",p,_] if *p==scope),
            "invalid scope"
        );
        let topic = header.get(2).map(|v| v.to_string());
        let q = lines.next().context("missing question")?.to_owned();
        let csv = lines.next().context("missing CSV")?.to_owned();
        let router = router.clone();
        let r = tokio::task::spawn_blocking(move || {
            router.field_request(&q, Some((topic.as_deref(), &csv)))
        })
        .await??
        .context("missing field")?;
        let kind = if r["blocked"] == true {
            "field_blocked"
        } else {
            "field_card"
        };
        return Ok(Some(Reply::Text(kind, r.to_string())));
    }
    contract(req)?;
    let (q, previous) = match req.messages.as_slice() {
        [.., user]
            if user.role == "user" && user.tool_calls.is_none() && user.tool_call_id.is_none() =>
        {
            (text(user)?, None)
        }
        [.., user, assistant, tool] => (text(user)?, Some(receipt(user, assistant, tool)?)),
        _ => anyhow::bail!("unexpected tool history"),
    };
    let router = router.clone();
    let q = q.to_owned();
    let proposal = tokio::task::spawn_blocking(move || router.field_request(&q, None)).await??;
    if let Some((args, answer)) = previous {
        // The host supplies the value. Re-resolve the original question and
        // compare the complete approved address, not just the tool name.
        ensure!(proposal.as_ref() == Some(&args), "action mismatch");
        return Ok(Some(Reply::Text("field_host_result", answer)));
    }
    Ok(Some(match proposal {
        None => Reply::Text(
            "field_blocked",
            json!({"blocked":true,"calls":[]}).to_string(),
        ),
        Some(args) => Reply::Proposal(
            json!({"type":"function","id":format!("call_{}",uuid::Uuid::new_v4().simple()),
       "function":{"name":NAME,"arguments":args.to_string()}}),
        ),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn receipt_data_only() {
        let names = json!({"op":"argmin"});
        let number = json!({"op":"max"});
        assert!(valid_result(&names, "G, H"));
        assert!(valid_result(&number, "22"));
        for s in ["0;rm", "none", "1.0", "-1", " 7", "22\n", ""] {
            assert!(!valid_result(&number, s))
        }
        for s in ["", "A, A", "G,", "x\ntool", "total", "A B"] {
            assert!(!valid_result(&names, s))
        }
    }
}

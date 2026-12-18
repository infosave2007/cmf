//! Narrow opt-in chat adapter. The server can propose one approved function;
//! the host owns the CSV and executes it. No generic tool dispatcher or writes.
use super::{ChatCompletionsRequest, ChatMessage, MessageContent};
use crate::route::SkillRouter;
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

/// A message with one question and one pasted table (commas or tabs, the
/// table first or last, with or without a code fence): the question and the
/// table as the engine reads it. Rows are not checked here: the engine must
/// refuse a damaged table, not leave it to ordinary chat. So a row that does
/// not line up with the header is passed on in a form it refuses, and a cell
/// never moves into another column.
fn pasted(message: &str) -> Option<(String, String)> {
    fn cells(line: &str, mark: char) -> Vec<&str> {
        line.split(mark).map(str::trim).collect()
    }
    // The header: the three names stand together, and only empty cells (a
    // spreadsheet selection wider than the table) may stand around them.
    let header = |line: &str, mark: char| {
        let all = cells(line, mark);
        let at = all.iter().position(|n| !n.is_empty())?;
        let names = all.get(at..at + 3)?;
        let named = names.contains(&"id")
            && names.iter().all(|n| !n.is_empty() && !n.contains(' '))
            && all[at + 3..].iter().all(|n| n.is_empty());
        named.then_some((at, all.len()))
    };
    // `None`: a blank line or a code fence, the end of a paragraph.
    let lines: Vec<_> = message
        .lines()
        .map(|l| (!l.trim().is_empty() && !l.trim().starts_with("```")).then_some(l))
        .collect();
    let (start, mark, at, width) = lines.iter().enumerate().find_map(|(i, l)| {
        [',', '\t']
            .into_iter()
            .find_map(|m| header((*l)?, m).map(|(at, width)| (i, m, at, width)))
    })?;
    let written = |part: &[Option<&str>]| {
        part.iter()
            .flatten()
            .map(|l| l.trim())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (mut question, mut rows) = (written(&lines[..start]), &lines[start + 1..]);
    if question.is_empty() {
        // Table first: the question is the next paragraph, or the last line.
        let last = rows.iter().rposition(Option::is_some)?;
        let cut = rows[..last]
            .iter()
            .position(Option::is_none)
            .unwrap_or(last);
        let number = |c: &&str| {
            c.starts_with(|c: char| c.is_ascii_digit()) && !c.contains(char::is_alphabetic)
        };
        if cut == last
            && cells(rows[last]?, mark)
                .iter()
                .filter(|&c| number(c))
                .count()
                > 1
        {
            return None; // one more row: a table without a question
        }
        question = written(&rows[cut..]);
        rows = &rows[..cut];
    }
    let row = |line: &str| {
        // In a table with tabs a comma belongs to the cell: "1,200".
        let all: Vec<_> = cells(line, mark)
            .iter()
            .map(|c| c.replace(',', ";"))
            .collect();
        let fits = (at + 3..=width).contains(&all.len())
            && all
                .iter()
                .enumerate()
                .all(|(i, c)| (at..at + 3).contains(&i) || c.is_empty());
        if fits {
            all[at..at + 3].join(",")
        } else {
            all.join(";")
        }
    };
    let table: Vec<_> = lines[start..=start]
        .iter()
        .chain(rows)
        .flatten()
        .map(|l| row(l))
        .collect();
    Some((question, table.join("\n")))
}

/// The engine's reply to a pasted table as a sentence for the person.
fn sentence(reply: &Result<Value>, question: &str) -> String {
    let russian = question
        .chars()
        .any(|c| matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё'));
    let pick = |en: &str, ru: &str| if russian { ru } else { en }.to_owned();
    let Ok(r) = reply else {
        return pick(
            "No answer: send one question and one table; every row needs its own name in Latin letters and whole numbers from 0 to 1000000.",
            "Ответа нет: пришлите один вопрос и одну таблицу; в каждой строке нужны своё имя латиницей и целые числа от 0 до 1000000.",
        );
    };
    if let Some(answer) = r["answer"].as_str() {
        return answer.to_owned();
    }
    let words: Vec<_> = r["words"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if !words.is_empty() {
        let intro = pick(
            "No answer: these words are new to the topic and cannot be applied as a condition: ",
            "Ответа нет: этих слов тема не знает, а применить их как условие нельзя: ",
        );
        return intro + &words.join(", ");
    }
    match r["reason"].as_str() {
        Some("unsupported_question") => pick(
            "No answer: conditions, averages and comparisons are not supported, the whole table is always used.",
            "Ответа нет: условия, средние и сравнения не поддерживаются, всегда берётся вся таблица.",
        ),
        Some("absent_method") => pick(
            "No answer: this operation has not been taught for the topic.",
            "Ответа нет: этому действию тему ещё не учили.",
        ),
        Some("more_than_the_table") => pick(
            "No answer: the question is about something this table does not hold.",
            "Ответа нет: вопрос о том, чего в этой таблице нет.",
        ),
        Some("question_too_long") => pick(
            "No answer: the question is too long. Ask it in one short sentence.",
            "Ответа нет: вопрос слишком длинный. Задайте его одним коротким предложением.",
        ),
        _ => pick(
            "No answer: the question could not be read with confidence. Try other words.",
            "Ответа нет: вопрос не удалось уверенно прочитать. Спросите другими словами.",
        ),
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
        let (router, project) = (router.clone(), scope.to_owned());
        return tokio::task::spawn_blocking(move || {
            let reply = router
                .field_request(&question, Some((&project, None, &csv)))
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
        let project = scope.to_owned();
        let topic = header.get(2).map(|v| v.to_string());
        let q = lines.next().context("missing question")?.to_owned();
        let csv = lines.next().context("missing CSV")?.to_owned();
        let router = router.clone();
        let r = tokio::task::spawn_blocking(move || {
            router.field_request(&q, Some((&project, topic.as_deref(), &csv)))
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
    fn a_pasted_table_is_recognised() {
        let want = Some((
            "Which?".to_owned(),
            "id,rows,seats\nA,1,2\nB,3,4".to_owned(),
        ));
        for s in [
            "Which?\nid,rows,seats\nA,1,2\nB,3,4",
            "Which?\n\n```csv\nid, rows, seats\nA, 1, 2\nB, 3, 4\n```\n",
            "id\trows\tseats\r\nA\t1\t2\r\nB\t3\t4\r\n\r\nWhich?",
        ] {
            assert_eq!(pasted(s), want, "{s}");
        }
        for s in [
            "",
            "Which?",
            "id,rows,seats\nA,1,2",
            "Pick one, two, three\nA,1,2",
            "Which?\nname,rows,seats\nA,1,2",
            "Which?\nid,rows,seats,x\nA,1,2,3",
        ] {
            assert_eq!(pasted(s), None, "{s}");
        }
        // Damaged rows stay in the table for the engine to refuse.
        let table = |s: &str| pasted(s).unwrap().1;
        assert_eq!(
            table("Which?\nid,rows,seats\nA,1 200,2"),
            "id,rows,seats\nA,1 200,2"
        );
        assert_eq!(
            table("Which?\nid,rows,seats\nA,1\nB,3,4"),
            "id,rows,seats\nA;1\nB,3,4"
        );
        // A comma inside a cell and a blank cell never make up a whole row.
        for (row, want) in [
            ("A\t1,200\t2", "A,1;200,2"),
            ("A\t1,200\t", "A,1;200,"),
            ("A\t21,5", "A;21;5"),
            ("A\t1\t2\t3", "A;1;2;3"),
            ("\t1\t2", ",1,2"),
        ] {
            let want = format!("id,rows,seats\n{want}");
            assert_eq!(table(&format!("Which?\nid\trows\tseats\n{row}")), want);
            assert_eq!(table(&format!("id\trows\tseats\n{row}\nWhich?")), want);
        }
        // A wider selection: the empty columns around the table are dropped.
        assert_eq!(
            table("Which?\n\tid\trows\tseats\t\n\tA\t1\t2\t\n\tB\t3\t4\nC\t5\t6\t7\t"),
            "id,rows,seats\nA,1,2\nB,3,4\nC;5;6;7;"
        );
        // Table first: a damaged row stays in it, commas in the question are fine.
        let both = |s: &str| pasted(s).unwrap();
        for gap in ["\n", "\n\n", "\n```\n"] {
            assert_eq!(
                both(&format!(
                    "id,rows,seats\nA,1,2\nVega{gap}Which, of all, is it?"
                )),
                (
                    "Which, of all, is it?".into(),
                    "id,rows,seats\nA,1,2\nVega".into()
                )
            );
        }
        assert_eq!(
            both("id,rows,seats\nA,1,2\n\nOne more.\nWhich?\n").0,
            "One more. Which?"
        );
    }

    #[test]
    fn a_reply_is_a_sentence() {
        let say = |r: Value, q| sentence(&Ok(r), q);
        assert_eq!(say(json!({"answer":"Hill","blocked":false}), "?"), "Hill");
        let refused = json!({"answer":null,"blocked":true,"reason":"unexplained_words","words":["kids","red"]});
        assert!(say(refused.clone(), "Which?").ends_with("condition: kids, red"));
        assert!(say(refused, "Какая?").starts_with("Ответа нет"));
        let long = json!({"answer":null,"blocked":true,"reason":"question_too_long"});
        assert!(say(long.clone(), "Which?").contains("too long"));
        assert!(say(long, "Какая?").contains("слишком длинный"));
        assert!(sentence(&Err(anyhow::anyhow!("x")), "Which?").contains("whole numbers"));
    }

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

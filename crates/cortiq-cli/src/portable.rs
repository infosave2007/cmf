//! Offline portable CMF authoring, inspection and limited inference.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use cortiq_core::CmfModel;
use cortiq_engine::{
    Pipeline, SamplerConfig, field,
    portable::{Card, KEY, Memory, Tool},
    portable_roles, router, tools,
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(clap::Subcommand)]
pub(crate) enum Action {
    /// Author a new, data-only bundle from a JSON memory definition.
    Pack {
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        /// Optional published R96 fixed-feature diagnostic directory.
        #[arg(long)]
        roles: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Save an approved fact under one or more exact questions in a new copy.
    Remember {
        model: PathBuf,
        #[arg(long, required = true)]
        key: Vec<String>,
        #[arg(long)]
        answer: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Register a /name value proposal. There is no executable payload.
    Tool {
        model: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long)]
        argument: String,
        #[arg(long)]
        description: String,
        #[arg(long)]
        out: PathBuf,
    },

    /// Add pinned R61/R95 heads and projection center to an existing ONE.
    InstallField {
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Recompute a local table action; store its method only on exact approval.
    Learn {
        model: PathBuf,
        /// Inline JSON with project, topic, a/b column names and ru/en glossaries.
        #[arg(long)]
        schema: String,
        #[arg(short, long)]
        prompt: String,
        /// Inline three-column CSV, never a path.
        #[arg(long)]
        table: String,
        /// Explicit confirmation of the observed op:role:answer, e.g. max:b:9.
        #[arg(long)]
        confirm: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Remove one method in a new copy. The file it was made from still has it.
    Revoke {
        model: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        topic: String,
        #[arg(long)]
        op: String,
        #[arg(long)]
        role: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Execute one approved table method locally. Reads CSV only from stdin.
    Apply {
        model: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        topic: String,
        #[arg(long)]
        op: String,
        #[arg(long)]
        column: String,
    },
    /// Print the registered question aliases, methods and client function schemas.
    List { model: PathBuf },
}

fn read_small(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(2 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 2 * 1024 * 1024, "oversize input");
    Ok(bytes)
}

fn load(model: &CmfModel) -> Result<Memory> {
    Memory::read(&model.header)?.context("no portable memory in this CMF")
}

fn checked(path: &Path) -> Result<CmfModel> {
    let model = CmfModel::open(path)?;
    ensure!(
        model.header.shard.is_none(),
        "a single unsharded file is required"
    );
    ensure!(model.verify().is_empty(), "tensor integrity check failed");
    Ok(model)
}

/// Where the current header stands: offset and length.
fn header_at(path: &Path) -> Result<(u64, u64)> {
    let mut envelope = [0; 0x20];
    File::open(path)?.read_exact(&mut envelope)?;
    let word = |at: usize| u64::from_le_bytes(envelope[at..at + 8].try_into().unwrap());
    Ok((word(0x10), word(0x18)))
}

/// A header in front of the tensors is not cut off by [`one_header`]. Blank it
/// when it held a memory, or what an edit removed would stay readable there.
fn blank_old_header(path: &Path, (at, len): (u64, u64)) -> Result<()> {
    if at < header_at(path)?.0 {
        let mut file = File::options().write(true).open(path)?;
        file.seek(SeekFrom::Start(at))?;
        std::io::copy(&mut std::io::repeat(b' ').take(len), &mut file)?;
        file.sync_all()?;
    }
    Ok(())
}

/// Leave the current header alone at the end of the file: a copy does not grow
/// with every edit, and no earlier appended header stays readable in it.
fn one_header(path: &Path) -> Result<()> {
    let (before, after) = CmfModel::trim_header_tail(path)?;
    if before == after {
        // Too little room in front of the header to move it there in place;
        // after one more copy of the same header there is enough.
        CmfModel::update_header_append(path, |_| {})?;
        CmfModel::trim_header_tail(path)?;
    }
    Ok(())
}

pub(crate) fn edit(action: Action) -> Result<()> {
    let (path, out) = match &action {
        Action::Apply {
            model,
            project,
            topic,
            op,
            column,
        } => {
            let model = checked(model)?;
            load(&model)?;
            let bundle = &model.header.provenance.as_ref().context("no provenance")?[KEY];
            validate_field(bundle)?;
            let mut csv = String::new();
            std::io::stdin()
                .take(128 * 1024 + 1)
                .read_to_string(&mut csv)?;
            let call =
                field::Book::read(bundle)?.execute_approved(project, topic, op, column, &csv)?;
            println!("{}", json!({"result":call["result"]}));
            return Ok(());
        }
        Action::List { model } => {
            let model = checked(model)?;
            let memory = load(&model)?;
            let methods = field::Book::read(
                &model.header.provenance.as_ref().context("no provenance")?[KEY],
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "methods":methods,"keys":memory.cards.iter().map(|c| &c.keys).collect::<Vec<_>>(),
                    "tools":memory.tools.iter().map(Tool::schema).collect::<Vec<_>>()
                }))?
            );
            return Ok(());
        }
        Action::Pack { model, out, .. }
        | Action::InstallField { model, out, .. }
        | Action::Learn { model, out, .. }
        | Action::Revoke { model, out, .. }
        | Action::Remember { model, out, .. }
        | Action::Tool { model, out, .. } => (model, out),
    };
    ensure!(
        !out.try_exists()?,
        "output already exists; choose a NEW path"
    );
    // Snapshot the source first. Never edit an open model or publish partial data.
    let mut temp = tempfile::NamedTempFile::new_in(out.parent().unwrap_or_else(|| Path::new(".")))?;
    std::io::copy(&mut File::open(path)?, temp.as_file_mut())?;
    temp.as_file().sync_all()?;
    let model = Arc::new(checked(temp.path())?);
    let prov = model.header.provenance.as_ref();
    ensure!(prov.is_none_or(Value::is_object), "incompatible provenance");
    let mut bundle = prov.and_then(|p| p.get(KEY)).cloned().unwrap_or(json!({}));
    ensure!(bundle.is_object(), "invalid portable bundle");
    let memory = match &action {
        Action::Pack { data, roles, .. } => {
            ensure!(
                prov.is_none_or(|v| v.get(KEY).is_none()),
                "bundle already present"
            );
            if let Some(dir) = roles {
                for name in [
                    "unit17-0.fcd",
                    "unit18-0.fcd",
                    "features.q12",
                    "examples.json",
                ] {
                    bundle["roles"][name] =
                        Value::String(STANDARD.encode(read_small(&dir.join(name))?));
                }
            }
            serde_json::from_slice::<Memory>(&read_small(data)?)?
        }

        Action::InstallField { data, .. } => {
            // Complete a file made before the word bank or the role skill;
            // never replace a part.
            let missing = |b: &Value, key: &str| b["field"].get(key).is_none();
            ensure!(
                missing(&bundle, "plain.bin") || missing(&bundle, "role.dtg"),
                "field already present"
            );
            for key in [
                "role.dtg",
                "plain.bin",
                "center.bin",
                "contract17-0.fcd",
                "contract18-0.fcd",
                "contrast17.fcd",
                "contrast18.fcd",
            ] {
                if missing(&bundle, key) {
                    bundle["field"][key] =
                        Value::String(STANDARD.encode(read_small(&data.join(key))?));
                }
            }
            load(&model)?
        }
        Action::Learn {
            schema,
            prompt,
            table,
            confirm,
            ..
        } => {
            let field = field::Field::load(&bundle)?;
            let mut p = backbone(&model)?;
            let schema = serde_json::from_str(schema)?;
            let method = field
                .topic(&mut p, &schema)?
                .learn(&mut p, prompt, table, confirm)?;
            if !method.words().is_empty() {
                eprintln!("accepted for this topic: {}", method.words().join(", "));
            }
            let mut book = field::Book::read(&bundle)?;
            book.add(method)?;
            bundle["methods"] = serde_json::to_value(book)?;
            load(&model)?
        }
        Action::Revoke {
            project,
            topic,
            op,
            role,
            ..
        } => {
            let mut book = field::Book::read(&bundle)?;
            book.revoke(project, topic, op, role)?;
            bundle["methods"] = serde_json::to_value(book)?;
            load(&model)?
        }
        Action::Remember { key, answer, .. } => {
            let mut m = load(&model)?;
            m.cards.push(Card {
                keys: key.clone(),
                text: answer.clone(),
            });
            m
        }
        Action::Tool {
            name,
            argument,
            description,
            ..
        } => {
            let mut m = load(&model)?;
            m.tools.push(Tool {
                name: name.clone(),
                argument: argument.clone(),
                description: description.clone(),
            });
            m
        }
        Action::List { .. } | Action::Apply { .. } => unreachable!(),
    };
    memory.validate()?;
    if let Some(roles) = bundle.get("roles") {
        portable_roles::replay(roles)?;
    }
    bundle["memory"] = serde_json::to_value(&memory)?;
    validate_field(&bundle)?;
    let expected = bundle.clone();
    let old = prov
        .is_some_and(|p| p.get(KEY).is_some())
        .then(|| header_at(temp.path()))
        .transpose()?;
    drop(model);
    CmfModel::update_header_append(temp.path(), |h| {
        h.provenance.get_or_insert_with(|| json!({}))[KEY] = bundle;
    })?;
    one_header(temp.path())?;
    if let Some(old) = old {
        blank_old_header(temp.path(), old)?;
    }
    let reopened = checked(temp.path())?;
    ensure!(load(&reopened)? == memory, "memory readback failed");
    ensure!(
        reopened
            .header
            .provenance
            .as_ref()
            .context("no provenance")?[KEY]
            == expected,
        "bundle readback failed"
    );
    drop(reopened);
    // A temporary file is readable by its owner only; the copy is as open as the source.
    temp.as_file()
        .set_permissions(std::fs::metadata(path)?.permissions())?;
    temp.persist_noclobber(out)?;
    println!(
        "{} cards, {} tool schemas -> {}",
        memory.cards.len(),
        memory.tools.len(),
        out.display()
    );
    Ok(())
}

pub(crate) fn direct(m: &Memory, text: &str) -> Option<String> {
    if let Some(a) = m.answer(text) {
        eprintln!("route: portable_card | exact match; no generation");
        return Some(a.to_string());
    }
    let (t, args) = m.proposal(text)?;
    eprintln!("route: portable_proposal | not executed");
    Some(json!({"name":t.name,"arguments":args,"executed":false}).to_string())
}

// Keep the probe separate: its system head is reusable, while the backbone
// may continue its own exact token prefix across the local tool round.
struct Session<'a> {
    model: &'a Arc<CmfModel>,
    probe: Pipeline,
    base: Pipeline,
    sampler: SamplerConfig,
}

impl<'a> Session<'a> {
    fn new(model: &'a Arc<CmfModel>) -> Result<Self> {
        let mut sampler = SamplerConfig::from_provenance(model.header.provenance.as_ref());
        sampler.temperature = 0.0;
        sampler.repetition_penalty = 1.0;
        let mut probe = Pipeline::from_model(model, sampler.clone())?;
        probe.set_probe_keep(true);
        let base = Pipeline::from_model(model, sampler.clone())?;
        Ok(Self {
            model,
            probe,
            base,
            sampler,
        })
    }

    fn infer(&mut self, m: &Memory, task: &str) -> Result<Value> {
        let model = self.model;
        ensure!(
            !task.trim().is_empty() && task.len() <= 8192 && !task.contains("<|"),
            "invalid task"
        );
        let d = router::route_request_system(
            model,
            &mut self.probe,
            Some(&m.system),
            task,
            Default::default(),
        );
        let prefix = self.probe.take_probe_prefix();
        let (d, _) =
            router::enforce_prompt_contract(&model.header, d, router::PromptFrame::CmfImV1, false);
        let mut lane = if let Some(id) = d.skill() {
            Some(Pipeline::from_model_with_skill(
                model,
                self.sampler.clone(),
                Some(id),
            )?)
        } else {
            None
        };
        let mut prompt = format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{task}<|im_end|>\n<|im_start|>assistant\n",
            m.system
        );
        let mut trace = vec![];
        for i in 0..=4 {
            let p = if i == 0 {
                lane.as_mut().unwrap_or(&mut self.base)
            } else {
                &mut self.base
            };
            let ids = p.tokenizer.with_bos(p.tokenizer.encode(&prompt));
            ensure!(
                ids.len() + 192 <= p.kv_cache.max_seq_len,
                "prompt exceeds context"
            );
            // Never transfer cached state across skills. The engine checks
            // token identity and device ownership before accepting any prefix.
            if i == 0
                && d.skill().is_none()
                && let Some(pp) = &prefix
            {
                p.adopt_probe_prefix(pp, &ids);
            }
            let r = p
                .generate_from_ids(&ids, 192, None, None)
                .map_err(anyhow::Error::msg)?;
            let calls = tools::turn_calls(&r.text);
            // A generated lookup can read an exact, public "manual NAME"
            // alias, not an arbitrary personal fact. Stop on misses or mixtures.
            if i < 4
                && r.finish_reason == "stop"
                && let [Some((name, args))] = calls.as_slice()
                && name == "lookup"
                && let Some(query) = args.get("query").and_then(Value::as_str)
                && query
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
                && let Some(result) = m.answer(&format!("manual {query}"))
            {
                let round = tools::Round {
                    calls: vec![(name.clone(), args.clone(), result.into())],
                    tool_turns: format!(
                        "<|im_start|>tool\n<tool_response>\n{result}\n</tool_response><|im_end|>\n"
                    ),
                };
                trace.push(json!({"name":name,"arguments":args,"result":result}));
                prompt = tools::continue_prompt(&prompt, &r.text, &round);
                continue;
            }
            let blocked = i == 4
                || r.finish_reason != "stop"
                || calls.len() > 4
                || !calls
                    .iter()
                    .all(|c| matches!(c,Some((n,_)) if matches!(n.as_str(),"calc"|"table")));
            if calls.is_empty() || blocked {
                return Ok(
                    json!({"route":d.target_label(),"calls":trace,"answer":r.text.trim(),
                "finish":r.finish_reason,"blocked":blocked && !calls.is_empty()}),
                );
            }
            // round() also supports host help in some builds: the positive list
            // above is mandatory, even when the model itself suggests otherwise.
            let round = tools::round(&prompt, &r.text).context("invalid tool turn")?;
            for (name, args, result) in &round.calls {
                trace.push(json!({"name":name, "arguments":args, "result":result}));
            }
            prompt = tools::continue_prompt(&prompt, &r.text, &round);
        }
        unreachable!()
    }
}

fn validate_field(bundle: &Value) -> Result<()> {
    if bundle.get("field").is_some() || bundle.get("methods").is_some() {
        field::Field::load(bundle)?;
        field::Book::read(bundle)?;
    }
    Ok(())
}
fn backbone(model: &Arc<CmfModel>) -> Result<Pipeline> {
    Pipeline::from_model(
        model,
        SamplerConfig::from_provenance(model.header.provenance.as_ref()),
    )
    .map_err(Into::into)
}

#[derive(clap::Args)]
pub(crate) struct FieldArgs {
    /// Explicit local CSV (inline, id + two nonnegative integer columns).
    #[arg(long, requires = "project")]
    table: Option<String>,
    /// Method scope. No fallback to generation on an unknown scope.
    #[arg(long, requires = "table")]
    project: Option<String>,
    /// Pin an approved topic; omit to infer one from this project's approved methods.
    #[arg(long, requires = "table")]
    topic: Option<String>,
    /// Preview only: inline schema JSON instead of an approved method.
    #[arg(long, requires = "table", requires = "topic")]
    preview: Option<String>,
}

pub(crate) fn agent(path: &str, prompt: &str, args: FieldArgs) -> Result<()> {
    let model = Arc::new(checked(Path::new(path))?);
    let m = load(&model)?;
    if let Some(csv) = args.table {
        let bundle = &model.header.provenance.as_ref().context("no provenance")?[KEY];
        let field = field::Field::load(bundle)?;
        let project = args.project.context("missing project")?;
        let mut p = backbone(&model)?;
        let result = if let Some(data) = args.preview {
            let topic = args.topic.context("missing preview topic")?;
            let schema: field::Schema = serde_json::from_str(&data)?;
            ensure!(
                schema.project == project && schema.topic == topic,
                "preview scope mismatch"
            );
            field
                .topic(&mut p, &schema)?
                .preview(&mut p, prompt, &csv)?
        } else if let Some(topic) = args.topic {
            field::Book::read(bundle)?.recall(&field, &mut p, &project, &topic, prompt, &csv)?
        } else {
            field::Book::read(bundle)?
                .index(&field, &mut p, &project)?
                .recall(&mut p, prompt, &csv)?
        };
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else if let Some(text) = direct(&m, prompt) {
        println!("{text}");
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&Session::new(&model)?.infer(&m, prompt)?)?
        );
    }
    Ok(())
}

pub(crate) fn selftest(path: &str) -> Result<()> {
    let model = Arc::new(checked(Path::new(path))?);
    let m = load(&model)?;
    let mut report =
        json!({"tensors":model.tensors.len(),"cards":m.cards.len(),"tools":m.tools.len()});
    for c in &m.cards {
        for key in &c.keys {
            ensure!(
                m.answer(key) == Some(c.text.as_str()),
                "card roundtrip failed"
            );
        }
    }
    if let Some(roles) = model
        .header
        .provenance
        .as_ref()
        .and_then(|p| p[KEY].get("roles"))
    {
        report["roles"] = portable_roles::replay(roles)?;
    }
    let bundle = &model.header.provenance.as_ref().context("no provenance")?[KEY];
    validate_field(bundle)?;
    if bundle.get("field").is_some() {
        report["field_assets_verified"] = json!(true);
    }
    let mut ok = true;
    let mut live = vec![];
    let mut session = None;
    for check in &m.checks {
        let s = match &mut session {
            Some(session) => session,
            None => session.insert(Session::new(&model)?),
        };
        let r = s.infer(&m, &check.task)?;
        let pass = r["finish"] == "stop"
            && r["blocked"] == false
            && r["answer"] == check.expected
            && r["calls"].as_array().is_some_and(|c| c.len() == 1)
            && r["calls"][0]["name"] == check.tool
            && r["calls"][0]["result"] == check.expected;
        live.push(json!({"pass":pass,"trace":r}));
        ok &= pass;
    }
    report["live"] = json!(live);
    println!("{}", serde_json::to_string_pretty(&report)?);
    ensure!(ok, "live checks failed");
    Ok(())
}

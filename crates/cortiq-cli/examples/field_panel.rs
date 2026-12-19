//! Offline evaluation. MODEL: JSONL with schema + question only, no tools.
//! MODEL PROJECT: JSONL with question + inline csv only; read approved
//! methods, infer topic and run at most one local table action per request.
use anyhow::{Context, Result, ensure};
use cortiq_core::CmfModel;
use cortiq_engine::{
    Pipeline, SamplerConfig,
    field::{Book, Field, Schema},
    portable::KEY,
};
use serde::Deserialize;
use std::{io::BufRead, sync::Arc};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema: Schema,
    question: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    question: String,
    csv: String,
}

fn main() -> Result<()> {
    let m = Arc::new(CmfModel::open(
        std::env::args_os().nth(1).context("expected ONE path")?,
    )?);
    ensure!(m.header.shard.is_none() && m.verify().is_empty(), "bad CMF");
    let bundle = &m.header.provenance.as_ref().context("no provenance")?[KEY];
    let field = Field::load(bundle)?;
    let mut p = Pipeline::from_model(
        &m,
        SamplerConfig::from_provenance(m.header.provenance.as_ref()),
    )?;
    if let Some(project) = std::env::args().nth(2) {
        let book = Book::read(bundle)?;
        let index = book.index(&field, &mut p, &project)?;
        for line in std::io::stdin().lock().lines() {
            let q: Query = serde_json::from_str(&line?)?;
            println!(
                "{}",
                serde_json::to_string(&index.recall(&mut p, &q.question, &q.csv)?)?
            );
        }
        return Ok(());
    }
    let rows = std::io::stdin()
        .lock()
        .lines()
        .map(|l| -> Result<Input> { Ok(serde_json::from_str(&l?)?) })
        .collect::<Result<Vec<_>>>()?;
    let mut rest = &rows[..];
    while let Some(item) = rest.first() {
        let topic = field.topic(&mut p, &item.schema)?;
        let n = rest.iter().take_while(|i| i.schema == item.schema).count();
        for r in &rest[..n] {
            println!(
                "{}",
                serde_json::to_string(&topic.predict(&mut p, &r.question)?)?
            );
        }
        rest = &rest[n..];
    }
    Ok(())
}

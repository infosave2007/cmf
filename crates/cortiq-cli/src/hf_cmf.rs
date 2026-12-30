//! Resolve explicit public Hub references to one complete, verified CMF.
//! Local paths never trigger network I/O. No Hub credentials are read or sent.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Duration;

fn component(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && !s.ends_with(['.', '-'])
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn base_file(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".cmf") else {
        return false;
    };
    if !component(name) || cortiq_server::model_id_of(name) != stem {
        return false; // no split models
    }
    // Device names can remain special on Windows even with an extension.
    let device = stem.split('.').next().unwrap().to_ascii_uppercase();
    if matches!(device.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (device.len() == 4
            && (device.starts_with("COM") || device.starts_with("LPT"))
            && device.as_bytes()[3].is_ascii_digit())
    {
        return false;
    }
    let sidecars = [
        "skill", "dflash", "mtp", "loop", "dspark", "vision", "vis", "mm",
    ];
    !stem
        .rsplit_once('.')
        .is_some_and(|(_, ext)| sidecars.iter().any(|s| s.eq_ignore_ascii_case(ext)))
}

fn parse(spec: &str) -> Result<(&str, Option<&str>)> {
    let usage = "expected hf://owner/repo or hf://owner/repo/model.cmf (single base file)";
    let (owner, rest) = spec.split_once('/').context(usage)?;
    let (name, file) = rest
        .split_once('/')
        .map_or((rest, None), |(n, f)| (n, Some(f)));
    ensure!(
        component(owner) && component(name) && file.is_none_or(base_file),
        usage
    );
    Ok((&spec[..owner.len() + 1 + name.len()], file))
}

struct Artifact<'a> {
    name: &'a str,
    revision: &'a str,
    sha256: &'a str,
    bytes: u64,
}

fn select<'a>(info: &'a Value, wanted: Option<&str>) -> Result<Artifact<'a>> {
    let files = info["siblings"]
        .as_array()
        .context("missing Hub file list")?;
    let mut choices = Vec::new();
    for file in files {
        if let Some(name) = file["rfilename"].as_str()
            && base_file(name)
            && wanted.is_none_or(|w| w == name)
        {
            choices.push((name, file));
        }
    }
    ensure!(
        !choices.is_empty(),
        "no matching single-file base CMF in the repository"
    );
    if choices.len() > 1 {
        let q4: Vec<_> = choices
            .iter()
            .copied()
            .filter(|(n, _)| {
                n.split(['-', '_', '.'])
                    .any(|p| p.eq_ignore_ascii_case("q4tp"))
            })
            .collect();
        let names = choices.iter().map(|c| c.0).collect::<Vec<_>>().join(", ");
        ensure!(
            q4.len() == 1,
            "choose hf://owner/repo/model.cmf from: {names}"
        );
        choices = q4;
    }
    let (name, file) = choices[0];
    let hex = |s: &str, len| s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit());
    let revision = info["sha"]
        .as_str()
        .filter(|s| hex(s, 40))
        .context("missing Hub commit SHA")?;
    let lfs = &file["lfs"];
    let sha256 = lfs["sha256"]
        .as_str()
        .filter(|s| hex(s, 64))
        .context("missing Hub LFS SHA-256")?;
    let bytes = lfs["size"]
        .as_u64()
        .or_else(|| file["size"].as_u64())
        .filter(|n| *n > 0)
        .context("missing Hub file size")?;
    ensure!(
        file["size"].as_u64().is_none_or(|n| n == bytes),
        "inconsistent Hub file sizes"
    );
    Ok(Artifact {
        name,
        revision,
        sha256,
        bytes,
    })
}

fn get(url: &str, redirects: u32) -> Result<ureq::Response> {
    let response = ureq::AgentBuilder::new()
        .https_only(true)
        .redirects(redirects)
        .redirect_auth_headers(ureq::RedirectAuthHeaders::Never)
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(300))
        .build()
        .get(url)
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(code, _) => anyhow::anyhow!("Hub returned HTTP {code} for {url}"),
            ureq::Error::Transport(t) => anyhow::anyhow!("Hub request failed: {:?}", t.kind()),
        })?;
    ensure!(
        response.status() == 200,
        "unexpected Hub HTTP status {}",
        response.status()
    );
    Ok(response)
}

fn verified_copy(mut src: impl Read, mut dst: impl Write, file: &Artifact<'_>) -> Result<()> {
    let mut digest = Sha256::new();
    let mut left = file.bytes;
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        left = left
            .checked_sub(n as u64)
            .context("CMF exceeds advertised size")?;
        digest.update(&buf[..n]);
        dst.write_all(&buf[..n])?;
    }
    ensure!(left == 0, "incomplete CMF: missing {left} bytes");
    ensure!(
        format!("{:x}", digest.finalize()).eq_ignore_ascii_case(file.sha256),
        "CMF SHA-256 mismatch"
    );
    Ok(())
}

fn install<R: Read>(
    path: &Path,
    file: &Artifact<'_>,
    download: impl FnOnce() -> Result<R>,
) -> Result<()> {
    if path.try_exists()? {
        ensure!(
            path.symlink_metadata()?.is_file(),
            "not a regular cache file"
        );
        return verified_copy(fs::File::open(path)?, io::sink(), file);
    }
    let dir = path.parent().context("missing CMF cache directory")?;
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    eprintln!("Downloading {} ({} bytes)…", file.name, file.bytes);
    verified_copy(download()?, &mut tmp, file)?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

pub fn resolve(model: String) -> Result<String> {
    let Some(spec) = model.strip_prefix("hf://") else {
        return Ok(model);
    };
    let (repo, wanted) = parse(spec)?;
    let url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let reader = io::BufReader::new(get(&url, 0)?.into_reader().take(16 << 20));
    let info: Value = serde_json::from_reader(reader)?;
    let file = select(&info, wanted)?;
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|p| Path::new(p).is_absolute())
        .context("no home directory for the CMF cache")?;
    let path = Path::new(&home)
        .join(".cache/cortiq/models")
        .join(file.sha256)
        .join(file.name);
    let url = format!(
        "https://huggingface.co/{repo}/resolve/{}/{}",
        file.revision, file.name
    );
    let local = path.to_str().context("CMF cache path is not UTF-8")?;
    install(&path, &file, || Ok(get(&url, 6)?.into_reader()))
        .with_context(|| format!("resolving {model} to {}", path.display()))?;
    Ok(local.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn repo(names: &[&str]) -> Value {
        let lfs = json!({"size":3,"sha256":format!("{:x}", Sha256::digest(b"abc"))});
        let files: Vec<_> = names
            .iter()
            .map(|n| json!({"rfilename":n,"lfs":lfs}))
            .collect();
        json!({"sha":"a".repeat(40),"siblings":files})
    }

    #[test]
    fn explicit_only_and_plain_components() {
        for s in [
            "org/repo",
            "./not-there.cmf",
            "/a/b.cmf",
            "https://example.com/m.cmf",
        ] {
            assert_eq!(resolve(s.into()).unwrap(), s);
        }
        let id = "infosave/MiniCPM-o-5_5-cmf";
        assert_eq!(parse(id).unwrap(), (id, None));
        assert_eq!(
            parse(&format!("{id}/q4tp.cmf")).unwrap(),
            (id, Some("q4tp.cmf"))
        );
        for bad in [
            "",
            "/",
            "./x",
            "x/..",
            "x//z",
            "a@b/r",
            "x/r?",
            "x/r/",
            "x/r/a/z.cmf",
            "x/r/../z.cmf",
            "x/r/a%2fb.cmf",
            "x/r/a#b.cmf",
            "x/r/a\\b.cmf",
            "x/r/name:ads.cmf",
            "x/r/CON.cmf",
            "x/r/Com1.a.cmf",
            "x/r/.cmf",
            "x/r/m.mtp.cmf",
            "x/r/m-00001-of-00003.cmf",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn pick_base_or_explicit_profile_without_guessing() {
        let info = repo(&[
            "m-q8.cmf",
            "m-q4tp.cmf",
            "m-q4tp.vision.cmf",
            "../x-q4tp.cmf",
        ]);
        assert_eq!(select(&info, None).unwrap().name, "m-q4tp.cmf");
        assert_eq!(select(&info, Some("m-q8.cmf")).unwrap().name, "m-q8.cmf");
        assert!(select(&info, Some("missing.cmf")).is_err());
        assert!(select(&repo(&["a-q4tp.cmf", "b-q4tp.cmf"]), None).is_err());
        assert!(select(&repo(&["a-q2tp.cmf", "a-q8.cmf"]), None).is_err());
        assert!(select(&repo(&["x.dspark.cmf", "x.mm.cmf"]), None).is_err());
    }

    #[test]
    fn fail_closed_on_bad_metadata() {
        let mut info = repo(&["m.cmf"]);
        info["siblings"][0]["size"] = json!(4);
        assert!(select(&info, None).is_err());
        let mut info = repo(&["m.cmf"]);
        info["sha"] = json!("main");
        assert!(select(&info, None).is_err());
        let mut info = repo(&["m.cmf"]);
        info["siblings"][0]["lfs"]["sha256"] = json!("../oops");
        assert!(select(&info, None).is_err());
    }

    #[test]
    fn verify_before_publish_and_never_clobber_cache() {
        let info = repo(&["m.cmf"]);
        let file = select(&info, None).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(file.name);
        for bytes in [&b"ab"[..], b"abcd", b"xyz"] {
            assert!(install(&path, &file, || Ok(bytes)).is_err());
            assert!(!path.exists());
        }
        install(&path, &file, || Ok(&b"abc"[..])).unwrap();
        install(&path, &file, || -> Result<io::Empty> {
            panic!("download on cache hit")
        })
        .unwrap();
        fs::write(&path, b"xyz").unwrap();
        assert!(install(&path, &file, || Ok(&b"abc"[..])).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"xyz");
    }
}

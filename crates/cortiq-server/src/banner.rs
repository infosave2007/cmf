//! The framed block `cortiq serve` prints once its port is open: the
//! addresses to open in a browser and the settings a coding assistant asks
//! for. Plain ASCII, so that every console shows it alike.

use std::net::{IpAddr, SocketAddr};

/// The block's rows, by section.
#[derive(Debug, Default, Clone)]
pub struct Banner {
    sections: Vec<Section>,
}

#[derive(Debug, Default, Clone)]
struct Section {
    title: String,
    rows: Vec<(String, String)>,
    notes: Vec<String>,
}

impl Banner {
    pub fn section(mut self, title: &str) -> Self {
        self.sections.push(Section { title: title.into(), ..Section::default() });
        self
    }

    pub fn row(mut self, label: &str, value: impl Into<String>) -> Self {
        self.sections.last_mut().expect("a section first").rows.push((format!("{label}:"), value.into()));
        self
    }

    pub fn note(mut self, text: impl Into<String>) -> Self {
        self.sections.last_mut().expect("a section first").notes.push(text.into());
        self
    }

    /// The framed text, with a newline after every line.
    pub fn render(&self) -> String {
        let mut blocks: Vec<Vec<String>> = Vec::new();
        for s in &self.sections {
            let w = s.rows.iter().map(|(l, _)| l.chars().count()).max().unwrap_or(0);
            let mut lines = vec![s.title.clone()];
            lines.extend(s.rows.iter().map(|(l, v)| format!("  {l:<w$}  {v}")));
            lines.extend(s.notes.iter().map(|n| format!("  {n}")));
            blocks.push(lines);
        }
        let width = blocks.iter().flatten().map(|l| l.chars().count()).max().unwrap_or(0).max(60);
        let (frame, rule) = ("=".repeat(width), "-".repeat(width));
        let mut out = format!("{frame}\n");
        for (i, b) in blocks.iter().enumerate() {
            if i > 0 {
                out.push_str(&rule);
                out.push('\n');
            }
            for l in b {
                out.push_str(l);
                out.push('\n');
            }
        }
        out.push_str(&frame);
        out.push('\n');
        out
    }

    /// Every address printed (the tests open each of them).
    pub fn urls(&self) -> Vec<&str> {
        let rows = self.sections.iter().flat_map(|s| s.rows.iter());
        rows.map(|(_, v)| v.as_str()).filter(|v| v.starts_with("http://")).collect()
    }

    /// Say where else the server answers: a wildcard address is open to the network.
    pub fn reach(self, bound: SocketAddr) -> Self {
        if bound.ip().is_unspecified() {
            self.note(format!(
                "Other devices on your network can open it too, at this computer's address, port {}.",
                bound.port()
            ))
            .note("To keep the server on this computer only, start it with --host 127.0.0.1")
        } else {
            self
        }
    }
}

/// The address to open on this computer for a server bound to `bound`: a
/// wildcard address is not one a browser can open.
pub fn local_url(bound: SocketAddr) -> String {
    let host = match bound.ip() {
        ip if ip.is_unspecified() => "127.0.0.1".to_string(),
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    };
    format!("http://{host}:{}", bound.port())
}

/// The block of a language model's server.
pub fn language_model(bound: SocketAddr, info: &crate::ServerInfo, model_id: &str) -> Banner {
    let url = local_url(bound);
    let mut context = info.context_window.to_string();
    if info.model_context > info.context_window {
        context = format!("{context} (the model allows {}: set CMF_MAX_SEQ to raise it)", info.model_context);
    }
    Banner::default()
        .section("CORTIQ ADDRESSES - open in a browser:")
        .row("Web interface, dashboard and chat", format!("{url}/"))
        .row("API request monitor", format!("{url}/api-monitor"))
        .row("Models and their Model ID (JSON)", format!("{url}/v1/models"))
        .row("Server state (JSON)", format!("{url}/health"))
        .reach(bound)
        .section("HARNESS / ZCODE SETTINGS:")
        .row("Base URL", format!("{url}/v1"))
        .row("API format", "Chat completions (/chat/completions)")
        .row("API key", format!("{} (any text: this server does not check it)", crate::API_KEY))
        .row("Model ID", model_id)
        .row("Context window", context)
        .row("Max output tokens", format!("{} (recommended)", info.max_output()))
        .note(format!(
            "The client sets the reply limit; a request without one gets {} tokens.",
            info.default_max_tokens
        ))
        .note("The limit is bounded by the free context: leave room for the request,")
        .note("the history and the model's reasoning.")
}

/// The block of a generator's or a speech recognizer's server.
pub fn generator(bound: SocketAddr, model_id: &str, transcriptions: bool) -> Banner {
    let url = local_url(bound);
    let b = Banner::default()
        .section("CORTIQ ADDRESSES - open in a browser:")
        .row("Web interface", format!("{url}/"))
        .row("What it can make (JSON)", format!("{url}/v1/cortiq/media"))
        .row("Server state (JSON)", format!("{url}/health"))
        .reach(bound);
    if !transcriptions {
        return b;
    }
    b.section("CLIENT SETTINGS:")
        .row("Base URL", format!("{url}/v1"))
        .row("API format", "Transcriptions (POST /audio/transcriptions)")
        .row("API key", format!("{} (any text: this server does not check it)", crate::API_KEY))
        .row("Model ID", model_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ServerInfo;

    fn info() -> ServerInfo {
        ServerInfo {
            model_id: "Qwen4-35B-A3B".into(),
            context_window: 200_000,
            hard_window: false,
            model_context: 200_000,
            default_max_tokens: 256,
        }
    }

    #[test]
    fn the_block_is_framed_and_aligned() {
        let text = language_model("127.0.0.1:8080".parse().unwrap(), &info(), "Qwen4-35B-A3B").render();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].chars().all(|c| c == '=') && lines[0] == *lines.last().unwrap());
        assert_eq!(lines.iter().filter(|l| l.chars().all(|c| c == '-')).count(), 1);
        assert!(lines.iter().all(|l| l.len() <= lines[0].len()), "{text}");
        assert!(text.is_ascii());
        for want in [
            "  Web interface, dashboard and chat:  http://127.0.0.1:8080/",
            "  API request monitor:                http://127.0.0.1:8080/api-monitor",
            "  Models and their Model ID (JSON):   http://127.0.0.1:8080/v1/models",
            "  Server state (JSON):                http://127.0.0.1:8080/health",
            "  Base URL:           http://127.0.0.1:8080/v1",
            "  Model ID:           Qwen4-35B-A3B",
            "  Context window:     200000",
            "  Max output tokens:  32768 (recommended)",
        ] {
            assert!(lines.contains(&want), "no line {want:?} in\n{text}");
        }
    }

    #[test]
    fn a_wildcard_address_prints_one_a_browser_opens() {
        let b = language_model("0.0.0.0:9000".parse().unwrap(), &info(), "m");
        assert!(b.urls().iter().all(|u| u.starts_with("http://127.0.0.1:9000/")), "{:?}", b.urls());
        assert!(b.render().contains("--host 127.0.0.1"));
        assert_eq!(local_url("[::1]:80".parse().unwrap()), "http://[::1]:80");
        assert!(!language_model("127.0.0.1:1".parse().unwrap(), &info(), "m").render().contains("--host"));
    }

    #[test]
    fn a_capped_context_says_how_to_raise_it() {
        let i = ServerInfo { context_window: 32_768, model_context: 1_048_576, ..info() };
        let text = language_model("127.0.0.1:1".parse().unwrap(), &i, "m").render();
        assert!(text.contains("32768 (the model allows 1048576: set CMF_MAX_SEQ to raise it)"), "{text}");
        assert!(text.contains("8192 (recommended)"), "{text}");
    }
}

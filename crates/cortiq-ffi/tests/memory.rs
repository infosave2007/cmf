//! The file's own memory through the C ABI: an approved card answers a chat turn
//! with nothing generated, new cards count at once and stay after `save`, and a
//! file without tables or without a memory says so. The table memory needs the
//! trained weights: `scripts/ffi_memory.py` checks it on the published file.

#[path = "../../cortiq-engine/tests/common/embryo_synth.rs"]
mod embryo_synth;
#[path = "../../cortiq-engine/tests/common/knowledge_synth.rs"]
mod knowledge_synth;

use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_void};

extern "C" fn collect(token: *const c_char, user: *mut c_void) -> bool {
    let piece = unsafe { CStr::from_ptr(token) }.to_string_lossy();
    unsafe { &mut *(user as *mut String) }.push_str(&piece);
    true
}

fn read(p: *const c_char) -> Option<Value> {
    (!p.is_null())
        .then(|| serde_json::from_str(unsafe { CStr::from_ptr(p) }.to_str().unwrap()).unwrap())
}

fn memory(h: *mut c_void, request: Value) -> Result<Value, String> {
    let request = CString::new(request.to_string()).unwrap();
    read(cortiq_ffi::cortiq_memory(h, request.as_ptr())).ok_or_else(|| {
        let e = unsafe { CStr::from_ptr(cortiq_ffi::cortiq_last_error()) };
        e.to_string_lossy().into_owned()
    })
}

/// The messages of a chat, the token count, the text and the route.
fn chat(h: *mut c_void, messages: Value) -> (i32, String, Value) {
    let json = CString::new(messages.to_string()).unwrap();
    let mut text = String::new();
    let user = &mut text as *mut String as *mut c_void;
    let n = cortiq_ffi::cortiq_chat_messages(h, json.as_ptr(), 3, Some(collect), user);
    (n, text, read(cortiq_ffi::cortiq_last_route(h)).unwrap())
}

fn ask(h: *mut c_void, question: &str) -> (i32, String, Value) {
    chat(h, json!([{"role": "user", "content": question}]))
}

fn load(path: &std::path::Path) -> *mut c_void {
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let h = cortiq_ffi::cortiq_load(path.as_ptr());
    assert!(!h.is_null(), "load failed: {:?}", unsafe {
        CStr::from_ptr(cortiq_ffi::cortiq_last_error())
    });
    h
}

#[test]
fn chat_answers_from_the_memory_and_keeps_what_it_is_told() {
    // SAFETY: set before any pipeline of this test binary exists.
    unsafe { std::env::set_var("CMF_GPU", "0") };
    let dir = std::env::temp_dir().join(format!("cmf-ffi-memory-{}", std::process::id()));
    let geom = embryo_synth::SynthGeom::tiny_gdn_bounded();
    let file = knowledge_synth::write_lookup_pair(&dir, &geom, "active").f1;

    // A file without a memory generates and says that it has none.
    let h = load(&file);
    assert!(
        memory(h, json!({"do": "info"}))
            .unwrap_err()
            .contains("no memory")
    );
    assert!(ask(h, "Backup day?").0 > 0);
    cortiq_ffi::cortiq_free(h);

    let card = json!({"memory": {"cards": [{"keys": ["Backup day"], "text": "Friday"}],
        "tools": [{"name": "weather", "argument": "city", "description": "Weather"}],
        "system": "Agent", "checks": []}});
    cortiq_engine::portable::store(&file, &card).unwrap();
    let h = load(&file);
    let info = memory(h, json!({"do": "info"})).unwrap();
    assert_eq!(info["cards"][0]["text"], "Friday");
    assert_eq!(info["tools"][0]["function"]["name"], "weather");
    assert_eq!(
        (&info["tables"], &info["projects"]),
        (&json!(false), &json!([]))
    );

    let route = json!({"target": "portable_card", "generated": false});
    assert_eq!(ask(h, "backup day?"), (0, "Friday".into(), route));
    // An earlier turn and a raw completion are not answered from a card.
    let past = json!([{"role": "user", "content": "Backup day"}, {"role": "assistant", "content": "Friday"},
        {"role": "user", "content": "Why then?"}]);
    assert!(chat(h, past).0 > 0);
    let raw = CString::new("Backup day").unwrap();
    assert!(cortiq_ffi::cortiq_complete(h, raw.as_ptr(), 2, None, std::ptr::null_mut()) > 0);

    // A new card counts at once, and after a save in the next load.
    memory(
        h,
        json!({"do": "remember", "keys": ["Wi-Fi", "Вай-фай"], "answer": "На полке"}),
    )
    .unwrap();
    assert_eq!(ask(h, "вай-фай?").1, "На полке");
    assert!(
        memory(
            h,
            json!({"do": "remember", "keys": ["wi-fi"], "answer": "x"})
        )
        .is_err()
    );
    assert!(
        memory(h, json!({"do": "project", "name": "work"}))
            .unwrap_err()
            .contains("no table memory")
    );
    memory(h, json!({"do": "save"})).unwrap();
    // The open model goes on after its file was written.
    assert!(ask(h, "And now something else").0 > 0);
    cortiq_ffi::cortiq_free(h);
    let h = load(&file);
    assert_eq!(ask(h, "Wi-Fi").1, "На полке");
    memory(h, json!({"do": "forget", "key": "Backup day"})).unwrap();
    assert!(ask(h, "Backup day").0 > 0);
    cortiq_ffi::cortiq_free(h);
    let _ = std::fs::remove_dir_all(&dir);
}

# cortiq-ffi — embed the CMF runtime in your app

A C ABI over the CMF engine: load a `.cmf` file, stream tokens through a
callback, free. One call at a time per handle (internally serialized);
no panics cross the boundary; errors are readable strings.

The surface — see [`include/cortiq.h`](include/cortiq.h):

| function | what it does |
|---|---|
| `cortiq_load(path)` | open a `.cmf` (mmap), returns a handle |
| `cortiq_chat(h, prompt, max, cb, user)` | one user turn through the chat template |
| `cortiq_chat_messages(h, json, max, cb, user)` | multi-turn: `[{"role","content"},…]` through the template |
| `cortiq_chat_media(h, json, max, cb, pcm, user)` | [MiniCPM-o 5.5](#minicpm-o-55): text, image, audio and optional spoken answer |
| `cortiq_complete(h, prompt, max, cb, user)` | raw completion, no template |
| `cortiq_last_route(h)` | the decision of the last generate as JSON: `target`, `lookup_hit`, `lookup_key`, `reason`… |
| `cortiq_memory(h, json)` | the memory a file carries: its cards, the tables it can read, new lessons ([below](#memory)) |
| `cortiq_set_options(h, json)` | sampler options, partial JSON: `temperature`, `top_p`, `top_k`, `repetition_penalty`, `min_p`, `seed`, `greedy` |
| `cortiq_free(h)` | release |
| `cortiq_last_error()` / `cortiq_version()` | diagnostics |

```c
cortiq_set_options(h, "{\"temperature\": 0.2, \"top_p\": 0.95}");   // sticky per handle
cortiq_chat_messages(h,
    "[{\"role\": \"system\", \"content\": \"Be brief.\"},"
    " {\"role\": \"user\", \"content\": \"Hi!\"}]",
    256, cb, user);
```

Absent option keys keep their current values (the file's own sampling
recommendation, else 0.7 / 0.9 / 40 / 1.1 / 0.05 / random seed); `"greedy":
true` pins temperature to 0. History for `cortiq_chat_messages` is the
caller's: pass the full conversation each call — the engine is stateless
between calls. A file with `sampling.history_turns` shows the network only that
many of the last user turns.

A file with lookup records (Embryo-56M) answers a chat turn the way `cortiq
serve` does: its router decides on the last user message, and a hit is the
record's text, delivered through the callback as one piece with nothing
generated, so the call returns 0. `cortiq_last_route` names the record.
Other files generate as before, and so does `cortiq_complete`.

## MiniCPM-o 5.5

Pass a local MiniCPM-o handle and a JSON message array, for example (replace the base64 placeholders):

```json
[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}},
  {"type":"input_audio","input_audio":{"format":"wav","data":"..."}},
  {"type":"text","text":"Answer the recorded question about this picture."}
]}]
```

Use up to 32 messages ending in a user turn (4 MiB JSON total). An initial
system message and assistant history take plain strings. User content is a
string or 1–8 parts. Across the request: 8192 UTF-8 text bytes, one inline
JPEG/PNG up to 1024×1024 and one 16 kHz mono WAV (0.1–15 s, at most 1 MiB
base64). Media are optional. Files, network sources and peer execution are
not supported. Set `max_tokens` to 1–512.

With `pcm = NULL`, text streams as usual. A non-NULL PCM callback requests
one spoken answer (voice pack required, thinking off). It gets mono 24 kHz
floats after the complete transcript; copy samples before returning. This
is synchronous, not live duplex. Call on a worker thread; `cortiq_cancel`
can stop decoding but cannot interrupt a running encoder or vocoder.

## Memory

The [Embryo-340M alpha](https://huggingface.co/infosave/Embryo-340M-cmf) carries approved answers and methods for tables
beside its weights. One call, one JSON object, the same on a phone and on a desktop:

```c
cortiq_memory(h, "{\"do\": \"info\"}");      // NULL + cortiq_last_error: this file has no memory
cortiq_memory(h, "{\"do\": \"project\", \"name\": \"demo\"}");
cortiq_chat(h, "In which school are there the most pupils?\n\n"
               "id,classes,pupils_per_class\nNorth,24,22\nRiver,18,27", 256, cb, user);   // North, returns 0
```

A message that is exactly a card's question is answered from the card as soon as the file is loaded. Tables are answered
after the host opened a project, when the message is a question, an empty line and the table (commas or tabs, the first
row names the columns). Both come through the callback as one piece with nothing generated, so the call returns 0, and
`cortiq_last_route` says what happened:

| `target` | meaning | `table` |
|---|---|---|
| `portable_card` | a card's answer, word for word | absent |
| `field_card` | a table's answer, computed by the engine | `answer`, `inferred_topic`, `calls[0].arguments` with `op` and `column` |
| `field_blocked` | the question is not answered; the text says why | `reason`; `words` and `reading` for unknown words; `columns` when the question does not say what to count |

Everything else is generated as before. A lesson takes three calls, and the person decides between the first two:

```c
// {"do":"preview","schema":{…},"question":"Which greenhouse has the most plants in total?","table":"id,beds,plants\n…"}
//   → {"answer":"North","confirm":"argmax:mul:North", …}   show the answer, ask whether it is right
// the same object with "do":"learn" and "confirm":"argmax:mul:North"   counts at once
// {"do":"save"}   writes it into the open file; without it the lesson is gone after cortiq_free
```

`remember` and `forget` do the same for cards, `revoke` takes a method back. The comment in `cortiq.h` lists every
request and the schema.

- **Saving.** The weights are not moved, and a save that is cut short leaves the earlier memory. The file's checksum
  changes. Windows does not let a mapped file shrink: pass `"path"` with a copy of the model there. A file that another
  program has changed since the load is refused: load it again and repeat the edit.
- **Cost** on an M4 CPU: about 70 ms for a question with its table, 0.2 s for a lesson and for a save. The first such
  question opens a second pipeline on the same mapped weights.
- **Integrity.** `cortiq_load` does not hash the weights. Check the downloaded file against the published SHA-256 once.

## Android (JNI)

Build the shared library with [cargo-ndk](https://github.com/bbqsrc/cargo-ndk):

```sh
cargo install cargo-ndk
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86_64 \
    -o app/src/main/jniLibs build --release -p cortiq-ffi
# → app/src/main/jniLibs/{arm64-v8a,armeabi-v7a,x86_64}/libcortiq_ffi.so
```

Or skip the toolchain: every release attaches prebuilt
`libcortiq-ffi-<target>.tar.gz` for all three ABIs — unpack into the
matching `jniLibs/` directory. arm64-v8a is the fast path (NEON SDOT
blocking, batched attention); armeabi-v7a and x86_64 run the portable
kernels — fine for old phones and emulators, don't benchmark on them.

Minimal JNI shim (`cortiq_jni.c`, compile into your app's native lib or
a tiny CMake target linking `libcortiq_ffi.so`):

```c
#include <jni.h>
#include "cortiq.h"

typedef struct { JNIEnv *env; jobject cb; jmethodID onToken; } StreamCtx;

static bool jni_token_cb(const char *token, void *user) {
    StreamCtx *s = (StreamCtx *)user;
    jstring t = (*s->env)->NewStringUTF(s->env, token);
    jboolean cont = (*s->env)->CallBooleanMethod(s->env, s->cb, s->onToken, t);
    (*s->env)->DeleteLocalRef(s->env, t);
    return cont == JNI_TRUE;
}

JNIEXPORT jlong JNICALL
Java_com_example_Cortiq_load(JNIEnv *env, jclass cls, jstring path) {
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    void *h = cortiq_load(p);
    (*env)->ReleaseStringUTFChars(env, path, p);
    return (jlong)h;
}

JNIEXPORT jint JNICALL
Java_com_example_Cortiq_chat(JNIEnv *env, jclass cls, jlong h,
                             jstring prompt, jint maxTokens, jobject cb) {
    jclass cbCls = (*env)->GetObjectClass(env, cb);
    jmethodID onToken =
        (*env)->GetMethodID(env, cbCls, "onToken", "(Ljava/lang/String;)Z");
    StreamCtx s = { env, cb, onToken };
    const char *p = (*env)->GetStringUTFChars(env, prompt, NULL);
    jint n = cortiq_chat((void *)h, p, (uint32_t)maxTokens, jni_token_cb, &s);
    (*env)->ReleaseStringUTFChars(env, prompt, p);
    return n;
}

JNIEXPORT jint JNICALL
Java_com_example_Cortiq_chatMessages(JNIEnv *env, jclass cls, jlong h,
                                     jstring msgs, jint maxTokens, jobject cb) {
    jclass cbCls = (*env)->GetObjectClass(env, cb);
    jmethodID onToken =
        (*env)->GetMethodID(env, cbCls, "onToken", "(Ljava/lang/String;)Z");
    StreamCtx s = { env, cb, onToken };
    const char *m = (*env)->GetStringUTFChars(env, msgs, NULL);
    jint n = cortiq_chat_messages((void *)h, m, (uint32_t)maxTokens,
                                  jni_token_cb, &s);
    (*env)->ReleaseStringUTFChars(env, msgs, m);
    return n;
}

JNIEXPORT jint JNICALL
Java_com_example_Cortiq_setOptions(JNIEnv *env, jclass cls, jlong h,
                                   jstring opts) {
    const char *o = (*env)->GetStringUTFChars(env, opts, NULL);
    jint r = cortiq_set_options((void *)h, o);
    (*env)->ReleaseStringUTFChars(env, opts, o);
    return r;
}

JNIEXPORT void JNICALL
Java_com_example_Cortiq_free(JNIEnv *env, jclass cls, jlong h) {
    cortiq_free((void *)h);
}
```

Kotlin side:

```kotlin
object Cortiq {
    init { System.loadLibrary("cortiq_jni") }  // your shim, linked to libcortiq_ffi

    fun interface TokenListener { fun onToken(token: String): Boolean }

    @JvmStatic external fun load(path: String): Long
    @JvmStatic external fun chat(handle: Long, prompt: String,
                                 maxTokens: Int, cb: TokenListener): Int
    @JvmStatic external fun chatMessages(handle: Long, messagesJson: String,
                                         maxTokens: Int, cb: TokenListener): Int
    @JvmStatic external fun setOptions(handle: Long, optionsJson: String): Int
    @JvmStatic external fun free(handle: Long)
}

// usage — run on a background thread, stream into your UI:
val h = Cortiq.load(File(filesDir, "model.cmf").absolutePath)
Cortiq.setOptions(h, """{"temperature": 0.2}""")
Cortiq.chat(h, "Привет!", 256) { token -> appendToUi(token); true }
// multi-turn: serialize the whole history each call
Cortiq.chatMessages(h, gson.toJson(history), 256) { t -> appendToUi(t); true }
Cortiq.free(h)
```

Notes for phones:
- keep the `.cmf` on storage — it is memory-mapped, RSS stays near the
  file size and load is instant;
- q4_tiled is the best size/speed point for mobile; for Embryo-340M take the Q8 file (675 MB), its lower-bit builds lose
  tasks;
- the engine picks its cores from the kernel's capacity table: on real
  big.LITTLE it takes the big cluster, on clock-binned same-µarch parts
  (JLQ JR510: 8×A55 as 4×2.0 + 4×1.5 GHz) it takes ALL of them —
  override with `CMF_THREADS` if you experiment;
- generation must not run on the main thread; the token callback fires
  on the calling thread.

Sizing for low-RAM devices (4 GB class, e.g. JR510 tablets): the model
file should stay well under free RAM or the page cache thrashes eMMC —
comfortable is ≤1 GB: Bonsai-1.7B q1 (334 MB), a 0.5–1.5B q8/q4t. A
27B q1 (4.8 GB) does NOT fit in 4 GB — it will run, at well under 1
tok/s, from storage. On all-A55 silicon expect single-digit tok/s for
a 1.7B: A55 is in-order with one 128-bit NEON pipe — measure on the
device, don't extrapolate from a flagship.

The arm64 and x86_64 `.so` ship with the Vulkan backend (Mali/Adreno).
It is opt-in: set `CMF_GPU=1` in the process environment *before*
`cortiq_load` (Kotlin: `android.system.Os.setenv("CMF_GPU", "1", true)`)
— a runtime probe then measures GPU vs your CPU per op class and keeps
whichever wins, so enabling it on a weak Mali is safe.

## iOS

Releases attach `libcortiq-ffi-aarch64-apple-ios.tar.gz` with the
static `libcortiq_ffi.a` — link it into the app binary (Xcode: add to
"Link Binary With Libraries", plus a bridging header including
`cortiq.h`). Flutter/Dart then reaches the symbols with
`DynamicLibrary.process()` — no separate .framework needed. To build it
yourself:

```sh
rustup target add aarch64-apple-ios
cargo build --release -p cortiq-ffi --target aarch64-apple-ios
# → target/aarch64-apple-ios/release/libcortiq_ffi.a
```

For Metal via wgpu, append `--features gpu` and call
`cortiq_set_gpu(cortiq_gpu_available())` before loading. An available
adapter does not guarantee the model fits the app's memory budget.

## Desktop

The same functions work anywhere: link the `staticlib`/`cdylib` and
include `cortiq.h`.

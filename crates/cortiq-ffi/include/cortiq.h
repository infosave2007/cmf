/* cortiq-ffi — C ABI over the CMF runtime.
 *
 * Threading: one call at a time per handle (internally serialized);
 * calls may come from any thread. Streaming callbacks fire
 * synchronously on the calling thread.
 * Errors: functions return NULL / -1; cortiq_last_error() describes the
 * most recent failure on the calling thread.
 */
#ifndef CORTIQ_H
#define CORTIQ_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Engine version, static UTF-8. */
const char *cortiq_version(void);

/* Most recent failure on this thread (UTF-8, valid until next failure). */
const char *cortiq_last_error(void);

/* Open a .cmf file (memory-mapped — keep it on storage). NULL on error. */
void *cortiq_load(const char *path);

/* Globally enable or disable the discrete GPU graph. Must be called before load. */
void cortiq_set_gpu(bool enable);

/* True when this build has a working GPU backend and the device can
 * bring an adapter up (Vulkan on Android, Metal on iOS/macOS). A
 * CPU-only library returns false while cortiq_set_gpu still accepts
 * the flag. */
bool cortiq_gpu_available(void);

/* Worker-pool size from the embedder (instead of the process-wide
 * CMF_THREADS environment variable). 0 = automatic. Call before
 * cortiq_load. */
void cortiq_set_threads(int32_t n);

/* Kernel thread ids of the current worker pool (Android/Linux; for
 * ADPF work-duration reporting). Copies up to cap ids into out and
 * returns the total count; 0 before a load or on other platforms. */
int32_t cortiq_worker_tids(int32_t *out, int32_t cap);

/* Cancel the generation currently running on this handle (thread-safe;
 * cortiq_chat* blocks its caller, so call this from another thread).
 * The run finishes with finish_reason "cancelled". */
void cortiq_cancel(void *handle);

/* Execution summary JSON for status/About surfaces:
 * {"simd":"neon","threads":4,"gpu_backend":true}. threads is the real
 * worker-pool resolution (forced > CMF_THREADS > topology). Process-
 * lifetime string; do not free. */
const char *cortiq_execution_info(void);

/* Release a handle. NULL is a no-op. */
void cortiq_free(void *handle);

/* Streaming callback: token is NUL-terminated UTF-8, valid only during
 * the call; return true to continue generating, false to stop early. */
typedef bool (*cortiq_token_cb)(const char *token, void *user);

/* One chat turn through the file's own chat template (models without a
 * template fall back to plain completion). Returns generated-token
 * count, or -1. cb may be NULL (generate without streaming). */
int32_t cortiq_chat(void *handle, const char *prompt, uint32_t max_tokens,
                    cortiq_token_cb cb, void *user);

/* Raw completion: the prompt reaches the model verbatim (plus the
 * tokenizer's BOS contract). Same contract as cortiq_chat. */
int32_t cortiq_complete(void *handle, const char *prompt,
                        uint32_t max_tokens, cortiq_token_cb cb, void *user);

/* Multi-turn chat: messages_json is [{"role": "...", "content": "..."},
 * ...] rendered through the file's own chat template (roles the
 * template knows — typically system / user / assistant). Same
 * streaming/return contract as cortiq_chat. */
int32_t cortiq_chat_messages(void *handle, const char *messages_json,
                             uint32_t max_tokens, cortiq_token_cb cb,
                             void *user);

/* MiniCPM-o 5.5, local model only. UTF-8 messages array (<= 4 MiB), ending
 * in a user turn. User content can be an array of text, image_url (inline
 * JPEG/PNG data URL) and input_audio (base64 WAV) parts. No paths or remote
 * URLs. See README for exact limits. max_tokens: 1..512. Returns generated
 * token count or -1; see cortiq_last_error().
 *
 * NULL pcm: stream text as in cortiq_chat. Non-NULL pcm: request speech,
 * deliver the complete transcript to cb once (if provided), then call pcm
 * once with count mono 24 kHz samples. Returning false from cb suppresses
 * playback. Both buffers are borrowed only for the duration of the callback. */
typedef void (*cortiq_pcm_cb)(const float *samples, uint32_t count, void *user);
int32_t cortiq_chat_media(void *handle, const char *messages_json,
                          uint32_t max_tokens, cortiq_token_cb cb,
                          cortiq_pcm_cb pcm, void *user);

/* A file with lookup records answers a chat turn the way `cortiq serve` does:
 * its router decides on the last user message, and a hit is the record's text,
 * delivered through cb as one piece, with nothing generated: cortiq_chat and
 * cortiq_chat_messages return 0. Otherwise the model generates as usual.
 *
 * The decision of the last generate as JSON, the object `cortiq serve` returns
 * as x_cortiq_route: target is the record id or "backbone"; when lookup_hit is
 * true the answer came from that record word for word (lookup_key, field,
 * lookup_lang, lookup_turn, decided_by, reason). "{}" when the generate was not
 * routed. Valid until the next JSON getter on this thread. */
const char *cortiq_last_route(void *handle);

/* The memory a file carries: approved cards, tables it was taught to read, and
 * new lessons. Without further calls cortiq_chat and cortiq_chat_messages
 * answer a person's message from a card when it is exactly one of the card's
 * questions; after {"do":"project","name":"..."} also a pasted table (a header
 * "id,a,b" and its rows) of a topic of that project. Such an answer comes
 * through cb as one piece, the call returns 0 and cortiq_last_route gives
 *   {"target":"portable_card"|"field_card"|"field_blocked","generated":false,
 *    "table":{...}}
 * where "table" (tables only) has "answer", "blocked", "reason", and for
 * unknown words "words" and "reading": what to show when offering a lesson;
 * for a question that does not say what to count, "columns".
 *
 * One call is one JSON object, "do" names it:
 *   {"do":"info"}         project, projects, tables, methods, cards, tools, system
 *   {"do":"project","name":"home"}    answer the tables of this project; null = none.
 *                         A new name is allowed: its first lesson opens it.
 *   {"do":"ask","question":"...","table":"id,a,b\n...","topic":"halls"}   topic optional
 *   {"do":"preview","schema":{...},"question":"...","table":"..."}
 *                         how it would be read; "confirm" is what learn expects
 *   {"do":"learn","schema":{...},"question":"...","table":"...","confirm":"max:b:21"}
 *                         only after the person agreed with the answer of preview
 *   {"do":"revoke","project":"home","topic":"halls","op":"max","column":"b"}
 *   {"do":"remember","keys":["Wi-Fi"],"answer":"On the shelf"}
 *   {"do":"forget","key":"Wi-Fi"}
 *   {"do":"save"}         write the memory into the open file ("path": a copy of it)
 * schema: {"project":"home","topic":"halls","a":"rows","b":"seats",
 *   "en":{"entity":"hall","a":"rows","b":"seats in one row","mul":"seats"},
 *   "ru":{"entity":"зал","a":"ряды","b":"места в одном ряду","mul":"места"}}
 *
 * Changes count at once and are lost on cortiq_free unless saved. A save does
 * not move the tensors; cut short, it leaves the earlier memory.
 * Returns the reply as JSON, valid until the next JSON getter on this thread,
 * or NULL with cortiq_last_error. */
const char *cortiq_memory(void *handle, const char *request_json);

/* Partial sampler options as JSON — absent keys keep their current
 * values; applies to every later generate on this handle. Keys:
 * temperature, top_p, top_k, repetition_penalty, min_p, seed,
 * greedy (true = argmax). Defaults: 0.7 / 0.9 / 40 / 1.1 / 0.05 /
 * random. Returns 0, or -1. */
int32_t cortiq_set_options(void *handle, const char *options_json);

/* ---- Network split (wire v5) -------------------------------------
 * A phone can be either side of a layer split: the worker that holds a
 * span of someone else's model, or the coordinator that borrows a
 * desktop's. Both are additive; an app that calls neither is unchanged.
 */

/* Serve layer spans to a coordinator — `cortiq worker` as a call, for
 * platforms that cannot spawn a binary. Runs on a background thread.
 * config_json: {"model":"/path/x.cmf","listen":"0.0.0.0:9911",
 *               "token":"secret"}
 * A token is REQUIRED beyond loopback. Returns 0 once the port is
 * known-bindable and the file exists, -1 with cortiq_last_error. */
int32_t cortiq_worker_start(const char *config_json);

/* Run every later generate through a peer holding the SAME model.
 * config_json: {"addr":"192.168.1.5:9911","token":"secret","split":0,
 *               "dtype":"f16","head":true}
 *   split - first layer the peer runs; 0 = all of them, this side keeps
 *           only the tokenizer. Default: half the stack.
 *   head  - the peer also owns lm_head and the sampler and answers token
 *           ids. Worth ~29 ms of a 73 ms token on a phone, because the
 *           head does not shrink as you move layers away.
 *   dtype - f32 reproduces local text bit for bit; f16 halves the wire.
 * NULL or {} clears it. The dial happens on the next generate, so an
 * unreachable peer fails there, with a message. Returns 0 or -1. */
int32_t cortiq_set_peer(const char *config_json);

/* What the peer is worth right now, as JSON: thermal_mc, powered,
 * cpu_khz_cur/max, mem_avail_kb, threads, platform. Absent fields mean
 * the platform does not expose them - never assume zero. "{}" when no
 * peer is connected. Valid until the next call on this thread. */
const char *cortiq_peer_stats(void);

#ifdef __cplusplus
}
#endif
#endif /* CORTIQ_H */

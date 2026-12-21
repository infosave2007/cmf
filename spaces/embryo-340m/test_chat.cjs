// Run with node --test test_chat.cjs, no browser or external packages.
const test = require("node:test");
const assert = require("node:assert/strict");
const {chatRequest, readChatStream} = require("./chat.js");

const pair = text => [{role:"user", content:text}, {role:"assistant", content:text}];

test("a question goes alone, a follow-up with the one pair it was asked about", () => {
  assert.deepEqual(chatRequest(" next ").messages, [{role:"user", content:"next"}]);
  assert.deepEqual(chatRequest("next", pair("q")).messages, [...pair("q"), {role:"user", content:"next"}]);
});

test("the longest follow-up fits the limit of the server", () => {
  const r = chatRequest("文".repeat(1500), pair("文".repeat(1500)));
  assert(Buffer.byteLength(JSON.stringify(r)) <= 32768);
});

const chunk = (delta, finish_reason=null) => "data: " + JSON.stringify({choices:[{delta, finish_reason}]}) + "\r\n\r\n";
const stop = chunk({}, "stop"), end = "data: [DONE]";
const read = text => {
  const bytes = new TextEncoder().encode(text);
  let index = 0;
  return readChatStream({
    async read() {
      if (index >= bytes.length) return {done:true};
      const value = bytes.slice(index,index+3);
      index += 3;
      return {value,done:false};
    }
  }, () => {});
};

test("only visible UTF-8 content is the answer; CRLF and trailing DONE are supported", async () => {
  const r = await read(chunk({reasoning_content:"skip"}) + chunk({content:"Ответ: "}) +
    chunk({content:"сорок два"}) + stop + end);
  assert.equal(r.answer,"Ответ: сорок два");
  assert.equal(r.issue,null);
});

test("truncated, stopped or failed responses cannot be followed up", async () => {
  const start = chunk({content:"partial"});
  for (const finish of ["length","max_tokens","cancelled","loop","error"]) {
    assert.equal((await read(start + chunk({},finish) + end)).issue,"partial");
  }
  for (const body of [start + stop, start + end, stop + end, chunk({content:"<think>unfinished"}) + stop + end]) {
    assert.equal((await read(body)).issue, "partial");
  }
  await assert.rejects(read("data: {bad json}\n"));
});

test("tool-only replies are not treated as completed work", async () => {
  for (const delta of [{tool_calls:[{}]}, {content:"<tool_call>{}</tool_call>"}]) {
    assert.equal((await read(chunk(delta) + stop + end)).issue,"tool");
  }
});

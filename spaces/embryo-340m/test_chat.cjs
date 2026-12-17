// Run with node --test test_chat.cjs, no browser or external packages.
const test = require("node:test");
const assert = require("node:assert/strict");
const {chatRequest, readChatStream} = require("./chat.js");

const pair = n => [
  {role:"user", content:"q" + n},
  {role:"assistant", content:"a" + n},
];

test("history starts with the user, even beyond seven turns", () => {
  const turns = [];
  for (let n = 0; n < 16; n++) {
    const request = chatRequest(turns, " next ");
    assert.deepEqual(request.messages, [...turns.slice(-7).flat(), {role:"user",content:"next"}]);
    assert.equal(turns.length, n);
    turns.push(pair(n));
  }
});

test("discard whole pairs, not bytes inside a Unicode message", () => {
  const turns = Array.from({length:7}, () => pair("文".repeat(1450)));
  const r = chatRequest(turns, "новый вопрос");
  assert(Buffer.byteLength(JSON.stringify(r)) <= 32768);
  assert.equal(r.messages.length, 7);
  assert.equal(r.messages[0].content.length,1451);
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

test("only visible UTF-8 content enters context; CRLF and trailing DONE are supported", async () => {
  const r = await read(chunk({reasoning_content:"skip"}) + chunk({content:"Ответ: "}) +
    chunk({content:"сорок два"}) + stop + end);
  assert.equal(r.answer,"Ответ: сорок два");
  assert.equal(r.issue,null);
});

test("truncated, stopped or failed responses must not become turns", async () => {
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

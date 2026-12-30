#!/usr/bin/env python3
"""Exercise the real chat UI, AudioWorklet and WebSocket with virtual devices.

Requires Playwright + Chromium, a loopback test server on :18155, and WAV
questions as in live_check.py. No hardware permissions or real recordings.
The second WAV starts while the model is audible. No manual interrupt event
is ever injected: failing to detect overlap fails the test.
"""
import argparse
import base64
import json
from pathlib import Path
import wave

from playwright.sync_api import sync_playwright

ORIGIN = "http://127.0.0.1:18155"

# Only the physical devices are replaced. Use Web Audio's real clock,
# resampler and rendering thread; never short-circuit the worklet or UI.
SETUP = r"""
async ({first, second}) => {
    const ctx = new AudioContext();
    const load = wav => ctx.decodeAudioData(Uint8Array.from(atob(wav), c => c.charCodeAt(0)).buffer);
    const [q1, q2] = await Promise.all([load(first), load(second)]);
    const mic = ctx.createMediaStreamDestination();
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 240;
    const draw = canvas.getContext("2d");
    const video = canvas.captureStream(10);
    const records = window.testCall = {events: [], pcm: [[], []], ack: false};
    function record(event, data = {}) {
        records.events.push({ms: Math.round(performance.now()), event, ...data});
    }
    const say = buffer => {
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(mic);
        source.start();
    };
    let frame = 0, asked = false;
    const paint = () => {
        draw.fillStyle = asked ? "blue" : "red";
        draw.fillRect(0,0,320,240);
        draw.fillStyle = "white";
        draw.fillRect((frame++ * 7) % 300,10,16,16);
    };
    paint();
    const timer = setInterval(paint, 100);
    navigator.mediaDevices.getUserMedia = async opt => {
        if (opt.audio && !opt.video) {
            await ctx.resume();
            return mic.stream;
        }
        if (opt.video && !opt.audio) return video;
        throw Error("unexpected device request");
    };
    window.finishCall = async () => {
        clearInterval(timer);
        await ctx.close();
        records.released = [...mic.stream.getTracks(), ...video.getTracks()].every(t => t.readyState === "ended");
        return records;
    };
    const Original = window.WebSocket;
    window.WebSocket = class extends Original {
        constructor(url, ...args) {
            if (String(url) !== "ws://127.0.0.1:18155/v1/realtime") throw Error("non-local WebSocket");
            super(url, ...args);
            this.addEventListener("message", ({data}) => {
                if (typeof data === "string") {
                    const body = JSON.parse(data);
                    record(body.type, body);
                    if (body.type === "ready") say(q1);
                    if (body.type === "interrupted") records.ack = true;
                    return;
                }
                const bytes = new Uint8Array(data);
                let text = "";
                for (let i = 0; i < bytes.length; i += 8192)
                    text += String.fromCharCode(...bytes.subarray(i, i + 8192));
                records.pcm[+records.ack].push(btoa(text));
                record("pcm", {bytes: bytes.length, after: records.ack});
                // The causal vocoder can lead with 400 ms of silence.
                // Wait for actual voice at the playback cursor, not just
                // the arrival of a buffer in the WebSocket event loop.
                if (!asked) {
                    const samples = new DataView(data);
                    for (let i = 0; i + 480 <= bytes.length; i += 480) {
                        let sum = 0;
                        for (let k = i; k < i + 480; k += 2)
                            sum += samples.getInt16(k, true) ** 2;
                        if (sum / 240 > 320 ** 2) {
                            asked = true;
                            setTimeout(() => { record("overlap", {duration: q2.duration * 1000}); say(q2); }, i / 48 + 130);
                            break;
                        }
                    }
                }
            });
        }
        send(data) {
            if (typeof data === "string") record("send_" + JSON.parse(data).type);
            else record("mic");
            super.send(data);
        }
    };
}
"""

def run(browser, args):
    page = browser.new_page()
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(ORIGIN + "/") else r.abort())
    page.on("pageerror", lambda err: print("Page error:", err, flush=True))
    page.goto(ORIGIN + "/chat")
    page.locator("#chat-live").click(timeout=30000)
    page.evaluate(SETUP, {
        key: base64.b64encode(p.read_bytes()).decode("ascii")
        for key, p in [("first", args.q1), ("second", args.q2)]
    })
    page.locator("#call-start").click()
    page.wait_for_function("""() => !document.getElementById('call-camera').disabled
        || !document.getElementById('call-error').hidden""", timeout=185000)
    error = page.locator("#call-error")
    if error.is_visible():
        raise RuntimeError(error.inner_text())
    page.locator("#call-camera").click()
    page.wait_for_function("""() => {
        const e = testCall.events;
        if (!document.getElementById('call-error').hidden || e.filter(x => x.event === 'mic').length > 330) return true;
        const q2 = e.find(x => x.event === 'overlap');
        const end = e.find(x => x.epoch === 1 && x.end_of_turn && q2 && x.ms >= q2.ms + q2.duration);
        return end && e.some(x => x.event === 'pcm' && x.ms >= end.ms && performance.now() - x.ms > 2300);
    }""", timeout=45000)
    print("Transcript:", page.locator("#call-lines").text_content(), flush=True)
    err = error.text_content() if error.is_visible() else None
    if page.locator("#call-stop").is_visible():
        page.locator("#call-stop").click()
    result = page.evaluate("finishCall()")
    pcm = result.pop("pcm")
    for name, parts in zip(["before", "after"], pcm):
        with wave.open(str(args.out / (name + ".wav")), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", "no compression"))
            for part in parts:
                f.writeframesraw(base64.b64decode(part))
    (args.out / "events.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    events = result["events"]
    def when(event):
        return [x["ms"] for x in events if x["event"] == event]
    for event in ("ready", "overlap", "send_interrupt", "interrupted"):
        print(event, when(event))
    if err:
        raise RuntimeError(err)
    assert result["released"] and all(pcm)
    assert len(when("send_interrupt")) == len(when("interrupted")) == 1
    start, cut, ack = [when(e)[0] for e in ("overlap", "send_interrupt", "interrupted")]
    assert 0 < cut - start < 1500 and 0 <= ack - cut < 1000
    assert all(any(x.get("camera_seq") and x["epoch"] == i for x in events) for i in (0, 1))
    times = when("mic")
    assert max(b - a for a, b in zip(times, times[1:])) < 300
    assert any(x.get("end_of_turn") and x["epoch"] == 1 for x in events)
    print(f"Automatic interruption: {cut-start} ms; acknowledgment: {ack-cut} ms; {len(times)} mic packets")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("q1", "q2", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--channel", choices=["chrome", "chromium"], help="Use an installed browser with a clean test profile")
    args = parser.parse_args()
    args.out.mkdir()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True, chromium_sandbox=True)
        try:
            run(browser, args)
        finally:
            browser.close()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exercise the local MiniCPM-o full-duplex server with two spoken questions.

    python scripts/minicpmo/live_check.py question1.wav question2.wav NEW_DIR [--camera]

Needs websockets >= 13, numpy and soundfile; --camera also needs Pillow.
No audio devices are opened. The clocked microphone keeps running throughout
inference, playback and interruption. Listen to before.wav and after.wav or
transcribe them separately: this check measures delivery, not answer quality.
"""

import argparse
import asyncio
import base64
from datetime import datetime, timezone
import inspect
import io
import json
from pathlib import Path
from time import monotonic

import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect


URL = "ws://127.0.0.1:18155/v1/realtime"
MIC, SPK = 16_000, 24_000
SAMPLES = MIC // 10
QUIET = bytes(SAMPLES * 2)
MAX_LAG = 2.0


class LocalConnection(connect):
    def process_redirect(self, exc):
        # Do not follow even same-origin HTTP redirects.
        return exc


def question(path):
    with sf.SoundFile(path) as f:
        if f.format not in ("WAV", "WAVEX") or not 0.1 <= len(f) / f.samplerate <= 30:
            raise ValueError(f"{path}: expected a WAV question of 0.1 to 30 seconds")
        rate = f.samplerate
        audio = f.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.005:
        raise ValueError(f"{path}: no usable speech signal")
    if rate != MIC:
        if rate > MIC:
            # Low-pass before downsampling, including common 24/48 kHz TTS inputs.
            kernel = np.sinc(np.arange(-48, 49) * (MIC / rate)) * np.hamming(97)
            audio = np.convolve(audio, kernel / kernel.sum(), mode="same")
        positions = np.arange(round(len(audio) * MIC / rate)) * (rate / MIC)
        audio = np.interp(positions, np.arange(len(audio)), audio)
    pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
    pcm = np.pad(pcm, (0, -len(pcm) % SAMPLES))
    return [p.tobytes() for p in pcm.reshape(-1, SAMPLES)]


def camera_frame(out, second, tick):
    from PIL import Image, ImageDraw

    name, color = ("after", "blue") if second else ("before", "red")
    image = Image.new("RGB", (320, 240), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((6, 6, 313, 233), outline="white", width=3)
    x = (tick * 31) % 272 + 12
    draw.ellipse((x, 16, x + 18, 34), fill="white")
    jpeg = io.BytesIO()
    image.save(jpeg, "JPEG", quality=85)
    path = out / f"{name}.jpg"
    if not path.exists():
        with path.open("xb") as f:
            f.write(jpeg.getvalue())
    return json.dumps({"type": "frame", "data": base64.b64encode(jpeg.getvalue()).decode()})


def save_audio(path, packets, rate):
    samples = np.frombuffer(b"".join(packets), dtype="<i2")
    with path.open("x+b") as f:
        sf.write(f, samples, rate, format="WAV", subtype="PCM_16")
    signal = samples.astype(np.float32) / 32768
    frames = np.pad(signal, (0, -len(signal) % (rate // 100))).reshape(-1, rate // 100)
    active = np.count_nonzero(np.mean(frames ** 2, axis=1) > 1e-6)
    duration = round(len(samples) * 1000 / rate, 2)
    return {
        "duration_ms": duration,
        "active_ms": min(duration, int(active) * 10),
        "peak": float(np.max(np.abs(signal), initial=0)),
    }


def timing(values):
    if not values:
        return {}
    return {k: round(float(v), 2) for k, v in (
        ("last", values[-1]), ("max", max(values)), ("p95", np.percentile(values, 95)),
    )}


class Call:
    def __init__(self, args, journal):
        self.args, self.journal = args, journal
        self.started = monotonic()
        self.start = self.cut = self.ack = None
        self.cut_packet = self.seq = self.cancelled_units = 0
        self.sent, self.discarded, self.failures = [], [], []
        self.units = [[], []]
        self.audio = [[], []]
        self.first = [None, None]
        self.last_pcm = self.end_turn = None
        self.errors_ms, self.lag_ms, self.audio_lag_ms = [], [], []
        self.frames = self.stale = 0
        self.q1_packets = self.q2_packets = 0
        self.recovered = False
        self.overlap = None
        self.projected = [[], []]
        self.log("begin", url=URL, utc=datetime.now(timezone.utc).isoformat())

    def log(self, event, **data):
        row = {"ms": round((monotonic() - self.started) * 1000, 2), "event": event,
               "packets_sent": len(self.sent), **data}
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=self.journal, flush=True)

    def fail(self, reason):
        if reason not in self.failures:
            self.failures.append(reason)
            self.log("failed", reason=reason)

    async def microphone(self, ws, q1, q2, camera):
        # Absolute deadlines, not sleep(0.1) after each send. Never burst
        # delayed packets at the server to manufacture an apparent catch-up.
        while True:
            i = len(self.sent)
            target = self.start + (i + 1) / 10
            await asyncio.sleep(max(0, target - monotonic()))
            async with self.lock:
                second = self.cut is not None
                index = i - (self.cut_packet if second else 0)
                q = q2 if second else q1
                speech = 0 <= index < len(q)
                packet = q[index] if speech else QUIET
                if camera and i % 10 == 0:
                    await ws.send(camera_frame(self.args.out, second, i // 10))
                    self.frames += 1
                    self.log("camera", color="blue" if second else "red")
                if monotonic() - target > 0.08:
                    raise RuntimeError("missed 100 ms microphone deadline")
                self.sent.append(packet)
                await ws.send(packet)
                jitter = (monotonic() - target) * 1000
                self.errors_ms.append(jitter)
                self.log("mic", source=f"q{1 + second}" if speech else "silence",
                         schedule_error_ms=round(jitter, 2))
            if self.cut and not self.ack and monotonic() - self.cut > 1:
                raise RuntimeError("no interrupt acknowledgment within one second")
            if len(self.sent) % 10:
                continue
            if index + 1 >= len(q) + self.args.wait * 10:
                break
            if (second and index + 1 >= len(q) and self.end_turn and self.last_pcm
                    and self.last_pcm >= self.end_turn and monotonic() - self.last_pcm >= 1):
                break
        self.log("mic_end", pending_units=len(self.sent) // 10 - self.seq)
        # Drain after a whole second of capture; account for this time in
        # receipt lag, never in the synthetic microphone's duration.
        await asyncio.sleep(MAX_LAG + 0.1)

    def unit(self, msg, now):
        p, elapsed = msg["p_speak"], msg["elapsed_ms"]
        speak, end, text = msg["speaking"], msg["end_of_turn"], msg["text"]
        if not (type(p) in (int, float) and 0 <= p <= 1 and type(elapsed) is int
                and elapsed >= 0 and type(speak) is bool and type(end) is bool
                and isinstance(text, str) and (speak or not (end or text))):
            raise ValueError("invalid unit, p_speak, or elapsed_ms")
        epoch = int(self.ack is not None)
        if type(msg["epoch"]) is not int or msg["epoch"] != epoch:
            raise ValueError(f"stale unit epoch {msg['epoch']}, expected {epoch}")
        if type(msg["seq"]) is not int or msg["seq"] != self.seq + 1:
            raise ValueError(f"out-of-order unit {msg['seq']}, expected {self.seq + 1}")
        if msg["seq"] > len(self.sent) // 10:
            raise ValueError("unit without a completed 1 s input")
        self.seq = msg["seq"]
        lag = (now - self.start - self.seq) * 1000
        self.lag_ms.append(lag)
        self.log("unit", input_second=self.seq, epoch=epoch, lag_ms=round(lag, 2), unit=msg)
        if self.cut and not self.ack:
            return
        self.units[epoch].append((self.seq, msg))
        frame = msg.get("camera_seq")
        if frame is not None:
            if (not self.args.camera or type(frame) is not int or not 0 < frame <= self.seq
                    or (epoch and (frame - 1) * 10 < self.cut_packet)
                    or (self.projected[epoch] and frame <= self.projected[epoch][-1])):
                raise ValueError(f"stale or invalid camera frame {frame}")
            self.projected[epoch].append(frame)
        if epoch and end and self.seq * 10 >= self.cut_packet + self.q2_packets:
            self.end_turn = now

    def speech_units(self, epoch):
        # Voice.push may buffer a short initial unit. Each middle unit
        # generates 25 codes and the final one flushes the remainder.
        speakers, required = [], []
        first = True
        for seq, unit in self.units[epoch]:
            if unit["speaking"]:
                speakers.append(seq)
                if not first or unit["end_of_turn"]:
                    required.append(seq)
                first = unit["end_of_turn"]
        return speakers, required

    async def pcm(self, ws, data, now):
        if not data or len(data) % 2:
            raise ValueError("invalid PCM16 output")
        epoch = int(self.ack is not None)
        samples = np.frombuffer(data, dtype="<i2")
        nonzero = bool(samples.any())
        speakers, required = self.speech_units(epoch)
        pending = self.cut is not None and self.ack is None
        stale = (len(self.audio[epoch]) >= len(speakers)
                 or (epoch and nonzero and data in self.audio[0]))
        if pending or stale:
            self.discarded.append(data)
            if not pending:
                self.stale += 1
                self.fail("stale or unmatched PCM after ack" if epoch else "unexpected PCM")
            self.log("discarded_pcm", pending_ack=pending, samples=len(samples), nonzero=nonzero)
            return
        # The binary format has no IDs. Even if every optional first unit
        # were empty, packet i can't belong to a unit later than required[i].
        i = len(self.audio[epoch])
        latest = required[i] if i < len(required) else speakers[-1]
        lag = (now - self.start - latest) * 1000
        self.audio_lag_ms.append(lag)
        self.audio[epoch].append(data)
        self.last_pcm = now
        if epoch and nonzero and latest * 10 >= self.cut_packet + self.q2_packets:
            self.recovered = True
        self.log("pcm", epoch=epoch, samples=len(samples), nonzero=nonzero,
                 latest_input_second=latest, lag_lower_bound_ms=round(lag, 2))
        if (len(samples) and np.mean(samples.astype(np.float32) ** 2) > 32 ** 2
                and self.first[epoch] is None and (epoch or latest * 10 >= self.q1_packets)):
            self.first[epoch] = now
        if not epoch and self.overlap is None and latest * 10 >= self.q1_packets:
            # A nonempty packet may start with several hundred ms of silence.
            # Interrupt during speech, not while a silent lead-in is playing.
            width = SPK // 100
            frames = samples[:len(samples) // width * width].astype(np.float32).reshape(-1, width)
            audible = np.flatnonzero(np.mean(frames ** 2, axis=1) > 320 ** 2)
            if len(audible):
                self.overlap = asyncio.create_task(self.interrupt(ws, now, audible[0] / 100))

    async def interrupt(self, ws, received, onset):
        await asyncio.sleep(onset + 0.16)
        async with self.lock:
            self.cut_packet = len(self.sent)
            self.cut = monotonic()
            await ws.send('{"type":"interrupt"}')
            self.log("interrupt", since_pcm_ms=round(1000 * (self.cut - received), 2),
                     onset_ms=round(1000 * onset, 2))

    async def receive(self, ws):
        while True:
            data = await ws.recv()
            now = monotonic()
            if isinstance(data, bytes):
                await self.pcm(ws, data, now)
                continue
            msg = json.loads(data)
            kind = msg["type"]
            if kind == "unit":
                self.unit(msg, now)
            elif kind == "interrupted" and self.cut and not self.ack:
                if type(msg["epoch"]) is not int or msg["epoch"] != 1:
                    raise ValueError("interrupt did not advance the epoch")
                self.ack = now
                # The capture buffer retains the fractional input second.
                # Completed old units still in flight are cancelled, not lag.
                self.cancelled_units = self.cut_packet // 10 - self.seq
                self.seq = self.cut_packet // 10
                self.log("interrupted", ack_ms=round(1000 * (now - self.cut), 2),
                         cancelled_units=self.cancelled_units)
            elif kind == "error":
                raise RuntimeError(msg["message"])
            else:
                raise ValueError(f"unexpected control message: {kind}")

    async def run(self):
        self.lock = asyncio.Lock()
        q1, q2 = question(self.args.q1), question(self.args.q2)
        self.q1_packets, self.q2_packets = len(q1), len(q2)
        camera = self.args.camera
        if camera:
            camera_frame(self.args.out, False, 0)  # initialize JPEG before starting the clock
        self.log("questions", q1_packets=len(q1), q2_packets=len(q2))
        options = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
        async with LocalConnection(URL, compression=None, close_timeout=2, **options) as ws:
            self.log("connected")
            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=185))
            if (ready.get("type"), ready.get("input_rate"), ready.get("output_rate")) != ("ready", MIC, SPK):
                raise ValueError(f"expected ready at 16/24 kHz: {ready}")
            self.start = monotonic()
            self.log("ready", ready=ready)
            tasks = [asyncio.create_task(self.receive(ws)),
                     asyncio.create_task(self.microphone(ws, q1, q2, camera))]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                if self.overlap is not None:
                    tasks.append(self.overlap)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        if self.cut_packet < len(q1):
            self.fail("first answer missing or arrived before question 1 finished")
        if len(self.sent) < self.cut_packet + len(q2):
            self.fail("question 2 was not delivered in full")

    def report(self):
        out = self.args.out
        save_audio(out / "sent.wav", self.sent, MIC)
        if self.discarded:
            save_audio(out / "discarded.wav", self.discarded, SPK)
        replies = {}
        for i, name in enumerate(("before", "after")):
            stats = save_audio(out / f"{name}.wav", self.audio[i], SPK)
            replies[name] = {**stats, "units": len(self.units[i]),
                             "text": "".join(u["text"] for _, u in self.units[i])}
            if not self.first[i] or stats["active_ms"] < (100 if i else 10):
                self.fail(f"missing or silent speech: {name}")
        if self.args.camera and not all(self.projected):
            self.fail("missing projected camera frame before or after interruption")
        if not self.ack or self.ack - self.cut > 1:
            self.fail("missing or slow interrupt acknowledgment")
        if not self.recovered or not self.end_turn or not self.last_pcm or self.last_pcm < self.end_turn:
            self.fail("second answer did not finish with audio")
        if len(self.audio[1]) < len(self.speech_units(1)[1]):
            self.fail("missing PCM for one or more post-interrupt speaking units")
        if self.seq != len(self.sent) // 10:
            self.fail("undrained input units")
        if max(self.lag_ms + self.audio_lag_ms, default=0) >= MAX_LAG * 1000:
            self.fail("real-time lag reached two seconds")
        result = {
            "status": "failed" if self.failures else "passed", "failures": self.failures,
            "ready_ms": round((self.start - self.started) * 1000, 2) if self.start else None,
            "ack_ms": round((self.ack - self.cut) * 1000, 2) if self.ack else None,
            "first_pcm_after_question_ms": [
                round((t - self.start - packets / 10) * 1000, 2) if t else None
                for t, packets in zip(self.first, (self.q1_packets, self.cut_packet + self.q2_packets))
            ],
            "input_packets": len(self.sent), "camera_frames": self.frames,
            "projected_frames": self.projected,
            "mic_schedule_error_ms": timing(self.errors_ms),
            "server_unit_ms": timing([u["elapsed_ms"] for units in self.units for _, u in units]),
            "unit_lag_ms": timing(self.lag_ms), "pcm_lag_lower_bound_ms": timing(self.audio_lag_ms),
            "pending_units": len(self.sent) // 10 - self.seq, "cancelled_units": self.cancelled_units,
            "discarded_pcm_packets": len(self.discarded), "stale_pcm_packets": self.stale,
            "replies": replies,
        }
        self.log("result", **result)
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        with (out / "report.json").open("x", encoding="utf8") as f:
            print(output, file=f)
        print(output)
        return int(bool(self.failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q1", type=Path)
    parser.add_argument("q2", type=Path)
    parser.add_argument("out", type=Path, help="new directory; existing paths are refused")
    parser.add_argument("--camera", action="store_true", help="one red/blue JPEG per second")
    parser.add_argument("--wait", type=int, default=15, help="response window per question, seconds")
    args = parser.parse_args()
    if not 3 <= args.wait <= 60:
        parser.error("--wait must be 3..60 seconds")
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as e:
        parser.error(str(e))
    with (args.out / "events.jsonl").open("x", encoding="utf8") as journal:
        call = Call(args, journal)
        try:
            asyncio.run(call.run())
        except (Exception, KeyboardInterrupt) as exc:
            call.fail(f"{type(exc).__name__}: {exc}")
        return call.report()


if __name__ == "__main__":
    raise SystemExit(main())

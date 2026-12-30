"use strict";

// AudioWorklet. Input 0: mono mic. Input 1: the reply *as it plays*, not
// what may be queued for later. Never copy either one to the output.
class LiveCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new DataView(new ArrayBuffer(3200)); // 100 ms, PCM16-LE
    this.count = this.phase = this.level = 0;
    this.mic = this.reply = this.frames = this.voice = this.tail = 0;
    this.floor = .004;
    this.window = Math.round(sampleRate / 50);

    // The AudioContext runs at the device rate to support both the mic
    // and speakers. Windowed-sinc low-pass before downsampling; keep the
    // delay line and integer sample clock across render quanta and packets.
    const n = this.taps = 2 * Math.ceil(sampleRate / 2000);
    const cutoff = Math.min(.48, 7000 / sampleRate);
    this.pos = 0;
    this.history = new Float32Array(n * 2);
    this.filters = Array.from({ length: 33 }, (_, p) => {
      const h = new Float32Array(n);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const x = Math.PI * (i - (n / 2 - 1) - p / 32);
        h[i] = (x ? Math.sin(2 * cutoff * x) / x : 2 * cutoff) * (.5 + .5 * Math.cos(2 * x / n));
        sum += h[i];
      }
      for (let i = 0; i < n; i++) h[i] /= sum;
      return h;
    });
  }

  // Require sustained near-end speech (8 consecutive 20 ms windows).
  // Let short pauses in a reply pass, but don't trigger on silence,
  // isolated clicks, or simply because the server says "speaking".
  detect() {
    const mic = Math.sqrt(this.mic / this.window), reply = Math.sqrt(this.reply / this.window);
    this.mic = this.reply = this.frames = 0;
    this.level = Math.max(this.level, mic);
    const audible = reply > .003;
    if (audible) this.tail = 3;
    else if (this.tail) this.tail--;
    if (!this.tail) this.floor += .04 * (Math.min(mic, .02) - this.floor);
    const speech = this.tail && mic > Math.max(.02, this.floor * 3, .2 * reply);
    this.voice = speech ? this.voice + 1 : 0;
    if (!speech) this.interrupted = false;
    if (audible && this.voice >= 8 && !this.interrupted) {
      this.interrupted = true;
      this.port.postMessage({ interrupt: true });
    }
  }

  process(inputs) {
    const mic = inputs[0][0], reply = inputs[1][0];
    if (!mic) return true;
    const h = this.history, n = this.taps;
    for (let i = 0; i < mic.length; i++) {
      this.mic += mic[i] * mic[i];
      if (reply) this.reply += reply[i] * reply[i];
      if (++this.frames === this.window) this.detect();
      if (!this.pos) this.pos = n;
      this.pos--;
      h[this.pos] = h[this.pos + n] = mic[i];
      this.phase += 16000;
      while (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        const f = this.filters[Math.round(this.phase / 500)];
        let value = 0;
        for (let j = 0; j < n; j++) value += f[j] * h[this.pos + j];
        this.packet.setInt16(this.count * 2, Math.max(-32768, Math.min(32767, Math.round(value * 32768))), true);
        if (++this.count === 1600) {
          const pcm = this.packet.buffer;
          this.port.postMessage({ pcm, level: this.level }, [pcm]);
          this.packet = new DataView(new ArrayBuffer(3200));
          this.count = this.level = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("cortiq-live-capture", LiveCapture);

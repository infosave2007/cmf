"""Package the official MiniCPM-o 5.5 default voice once, at conversion.

The runtime uses the resulting CMF alone. It never opens an ONNX model, loads
pickle data, runs Python or needs the separate audio tokenizer. Reference:
OpenBMB MiniCPM-o-5_5 360ce87c and minicpmo-utils 2.0.7 Token2wav._prepare_prompt.
"""
import argparse
import hashlib
from pathlib import Path

# Only the pinned assets below are accepted, before loading any checkpoint.
ASSETS = {
    "assets/ref_audio_en.wav": [
        1397732,
        "6f13a44f85a3fdd2710032401674a197e7f2660e274968f78e2944c5abab3f70"
    ],
    "assets/token2wav_causal_vocoder/campplus.onnx": [
        28303423,
        "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"
    ],
    "assets/token2wav_causal_vocoder/flow.pt": [
        623466603,
        "15ccff24256ff61537c7f8b51e025116b83405f3fb017b54b008fc97da115446"
    ],
    "assets/token2wav_causal_vocoder/hift.pt": [
        83224239,
        "70997e384cb034fa9a33c875f357e4f3809defb46116fabed8ae31d57e9a02ec"
    ],
    "assets/token2wav_causal_vocoder/hift_original.pt": [
        83390254,
        "3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879"
    ],
    "assets/token2wav_causal_vocoder/speech_tokenizer_v2_25hz.onnx": [
        496082973,
        "d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71"
    ]
}


def check(root):
    for name, (size, digest) in ASSETS.items():
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"{name}: unexpected size")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"{name}: SHA-256 mismatch")


def prepare(root):
    import librosa
    import onnxruntime as ort
    import s3tokenizer
    import soundfile as sf
    import torch
    import torchaudio as ta
    from safetensors.torch import save_file

    out = root / "assets/token2wav.safetensors"
    if out.exists():
        raise FileExistsError(out)
    base = root / "assets/token2wav_causal_vocoder"
    torch.set_num_threads(min(8, torch.get_num_threads()))
    with torch.inference_mode():
        samples, rate = sf.read(root / "assets/ref_audio_en.wav", dtype="float32")
        # The chat uses a 16 kHz reference. Pass exactly the same PCM through
        # S3, CampPlus and the 24 kHz mel frontend as through the APM tower.
        pcm = ta.functional.resample(torch.from_numpy(samples), rate, 16000)
        pcm = pcm.mul(32768).round().clamp(-32768, 32767).div(32768)
        enc = s3tokenizer.load_model(str(base / "speech_tokenizer_v2_25hz.onnx")).cpu().eval()
        feat, length = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(pcm)])
        codes, lengths = enc.quantize(feat, length)
        codes = codes[0, :int(lengths[0])].float()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(base / "campplus.onnx"), opts, providers=["CPUExecutionProvider"])
        bank = ta.compliance.kaldi.fbank(pcm[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        signal = (bank - bank.mean(0, keepdim=True)).unsqueeze(0).numpy()
        speaker = torch.from_numpy(session.run(None, {session.get_inputs()[0].name: signal})[0]).flatten()
        signal = ta.functional.resample(pcm, 16000, 24000)
        signal = torch.nn.functional.pad(signal[None], (720, 720), mode="reflect")[0]
        spectrum = torch.stft(signal, 1920, 480, window=torch.hann_window(1920),
                              center=False, return_complex=True)
        basis = librosa.filters.mel(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=8000)
        mel = torch.from_numpy(basis) @ (spectrum.abs().square() + 1e-9).sqrt()
        mel = mel.clamp_min(1e-5).log()
        mel = torch.nn.functional.pad(mel, (0, 2 * len(codes) - mel.size(1)), mode="replicate").T
        if not (len(codes) and codes.min() >= 0 and codes.max() < 6561 and speaker.shape == (192,)):
            raise ValueError("unexpected voice token or speaker shape")
        data = {"token2wav.voice." + key: value.contiguous() for key, value in
                dict(pcm=pcm, codes=codes, speaker=speaker, mel=mel).items()}
        print("Voice:", {k: tuple(v.shape) for k, v in data.items()}, flush=True)
        for name, file in (("flow", "flow.pt"), ("hift", "hift_original.pt"),
                           ("hift_causal", "hift.pt")):
            tensors = torch.load(base / file, map_location="cpu", weights_only=True)
            for key, value in tensors.items():
                key = key.removeprefix("generator.")
                data[f"token2wav.{name}.{key}"] = value.contiguous()
        for key, value in data.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"invalid tensor {key}")
        import tempfile
        with tempfile.TemporaryDirectory(dir=out.parent) as d:
            tmp = Path(d) / out.name
            save_file(data, tmp)
            out.hardlink_to(tmp)
        print(f"{len(data)} tensors, {out.stat().st_size} bytes: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    check(args.root)
    prepare(args.root)

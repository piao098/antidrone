"""Create causal log-Mel audio reports aligned to fusion timestamps."""

from __future__ import annotations

import argparse
import io
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_index(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def window_feature(blob: bytes, sample_rate: int = 48000,
                   window_seconds: float = 0.5, n_mels: int = 40) -> dict:
    audio, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    wanted = round(window_seconds * sr)
    if len(mono) >= wanted:
        mono = mono[-wanted:]
    else:
        mono = np.pad(mono, (wanted - len(mono), 0))
    power = float(np.mean(mono * mono))
    energy_dbfs = 10.0 * np.log10(power + 1e-12)
    frame_length = min(1024, len(mono))
    hop = 256
    rms = librosa.feature.rms(y=mono, frame_length=frame_length,
                              hop_length=hop, center=False).reshape(-1)
    low = float(np.percentile(rms, 20)) if len(rms) else 0.0
    high = float(np.percentile(rms, 90)) if len(rms) else 0.0
    snr_estimate = 20.0 * np.log10((high + 1e-8) / (low + 1e-8))
    mel = librosa.feature.melspectrogram(
        y=mono, sr=sr, n_fft=1024, hop_length=hop, n_mels=n_mels,
        fmin=50.0, fmax=min(12000.0, sr / 2), power=2.0)
    logmel = 10.0 * np.log10(mel + 1e-10)
    flatness = librosa.feature.spectral_flatness(y=mono, n_fft=1024,
                                                 hop_length=hop)
    return {
        "valid": True,
        "sample_rate": int(sr),
        "window_seconds": window_seconds,
        "energy_dbfs": energy_dbfs,
        "snr_estimate_db": float(snr_estimate),
        "spectral_flatness": float(flatness.mean()),
        "logmel_mean": logmel.mean(axis=1).astype(float).tolist(),
        "logmel_std": logmel.std(axis=1).astype(float).tolist(),
    }


def run(fusion_reports: str, audio_dir: str, output: str,
        window_seconds: float = 0.5) -> dict:
    audio_root = Path(audio_dir)
    streams = {}
    for channel in range(1, 5):
        key = f"audio{channel}"
        index = load_index(audio_root / f"{key}.jsonl")
        streams[key] = {
            "index": index,
            "times": [x["timestamp"] for x in index],
            "data": (audio_root / f"{key}.mp3").read_bytes(),
        }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {key: 0 for key in streams}
    rows = 0
    with Path(fusion_reports).open(encoding="utf-8") as source, \
            output_path.open("w", encoding="utf-8") as target:
        for line in source:
            base = json.loads(line)
            timestamp = base["timestamp"]
            report = {"timestamp": timestamp, "channels": {}}
            for key, stream in streams.items():
                times = stream["times"]
                lo = bisect_left(times, timestamp - window_seconds)
                hi = bisect_right(times, timestamp)
                if hi - lo < 2:
                    report["channels"][key] = {"valid": False,
                        "missing_reason": "insufficient_packets"}
                    continue
                start = stream["index"][lo]["offset"]
                last = stream["index"][hi - 1]
                end = last["offset"] + last["length"]
                try:
                    feature = window_feature(stream["data"][start:end],
                                             window_seconds=window_seconds)
                    feature["packet_count"] = hi - lo
                    feature["start_timestamp"] = times[lo]
                    feature["end_timestamp"] = times[hi - 1]
                    report["channels"][key] = feature
                    counts[key] += 1
                except Exception as exc:
                    report["channels"][key] = {"valid": False,
                        "missing_reason": type(exc).__name__}
            target.write(json.dumps(report, separators=(",", ":")) + "\n")
            rows += 1
    return {"rows": rows, "valid": counts, "output": str(output_path),
            "window_seconds": window_seconds}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fusion_reports")
    parser.add_argument("audio_dir")
    parser.add_argument("output")
    parser.add_argument("--window-seconds", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(run(args.fusion_reports, args.audio_dir, args.output,
                         args.window_seconds), indent=2))


if __name__ == "__main__":
    main()

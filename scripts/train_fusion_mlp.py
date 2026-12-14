"""Train a small single-time MMAUD report-fusion baseline.

Features are derived only from sensor reports; Leica targets are used only as
labels. Validation rows are selected by the upstream contiguous-time split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


def num(value: object) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError):
        return 0.0


def fixed(values: object, width: int, log_first: bool = False) -> list[float]:
    seq = list(values) if isinstance(values, (list, tuple)) else []
    out = [num(x) for x in seq[:width]]
    out.extend([0.0] * (width - len(out)))
    if log_first and seq:
        out[0] = math.log1p(max(0.0, out[0]))
    return out


def candidate_features(sensor: dict, kind: str, top_k: int = 4) -> list[float]:
    candidates = sensor.get("candidates", []) if isinstance(sensor, dict) else []
    result = [float(bool(sensor.get("valid"))), num(sensor.get("age_seconds")),
              math.log1p(max(0.0, num(sensor.get("point_count"))))]
    for i in range(top_k):
        c = candidates[i] if i < len(candidates) else {}
        result.append(float(bool(c)))
        result.extend(fixed(c.get("position_sensor"), 3))
        if kind in {"lidar", "radar"}:
            result.extend(fixed(c.get("extent"), 3))
            result.append(math.log1p(max(0.0, num(c.get("point_count")))))
            result.append(num(c.get("range", c.get("range_from_position"))))
        if kind == "lidar":
            cov = c.get("covariance_sensor", [])
            diag = [cov[j][j] if len(cov) > j and len(cov[j]) > j else 0.0
                    for j in range(3)]
            result.extend(fixed(diag, 3))
        elif kind == "radar":
            f = c.get("features", {})
            for key in ("Doppler", "Power"):
                stat = f.get(key, {})
                result.extend([num(stat.get("mean")), num(stat.get("std"))])
        elif kind == "track":
            result.extend(fixed(c.get("reported_velocity_fields"), 3))
            result.extend([num(c.get("reported_class")),
                           num(c.get("reported_confidence"))])
    return result


def encode(record: dict) -> list[float]:
    x = record["inputs"]
    features: list[float] = []
    vision = x.get("vision", {})
    for side in ("left", "right"):
        view = vision.get("views", {}).get(side, {})
        detections = view.get("detections", [])
        det = max(detections, key=lambda d: num(d.get("confidence")), default={})
        features.append(float(bool(det)))
        features.extend([num(det.get("confidence")),
                         *fixed(det.get("center_normalized"), 2),
                         *fixed(det.get("size_normalized"), 2)])
    features.extend(candidate_features(x.get("lidar_360", {}), "lidar"))
    features.extend(candidate_features(x.get("livox_avia", {}), "lidar"))
    features.extend(candidate_features(x.get("radar_points", {}), "radar"))
    features.extend(candidate_features(x.get("radar_tracks", {}), "track"))
    audio = x.get("audio", {}).get("channels", {})
    for channel in ("audio1", "audio2", "audio3", "audio4"):
        a = audio.get(channel, {})
        features.extend([float(bool(a.get("valid"))), num(a.get("energy_dbfs")),
                         num(a.get("snr_estimate_db")),
                         num(a.get("spectral_flatness")),
                         *fixed(a.get("logmel_mean"), 40),
                         *fixed(a.get("logmel_std"), 40)])
    return features


def read_data(specs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[float]]:
    xs, ys, splits, sequences, timestamps = [], [], [], [], []
    for spec in specs:
        sequence, filename = spec.split("=", 1)
        with Path(filename).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                split = row.get("split")
                if split not in {"train", "validation", "gap"}:
                    raise ValueError(f"missing/invalid split in {filename}")
                target = row["target"]["position_world"]
                if len(target) != 3 or not all(math.isfinite(num(v)) for v in target):
                    continue
                xs.append(encode(row))
                ys.append([num(v) for v in target])
                splits.append(split)
                sequences.append(sequence)
                timestamps.append(num(row.get("timestamp")))
    if not xs:
        raise ValueError("no valid labeled records")
    widths = {len(v) for v in xs}
    if len(widths) != 1:
        raise ValueError(f"inconsistent feature widths: {sorted(widths)}")
    return (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32),
            splits, sequences, timestamps)


class Regressor(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_size, 128), nn.GELU(),
                                 nn.Dropout(0.15), nn.Linear(128, 64),
                                 nn.GELU(), nn.Linear(64, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    delta = pred - truth
    distance = np.linalg.norm(delta, axis=1)
    return {"rows": int(len(truth)),
            "mae_m": float(np.mean(np.abs(delta))),
            "rmse_m": float(np.sqrt(np.mean(delta ** 2))),
            "mean_3d_error_m": float(np.mean(distance)),
            "median_3d_error_m": float(np.median(distance)),
            "p90_3d_error_m": float(np.percentile(distance, 90))}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grouped_metrics(pred: np.ndarray, truth: np.ndarray,
                    indices: np.ndarray, sequences: list[str]) -> dict[str, dict]:
    result = {}
    for sequence in sorted({sequences[i] for i in indices}):
        local = [j for j, i in enumerate(indices) if sequences[i] == sequence]
        result[sequence] = metrics(pred[local], truth[local])
    return result


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    X, Y, splits, sequences, timestamps = read_data(args.data)
    train_idx = np.array([i for i, s in enumerate(splits) if s == "train"])
    val_idx = np.array([i for i, s in enumerate(splits) if s == "validation"])
    if not len(train_idx) or not len(val_idx):
        raise ValueError("need both train and validation rows")
    # Fit all normalization statistics on training rows only.
    x_mean, x_std = X[train_idx].mean(0), X[train_idx].std(0)
    x_std[x_std < 1e-6] = 1.0
    y_mean, y_std = Y[train_idx].mean(0), Y[train_idx].std(0)
    y_std[y_std < 1e-6] = 1.0
    Xn = (X - x_mean) / x_std
    Yn = (Y - y_mean) / y_std
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    data_files = []
    for spec in args.data:
        sequence, filename = spec.split("=", 1)
        path = Path(filename).resolve()
        data_files.append({"sequence": sequence, "path": str(path),
                           "bytes": path.stat().st_size,
                           "sha256": sha256_file(path)})
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": "fixed_top4_report_mlp",
        "seed": args.seed, "epochs": args.epochs,
        "patience": args.patience, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "sampling": args.sampling,
        "selection_metric": "macro_sequence_rmse_m",
        "data_files": data_files,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2),
                                         encoding="utf-8")
    model = Regressor(X.shape[1]).to(device)
    train_ds = TensorDataset(torch.from_numpy(Xn[train_idx]),
                             torch.from_numpy(Yn[train_idx]))
    generator = torch.Generator().manual_seed(args.seed)
    train_sequence_counts = Counter(sequences[i] for i in train_idx)
    if args.sampling == "sequence_balanced":
        weights = torch.tensor(
            [1.0 / train_sequence_counts[sequences[i]] for i in train_idx],
            dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_idx),
                                        replacement=True, generator=generator)
        loader = DataLoader(train_ds, batch_size=args.batch_size,
                            sampler=sampler)
    else:
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                            generator=generator)
    tx = torch.from_numpy(Xn[val_idx]).to(device)
    ty = torch.from_numpy(Y[val_idx]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    best_score, best_state, stale, best_epoch = float("inf"), None, 0, 0
    history_path = output / "training_history.jsonl"
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            model.train(); loss_sum = 0.0; seen = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.smooth_l1_loss(model(xb), yb)
                loss.backward(); optimizer.step()
                loss_sum += float(loss.detach()) * len(xb); seen += len(xb)
            model.eval()
            with torch.no_grad():
                pred = model(tx).cpu().numpy() * y_std + y_mean
            overall = metrics(pred, Y[val_idx])
            by_sequence = grouped_metrics(pred, Y[val_idx], val_idx, sequences)
            score = float(np.mean([m["rmse_m"] for m in by_sequence.values()]))
            improved = score < best_score
            row = {"epoch": epoch, "train_loss": loss_sum / seen,
                   "validation": overall,
                   "validation_macro_sequence_rmse_m": score,
                   "validation_by_sequence": by_sequence,
                   "improved": improved}
            history.write(json.dumps(row, separators=(",", ":")) + "\n")
            history.flush()
            if improved:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= args.patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(tx).cpu().numpy() * y_std + y_mean
    mean_pred = np.repeat(Y[train_idx].mean(0, keepdims=True), len(val_idx), axis=0)
    torch.save({"state_dict": model.state_dict(), "input_size": X.shape[1]},
               output / "model.pt")
    np.savez(output / "normalization.npz", x_mean=x_mean, x_std=x_std,
             y_mean=y_mean, y_std=y_std)
    report = {
        "model": "fixed_top4_report_mlp",
        "feature_size": int(X.shape[1]),
        "sequences": sorted(set(sequences)),
        "sampling": args.sampling,
        "selection_metric": "macro_sequence_rmse_m",
        "best_selection_score": best_score,
        "train_sequence_counts": dict(sorted(train_sequence_counts.items())),
        "counts": {"total": len(X), "train": len(train_idx),
                   "validation": len(val_idx),
                   "gap": sum(s == "gap" for s in splits)},
        "device": str(device), "best_epoch": best_epoch,
        "validation": metrics(val_pred, Y[val_idx]),
        "training_mean_baseline": metrics(mean_pred, Y[val_idx]),
        "validation_by_sequence": grouped_metrics(
            val_pred, Y[val_idx], val_idx, sequences),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    with (output / "validation_predictions.jsonl").open("w", encoding="utf-8") as f:
        for j, i in enumerate(val_idx):
            error = float(np.linalg.norm(val_pred[j] - Y[i]))
            f.write(json.dumps({
                "sequence": sequences[i], "timestamp": timestamps[i],
                "position_true": Y[i].tolist(),
                "position_predicted": val_pred[j].tolist(),
                "error_3d_m": error,
            }, separators=(",", ":")) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="append", required=True,
                   help="Repeat as SEQUENCE=path/to/model_input.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampling", choices=("sequence_balanced", "rows"),
                   default="sequence_balanced")
    args = p.parse_args()
    print(json.dumps(train(args), indent=2))


if __name__ == "__main__":
    main()

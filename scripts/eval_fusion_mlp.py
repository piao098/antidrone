"""Evaluate a trained fusion MLP on complete held-out sequences."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from train_fusion_mlp import Regressor, encode, metrics


def evaluate(model_dir: Path, specs: list[str], output: Path) -> dict:
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu",
                            weights_only=True)
    norm = np.load(model_dir / "normalization.npz")
    model = Regressor(int(checkpoint["input_size"]))
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    sequence_rows: dict[str, list[dict]] = {}
    for spec in specs:
        sequence, filename = spec.split("=", 1)
        rows = [json.loads(line) for line in Path(filename).open(encoding="utf-8")]
        if not rows:
            raise ValueError(f"empty test sequence: {sequence}")
        sequence_rows[sequence] = rows
    output.mkdir(parents=True, exist_ok=False)
    report = {"model_dir": str(model_dir), "sequences": {}}
    all_pred, all_truth, all_baseline = [], [], []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for sequence, rows in sequence_rows.items():
            x = np.asarray([encode(r) for r in rows], dtype=np.float32)
            if x.shape[1] != checkpoint["input_size"]:
                raise ValueError(f"feature width mismatch for {sequence}")
            truth = np.asarray([r["target"]["position_world"] for r in rows],
                               dtype=np.float32)
            if not np.isfinite(truth).all():
                raise ValueError(f"nonfinite truth in {sequence}")
            xn = (x - norm["x_mean"]) / norm["x_std"]
            with torch.no_grad():
                pred = model(torch.from_numpy(xn)).numpy()
            pred = pred * norm["y_std"] + norm["y_mean"]
            baseline = np.repeat(norm["y_mean"][None, :], len(truth), axis=0)
            report["sequences"][sequence] = {
                "model": metrics(pred, truth),
                "training_mean_baseline": metrics(baseline, truth),
            }
            all_pred.append(pred); all_truth.append(truth)
            all_baseline.append(baseline)
            for row, p, t in zip(rows, pred, truth, strict=True):
                handle.write(json.dumps({
                    "sequence": sequence, "timestamp": row["timestamp"],
                    "position_true": t.tolist(), "position_predicted": p.tolist(),
                    "error_3d_m": float(np.linalg.norm(p - t)),
                }, separators=(",", ":")) + "\n")
    combined_truth = np.concatenate(all_truth)
    report["combined"] = {
        "model": metrics(np.concatenate(all_pred), combined_truth),
        "training_mean_baseline": metrics(np.concatenate(all_baseline),
                                           combined_truth),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    print(json.dumps(report, indent=2)); return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir", type=Path)
    p.add_argument("--data", action="append", required=True,
                   help="Repeat as SEQUENCE=path/to/model_input.jsonl")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); evaluate(a.model_dir, a.data, a.output)


if __name__ == "__main__":
    main()

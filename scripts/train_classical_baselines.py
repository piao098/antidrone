"""Train classical single-time fusion baselines on the MMAUD reports."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from train_fusion_mlp import encode, grouped_metrics, metrics, read_data, sha256_file


def read_test(specs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], list[float]]:
    xs, ys, sequences, timestamps = [], [], [], []
    for spec in specs:
        sequence, filename = spec.split("=", 1)
        with Path(filename).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                target = [float(v) for v in row["target"]["position_world"]]
                if len(target) != 3 or not all(math.isfinite(v) for v in target):
                    raise ValueError(f"nonfinite target in {filename}")
                xs.append(encode(row)); ys.append(target)
                sequences.append(sequence); timestamps.append(float(row["timestamp"]))
    if not xs:
        raise ValueError("no test rows")
    return (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32),
            sequences, timestamps)


def macro_rmse(pred: np.ndarray, truth: np.ndarray,
               indices: np.ndarray, sequences: list[str]) -> tuple[float, dict]:
    by_sequence = grouped_metrics(pred, truth, indices, sequences)
    score = float(np.mean([item["rmse_m"] for item in by_sequence.values()]))
    return score, by_sequence


def test_metrics(pred: np.ndarray, truth: np.ndarray,
                 sequences: list[str]) -> dict:
    result = {"combined": metrics(pred, truth), "by_sequence": {}}
    for sequence in sorted(set(sequences)):
        idx = np.asarray([i for i, value in enumerate(sequences)
                          if value == sequence])
        result["by_sequence"][sequence] = metrics(pred[idx], truth[idx])
    return result


def file_records(specs: list[str]) -> list[dict]:
    records = []
    for spec in specs:
        sequence, filename = spec.split("=", 1)
        path = Path(filename).resolve()
        records.append({"sequence": sequence, "path": str(path),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)})
    return records


def write_predictions(path: Path, model_name: str, pred: np.ndarray,
                      truth: np.ndarray, sequences: list[str],
                      timestamps: list[float]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for p, t, sequence, timestamp in zip(
                pred, truth, sequences, timestamps, strict=True):
            handle.write(json.dumps({
                "model": model_name, "sequence": sequence,
                "timestamp": timestamp, "position_true": t.tolist(),
                "position_predicted": p.tolist(),
                "error_3d_m": float(np.linalg.norm(p - t)),
            }, separators=(",", ":")) + "\n")


def run(args: argparse.Namespace) -> dict:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    x, y, splits, sequences, _ = read_data(args.train_data)
    test_x, test_y, test_sequences, test_timestamps = read_test(args.test_data)
    if test_x.shape[1] != x.shape[1]:
        raise ValueError("train/test feature width mismatch")
    train_idx = np.asarray([i for i, value in enumerate(splits)
                            if value == "train"])
    val_idx = np.asarray([i for i, value in enumerate(splits)
                          if value == "validation"])
    counts = Counter(sequences[i] for i in train_idx)
    sample_weight = np.asarray(
        [1.0 / counts[sequences[i]] for i in train_idx], dtype=np.float64)
    sample_weight *= len(sample_weight) / sample_weight.sum()

    x_mean, x_std = x[train_idx].mean(0), x[train_idx].std(0)
    x_std[x_std < 1e-6] = 1.0
    xn = (x - x_mean) / x_std
    test_xn = (test_x - x_mean) / x_std
    selection_rows = []
    chosen: dict[str, dict] = {}

    for alpha in args.ridge_alpha:
        started = time.perf_counter()
        model = Ridge(alpha=alpha)
        model.fit(xn[train_idx], y[train_idx], sample_weight=sample_weight)
        pred = model.predict(xn[val_idx])
        score, by_sequence = macro_rmse(pred, y[val_idx], val_idx, sequences)
        row = {"model": "ridge", "parameters": {"alpha": alpha},
               "macro_sequence_rmse_m": score,
               "elapsed_seconds": time.perf_counter() - started,
               "validation": metrics(pred, y[val_idx]),
               "validation_by_sequence": by_sequence}
        selection_rows.append(row)
        if "ridge" not in chosen or score < chosen["ridge"]["score"]:
            chosen["ridge"] = {"score": score, "model": model, "row": row}

    for min_leaf in args.extra_min_leaf:
        started = time.perf_counter()
        model = ExtraTreesRegressor(
            n_estimators=args.extra_trees, max_features=args.extra_max_features,
            min_samples_leaf=min_leaf, n_jobs=-1, random_state=args.seed)
        model.fit(x[train_idx], y[train_idx], sample_weight=sample_weight)
        pred = model.predict(x[val_idx])
        score, by_sequence = macro_rmse(pred, y[val_idx], val_idx, sequences)
        row = {"model": "extra_trees",
               "parameters": {"n_estimators": args.extra_trees,
                              "max_features": args.extra_max_features,
                              "min_samples_leaf": min_leaf},
               "macro_sequence_rmse_m": score,
               "elapsed_seconds": time.perf_counter() - started,
               "validation": metrics(pred, y[val_idx]),
               "validation_by_sequence": by_sequence}
        selection_rows.append(row)
        if "extra_trees" not in chosen or score < chosen["extra_trees"]["score"]:
            chosen["extra_trees"] = {"score": score, "model": model, "row": row}

    with (output / "selection.jsonl").open("w", encoding="utf-8") as handle:
        for row in selection_rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    report = {
        "feature_size": int(x.shape[1]),
        "counts": {"total": len(x), "train": len(train_idx),
                   "validation": len(val_idx),
                   "gap": sum(value == "gap" for value in splits),
                   "test": len(test_x)},
        "train_sequence_counts": dict(sorted(counts.items())),
        "selection_metric": "macro_sequence_rmse_m",
        "models": {},
    }
    mean_pred = np.repeat(y[train_idx].mean(0, keepdims=True), len(test_y), axis=0)
    report["training_mean_baseline"] = test_metrics(
        mean_pred, test_y, test_sequences)
    for model_name, item in chosen.items():
        model = item["model"]
        model_input = test_xn if model_name == "ridge" else test_x
        pred = model.predict(model_input).astype(np.float32)
        report["models"][model_name] = {
            "selected": item["row"],
            "test": test_metrics(pred, test_y, test_sequences),
        }
        joblib.dump({"model": model, "x_mean": x_mean if model_name == "ridge" else None,
                     "x_std": x_std if model_name == "ridge" else None},
                    output / f"{model_name}.joblib")
        write_predictions(output / f"{model_name}_predictions.jsonl",
                          model_name, pred, test_y, test_sequences, test_timestamps)

    config = {"seed": args.seed, "ridge_alpha": args.ridge_alpha,
              "extra_trees": args.extra_trees,
              "extra_max_features": args.extra_max_features,
              "extra_min_leaf": args.extra_min_leaf,
              "train_files": file_records(args.train_data),
              "test_files": file_records(args.test_data)}
    (output / "config.json").write_text(json.dumps(config, indent=2),
                                         encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, indent=2),
                                          encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", action="append", required=True)
    parser.add_argument("--test-data", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ridge-alpha", action="append", type=float,
                        default=[])
    parser.add_argument("--extra-trees", type=int, default=200)
    parser.add_argument("--extra-max-features", type=float, default=0.5)
    parser.add_argument("--extra-min-leaf", action="append", type=int,
                        default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.ridge_alpha:
        args.ridge_alpha = [0.1, 1.0, 10.0, 100.0]
    if not args.extra_min_leaf:
        args.extra_min_leaf = [1, 4, 12]
    run(args)


if __name__ == "__main__":
    main()

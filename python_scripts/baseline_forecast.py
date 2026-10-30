"""Reproducible chronological baselines for the included Delhi PM2.5 series.

Standard library only. Evaluation is rolling one-step-ahead on observed days,
with prior observed test targets available after each prediction.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def load_daily(path: Path, target: str = "pm2_5") -> tuple[list, dict]:
    grouped = defaultdict(list)
    hourly = 0
    timestamps = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"date", target}.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain date and {target!r} columns")
        for line, row in enumerate(reader, 2):
            try:
                stamp = datetime.fromisoformat(row["date"])
                value = float(row[target])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid timestamp/target at CSV line {line}") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Target must be finite and nonnegative at line {line}")
            if stamp in timestamps:
                raise ValueError(f"Duplicate timestamp at CSV line {line}")
            timestamps.add(stamp)
            grouped[stamp.date()].append(value)
            hourly += 1
    daily = [(day, fmean(values), len(values)) for day, values in sorted(grouped.items())]
    if len(daily) < 10:
        raise ValueError("At least 10 observed days are required")
    span = (daily[-1][0] - daily[0][0]).days + 1
    return daily, {"input_rows": hourly, "observed_days": len(daily),
                   "missing_calendar_days": span - len(daily),
                   "days_with_fewer_than_24_rows": sum(n < 24 for _, _, n in daily)}


def metrics(actual: list[float], predicted: list[float]) -> dict:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have the same nonzero length")
    errors = [a - p for a, p in zip(actual, predicted)]
    sse = sum(e * e for e in errors)
    total = sum((a - fmean(actual)) ** 2 for a in actual)
    return {"mae": fmean(abs(e) for e in errors),
            "rmse": math.sqrt(sse / len(errors)),
            "r2": 1 - sse / total if total else None}


def evaluate(daily: list, train_fraction: float = 0.8) -> tuple[dict, list[dict]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    split = int(len(daily) * train_fraction)
    if split < 7 or split >= len(daily):
        raise ValueError("Need at least seven training days and one test day")
    history = [value for _, value, _ in daily[:split]]
    train_mean = fmean(history)
    predictions = []
    for day, actual, count in daily[split:]:
        predictions.append({"date": day.isoformat(), "actual": actual,
                            "observation_count": count, "train_mean": train_mean,
                            "persistence": history[-1], "trailing_7_observations": fmean(history[-7:])})
        history.append(actual)  # Available only AFTER this day's prediction.
    actual = [row["actual"] for row in predictions]
    scores = {name: metrics(actual, [row[name] for row in predictions])
              for name in ("train_mean", "persistence", "trailing_7_observations")}
    return {"train_days": split, "test_days": len(predictions),
            "train_start": daily[0][0].isoformat(), "train_end": daily[split - 1][0].isoformat(),
            "test_start": daily[split][0].isoformat(), "test_end": daily[-1][0].isoformat(),
            "metrics": scores}, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/delhi_aqi.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/runs/delhi_baselines")
    parser.add_argument("--target", default="pm2_5")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset unavailable: {args.data}. See data/raw/README.md")
    daily, quality = load_daily(args.data, args.target)
    result, predictions = evaluate(daily, args.train_fraction)
    result.update({"dataset": args.data.name, "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                   "target": args.target, "target_units": "not verified from source metadata",
                   "aggregation": "mean of available observations per calendar day; no imputation",
                   "protocol": "chronological holdout; rolling one-step-ahead on observed days",
                   "train_fraction": args.train_fraction, "data_quality": quality})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

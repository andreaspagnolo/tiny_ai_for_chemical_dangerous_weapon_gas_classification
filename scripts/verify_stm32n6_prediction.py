#!/usr/bin/env python3
"""Compare deterministic host and physical STM32N6 prediction results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CLASSES = ["TEP", "TEP", "DIMP", "DIMP", "DMMP", "DMMP"]
CLASS_NAMES = ["TEP", "DIMP", "DMMP"]
# Thirty-two output quantization steps. The model's output scale is exactly 1/256.
MAX_SCORE_DELTA = 32.0 / 256.0


def _load_predictions(path: Path, expected_target: str) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction result: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("target") != expected_target:
        raise AssertionError(
            f"{path}: expected target {expected_target!r}, obtained {payload.get('target')!r}"
        )
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != len(EXPECTED_CLASSES):
        raise AssertionError(
            f"{path}: expected {len(EXPECTED_CLASSES)} predictions, obtained "
            f"{len(predictions) if isinstance(predictions, list) else 'invalid JSON'}"
        )
    ground_truth = [item.get("ground_truth_class") for item in predictions]
    if ground_truth != EXPECTED_CLASSES:
        raise AssertionError(
            f"{path}: expected ground truth {EXPECTED_CLASSES}, obtained {ground_truth}"
        )
    for item in predictions:
        expected_correct = item.get("predicted_class") == item.get("ground_truth_class")
        if item.get("correct") != expected_correct:
            raise AssertionError(f"{path}: invalid correctness flag in row {item.get('row')}")
    return predictions


def verify_stm32n6_prediction(host_path: Path, n6_path: Path) -> float:
    host = _load_predictions(host_path, "host")
    n6 = _load_predictions(n6_path, "stedgeai_n6")

    host_classes = [item.get("predicted_class") for item in host]
    n6_classes = [item.get("predicted_class") for item in n6]
    if host_classes != EXPECTED_CLASSES:
        raise AssertionError(
            f"Host predictions differ from the expected classes: {host_classes}"
        )
    if n6_classes != host_classes:
        raise AssertionError(
            f"STM32N6 predictions {n6_classes} differ from host {host_classes}"
        )

    host_scores = np.asarray(
        [[item["scores"][name] for name in CLASS_NAMES] for item in host],
        dtype=np.float64,
    )
    n6_scores = np.asarray(
        [[item["scores"][name] for name in CLASS_NAMES] for item in n6],
        dtype=np.float64,
    )
    max_delta = float(np.max(np.abs(host_scores - n6_scores)))
    if not np.isfinite(max_delta) or max_delta > MAX_SCORE_DELTA:
        raise AssertionError(
            "STM32N6 score delta exceeds 32 INT8 output steps: "
            f"{max_delta:.8f} > {MAX_SCORE_DELTA:.8f}"
        )
    return max_delta


def verify_target(model_dir: Path) -> float:
    """Compare the six reference rows with their positions in the full ST run."""
    samples = model_dir / "samples/linear_softmax"
    manifest = json.loads((samples / "manifest.json").read_text(encoding="utf-8"))
    target_dir = model_dir / "validate_target"
    with np.load(samples / "validation_data.npz", allow_pickle=False) as data:
        inputs, labels = data["x_test"], data["y_test"]
    with np.load(target_dir / "network_val_io.npz", allow_pickle=False) as data:
        actual = data["c_inputs_1"]
        if actual.dtype != inputs.dtype or not np.array_equal(actual.reshape(inputs.shape), inputs):
            raise ValueError("Board inputs differ from the exported test spectra")
        scores = data["c_outputs_1"].reshape(len(inputs), len(CLASS_NAMES))
    if scores.dtype == np.int8:
        quant = manifest["output_quantization"]
        scores = (scores.astype(np.float32) - quant["zero_point"]) * quant["scale"]
    if not np.issubdtype(scores.dtype, np.floating) or not np.isfinite(scores).all():
        raise ValueError("Invalid STM32N6 output scores")

    host, target = [], []
    for row in manifest["samples"]:
        index = row["test_index"]
        truth = CLASS_NAMES[int(np.argmax(labels[index]))]
        for records, values in (
            (host, row["expected_host_scores_dequantized"]),
            (target, dict(zip(CLASS_NAMES, scores[index].tolist(), strict=True))),
        ):
            predicted = max(CLASS_NAMES, key=values.get)
            records.append({
                "row": index, "ground_truth_class": truth, "predicted_class": predicted,
                "correct": predicted == truth, "scores": values,
            })
    host_path = samples / "prediction_results.json"
    n6_path = target_dir / "prediction_results.json"
    for path, name, records in ((host_path, "host", host), (n6_path, "stedgeai_n6", target)):
        path.write_text(json.dumps({"target": name, "predictions": records}, indent=2), encoding="utf-8")
    return verify_stm32n6_prediction(host_path, n6_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts")
    max_delta = verify_target(parser.parse_args().model_dir)
    print("STM32N6 physical inference verified: 6/6 predictions match the host")
    print(f"Maximum score delta: {max_delta:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

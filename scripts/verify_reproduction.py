#!/usr/bin/env python3
"""Recompute the reference results from local models and the prepared test set."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np

from raman_stm32.config import load_config, project_path
from raman_stm32.constants import CLASS_NAMES
from raman_stm32.data import load_prepared
from raman_stm32.evaluation import quantize_int8
from raman_stm32.linear_softmax_experiment import (
    DEFAULT_EXPERIMENT_CONFIG,
    DEFAULT_PROJECT_CONFIG,
    evaluate_linear_softmax,
    load_experiment_config,
)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ACCURACY = 331 / 332
REFERENCE_MACRO_F1 = 0.9970209513356721


def check_reference(report: dict[str, Any]) -> None:
    if report["test_samples"] != 332:
        raise ValueError(f"Expected 332 test spectra, got {report['test_samples']}")
    for name in ("linear_softmax_float32_keras", "linear_softmax_float32_tflite", "linear_softmax_int8"):
        metrics = report["metrics"][name]
        for metric, expected in (("accuracy", REFERENCE_ACCURACY), ("macro_f1", REFERENCE_MACRO_F1)):
            if not isclose(metrics[metric], expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{name} {metric} expected {expected}, got {metrics[metric]}")
    if (
        report["keras_float_tflite_agreement"] != 1
        or report["linear_float_int8"]["prediction_agreement"] != 1
    ):
        raise ValueError("Class predictions differ between Keras, FP32 TFLite and INT8 TFLite")


def check_validation_data(path: Path, data: dict[str, np.ndarray], tensor: dict[str, Any]) -> None:
    expected_x = quantize_int8(data["x_test"], tensor["scale"], tensor["zero_point"])
    expected_y = np.eye(len(CLASS_NAMES), dtype=np.float32)[data["y_test"]]
    with np.load(path, allow_pickle=False) as archive:
        for key, expected in (("x_test", expected_x), ("y_test", expected_y)):
            actual = archive[key]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"{path} has inconsistent {key}. Run make export_samples.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-config", default=ROOT / DEFAULT_PROJECT_CONFIG)
    parser.add_argument("--experiment-config", default=ROOT / DEFAULT_EXPERIMENT_CONFIG)
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    config = load_config(args.project_config, model_dir=args.model_dir)
    experiment = load_experiment_config(args.experiment_config)
    data = load_prepared(config)
    for split, count in (("train", 1445), ("validation", 346), ("test", 332)):
        if len(data[f"y_{split}"]) != count:
            raise ValueError(f"Expected {count} spectra in {split}")
    if not np.array_equal(np.unique(data["concentration_percent_test"]), [6, 75]):
        raise ValueError("Expected the reference 6% and 75% test concentrations")
    groups = [set(data[f"concentration_fraction_{split}"]) for split in ("train", "validation", "test")]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("Concentration groups overlap between splits")

    report = evaluate_linear_softmax(config, experiment)
    check_reference(report)
    samples = project_path(config, config["paths"]["samples_dir"])
    archive = samples / "linear_softmax/validation_data.npz"
    if archive.is_file():
        check_validation_data(archive, data, report["model_files"]["linear_int8_tflite"]["input"])
        print(f"Verified board inputs and labels in {archive}")
    for name, metrics in report["metrics"].items():
        print(f"{name} accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.2%}")
    print(f"Local reproduction verified on {report['test_samples']} test spectra")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

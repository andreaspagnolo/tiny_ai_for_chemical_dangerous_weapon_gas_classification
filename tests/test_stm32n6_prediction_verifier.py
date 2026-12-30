from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.verify_stm32n6_prediction import MAX_SCORE_DELTA, verify_stm32n6_prediction


EXPECTED = ["TEP", "TEP", "DIMP", "DIMP", "DMMP", "DMMP"]
CLASS_NAMES = ["TEP", "DIMP", "DMMP"]


def _write(path: Path, target: str, score_shift: float = 0.0, last_class: str | None = None):
    predictions = []
    for row, class_name in enumerate(EXPECTED):
        predicted_class = last_class if row == 5 and last_class else class_name
        scores = {name: 0.0 for name in CLASS_NAMES}
        scores[predicted_class] = 1.0 - score_shift
        predictions.append(
            {
                "row": row,
                "ground_truth_index": CLASS_NAMES.index(class_name),
                "ground_truth_class": class_name,
                "predicted_index": CLASS_NAMES.index(predicted_class),
                "predicted_class": predicted_class,
                "correct": predicted_class == class_name,
                "scores": scores,
            }
        )
    path.write_text(
        json.dumps({"target": target, "predictions": predictions}), encoding="utf-8"
    )


def test_n6_verifier_accepts_matching_predictions(tmp_path):
    host = tmp_path / "host.json"
    n6 = tmp_path / "n6.json"
    _write(host, "host")
    _write(n6, "stedgeai_n6", score_shift=1.0 / 256.0)
    assert verify_stm32n6_prediction(host, n6) == pytest.approx(1.0 / 256.0)


def test_n6_verifier_uses_32_quantization_step_limit(tmp_path):
    host = tmp_path / "host.json"
    n6 = tmp_path / "n6.json"
    _write(host, "host")
    _write(n6, "stedgeai_n6", score_shift=MAX_SCORE_DELTA)
    assert verify_stm32n6_prediction(host, n6) == pytest.approx(MAX_SCORE_DELTA)

    _write(n6, "stedgeai_n6", score_shift=MAX_SCORE_DELTA + 1.0 / 256.0)
    with pytest.raises(AssertionError, match="exceeds 32 INT8 output steps"):
        verify_stm32n6_prediction(host, n6)


def test_n6_verifier_rejects_class_disagreement(tmp_path):
    host = tmp_path / "host.json"
    n6 = tmp_path / "n6.json"
    _write(host, "host")
    _write(n6, "stedgeai_n6", last_class="TEP")
    with pytest.raises(AssertionError, match="differ from host"):
        verify_stm32n6_prediction(host, n6)


def test_local_st_archive_compares_selected_rows_and_rejects_reordered_inputs(tmp_path):
    import numpy as np
    from scripts.verify_stm32n6_prediction import verify_target

    samples = tmp_path / "samples/linear_softmax"
    target = tmp_path / "validate_target"
    samples.mkdir(parents=True)
    target.mkdir()
    x = np.arange(12, dtype=np.int8).reshape(12, 1, 1, 1)
    y = np.eye(3)[np.repeat([0, 1, 2], 4)]
    np.savez(samples / "validation_data.npz", x_test=x, y_test=y)
    manifest = {
        "output_quantization": {"scale": 1 / 256, "zero_point": -128},
        "samples": [
            {"test_index": i, "expected_host_scores_dequantized": dict(zip(CLASS_NAMES, y[i]))}
            for i in range(1, len(x), 2)
        ],
    }
    (samples / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    outputs = (y * 255 - 128).astype(np.int8)
    outputs[::2] = 0  # Only the six selected rows are part of this check.
    path = target / "network_val_io.npz"
    np.savez(path, c_inputs_1=x, c_outputs_1=outputs)
    assert verify_target(tmp_path) == pytest.approx(1 / 256)
    np.savez(path, c_inputs_1=x[::-1], c_outputs_1=outputs)
    with pytest.raises(ValueError, match="Board inputs differ"):
        verify_target(tmp_path)

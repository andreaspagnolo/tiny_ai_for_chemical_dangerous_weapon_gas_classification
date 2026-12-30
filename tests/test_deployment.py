"""Local deployment checks that also run without the experimental workbooks."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from raman_stm32.config import load_config
from raman_stm32.data import snv_clip_scale
from raman_stm32.evaluation import quantize_int8
from raman_stm32.linear_softmax_experiment import (
    DEFAULT_PROJECT_CONFIG,
    MODEL_STEM,
    export_model_header,
    validate_linear_tflite,
)
from raman_stm32.modeling import tflite_details
from raman_stm32.samples import export_validation_data


REFERENCE_MODEL = Path("artifacts/models") / f"{MODEL_STEM}_int8.tflite"


def test_validation_npz_preserves_order_quantization_and_ground_truth(tmp_path):
    path = tmp_path / "validation_data.npz"
    features = np.zeros((3, 1, 512, 1), dtype=np.float32)
    features[0, 0, :5, 0] = [-100, -0.75, 0, 0.75, 100]
    labels = np.array([2, 0, 1])
    export_validation_data(path, features, labels, scale=0.5, zero_point=-2)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"x_test", "y_test"}
        assert data["x_test"].shape == features.shape
        assert data["x_test"].dtype == np.int8
        np.testing.assert_array_equal(data["x_test"][0, 0, :5, 0], [-128, -4, -2, 0, 127])
        assert data["y_test"].dtype == np.float32
        np.testing.assert_array_equal(data["y_test"], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError):
        export_validation_data(path, features, np.array([0, 1, -1]), 0.5, -2)
    with pytest.raises(ValueError):
        export_validation_data(path, features, labels, 0, -2)


@pytest.mark.parametrize("field,value", [
    ("shape_signature", [-1, 3]),
    ("dtype", "uint8"),
    ("scale", float("nan")),
    ("zero_point", 128),
])
def test_linear_deployment_rejects_bad_outputs(field, value):
    details = tflite_details(REFERENCE_MODEL)
    validate_linear_tflite(details, "int8")
    details["output"][field] = value
    with pytest.raises(ValueError):
        validate_linear_tflite(details, "int8")


def test_linear_deployment_rejects_unexpected_graph():
    details = tflite_details(REFERENCE_MODEL)
    details["operators"].insert(1, "CONV_2D")
    with pytest.raises(ValueError, match="operators"):
        validate_linear_tflite(details, "int8")


def test_linear_deployment_detects_swapped_model_files():
    with pytest.raises(ValueError, match="Expected float32"):
        validate_linear_tflite(tflite_details(REFERENCE_MODEL), "float32")


@pytest.mark.skipif(shutil.which("cc") is None, reason="C compiler unavailable")
def test_c_preprocessing_matches_quantized_python_inputs(tmp_path):
    config = load_config(DEFAULT_PROJECT_CONFIG, model_dir=tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    details = tflite_details(REFERENCE_MODEL)
    export_model_header(config, details)
    source = tmp_path / "preprocess.c"
    source.write_text(
        '#include "raman_preprocess.h"\n'
        'bool convert(float *raw, int8_t *input) { return raman_preprocess(raw, input); }\n'
    )
    library = tmp_path / "preprocess.so"
    subprocess.run(
        ["cc", "-std=c99", "-Wall", "-Werror", "-fPIC", "-shared", "-Iapplication",
         f"-I{models}", str(source), "-lm", "-o", str(library)], check=True,
    )
    convert = ctypes.CDLL(str(library)).convert
    convert.argtypes = [np.ctypeslib.ndpointer(dtype=t, shape=(512,), flags="C_CONTIGUOUS")
                        for t in (np.float32, np.int8)]
    convert.restype = ctypes.c_bool
    raw = np.random.default_rng(42).normal(size=(16, 512)).astype(np.float32)
    raw[0, :2] = [-1e6, 1e6]
    tensor = details["input"]
    expected = quantize_int8(snv_clip_scale(raw), tensor["scale"], tensor["zero_point"])
    actual = np.empty_like(expected)
    for row, output in zip(raw, actual, strict=True):
        assert convert(row, output)
    np.testing.assert_array_equal(actual, expected)
    assert not convert(np.ones(512, dtype=np.float32), actual[0])
    raw[0, 0] = np.nan
    assert not convert(raw[0], actual[0])

"""Check the local ST CLI and loader wiring without flashing hardware."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from raman_stm32.linear_softmax_experiment import MODEL_STEM


pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="GNU Make unavailable")


def test_st_services_use_selected_model_and_local_serial_board(tmp_path):
    run = tmp_path / "custom model"
    model = run / "models" / f"{MODEL_STEM}_int8.tflite"
    model.parent.mkdir(parents=True)
    shutil.copyfile(Path("artifacts/models") / model.name, model)
    validation = run / "samples/linear_softmax/validation_data.npz"
    validation.parent.mkdir(parents=True)
    validation.touch()

    # Record actual argument boundaries. Only simulate the files the loader needs.
    recorder = tmp_path / "stedgeai"
    recorder.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
with Path(__file__).with_suffix('.log').open('a') as log:
    print(json.dumps(sys.argv[1:]), file=log)
if sys.argv[1] == 'generate':
    output = Path(sys.argv[sys.argv.index('-o') + 1])
    output.mkdir(parents=True)
    (output / 'network.c').touch()
""")
    recorder.chmod(0o755)
    loader = tmp_path / "test loader.py"
    loader.write_text("""import sys
from pathlib import Path
assert sys.argv[1:] == ['--build-config', 'N6-DK']
assert Path('st_ai_output/network.c').exists()
assert Path('raman_model.h').exists()
assert Path('raman_preprocess.h').exists()
Path('loader_called').touch()
""")
    subprocess.run(
        [
            "make", "validate_host_c", "validate_target", "analyze", "run",
            f"PYTHON={sys.executable}", f"MODEL_DIR={run}", f"STEDGEAI={recorder}",
            f"N6_LOADER={loader}", "DESC=serial:COM7:921600",
        ],
        check=True,
    )
    assert (run / "application/loader_called").exists()
    calls = [json.loads(line) for line in recorder.with_suffix(".log").read_text().splitlines()]
    assert [args[0] for args in calls] == ["validate", "validate", "analyze", "generate"]
    for args in calls:
        assert args[args.index("-m") + 1] == str(model)
        assert args[args.index("--target") + 1] == "stm32n6"
    host, target, analyze, generate = calls
    for args in (host, target):
        assert args[args.index("-vi") + 1] == str(validation)
    assert host[host.index("--mode") + 1] == "host"
    assert "--st-neural-art" not in host
    assert target[target.index("--mode") + 1] == "target"
    assert target[target.index("-d") + 1] == "serial:COM7:921600"
    assert all("--st-neural-art" in args for args in (target, analyze, generate))


def test_missing_stedgeai_fails_explicitly(tmp_path):
    result = subprocess.run(
        ["make", "generate", f"STEDGEAI={tmp_path / 'absent'}"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Install ST Edge AI Core" in result.stderr

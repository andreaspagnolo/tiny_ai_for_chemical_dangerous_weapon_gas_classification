# Tiny AI for Raman classification on STM32

Classify recorded Raman spectra as **TEP, DIMP or DMMP** using the [pretrained INT8 model](artifacts/models/raman_linear_softmax_int8.tflite). Local inference needs no cloud services, ST tools or retraining. The model always selects one of the three classes and is unsuitable for safety decisions.

## 1. Install

Use **Git and Python 3.12**. Clone the project and stay in the `raman` directory for the remaining steps.

```sh
git clone https://github.com/andreaspagnolo/tiny_ai_for_chemical_dangerous_weapon_gas_classification.git raman
cd raman
```

| Terminal | Create the environment once | Activate in each new terminal |
| --- | --- | --- |
| macOS / Linux | `python3.12 -m venv .venv` | `. .venv/bin/activate` |
| Windows PowerShell | `py -3.12 -m venv .venv` | `$env:Path = "$PWD\.venv\Scripts;$env:Path"` |

```sh
python -m pip install -e ".[dev]"
```

## 2. Run the model

**Have your own spectra?** Use a headerless CSV with 512 raw intensities per row in [Raman axis order](docs/DATASET.md). Otherwise, go straight to step 3.

```sh
raman-linear-softmax predict --input-csv path/to/spectra.csv
```

## 3. Reproduce the reference results

Download [Mendeley Data v1](https://data.mendeley.com/datasets/jtk7rv77td/1) (CC BY-NC 4.0). Place the three experimental workbooks in this directory under the repository root.

```text
Raw Raman spectral datasets of TEP, DIMP, and DMMP/
├── TEP_raw_Raman_spectra.xlsx
├── DIMP_raw_Raman_spectra.xlsx
└── DMMP_raw_Raman_spectra.xlsx
```

```sh
raman-stm32 prepare
raman-linear-softmax export-samples
python scripts/verify_reproduction.py
raman-linear-softmax predict
```

All three models (Keras FP32, TFLite FP32 and TFLite INT8) should score **331/332 correct** on the computer, with 99.70% accuracy and macro F1. The last command should predict `TEP, TEP, DIMP, DIMP, DMMP, DMMP` in that order.

On macOS or Linux, use `make test` for the test suite. To [retrain](docs/LINEAR_SOFTMAX_EXPERIMENT.md) without replacing the supplied models, run `make all MODEL_DIR=artifacts/local`.

## Optional hardware tests

Complete step 3, then follow the [hardware guide](docs/HARDWARE.md#st-tools) to install ST Edge AI Core and configure the board. Connect one board at a time and back up its firmware before programming.

<details>
<summary><strong>STM32N6570-DK</strong> · 332 inputs, 6 prediction checks</summary>

Follow the [Discovery setup](docs/HARDWARE.md#test-a-on-stm32n6570-dk) and [N6 loader configuration](docs/HARDWARE.md#n6-loader-setup). On macOS or Linux, run these commands one at a time. For Windows, use the [PowerShell commands](docs/HARDWARE.md#stm32n6-inference).

**`make run` programs the board and may overwrite external flash.** Keep it powered through validation.

```sh
make validate_host_c
make run
make validate_target DESC=serial:921600
make verify_target
```

Check the full report in `artifacts/validate_target/`. The `6/6` message covers six selected rows.

</details>

<details>
<summary><strong>LSM6DSO16IS ISPU</strong> · 6 predictions at 10 MHz</summary>

[Mount the X-NUCLEO-IKS4A1](docs/HARDWARE.md#test-b-on-the-lsm6dso16is-ispu) on a NUCLEO-F401RE or NUCLEO-U575ZI-Q. Install the ISPU Toolchain and GNU Make. Skip the clone if you already have a dedicated ST checkout.

```sh
git clone https://github.com/STMicroelectronics/st-mems-ispu.git ../st-mems-ispu
git -C ../st-mems-ispu checkout 03149889edc95f0a94177be127b8cb64f7d1716a
python scripts/ispu_validation.py prepare
python scripts/ispu_validation.py host
```

After both checks pass, [flash the bridge once](docs/HARDWARE.md#b6-flash-the-bridge-firmware-once). **This replaces the Nucleo firmware.** The command below is for the F401RE. For the U575ZI-Q, replace `nucleo-f401re` with `nucleo-u575zi-q`.

```sh
python scripts/ispu_validation.py flash --board nucleo-f401re --ispu-repository ../st-mems-ispu
```

Once the bridge is running, validate the sensor.

```sh
python scripts/ispu_validation.py target --clock-mhz 10 --ispu-repository ../st-mems-ispu
python scripts/ispu_validation.py verify
```

Look for `Physical ISPU inference verified: 6/6` and the measured time per sample.

</details>

[Hardware guide](docs/HARDWARE.md) · [Italian PDF](docs/Guida_test_STM32N6_ISPU_IT.pdf) · [Technical reference](docs/README_EN.md) · [Model card](docs/LINEAR_SOFTMAX_MODEL_CARD.md) · [License](LICENSE.md)

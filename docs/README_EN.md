# Tiny AI for Raman classification on STM32

[Quick start](../README.md) · [Step-by-step hardware guide](HARDWARE.md) · [Italian lab manual (PDF)](Guida_test_STM32N6_ISPU_IT.pdf)

All command examples below assume the repository root as the working directory.

Train, quantize and evaluate a Linear Softmax classifier locally. The
[Makefile](../Makefile) follows the service layout of ST's
[air-written letter recognition example](https://github.com/STMicroelectronics/st-mems-ispu/tree/master/model_zoo/air_written_letter_recognition).
The local model takes 512 Raman intensities per sample. Hardware checks
support STM32N6570-DK and the LSM6DSO16IS ISPU. It needs one Python environment and GNU Make. The optional
hardware steps call ST Edge AI Core on your machine. No service checkout,
account credentials, remote benchmark or model upload is part of the workflow.

This is a closed-set feasibility study on one small dataset. The classifier
always chooses TEP, DIMP or DMMP. It cannot recognize unknown substances or
estimate concentration. It is not a validated chemical-agent detector and
must not be used for operational, medical, environmental or safety decisions.

## Chemical simulants used in this study

TEP, DIMP, and DMMP are organophosphorus compounds commonly used as
lower-toxicity simulants of G-series nerve agents, including sarin (GB) and
soman (GD), in research and defence laboratories [1, 2]. Because real nerve
agents are extremely toxic and subject to strict international controls, these
simulants allow researchers to develop sensors, calibrate detection instruments,
and study protective materials under safer laboratory conditions [2].

### Meaning of the abbreviations

- **TEP (triethyl phosphate):** a liquid compound used commercially as a flame
  retardant, particularly in plastics. In defence research it is used to study
  adsorption and desorption behaviour on protective and environmental
  materials [1, 3].
- **DIMP (diisopropyl methylphosphonate):** a by-product, precursor, and
  lower-toxicity simulant of sarin. It is used to study sarin-like thermal
  decomposition and to calibrate ion-mobility spectrometers employed in warning
  and detection systems [2, 4].
- **DMMP (dimethyl methylphosphonate):** a colourless liquid also used
  commercially as a flame retardant. Its molecular structure and physical
  properties make it one of the most widely used sarin simulants for evaluating
  environmental sensors [1, 5].

### Why are samples of these substances used?

1. **Sensor development:** to evaluate portable detection systems used by
   defence and civil-protection organisations [2].
2. **Filtration systems:** to test adsorption materials such as the activated
   carbon used in protective filters and equipment.
3. **Training and calibration:** to calibrate analytical instruments, including
   gas chromatographs, ion-mobility spectrometers, and other spectrometers,
   without exposing operators to real nerve agents [2].

## Quick start

Run commands from the repository root in a POSIX shell. Use Python 3.12
(tested with 3.12.9) and the [pinned packages](../requirements.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

Make uses the sources in `src/`. For the standalone Python entry points,
also run `python -m pip install -e . --no-deps`. Set `PYTHON=/path/to/python`
on any Make invocation to select a different interpreter.

### Try a bundled model

The [reference models](../artifacts/models/) include Keras FP32, TFLite FP32
and TFLite INT8. To classify your own file with INT8, supply a headerless CSV
with exactly 512 raw intensities per row in the [dataset axis order](DATASET.md).
No training data or ST tools are required for this command.

```sh
make predict INPUT_CSV=path/to/spectra.csv
```

For inputs that have already received the same SNV normalization, clipping
and scaling, add `PREPROCESSED=1`. The output gives the predicted class and
three dequantized scores for each row.

### Prepare the reference dataset

Download version 1 from [Mendeley Data](https://data.mendeley.com/datasets/jtk7rv77td/1).
The CC BY-NC 4.0 workbooks are excluded from Git. Place the three experimental
files under the repository root as shown below. The simulation workbook is
ignored.

```text
Raw Raman spectral datasets of TEP, DIMP, and DMMP/
├── TEP_raw_Raman_spectra.xlsx
├── DIMP_raw_Raman_spectra.xlsx
└── DMMP_raw_Raman_spectra.xlsx
```

```sh
make prepare
make export_samples
make validate_host
make verify
make predict
```

`prepare` groups all spectra at a given concentration together across
compounds. With seed `20260805` the split has 1,445 training, 346 validation
and 332 test spectra. The test concentrations are 6% and 75%. Each spectrum
is centered and divided by its population standard deviation, clipped to
±8 and divided by 8. See the [dataset audit](DATASET.md) for details.
Without `INPUT_CSV`, `predict` uses six preprocessed examples from the test set.

### Train from scratch

```sh
make all MODEL_DIR=artifacts/local
make verify MODEL_DIR=artifacts/local
```

`MODEL_DIR` is the run directory. Its default is `artifacts`, which contains
the bundled models. Use a separate directory as above to preserve them.
Pass the same directory to subsequent commands. The processed dataset is
shared in `data/processed/`. The [project config](../configs/project/pipeline.yaml)
sets data paths and preprocessing. To change the training parameters, copy
the [experiment YAML](../configs/project/linear_softmax_experiment.yaml) and
pass `USER_CONFIG=path/to/experiment.yaml`.

| Make target | Local operation |
| --- | --- |
| `prepare` | Read the workbooks and write the splits, metadata, axis and dataset report. |
| `train` | Prepare, train from random Glorot weights, export FP32, calibrate INT8 on training data and export board inputs. |
| `validate_host` | Evaluate all three models on the held-out spectra with Keras and TFLite. |
| `export_samples` | Rebuild the ST validation archive and six board samples from a prepared dataset and INT8 model. |
| `export_header` | Generate `models/raman_model.h` from the INT8 tensor parameters and preprocessing config. |
| `all` | Run the complete local training, evaluation and export workflow and record model hashes. |
| `verify` | Recompute predictions, check the reference split and metrics, and compare the ST archive with the test set if present. |
| `test` | Run the test suite. A C compiler enables the preprocessing parity test. |

The network is `Flatten(512) → Dense(3, softmax)` with 1,539 trainable
parameters. Adam optimizes the weights and early stopping monitors validation
loss. Calibration uses 384 training spectra. The test set is excluded from
training, model selection and calibration.

## Reference results on the computer

| Export | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Keras FP32 | 331/332 | 99.70% | 99.70% |
| TFLite FP32 | 331/332 | 99.70% | 99.70% |
| TFLite INT8 | 331/332 | 99.70% | 99.70% |

All three exports make the same class predictions. `make verify` checks the
reference results strictly. Training on a different platform or with custom
parameters may change them. Use `make validate_host` to measure a new run.
The [experiment report](LINEAR_SOFTMAX_EXPERIMENT.md) and
[model card](LINEAR_SOFTMAX_MODEL_CARD.md) describe the limitations.

The run directory contains the following outputs.

- `models/` holds the trained exports and generated C constants. The deployment
  model is `raman_linear_softmax_int8.tflite` (3,424 bytes in the reference run).
- `reports/linear_softmax_evaluation_metrics.json` includes the confusion
  matrices, per-class and per-concentration results and prediction agreement.
- `samples/linear_softmax/validation_data.npz` contains all 332 test inputs
  as signed INT8 `x_test` in shape `[332,1,512,1]` and float32 one-hot
  ground truth `y_test` in shape `[332,3]`, ordered TEP, DIMP, DMMP.
  The six individual samples and `manifest.json` are for manual checks.

### Local model comparison

| Model | Definition | Parameters | Test accuracy |
|---|---|---:|---:|
| Linear Softmax | `Flatten(512) -> Dense(3, softmax)` | 1,539 | **99.70%** |
| Tiny spectral CNN | Four spectral convolution/pooling blocks, followed by `Dense(16)` and softmax | 10,899 | 83.73% |
| Residual spectral TCN | Five dilated residual blocks (`1, 2, 4, 8, 16`), average pooling, `Dense(16)`, and softmax | 10,771 | 72.89% |

All three models were trained and evaluated locally with the same deterministic,
concentration-grouped split. The table reports the accuracy of each selected
FP32 Keras checkpoint. CNN and TCN are included as model-selection experiments;
the reproducible workflow here concerns the selected Linear Softmax model.
Linear Softmax was selected because it achieved the highest test accuracy while
using approximately one seventh of the parameters of either convolutional
alternative. In this experiment, the added CNN and TCN complexity did not
improve generalization to the two held-out concentrations.

### Optional TFLite graph inspection

Use [Netron](https://github.com/lutzroeder/netron) to inspect the local
INT8 export. The expected graph has signed INT8 input and output, static
input shape `[1,1,512,1]`, and the operators `RESHAPE`, `FULLY_CONNECTED`
and `SOFTMAX`.

```sh
python -m pip install netron==9.1.8
netron artifacts/local/models/raman_linear_softmax_int8.tflite
```

## Local ST Edge AI Core and STM32N6570-DK

The commands below follow the [ST Edge AI Core 4.1 CLI](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-cli.html).
Install [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html)
with the STM32 MCU and Neural-ART components. Put `stedgeai` on PATH or set
`STEDGEAI=/absolute/path/to/stedgeai`. The commands below use the run trained
above. For the bundled model, set `MODEL_DIR=artifacts` instead and run
`make prepare` and `make export_samples` before validation.

```sh
export MODEL_DIR=artifacts/local
make validate_host_c
make analyze
make generate
```

- `validate_host_c` compares the ST CPU implementation with TFLite on the
  computer. The [Neural-ART compiler produces code for the physical NPU](https://dev.st.com/edge-ai-docs/general/latest/en/docs/tutorials/how-to-validate-neural-networks-on-stm32n6.html).
- `analyze` produces the STM32N6 Neural-ART analysis in `analysis/`. Use the
  compiler report to check memory estimates and hardware mapping.
- `generate` places the generated network and memory initializers under
  `application/st_ai_output/` in the run directory. It also copies
  [raman_preprocess.h](../application/raman_preprocess.h) and the matching
  `raman_model.h` into that run's `application/` for custom firmware.
  `raman_preprocess(raw, input)` accepts 512 raw floats and writes 512 signed
  bytes. Check its return value before inference. The ST validation firmware
  receives preprocessed inputs directly.

### Run and measure on a board

Follow the [STM32N6 validation project and loader instructions](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-getting-started.html)
to configure the build tools, ST-LINK and STM32CubeProgrammer, connect the
STM32N6570-DK and select development boot mode. Set `STEDGEAI_CORE_DIR` to
the absolute installation directory, or `N6_LOADER` to the absolute path of
the supplied `n6_loader.py`.

**`make run` programs the connected board**, including the model weights.
It regenerates the network and starts the bundled N6-DK validation firmware.
If matching firmware is already running, go straight to `validate_target`.

```sh
make run
make validate_target DESC=serial:921600
make verify_target
```

The optional `verify_target` step reads the generated `network_val_io.npz`,
checks the order of the board inputs and compares the six reference rows
with their TFLite predictions. The expected classes are TEP, TEP, DIMP,
DIMP, DMMP, DMMP. The maximum score difference is 32 INT8 steps (0.125).
Regenerate older sample manifests with `make export_samples` before validation.

Use a specific serial descriptor such as `DESC=serial:COM7:921600` if needed.
Both ST validation commands supply the [labeled NPZ with `-vi`](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-evaluation-report.html).
Their reports go to `validate_host_c/` and `validate_target/` within the run
directory. Compare classification accuracy against ground truth and X-cross
agreement against TFLite separately. Only the physical run can establish
on-board timing and cycles. The Python tests check CLI arguments using test
doubles and do not program a board.

### Additional STM32 boards

For B-U585I-IOT02A and NUCLEO-F401RE, use the local STM32 CPU backend with
the same exported model and validation archive. Select `stm32u5` or `stm32f4`
and a serial descriptor matching the board's validation firmware. The target
command requires matching firmware already running on that board.

```sh
family=stm32u5
model="$MODEL_DIR/models/raman_linear_softmax_int8.tflite"
stedgeai analyze --target "$family" -m "$model" -o "$MODEL_DIR/analysis_$family"
stedgeai validate --target "$family" --mode target -d serial:115200 -m "$model" --classifier -vi "$MODEL_DIR/samples/linear_softmax/validation_data.npz" -o "$MODEL_DIR/validate_$family"
```

## Validate a physical LSM6DSO16IS

The ISPU runs inference on six preprocessed spectra supplied by the PC.
The Nucleo bridges the PC and the sensor. Raman acquisition is external.
Use the same exported `MODEL_DIR` throughout. The scripts default to
`artifacts` when the variable is unset.

Run `make prepare` to create the sample CSV and its ground truth. Install
the Python entry points with `python -m pip install -e . --no-deps` for direct
script use. The following commands correspond to `make ispu_prepare` and
`make ispu_host`. The latter requires the ST Edge AI Core ISPU component
on PATH or an absolute `STEDGEAI_PATH`.

```sh
python scripts/ispu_validation.py prepare
python scripts/ispu_validation.py host
```

Physical validation also requires the [ISPU Toolchain](https://www.st.com/en/development-tools/ispu-toolchain.html)
1.5.0 or newer with `stred-gcc`, GNU Make and
[STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html).
Set `ISPU_TOOLCHAIN_BIN` and `STM32_PROGRAMMER_CLI` if needed. Follow the
[bridge firmware instructions](https://github.com/STMicroelectronics/st-mems-ispu/blob/03149889edc95f0a94177be127b8cb64f7d1716a/host_firmware/nucleo_ispu_stedgeai_validate/README.md)
for the expansion board and jumper positions.

**The flash command programs the connected Nucleo.** For the U575ZI-Q,
use `--board nucleo-u575zi-q`. Skip flashing if the bridge is already installed.

```sh
git clone https://github.com/STMicroelectronics/st-mems-ispu.git ../st-mems-ispu
git -C ../st-mems-ispu checkout 03149889edc95f0a94177be127b8cb64f7d1716a
python scripts/ispu_validation.py flash --board nucleo-f401re --ispu-repository ../st-mems-ispu
python scripts/ispu_validation.py target --clock-mhz 10 --ispu-repository ../st-mems-ispu
python scripts/ispu_validation.py verify
```

The last two commands correspond to `make ispu_target` and `make ispu_verify`.
The verifier requires six correct results matching host and ground truth
at 10 MHz. It reports the measured duration and score difference. The logs,
hashes, predictions and generated configuration reside in `prediction_st_ispu/`
under the run directory.

## References

1. [Diisopropyl Methylphosphonate — ScienceDirect Topics](https://www.sciencedirect.com/topics/chemistry/diisopropyl-methylphosphonate)
2. [Trace Detection of DIMP Using Ion Mobility Spectrometry or GC-MS](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861048/)
3. [Triethyl phosphate–dimethylsulfoxide as a green solvent mixture for solid-phase peptide synthesis](https://www.tandfonline.com/doi/full/10.1080/17518253.2024.2438068)
4. [Ignition delay time and laminar flame speed measurements of mixtures containing DIMP](https://www.researchgate.net/figure/Evolution-of-a-t-max-DIMP-DMMP-8-DEMP-9-and-TEP-7-and-b-t-ign-DIMP-and_fig5_341081951)
5. [Dimethyl methylphosphonate](https://en.wikipedia.org/wiki/Dimethyl_methylphosphonate)

## Licence

Except where otherwise stated, the original material in this repository is
licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License. Third-party software, models, datasets, and trademarks
retain their respective licences. See [LICENSE.md](../LICENSE.md).

Copyright © 2026 Andrea Spagnolo, Danilo Pau, and STMicroelectronics S.r.l.

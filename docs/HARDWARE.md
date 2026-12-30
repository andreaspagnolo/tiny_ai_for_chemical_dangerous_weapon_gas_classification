# Hardware guide for STM32N6570-DK and LSM6DSO16IS

[Quick start](../README.md) · [Getting started](#getting-started) · [Results](#test-results) · [Troubleshooting](#troubleshooting) · [Technical reference](README_EN.md) · [Italian guide (PDF)](Guida_test_STM32N6_ISPU_IT.pdf)

This project classifies recorded Raman spectra as **TEP, DIMP or DMMP** using a [pretrained INT8 Linear Softmax model](../artifacts/models/raman_linear_softmax_int8.tflite). The computer sends spectra to the board and compares the predictions with both the dataset labels and the local model's output.

All tests run locally. You can use the supplied models without Developer Cloud, STM32 Model Zoo services or retraining. The dataset provides the inputs, so you need neither chemical samples nor a spectrometer.

## Getting started

**Leave the boards disconnected.** Start with [Python setup](#python-setup) and [Local model checks](#local-model-checks). For a software-only test, stop after step 6. To test hardware, install the [ST tools](#st-tools), set the [executable paths](#executable-paths) and choose a test below.

| Test | Hardware | Steps |
| --- | --- | --- |
| **A · STM32N6570-DK** | Discovery kit and USB-C data cable for ST-LINK | [Connect the board](#test-a-on-stm32n6570-dk) → [Configure the N6 loader](#n6-loader-setup) → [Run 332 inputs and check 6 predictions](#stm32n6-inference) |
| **B · LSM6DSO16IS ISPU** | X-NUCLEO-IKS4A1 and either a NUCLEO-F401RE (Mini-B) or a NUCLEO-U575ZI-Q (Micro-B) with the matching USB data cable | [Assemble the boards](#test-b-on-the-lsm6dso16is-ispu) → [Prepare the firmware](#ispu-firmware-setup) → [Run 6 predictions at 10 MHz](#ispu-inference) |

The two tests are independent. **Connect one setup at a time.** In test B, the Nucleo bridges the computer and the sensor. The ISPU runs inference on the supplied data. The inertial sensor does not acquire Raman spectra.

> [!WARNING]
> **Before programming**, save the project and firmware images you need to restore each board. The Discovery loader may overwrite external flash. Programming the Nucleo replaces its current firmware.

The model always selects one of the three classes. It cannot identify unknown substances or estimate concentrations. This experimental classifier is unsuitable for operational, medical, environmental or safety decisions.

## Python setup

### 1. Choose a terminal

- **Windows 10 or 11, 64-bit.** Install [Git for Windows](https://git-scm.com/downloads/win) and [Python 3.12](https://www.python.org/downloads/). Enable the `py` launcher during installation. Open native PowerShell and use the Windows executables and PowerShell commands throughout the hardware tests.
- **macOS on Apple silicon.** Install Python 3.12. If Git, Make or a C compiler is missing, open Terminal and run `xcode-select --install` to install the Xcode Command Line Tools.
- **Linux.** Install Git, Python 3.12 with `venv`, GNU Make and a C compiler. On Ubuntu 24.04, run `sudo apt install git python3.12-venv build-essential`.

### 2. Clone a dedicated working copy

Open a terminal in a writable directory with a short path and no spaces. Run one command at a time. If a command fails, resolve the error before continuing.

```text
git clone https://github.com/andreaspagnolo/tiny_ai_for_chemical_dangerous_weapon_gas_classification.git raman
cd raman
git rev-parse --short HEAD
```

Record the commit printed by the last command in the [test record](#test-record). Run the remaining commands from the `raman` directory containing the [Makefile](../Makefile) and [requirements.txt](../requirements.txt).

Stay on `main` to follow this guide. The [Italian PDF](Guida_test_STM32N6_ISPU_IT.pdf) and its [Markdown source](Guida_test_STM32N6_ISPU_IT.md) describe [revision `453e2fb`](https://github.com/andreaspagnolo/tiny_ai_for_chemical_dangerous_weapon_gas_classification/tree/453e2fbe96e65650abde7f2ce6d76474165f56b9).

### 3. Set up a Python environment

Run only the block for your operating system. If you already have a Python 3.12 environment in `.venv`, skip the first line.

**macOS or Linux**

```bash
python3.12 -m venv .venv
. .venv/bin/activate
export MODEL_DIR=artifacts
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:MODEL_DIR = "artifacts"
```

**On all systems**, check that the first command prints a path containing `.venv` and a Python version starting with 3.12. Then install and check the dependencies.

```text
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

> [!TIP]
> When you open a new terminal, return to `raman`, reactivate the environment and set the variables again. Keep `MODEL_DIR=artifacts` throughout the tests. Reserve `artifacts/local` for a separate training run.

## Local model checks

### 4. Download the three experimental workbooks

Download and extract [version 1 of the dataset from Mendeley Data](https://data.mendeley.com/datasets/jtk7rv77td/1). Inside `raman`, create the directory below using the exact name shown. Check that the extraction process did not add an extra directory level.

```text
Raw Raman spectral datasets of TEP, DIMP, and DMMP/
    TEP_raw_Raman_spectra.xlsx
    DIMP_raw_Raman_spectra.xlsx
    DMMP_raw_Raman_spectra.xlsx
```

You can skip the simulated workbook. The original workbooks are licensed under CC BY-NC 4.0 and are available separately from the repository. See the [dataset notes](DATASET.md) for the file format and data split.

### 5. Prepare the samples and check the predictions

Choose **one** block. Both use the three models in `artifacts/models/`. Avoid `make all` here because it retrains the models and replaces the files in the selected directory.

**macOS or Linux**

```bash
make test
make prepare
make export_samples
make verify
make predict
```

**Windows PowerShell** or direct Python commands on macOS and Linux

```powershell
python -m pytest tests/test_data.py tests/test_linear_softmax.py
python -m raman_stm32.cli prepare
python -m raman_stm32.linear_softmax_experiment export-samples
python scripts/verify_reproduction.py
python -m raman_stm32.linear_softmax_experiment predict
```

The PowerShell block runs a subset of the tests to avoid Make recipes that require a POSIX shell. It still verifies the model on all 332 test spectra.

### 6. Check the local results before connecting hardware

| Check | Expected result with the supplied models |
| --- | --- |
| Data split | 1,445 training, 346 validation and 332 test spectra |
| `make verify` | 331/332 correct, 99.70% accuracy and 99.70% macro F1 for all three models |
| `make predict` | TEP, TEP, DIMP, DIMP, DMMP, DMMP on the six examples |
| `artifacts/samples/linear_softmax/` | Updated `validation_data.npz` and `manifest.json` |
| `data/processed/` | `prediction.csv` and `prediction_ground_truth.csv` for the ISPU |

> [!IMPORTANT]
> Continue when you see `Local reproduction verified on 332 test spectra`. The 99.70% figure is the computer's reference accuracy. The six examples are a separate check. None of these commands programs a board.

## ST tools

### 7. Install the tools with the boards disconnected

Choose the packages for your operating system and processor. This guide uses [ST Edge AI Core 4.1.0](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-installing-components.html) on Windows, Linux or macOS on Apple silicon. Use components from the same Core release to generate and load the code.

| Software | Test | Installation |
| --- | --- | --- |
| [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html) | A and B | In the installer, select **STM32 MCU** and **ST Neural-ART** for A and **ISPU** for B. Record the directory containing `Utilities` and `Projects`. |
| [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) | A and B | Install a version with STM32N6 support and the ST-LINK utilities. Find `STM32_Programmer_CLI` in the `bin` directory. |
| [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) | A | Install an N6-compatible version (1.15.1 or later) with GNU Arm Embedded, Make and ST-LINK GDB Server. Find the directory containing `plugins`. |
| [ISPU Toolchain](https://www.st.com/en/development-tools/ispu-toolchain.html) | B | Install **version 1.5.0 or later**. Find the `bin` directory containing `stred-gcc` and `ispu_gen`. |
| GNU Make | A and B | Run `make --version`. On Windows, you can add the folder containing CubeIDE's `make.exe` to `PATH`. For B, the Python script must also be able to find Make. |

Choose a writable directory for Core. To add missing components, open `maintenancetool` in the installation directory. The loader calls the CubeIDE tools from the command line. You can skip creating an IDE project and generating code in CubeMX.

### 8. Enable USB access

**Windows.** Before connecting the F401RE, install the [STSW-LINK009 driver](https://www.st.com/en/development-tools/stsw-link009.html) if it is missing. For STLINK-V3, check in Device Manager that both the debug interface and the COM port appear when connected. Install the ST driver if necessary.

**Ubuntu.** Follow the [CubeProgrammer Linux installation instructions](https://www.st.com/resource/en/user_manual/dm00403500-stm32cubeprogrammer-software-description-stmicroelectronics.pdf#page=13). Install `libusb-1.0-0-dev` and use administrator privileges to copy the ST rules from the package's `Driver/rules/` directory to `/etc/udev/rules.d/`. Reload the rules or reboot. For serial access, check which group owns the device. Ubuntu often uses `dialout`. Log out and back in after any group membership change.

**macOS.** Allow the USB accessory if prompted. For an application packaged as an `.app`, use **Show Package Contents** to locate the executables.

> For test B alone, you can skip CubeIDE if you already have GNU Make and use the prebuilt bridge firmware.

## Executable paths

### 9. Set the variables in your current terminal

**Replace the example paths** with the ones you recorded while [installing the ST tools](#st-tools). The Core root contains `Utilities`. Both `STEDGEAI_PATH` and `STM32_PROGRAMMER_CLI` point to executable files. `ISPU_TOOLCHAIN_BIN` points to a directory. For test A alone, skip both lines that mention `ISPU_TOOLCHAIN_BIN`.

**macOS or Linux**

Set the Core root and locate the executable.

```bash
export STEDGEAI_CORE_DIR="/path/to/STEdgeAI/4.1"
find "$STEDGEAI_CORE_DIR/Utilities" -type f -name stedgeai
```

In the first line below, set `STEDGEAI_PATH` to the executable that `find` returned. The example shows a Linux installation. On Apple silicon, use the Mac executable, typically under `macarm`.

```bash
export STEDGEAI_PATH="$STEDGEAI_CORE_DIR/Utilities/linux/stedgeai"
export STM32_PROGRAMMER_CLI="/path/to/STM32CubeProgrammer/bin/STM32_Programmer_CLI"
export PATH="$(dirname "$STEDGEAI_PATH"):$PATH"
export ISPU_TOOLCHAIN_BIN="/path/to/ISPU-Toolchain/bin"
export PATH="$ISPU_TOOLCHAIN_BIN:$PATH"
"$STEDGEAI_PATH" --version
test -x "$STM32_PROGRAMMER_CLI" && echo "Programmer OK"
make --version
```

**Windows PowerShell**

Keep the quotes around paths, especially those containing spaces.

```powershell
$env:STEDGEAI_CORE_DIR = "C:\ST\STEdgeAI\4.1"
$env:STEDGEAI_PATH = "$env:STEDGEAI_CORE_DIR\Utilities\windows\stedgeai.exe"
$env:STM32_PROGRAMMER_CLI = "C:\path\to\bin\STM32_Programmer_CLI.exe"
$env:ISPU_TOOLCHAIN_BIN = "C:\path\to\ISPU-Toolchain\bin"
$env:Path = "$env:ISPU_TOOLCHAIN_BIN;$env:Path"
& $env:STEDGEAI_PATH --version
Test-Path $env:STM32_PROGRAMMER_CLI
make --version
```

If Make is missing, run `$env:Path = "C:\path\to\make-folder;$env:Path"` with the directory containing `make.exe` and try again.

### 10. Choose which board to connect

Check that you can see both the ST Edge AI Core and GNU Make versions and that the CubeProgrammer check prints `Programmer OK` or `True`. If you already set `STEDGEAI`, make sure it points to the same executable as `STEDGEAI_PATH`.

1. With the power off, follow [A1–A3 for the Discovery](#test-a-on-stm32n6570-dk) or [B1–B2 for the Nucleo and expansion board](#test-b-on-the-lsm6dso16is-ispu).
2. Once the power LED lights up, complete [USB checks 11–13](#st-link-and-serial-port-checks).
3. Resume at [A4 for the Discovery](#n6-loader-setup) or [B3 for the Nucleo](#ispu-firmware-setup).

## ST-LINK and serial port checks

**Repeat these checks each time you change boards**, after setting the jumpers and connecting the USB data cable. The **SWD** connection programs the microcontroller. The **virtual COM port** transfers data. Both use the same ST-LINK USB cable.

### 11. Identify the debug probe

1. Connect only the board under test. Plug the data cable directly into the computer and wait for the operating system to recognize the device.
2. Open STM32CubeProgrammer, select **ST-LINK** as the interface, refresh the list and record the probe serial number. If several probes appear, disconnect the others.
3. Check the ST-LINK firmware. If prompted to update, use **Firmware upgrade** or [STSW-LINK007](https://www.st.com/en/development-tools/stsw-link007.html). Keep the power connected throughout the update. Once it finishes, reconnect the board and refresh the list.
4. Select **SWD**, keep the suggested frequency and click **Connect**. Confirm that the device family is N6 for the Discovery or F4/U5 for the Nucleo. If prompted to erase or unlock the chip, cancel and check the board configuration.
5. Click **Disconnect** and close CubeProgrammer. Close any debug sessions, serial monitors and MEMS Studio.

### 12. Identify the virtual COM port

| System | Where to look | Example |
| --- | --- | --- |
| Windows | Device Manager → Ports (COM & LPT) → STLink Virtual COM Port | `COM7` |
| Linux | `ls /dev/ttyACM*` and, if available, `ls -l /dev/serial/by-id/` | `/dev/ttyACM0` |
| macOS | `ls /dev/cu.usbmodem*` | `/dev/cu.usbmodem1103` |

If in doubt, compare the port list with and without the board connected **before loading the application**. Leave the serial port free during validation.

### 13. Check the probe from the terminal

**macOS or Linux**

```bash
"$STM32_PROGRAMMER_CLI" -l
```

**Windows PowerShell**

```powershell
& $env:STM32_PROGRAMMER_CLI -l
```

> [!IMPORTANT]
> The serial number must match the one shown in CubeProgrammer. If the computer sees only the probe, check the board power and cable before continuing.

**Resume your test** → [A4 · Configure the N6 loader](#n6-loader-setup) or [B3 · Prepare the ISPU firmware](#ispu-firmware-setup).

---

## Test A on STM32N6570-DK

### A1. Prepare the Discovery with the power off

You need an **STM32N6570-DK**, a USB data cable with a USB-C connector at the board end and a computer USB port that can power the kit. Leave the Nucleo disconnected. Remove external power and all USB connections before changing jumpers.

**Computer → USB data cable → CN6 / STLINK-V3EC → STM32N6570-DK**

### A2. Check the board markings

Locate each label on the board using [ST's annotated Discovery photo](https://www.st.com/resource/en/user_manual/dm01140924.pdf#page=6) and [Figure 8 in UM3300](https://www.st.com/resource/en/user_manual/um3300-discovery-kit-with-stm32n657x0-mcu-stmicroelectronics.pdf#page=14). If you have a different board revision, confirm the labels in its manual before applying power.

| Label | Setting | Purpose |
| --- | --- | --- |
| `JP2` | Fit the jumper on pins **1–2**, labeled **5V_STLK** | Power from the ST-LINK cable |
| `SW1` / `BOOT1` | **ON** | Select DEV BOOT to run the application from RAM |
| `SW2` / `BOOT0` | **OFF** | Recommended setting. BOOT0 has no effect when BOOT1 is active. |
| `CN6` | **USB-C ST-LINK** | Power, programming and serial communication |

### A3. Apply power and check the connection

1. Check that the jumper covers only the selected pair of pins. Leave the other jumpers in their factory positions.
2. Plug the cable into **CN6** and then into the computer. Leave USER USB1 `CN18` free. Check that **LD5**, the 5 V power LED, lights up.
3. Use a port that can supply enough current. The [ST manual](https://www.st.com/resource/en/user_manual/um3300-discovery-kit-with-stm32n657x0-mcu-stmicroelectronics.pdf#page=14) specifies a 2 A request at the end of USB enumeration. If the board restarts or disappears from the device list, disconnect it and check the port and cable.
4. If you changed the boot switches after power-up, cycle the power before loading the application.
5. Complete the [ST-LINK and serial port checks](#st-link-and-serial-port-checks), then return to [A4](#n6-loader-setup). Record the ST-LINK serial number and virtual COM port. Leave the port free for validation.

> [!IMPORTANT]
> CubeProgrammer must recognize the STM32N6 device. The display demo may stay inactive in DEV BOOT. Leave the security configuration and option bytes unchanged.

## N6 loader setup

### A4. Locate the validation project

Open the directory specified by `STEDGEAI_CORE_DIR`. Check that both paths below exist. If either is missing, install the STM32 MCU and Neural-ART components from the same release.

```text
Utilities/scripts/N6_scripts/n6_loader.py
Projects/STM32N6570-DK/Applications/NPU_Validation/armgcc/Makefile
```

The `n6_loader.py` script copies generated files into the ST project, builds the firmware and starts the application. Check that the installation is writable and save any local changes to the ST project first.

### A5. Configure the compiler and tools

1. In `Utilities/scripts/N6_scripts/`, back up the original `config.json` if it exists. Open the file in a text editor or create it next to the loader.
2. If you use CubeIDE, replace the example path with the absolute path to the IDE directory containing `plugins`. Use **forward slashes**, including on Windows. On macOS, look for `plugins` inside the application bundle.
3. Select GCC. Remove any remaining example paths that point to other versions.

```json
{
  "compiler_type": "gcc",
  "cubeide_path": "C:/ST/STM32CubeIDE_1.xx.x/STM32CubeIDE"
}
```

If automatic detection fails, add the required fields to the same JSON object, separating them with commas. Look for the tools in the CubeIDE plugins and the CubeProgrammer installation directory.

| Field | Value |
| --- | --- |
| `gcc_binary_path` | The `bin` directory containing `arm-none-eabi-gcc` and GDB |
| `gdb_server_path` | Directory containing `ST-LINK_gdbserver` |
| `objcopy_binary_path` | Full path to `arm-none-eabi-objcopy` |
| `cubeProgrammerCLI_binary_path` | Full path to `STM32_Programmer_CLI` |
| `make_binary_path` | Full path to GNU Make |

### A6. Check the project configuration

The standard setup uses the bundled project without a custom `config_n6l.json` file. If your installation uses a custom file, check `project_path`, the `N6-DK` build configuration and the expected path to the `network.c` file that step A7 will generate. Keep `skip_external_flash_programming` and `skip_ram_data_programming` set to `false`.

See [ST's N6 loader and configuration guide](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-getting-started.html) for both configuration files. Return to the `raman` directory before continuing.

## STM32N6 inference

### A7. Test the C implementation on the computer and generate the network

**macOS or Linux**

```bash
make validate_host_c
make analyze
make generate
```

**Windows PowerShell** · Keep this session open for the following steps.

```powershell
$st = $env:STEDGEAI_PATH
$m = "artifacts/models/raman_linear_softmax_int8.tflite"
$v = "artifacts/samples/linear_softmax/validation_data.npz"
$n6 = @("--target","stm32n6","-m",$m,"--no-workspace")
& $st validate @n6 --classifier -vi $v --mode host -o artifacts/validate_host_c
& $st analyze @n6 --st-neural-art -o artifacts/analysis
New-Item -ItemType Directory -Force artifacts/application
& $st generate @n6 --st-neural-art -o artifacts/application/st_ai_output
```

Host validation runs CPU kernels on the computer. Review `artifacts/validate_host_c/` for the TFLite comparison and `artifacts/analysis/` for memory estimates. Check the [Neural-ART mapping](https://dev.st.com/edge-ai-docs/general/latest/en/docs/tutorials/how-to-validate-neural-networks-on-stm32n6.html) in the generation report. Look for `network.c`, `network_c_info.json` and the generated initializers in `artifacts/application/st_ai_output/`.

### A8. Program the Discovery

> [!WARNING]
> **This step programs the Discovery.** Confirm the probe and DEV BOOT setting. The loader may overwrite weights in external flash. Keep the board connected and avoid resetting it from the start of programming until the test finishes.

**macOS or Linux** · `make run` regenerates the network and starts the loader.

```bash
make run
```

**Windows PowerShell** · The loader looks for `st_ai_output` in the working directory.

```powershell
$loader = "$env:STEDGEAI_CORE_DIR\Utilities\scripts\N6_scripts\n6_loader.py"
Push-Location artifacts/application
python $loader --build-config N6-DK
Pop-Location
```

### A9. Measure inference with the board powered on

Wait for confirmation that the build, programming and startup succeeded. Stop if any step fails. With one board connected, use automatic port detection at 921600 baud. To specify a port manually, replace `serial:921600` with a descriptor such as `serial:COM7:921600` or `serial:/dev/ttyACM0:921600` using your actual port.

**macOS or Linux**

```bash
make validate_target DESC=serial:921600
make verify_target
```

**Windows PowerShell**

```powershell
$opt = @("--mode","target","--st-neural-art","-d","serial:921600")
& $st validate @n6 --classifier -vi $v @opt -o artifacts/validate_target
python scripts/verify_stm32n6_prediction.py --model-dir artifacts
```

Look for `STM32N6 physical inference verified: 6/6`. Separately, review the report for **all 332 inputs** and [record the results](#test-results).

The test application runs from RAM. After a power cycle or reset, restart at [A8](#a8-program-the-discovery). When the test is complete, unplug the cable before restoring the jumpers. Returning the jumpers to their original positions does not restore overwritten flash data.

[Back to getting started](#getting-started) · [Continue to test B](#test-b-on-the-lsm6dso16is-ispu)

---

## Test B on the LSM6DSO16IS ISPU

### B1. Choose a bridge board

Use **one of the two Nucleo boards below** and an **X-NUCLEO-IKS4A1**, which has an onboard LSM6DSO16IS sensor. If you just tested the Discovery, finish the test and disconnect it. Check the board identifiers and revisions printed on the circuit boards.

**Computer → Nucleo ST-LINK USB port → Arduino headers → IKS4A1 → ISPU**

| Board | USB connection to the computer | Settings for power from ST-LINK |
| --- | --- | --- |
| [NUCLEO-F401RE, MB1136](https://www.st.com/resource/en/user_manual/dm00105823-nucleo-f401re-user-manual-stmicroelectronics.pdf#page=12) | `CN1` Mini-B | `JP1` open, `JP5` on U5V, `JP6` IDD closed, both `CN2` jumpers in the NUCLEO position. |
| [NUCLEO-U575ZI-Q, MB1549](https://www.st.com/resource/en/user_manual/um2861-stm32u575ziq-nucleo-64-board-mb1549-stmicroelectronics.pdf#page=7) | `CN1` Micro-B | `JP1` open, `JP2` closed, `JP4` on pins 1–2 for 3.3 V, `JP5` closed, `JP6` on pins 1–2 for 5V_STLK. Leave `JP7` and `JP8` open. |

> [!IMPORTANT]
> **Using a different expansion board?** Check the [combinations supported by ST's firmware](https://github.com/STMicroelectronics/st-mems-ispu/blob/03149889edc95f0a94177be127b8cb64f7d1716a/host_firmware/nucleo_ispu_stedgeai_validate/README.md) before assembly. The IKS01A3 and IKS02A1 require a suitable adapter and a different INT2 selection. The IKS5A1 has a different sensor.

### B2. Configure the X-NUCLEO-IKS4A1

1. **Disconnect all power sources.** Place the boards on a nonconductive surface. Locate `J4` and `J5` on the expansion board. The jumper labels in the table above apply only to the Nucleo baseboard.
2. Use **standard I²C, Mode 1**, as shown in [Figure 3 of UM3239](https://www.st.com/resource/en/user_manual/um3239-getting-started-with-the-xnucleoiks4a1-motion-mems-and-environmental-sensor-expansion-board-for-stm32-nucleo-stmicroelectronics.pdf#page=5). On **J4**, fit jumpers across **1–2 and 11–12**. Repeat on **J5**. Leave the factory solder bridges unchanged.
3. Leave the **DIL24 socket empty**. The sensor is already on the board. A second sensor with the same I²C address can interfere with communication. The IKS4A1 already routes the INT2 signal used for timing.
4. Align the four groups of pins on the expansion board with the Arduino UNO R3 headers on the Nucleo. Check that `3V3`, `GND`, `A0` and the digital pins line up. On the larger Nucleo, use the Arduino-compatible section. Check for bent pins or misaligned rows. Press evenly without forcing the connectors.

**Check all four jumpers before connecting USB.** Use the pin numbers printed on the board and shown in the ST figure. A closed pair has a jumper across both pins.

| Header | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | 11–12 |
| --- | --- | --- | --- | --- | --- | --- |
| J4 · SDA | **Closed** | Open | Open | Open | Open | **Closed** |
| J5 · SCL | **Closed** | Open | Open | Open | Open | **Closed** |

**Connect the USB cable** to the Nucleo's **CN1 ST-LINK port**, then to the computer. The headers supply power to the expansion board. Look for **red LD3 on the F401RE** or **green LD5 on the U575ZI-Q**. If [red LD6 on the U575ZI-Q](https://www.st.com/resource/en/user_manual/um2861-stm32u575ziq-nucleo-64-board-mb1549-stmicroelectronics.pdf#page=25) lights up, unplug the cable and check the assembly and current draw.

Once power is stable, complete the [ST-LINK and serial port checks](#st-link-and-serial-port-checks), then return to [B3](#ispu-firmware-setup).

## ISPU firmware setup

### B3. Check out the required ST revision

From `raman`, clone the ST repository into a sibling directory. The [validation script](../scripts/ispu_validation.py) checks for an exact revision because it uses that revision's bridge binary and project template.

If `../st-mems-ispu` already exists, first run `git -C ../st-mems-ispu status`. Use a separate working copy if it contains changes you want to keep. If it is clean and dedicated to these tests, skip the clone command.

```text
git clone https://github.com/STMicroelectronics/st-mems-ispu.git ../st-mems-ispu
git -C ../st-mems-ispu checkout 03149889edc95f0a94177be127b8cb64f7d1716a
git -C ../st-mems-ispu rev-parse HEAD
```

The output of `rev-parse` must match the full 40-character commit ID in the `checkout` command.

### B4. Check the executables

Run the following commands in the terminal where you [set the executable paths](#executable-paths). Make and the compiler should print their versions. Each Python command should print a file path. If you see `None`, check the toolchain's `bin` directory and your GNU Make installation.

```text
make --version
stred-gcc --version
python -c "import shutil; print(shutil.which('stred-objcopy'))"
python -c "import shutil; print(shutil.which('stred-objdump'))"
python -c "import shutil; print(shutil.which('stred-size'))"
python -c "import shutil; print(shutil.which('ispu_gen'))"
```

### B5. Run both checks on the computer

These checks work before you install the bridge firmware. The Python commands work on Windows, macOS and Linux. On macOS and Linux, you can also use `make ispu_prepare` followed by `make ispu_host`.

```text
python scripts/ispu_validation.py prepare
python scripts/ispu_validation.py host
```

| Step | Expected output |
| --- | --- |
| `prepare` | `TFLite reference accuracy: 6/6`. The script creates the labeled validation archive, reference predictions and manifest. |
| `host` | `ISPU host accuracy against ground truth: 6/6`. ST Edge AI Core runs the C implementation on the computer. |

> [!IMPORTANT]
> **Before flashing**, confirm that `artifacts/prediction_st_ispu/host/prediction_results.json` exists. Repeat both steps if the model or data changes. The script checks file identifiers to prevent results from different runs from being mixed.

The [official validation template](https://github.com/STMicroelectronics/st-mems-ispu/tree/03149889edc95f0a94177be127b8cb64f7d1716a/examples/ism330is_lsm6dso16is/template_stedgeai_validate) uses device `imu_22`. Step B7 builds the application for the ISPU.

## ISPU inference

### B6. Flash the bridge firmware once

The firmware lets the Nucleo relay data between the computer and the sensor. If this board already runs the ST bridge from the required revision, skip to [B7](#b7-load-the-network-and-run-six-predictions). If unsure, compare the binary you used with [ST's binaries for the pinned revision](https://github.com/STMicroelectronics/st-mems-ispu/tree/03149889edc95f0a94177be127b8cb64f7d1716a/host_firmware/nucleo_ispu_stedgeai_validate/binary).

> [!WARNING]
> **This step replaces the Nucleo firmware.** Disconnect other ST-LINK probes. Confirm the Nucleo model and save the previous firmware. The script uses probe index 0 and writes to `0x08000000`. Run only the command for your board.

**NUCLEO-F401RE only**

```text
python scripts/ispu_validation.py flash --board nucleo-f401re --ispu-repository ../st-mems-ispu
```

**NUCLEO-U575ZI-Q only**

```text
python scripts/ispu_validation.py flash --board nucleo-u575zi-q --ispu-repository ../st-mems-ispu
```

Wait for CubeProgrammer to finish and look for `ISPU validation bridge flashed`. If an error occurs, stop and check `artifacts/prediction_st_ispu/bridge_flash.log`. Confirm that the virtual COM port is still available and no other program is using it.

### B7. Load the network and run six predictions

```text
python scripts/ispu_validation.py target --clock-mhz 10 --ispu-repository ../st-mems-ispu
python scripts/ispu_validation.py verify
```

On macOS and Linux, the equivalent commands are `make ispu_target` and `make ispu_verify`. Run just one sequence. The first command selects the template, sets `ispu_clock` to 10 MHz, generates the code, builds the `ispu.json` configuration and starts validation on the ISPU. ST Edge AI Core detects the serial port automatically.

### B8. Check the results

1. Read the six rows. The expected classes in order are **TEP, TEP, DIMP, DIMP, DMMP, DMMP**.
2. Look for `Physical ISPU inference verified: 6/6`. All six predictions must match both the host predictions and the dataset labels.
3. Record the maximum score difference and the measured time in milliseconds per sample at **10 MHz**. The time must be positive and finite. The verifier applies no fixed latency threshold.

Save the results before repeating the test. A new run can overwrite earlier files. Once all commands finish, you can disconnect the Nucleo and [complete the test record](#test-record).

---

## Test results

### Interpret the two tests

**STM32N6.** Open the ST report in `artifacts/validate_target/` and check that the board processed all **332 inputs**. Record both accuracy against the dataset labels and **X-cross** agreement with the original TFLite model. These metrics answer different questions. Record mean inference time and cycles if available. Use the generation report for the same network to check RAM, flash and hardware mapping. See [ST's metric definitions](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-evaluation-report.html).

The message `STM32N6 physical inference verified: 6/6` confirms that the inputs match and that **six selected rows** passed the prediction check. For these six rows, the classes must match the correct host predictions and the maximum score difference must be **≤ 0.125**. The 6/6 check does not establish accuracy on the other 326 spectra.

**ISPU.** In `artifacts/prediction_st_ispu/`, retain `manifest.json`, `host/`, `target/`, the build logs and the configuration used. The target results include the six predictions, measured duration and clock frequency. Compare timings only across runs with matching firmware, clock and test conditions.

### Troubleshooting

| Symptom | What to check first |
| --- | --- |
| Python cannot find `raman_stm32` | Return to `raman`, confirm that Python points to `.venv` and repeat the installation in [step 3](#3-set-up-a-python-environment). |
| Missing workbooks or `validation_data.npz` | Check the names and location of all three `.xlsx` files. Repeat [sample preparation](#local-model-checks). |
| `stedgeai` or `make` not found | Use the terminal where you set the [executable paths](#executable-paths) or set them again in this session. Check the versions. |
| ST-LINK missing or board powers off | Disconnect the board and check the data cable, USB port, power source and jumpers. Check drivers and USB permissions. |
| Probe visible but serial port missing or busy | Identify the port that appears when you connect the board. Close serial terminals, the IDE and CubeProgrammer. Leave only one probe connected. |
| N6 build or startup fails | Check `config.json`, permissions, GCC, GDB server and logs. Verify SW1 and JP2. After a reset, repeat [A8](#a8-program-the-discovery). |
| N6 unresponsive or `network_val_io.npz` missing | Check `N6-DK` and 921600 baud. Repeat [A9](#a9-measure-inference-with-the-board-powered-on) and confirm that the report is from the current run. Without the archive, the check is incomplete. |
| ISPU unresponsive or timing missing | Check the firmware for your Nucleo, Git revision, header alignment, DIL24 and INT2. Read `target/validation.log` and confirm the clock setting. |
| Inconsistent results | Check `MODEL_DIR`. Save the error logs, export the samples again and repeat the tests using the same model. |

### Test record

Copy this block into a message or text file. Mark skipped tests as “not run”. Check reports for personal paths and license restrictions before sharing them.

```text
Date and operating system =
Project commit =
ST Edge AI Core, ST-LINK firmware and toolchain versions =
Board models and revisions =
PC | correct predictions out of 332 =

A · STM32N6570-DK
Inputs processed out of 332 =
Accuracy against labels =                    X-cross agreement with TFLite =
Verified predictions out of 6 =              Maximum score difference =
Mean inference time in ms =                  Cycles =

B · LSM6DSO16IS ISPU
Nucleo and expansion board =                 Clock in MHz =
Host correct out of 6 =                      ISPU correct out of 6 =
Maximum score difference =                   Time per sample in ms =
```

## Additional commands and documentation

The [Makefile](../Makefile) follows the structure of [ST's air-written letter recognition example](https://github.com/STMicroelectronics/st-mems-ispu/tree/master/model_zoo/air_written_letter_recognition). The following optional commands use a macOS or Linux shell.

**Classify spectra from a CSV file.** Supply a headerless file with 512 raw intensities per row in [Raman axis order](DATASET.md). Replace the example path. Add `PREPROCESSED=1` only if you already applied the project's normalization, clipping and scaling.

```bash
make predict INPUT_CSV=path/to/spectra.csv
```

**Train a new model.** After downloading the three workbooks, use a separate output directory to preserve the supplied models. `make validate_host` evaluates the new run. `make verify` compares it against the reference and may report differences if you change the platform or parameters.

```bash
make all MODEL_DIR=artifacts/local
make validate_host MODEL_DIR=artifacts/local
make verify MODEL_DIR=artifacts/local
```

For more detail, see the [technical reference](README_EN.md), [model comparison](README_EN.md#local-model-comparison), [experiment report](LINEAR_SOFTMAX_EXPERIMENT.md) and [model card](LINEAR_SOFTMAX_MODEL_CARD.md).

## License

Unless otherwise stated, original material in this repository is licensed under [CC BY-NC-SA 4.0](../LICENSE.md). Third-party software, models, datasets and trademarks retain their respective licenses.

Copyright © 2026 Andrea Spagnolo, Danilo Pau and STMicroelectronics S.r.l.

[Back to getting started](#getting-started)

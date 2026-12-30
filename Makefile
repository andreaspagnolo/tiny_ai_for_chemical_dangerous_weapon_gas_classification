# Local Linear Softmax workflow. Only the explicit ST targets need ST Edge AI Core.
PYTHON ?= python3
PROJECT_CONFIG ?= configs/project/pipeline.yaml
USER_CONFIG ?= configs/project/linear_softmax_experiment.yaml
MODEL_DIR ?= artifacts
MODEL_PATH = $(MODEL_DIR)/models/raman_linear_softmax_int8.tflite
SAMPLES = $(MODEL_DIR)/samples/linear_softmax
VALIDATION_DATA = $(SAMPLES)/validation_data.npz
APP_DIR = $(MODEL_DIR)/application
STEDGEAI ?= $(if $(STEDGEAI_PATH),$(STEDGEAI_PATH),stedgeai)
N6_LOADER ?= $(STEDGEAI_CORE_DIR)/Utilities/scripts/N6_scripts/n6_loader.py
DESC ?= serial:921600

export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
CONFIG = --project-config "$(PROJECT_CONFIG)" --experiment-config "$(USER_CONFIG)" --model-dir "$(MODEL_DIR)"
LINEAR = "$(PYTHON)" -m raman_stm32.linear_softmax_experiment $(CONFIG)
ST_MODEL = --target stm32n6 -m "$(MODEL_PATH)" --no-workspace
ST_VALIDATE = $(ST_MODEL) --classifier -vi "$(VALIDATION_DATA)"

.PHONY: help test prepare train all validate_host verify predict export_samples export_header \
        check_stedgeai validate_host_c validate_target verify_target analyze generate run \
        ispu_prepare ispu_host ispu_target ispu_verify

help:
	@echo "Local: make prepare | train | validate_host | export_samples | export_header | predict | verify | all | test"
	@echo "ST Edge AI Core: make validate_host_c | analyze | generate"
	@echo "STM32N6570-DK: make run (program board) | validate_target | verify_target"
	@echo "LSM6DSO16IS: make ispu_prepare | ispu_host | ispu_target | ispu_verify"

test:
	"$(PYTHON)" -m pytest

prepare:
	"$(PYTHON)" -m raman_stm32.cli --config "$(PROJECT_CONFIG)" --model-dir "$(MODEL_DIR)" prepare

train: prepare
	$(LINEAR) train
	$(LINEAR) quantize
	$(LINEAR) export-samples

all: prepare
	$(LINEAR) all

validate_host:
	$(LINEAR) evaluate

verify:
	"$(PYTHON)" scripts/verify_reproduction.py $(CONFIG)

export_samples:
	$(LINEAR) export-samples

export_header:
	$(LINEAR) export-header

predict:
ifdef INPUT_CSV
	$(LINEAR) predict --input-csv "$(INPUT_CSV)" $(if $(filter 1,$(PREPROCESSED)),--preprocessed)
else
	$(LINEAR) predict
endif

check_stedgeai:
	@command -v "$(STEDGEAI)" >/dev/null || { echo "Install ST Edge AI Core or set STEDGEAI=/path/to/stedgeai" >&2; exit 1; }
	@test -f "$(MODEL_PATH)" || { echo "Missing $(MODEL_PATH). Run make train first." >&2; exit 1; }

# Host C validation uses CPU kernels. Neural-ART validation needs a physical N6.
validate_host_c: MODE = --mode host
validate_target: MODE = --mode target --st-neural-art -d "$(DESC)"
validate_host_c validate_target: check_stedgeai
	@test -f "$(VALIDATION_DATA)" || { echo "Run make export_samples first." >&2; exit 1; }
	"$(STEDGEAI)" validate $(ST_VALIDATE) $(MODE) -o "$(MODEL_DIR)/$@"

verify_target:
	"$(PYTHON)" scripts/verify_stm32n6_prediction.py --model-dir "$(MODEL_DIR)"

ispu_prepare ispu_host ispu_target ispu_verify:
	MODEL_DIR="$(MODEL_DIR)" STEDGEAI_PATH="$(STEDGEAI)" "$(PYTHON)" scripts/ispu_validation.py $(patsubst ispu_%,%,$@)

analyze: check_stedgeai
	"$(STEDGEAI)" analyze $(ST_MODEL) --st-neural-art -o "$(MODEL_DIR)/analysis"

generate: check_stedgeai
	$(LINEAR) export-header
	mkdir -p "$(APP_DIR)"
	cp application/raman_preprocess.h "$(MODEL_DIR)/models/raman_model.h" "$(APP_DIR)/"
	"$(STEDGEAI)" generate $(ST_MODEL) --st-neural-art -o "$(APP_DIR)/st_ai_output"

# Explicitly requested only. The ST loader finds st_ai_output in its working directory.
run: generate
	@test -f "$(N6_LOADER)" || { echo "Set STEDGEAI_CORE_DIR or N6_LOADER to use the STM32N6 validation loader." >&2; exit 1; }
	@test -f "$(APP_DIR)/st_ai_output/network.c" || { echo "Generated network.c missing." >&2; exit 1; }
	cd "$(APP_DIR)" && "$(PYTHON)" "$(N6_LOADER)" --build-config N6-DK

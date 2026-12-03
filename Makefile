PY ?= python
ARM_GCC ?= arm-none-eabi-gcc
SRC := firmware/startup.c firmware/board.c firmware/camera.c firmware/main.c core/model.c core/preprocess.c

.PHONY: help firmware elf-size host-lib train export demo test test-fast clean

help:
	@echo "make firmware     # 交叉编译固件（ARM GCC）"
	@echo "make host-lib     # x86 编译 core/ 为共享库（供 pytest 对比参考实现）"
	@echo "make train        # 训练端侧小 CNN"
	@echo "make export       # 导出 int8 权重到 core/model_data.h"
	@echo "make demo         # Renode 跑真实图片"
	@echo "make test         # 全部 pytest（含 Renode 端到端）"

firmware: build/firmware.elf

build/firmware.elf: $(SRC) core/model_data.h core/model.h core/quant.h firmware/linker.ld
	@mkdir -p build
	$(ARM_GCC) -mcpu=cortex-m4 -mthumb -O2 -ffreestanding -nostdlib -fno-common \
	  -ffunction-sections -fdata-sections -Icore -Ifirmware -T firmware/linker.ld \
	  -Wl,--gc-sections -o build/firmware.elf $(SRC)
	arm-none-eabi-size build/firmware.elf

train:
	$(PY) -m model.train_tiny_cnn --data ../mvtec-defect-detection/data/mvtec

export:
	$(PY) -m model.export_int8

demo: firmware
	$(PY) -m host.run_demo --cat bottle --per-kind 2

test: firmware
	$(PY) -m pytest tests -q

test-fast: firmware
	$(PY) -m pytest tests -q -m "not slow"

clean:
	rm -rf build .pytest_cache reports/*.json

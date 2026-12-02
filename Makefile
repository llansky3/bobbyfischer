# Virtual environment settings
PYTHON = python3.13

# ROCm build of PyTorch (check https://pytorch.org for the current version)
ROCM_VERSION = 6.4
TORCH_INDEX = https://download.pytorch.org/whl/rocm$(ROCM_VERSION)

# Radeon 780M (gfx1103) is not officially supported by the PyTorch ROCm wheels;
# present it as gfx1100 (RDNA3). Exported so every target below inherits it.
export HSA_OVERRIDE_GFX_VERSION = 11.0.0

VENV = venv
VENV_ACTIVATE = $(VENV)/bin/activate

.PHONY: venv install check-gpu check-code run activate deactivate clean-pkl clean

## Create virtual environment
venv:
	@if [ -n "$$VIRTUAL_ENV" ]; then \
		if [ "$$VIRTUAL_ENV" = "$(shell pwd)/$(VENV)" ]; then \
			echo "Project virtual environment is already active."; \
		else \
			echo "ERROR: Another virtual environment is active: $$VIRTUAL_ENV"; \
			echo "Please deactivate it first or use 'deactivate' command."; \
			echo "Expected: $(shell pwd)/$(VENV)"; \
			exit 1; \
		fi; \
	elif [ ! -d "$(VENV)" ]; then \
		echo "Creating virtual environment..."; \
		$(PYTHON) -m venv $(VENV); \
		echo "Virtual environment created successfully!"; \
	else \
		echo "Virtual environment exists but not active."; \
	fi

	@echo "Ensuring pip is up to date..."; 
	@. $(VENV_ACTIVATE) && pip install --upgrade pip > /dev/null


## Install the package in development mode
install: venv  
	. $(VENV_ACTIVATE) && pip install -q --upgrade pip
	. $(VENV_ACTIVATE) && pip install -q torch --index-url $(TORCH_INDEX)
	. $(VENV_ACTIVATE) && pip install -q -r requirements.txt
	@grep -q HSA_OVERRIDE_GFX_VERSION $(VENV_ACTIVATE) || { \
		echo 'export HSA_OVERRIDE_GFX_VERSION=$(HSA_OVERRIDE_GFX_VERSION)' >> $(VENV_ACTIVATE); \
		echo "✓ HSA_OVERRIDE_GFX_VERSION added to $(VENV_ACTIVATE)"; }
	@echo "✓ Dependencies installed"

## Verify that PyTorch sees the AMD GPU through ROCm/HIP
check-gpu:
	. $(VENV_ACTIVATE) && python -c "import torch; print('HIP:', torch.version.hip); print('GPU available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"


## Check the code syntax
check-code:
	python -m py_compile tinytokenizer.py
	python -m py_compile tinymodel.py
	python -m py_compile bobbyfischer-4.py

## Run the script with the GPU override applied
run:
	. $(VENV_ACTIVATE) && python bobbyfischer-1.py

## Print the command to activate the venv in your CURRENT shell:
##   eval "$(make -s activate)"
activate:
	@test -d "$(VENV)" || { echo "echo 'No venv found, run: make install' >&2"; exit 0; }
	@echo ". $(CURDIR)/$(VENV_ACTIVATE)"

## Print the command to deactivate the venv in your CURRENT shell:
##   eval "$(make -s deactivate)"
deactivate:
	@echo "type deactivate >/dev/null 2>&1 && deactivate || echo 'No venv active' >&2"

## Clean build artifacts and virtual environment
clean-pkl:
	rm -rf data/*.pkl

clean: clean-pkl 
	rm -rf $(VENV)/


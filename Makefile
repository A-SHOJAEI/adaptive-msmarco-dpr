VENV ?= .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
CONFIG ?= configs/smoke.yaml

export PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup:
	@if [ ! -d $(VENV) ]; then python3 -m venv $(VENV); fi
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) -m adaptive_msmarco_dpr.cli data --config $(CONFIG)

train:
	$(PYTHON) -m adaptive_msmarco_dpr.cli train --config $(CONFIG)

eval:
	$(PYTHON) -m adaptive_msmarco_dpr.cli eval --config $(CONFIG)

report:
	$(PYTHON) -m adaptive_msmarco_dpr.cli report --config $(CONFIG)

all: setup data train eval report

clean:
	rm -rf artifacts/* .cache data/processed/* data/raw/*

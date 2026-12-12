# ArchetypeRec - Part D: reproducible local runs.
#
#   make synthetic   tiny generated dataset, no download, ~1 minute end to end
#   make data        download and prepare the real Steam data (~77 MB)
#   make train       train LightGCN on the prepared data
#   make compare     train popularity, item-kNN, PureSVD and LightGCN on one split
#   make serve       start the REST API over a saved run
#
# Override any variable on the command line, e.g.
#   make serve RUN_DIR=artifacts/synthetic_lightgcn PORT=9000

PYTHON      ?= python
CONFIG      ?= configs/default.yaml
SYN_CONFIG  ?= configs/synthetic.yaml
RUN_DIR     ?= artifacts/lightgcn_default
SYN_RUN_DIR ?= artifacts/synthetic_lightgcn
HOST        ?= 127.0.0.1
PORT        ?= 8000
IMAGE       ?= archetyperec
TAG         ?= dev

.DEFAULT_GOAL := help
.PHONY: help install data prepare train compare serve synthetic test docker-build docker-run up down clean

help:  ## list the targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "} {printf "  %-13s %s\n", $$1, $$2}'

install:  ## install the package and test dependencies into the active environment
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[test]"

data:  ## download the Steam dataset and build the processed split
	$(PYTHON) -m archetyperec download --config $(CONFIG)
	$(PYTHON) -m archetyperec prepare  --config $(CONFIG)

prepare:  ## rebuild the split from data already downloaded
	$(PYTHON) -m archetyperec prepare --config $(CONFIG)

train:  ## train LightGCN, fit archetypes and save the run
	$(PYTHON) -m archetyperec train --config $(CONFIG)

compare:  ## train every model on the same split
	$(PYTHON) -m archetyperec compare --config $(CONFIG)

serve:  ## start the REST API over $(RUN_DIR)
	$(PYTHON) -m archetyperec serve --run-dir $(RUN_DIR) --host $(HOST) --port $(PORT)

synthetic:  ## full pipeline on generated data: no download, safe to run anywhere
	$(PYTHON) -m archetyperec prepare --config $(SYN_CONFIG) --synthetic
	$(PYTHON) -m archetyperec compare --config $(SYN_CONFIG)

test:  ## run the test suite
	$(PYTHON) -m pytest -q

docker-build:  ## build the CPU-only serving image
	docker build -t $(IMAGE):$(TAG) .

docker-run:  ## run the image, mounting a saved run read-only
	docker run --rm -p $(PORT):8000 \
		-v "$$(pwd)/$(RUN_DIR):/run:ro" \
		-e RUN_DIR=/run $(IMAGE):$(TAG)

up:  ## start the API with docker compose
	docker compose up --build

down:  ## stop and remove the compose stack
	docker compose down

clean:  ## remove caches and build output, keeping data and artifacts
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache *.egg-info

.PHONY: build gnn-pretrain all dataset features runs runtimes train ml evaluate predict export-bundle test clean list-runs show-current use-current experiments

# The developer interface. Every stage target runs the `bench` command inside the container;
# on the host, `uv run bench <command>` does the same (`uv run bench --help`).
#
#   make build
#   make all                                       # the default experiment
#   make all EXPERIMENT=experiments/toy.toml       # toy example
#   make all EXPERIMENT=experiments/qubo-qrisp-curve-smoke.toml
#   make runs SOLVER=qrisp_qaoa                    # one stage, one solver
#   make train RUN_ID=20260713-...                 # re-run a stage against an earlier run
#

IMAGE ?= performance-ml-pipeline:latest

PLATFORM ?= linux/amd64

# Which experiment.
EXPERIMENT ?= experiments/qubo-qrisp-curve.toml

RUN_ID ?=
# Empty means "every solver / task the config declares".
SOLVER ?=
TASK   ?=

INSTANCE   ?=
MODEL      ?=
OUTPUT_CSV ?=

# Run as the invoking user, so what the container writes under data/ and results/ stays
# owned by them. As root it would write a .current_run that `make use-current` -- which
# runs on the host -- could not rewrite.
DOCKER_USER ?= $(shell id -u):$(shell id -g)

# How many threads a stage's libraries may take. 0 means "say nothing and leave it to
# them", and is the default for both, because for some experiments this is not the
# harmless performance knob it looks like.
#
# It is safe to set wherever the label is not a duration. A QUBO anytime curve is
# counted in circuit evaluations, so pinning changes how long the stage takes and
# nothing it records:
#
#   make all SHARDED_THREADS=1 SOLO_THREADS=16 EXPERIMENT=experiments/qubo-...
#
# They default to off rather than to the value a big host would want, because only the
# experiment can say whether threads are harmless.
#
# What they are for: the sharded stages run `max_parallel` processes at once, and on a
# many-core host each one otherwise tries to take the whole machine.
SHARDED_THREADS ?= 0
SOLO_THREADS    ?= 0

THREAD_VARS  = OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS
SHARDED_ENV := $(if $(filter-out 0,$(SHARDED_THREADS)),\
                 $(foreach variable,$(THREAD_VARS),-e $(variable)=$(SHARDED_THREADS)),)
SOLO_ENV    := $(if $(filter-out 0,$(SOLO_THREADS)),\
                 $(foreach variable,$(THREAD_VARS),-e $(variable)=$(SOLO_THREADS)),)

RUN_ARGS := --experiment $(strip $(EXPERIMENT))
RUN_ARGS += $(if $(strip $(RUN_ID)),--run-id $(strip $(RUN_ID)),)
RUN_ARGS += $(if $(strip $(SOLVER)),--solver $(strip $(SOLVER)),)
RUN_ARGS += $(if $(strip $(TASK)),--task $(strip $(TASK)),)

# HOME and MPLCONFIGDIR come with DOCKER_USER: a non-root user cannot write /root, and
# `evaluate` draws matplotlib figures. mlruns/ is the MLflow store the stages track to; the
# directories are created first so Docker does not create them owned by root.
DOCKER_BASE = mkdir -p data results mlruns && docker run --rm \
	  --platform $(PLATFORM) \
	  -u $(DOCKER_USER) \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  -v "$$(pwd)/mlruns:/app/mlruns" \
	  -e HOME=/tmp \
	  -e MPLCONFIGDIR=/tmp/matplotlib

# One process per stage, or many. The two differ only in the thread limits above.
DOCKER_RUN_SOLO    = $(DOCKER_BASE) $(SOLO_ENV) $(IMAGE) bench
DOCKER_RUN_SHARDED = $(DOCKER_BASE) $(SHARDED_ENV) $(IMAGE) bench

build:
	docker build --platform $(PLATFORM) --build-arg BENCH_GIT_SHA=$(shell git rev-parse HEAD) -t $(IMAGE) .

# Mints the RUN_ID, validates the whole experiment, records the instances.
dataset:
	$(DOCKER_RUN_SOLO) dataset $(RUN_ARGS)

# The features. Sharded.
features:
	$(DOCKER_RUN_SHARDED) features $(RUN_ARGS)

# The solver runs the labels come from. Sharded.
runs:
	$(DOCKER_RUN_SHARDED) runs $(RUN_ARGS)

# One model per (task, solver).
train:
	$(DOCKER_RUN_SOLO) train $(RUN_ARGS)

# The stage names before the `bench` command.
runtimes: runs
ml: train

# Scores and figures.
evaluate:
	$(DOCKER_RUN_SOLO) evaluate $(RUN_ARGS)

# Predict for one new instance.
# Usage: make predict INSTANCE=/path/to/foo.lp [MODEL=results/<RUN_ID>/models/<task>/<solver>] [OUTPUT_CSV=...]
predict:
	@if [ ! -f "$(strip $(INSTANCE))" ]; then \
	  echo "Usage: make predict INSTANCE=/path/to/foo.lp [MODEL=<model dir>]"; exit 1; \
	fi
	$(DOCKER_BASE) $(SOLO_ENV) \
	  -v "$(abspath $(strip $(INSTANCE))):/app/input/$(notdir $(strip $(INSTANCE))):ro" \
	  $(IMAGE) bench predict $(RUN_ARGS) \
	  --instance "/app/input/$(notdir $(strip $(INSTANCE)))" \
	  $(if $(strip $(MODEL)),--model "$(strip $(MODEL))",) \
	  $(if $(strip $(OUTPUT_CSV)),--output "$(strip $(OUTPUT_CSV))",)

# Package a trained model as a versioned bundle for the prediction service.
# Runs on the host: it only reads files. The binding to a ProvideQ solver comes from the
# run's [provideq.<solver>] table.
#
# Usage: make export-bundle MODEL=results/<RUN_ID>/models/<task>/<solver> \
#                           BUNDLE_ID=qrisp-qubo-curve VERSION=1.0.0 [BUNDLE_DIR=bundles]
#
BUNDLE_DIR ?= bundles
export-bundle:
	@if [ -z "$(strip $(MODEL))" ] || [ -z "$(strip $(BUNDLE_ID))" ] || [ -z "$(strip $(VERSION))" ]; then \
	  echo "Usage: make export-bundle MODEL=<model dir> BUNDLE_ID=<id> VERSION=x.y.z [BUNDLE_DIR=bundles]"; \
	  exit 1; \
	fi
	uv run bench export-bundle \
	  --model "$(strip $(MODEL))" --bundle-id "$(strip $(BUNDLE_ID))" \
	  --version "$(strip $(VERSION))" --output-dir "$(BUNDLE_DIR)"

# The whole pipeline under a single RUN_ID.
all: dataset features runs train evaluate

# The frozen QUBO graph encoder the qubo_gnn extractor reads. Runs on the host, not in
# the image: it is offline, one-off, and the pipeline consumes only its output.
gnn-pretrain:
	uv run python tools/qubo-gnn-pretrain/pretrain.py

test:
	uv run pytest tests/ -q

# What can be passed as EXPERIMENT=.
experiments:
	@ls -1 experiments/*.toml

# Free disk space taken by dangling images.
clean:
	docker image prune -f

# List past runs, newest first.
list-runs:
	@uv run bench list-runs

# Point the follow-up stages at an earlier run.
# Usage: make use-current RUN_ID=20260424-153201-ab12cd
use-current:
	@uv run bench use-current "$(strip $(RUN_ID))"

# Print the RUN_ID the follow-up stages would pick up by default.
show-current:
	@uv run bench show-current

# Host: make check (Ruff + strict local tests). GPU: ALLOC=<jobid> make test-smoke/suite/matrix/server.
# GPU verdicts require completed JSON/JUnit evidence; Kit exit codes alone are unreliable.
# Commands and acceptance rules: wiki/Verification-Protocol.md.

SUITE      ?= tests/run_suite.py
SUITE_OUT  ?= tmp/suite/results.json
SUITE_XML  ?= tmp/suite/results.xml
SUITE_ARGS ?=
COVERAGE_DATA ?= tmp/coverage/.coverage
COVERAGE_OUT  ?= tmp/coverage/report.txt
PYTHON     ?= python3
RUFF       ?= ruff

define require_alloc
	@[ -n "$(ALLOC)" ] || { \
	  echo "ERROR: $@ needs a RUNNING Slurm allocation. Set ALLOC=<jobid>:"; \
	  echo "         ALLOC=<jobid> make $@"; \
	  echo "       squeue -u \$$USER          to find one"; \
	  echo "       'make check' needs no allocation, but covers tier 1 only."; \
	  exit 1; }
endef

.PHONY: check lint test test-static test-fast coverage test-smoke test-suite test-matrix test-server \
        test-list test-report build-docker build-apptainer fetch-assets

# --- tier 1 ---------------------------------------------------------------------------------------

check: ## Tier 1 in full: lint + the container-free tests. Runs BOTH, then fails if either did.
	@rc=0; \
	 $(MAKE) --no-print-directory lint || rc=1; \
	 echo ""; \
	 $(MAKE) --no-print-directory test-static || rc=1; \
	 echo ""; \
	 if [ $$rc -ne 0 ]; then \
	   echo "make check: one or more tier-1 checks failed (see above). Tier 1 is kept GREEN;"; \
	   echo "  a finding here is a real regression. A missing-tool message (ruff/pytest) means"; \
	   echo "  PATH, not REALM: run under 'uv run make check' or pass PYTHON=/path RUFF=/path."; \
	 else \
	   echo "make check: tier 1 clean."; \
	 fi; \
	 exit $$rc

lint: ## Ruff/Pyflakes over runtime code, host tools and tests.
	@command -v $(RUFF) >/dev/null 2>&1 || { \
	  echo "ruff is not installed: uv sync --locked, then 'uv run make lint'"; exit 1; }
	$(RUFF) check realm examples tests scripts tooling \
	  packages/realm-policy-clients packages/openpi-batch-server

test: ## Tier 1 only, then print what it skipped
	@echo "======================================================================================"
	@echo " make test runs TIER 1 ONLY. NOT RUN -- needs a GPU and the container:"
	@echo "   test_env_smoke                   the DROID env builds, resets, steps"
	@echo "   test_single_task / _drawer / test_all_tasks     tasks end to end"
	@echo "   test_vector_integrity*           the vectorized matrix"
	@echo "   test_perturbations_integrity     all 16 perturbations"
	@echo "   test_pi0_integration             needs a live policy server on :8000"
	@echo " For tier 2:  ALLOC=<slurm jobid> make test-smoke | test-suite | test-matrix"
	@echo "======================================================================================"
	@echo ""
	@$(MAKE) --no-print-directory test-static

test-static: ## The container-free tests (no GPU, no allocation, no container)
	$(PYTHON) $(SUITE) --only local --strict \
	    --out $(SUITE_OUT) --junit-xml $(SUITE_XML) $(SUITE_ARGS)

test-fast: ## The host tests in ONE pytest process, `slow` ones left out (edit loop; make check runs them all)
	$(PYTHON) -m pytest -q -p no:cacheprovider -m "not slow" tests/

coverage: ## Host-test line coverage of realm/ (pyproject omit: assets, robots), per module (baseline: tests/golden/coverage_baseline.txt)
	@mkdir -p $(dir $(COVERAGE_DATA)) $(dir $(COVERAGE_OUT))
	COVERAGE_FILE=$(COVERAGE_DATA) $(PYTHON) -m coverage run --source=realm -m pytest -q -p no:cacheprovider tests/
	COVERAGE_FILE=$(COVERAGE_DATA) $(PYTHON) -m coverage report --sort=name | tee $(COVERAGE_OUT)

# --- tier 2 ---------------------------------------------------------------------------------------

test-smoke: ## Tier 1 + the env smoke + one task end to end on the smoke preset
	$(require_alloc)
	$(PYTHON) $(SUITE) --jobid $(ALLOC) --level smoke --strict \
	    --out $(SUITE_OUT) --junit-xml $(SUITE_XML) $(SUITE_ARGS)

test-suite: ## Every task, every perturbation, the vector path. The gate before trusting a change.
	$(require_alloc)
	$(PYTHON) $(SUITE) --jobid $(ALLOC) --level suite --strict \
	    --out $(SUITE_OUT) --junit-xml $(SUITE_XML) $(SUITE_ARGS)

test-matrix: ## The full task x perturbation sweep through the vector path.
	$(require_alloc)
	$(PYTHON) $(SUITE) --jobid $(ALLOC) --level matrix --strict \
	    --out $(SUITE_OUT) --junit-xml $(SUITE_XML) $(SUITE_ARGS)

test-server: ## The tier that needs a live policy server on :8000
	$(require_alloc)
	$(PYTHON) $(SUITE) --jobid $(ALLOC) --only server --strict \
	    --out $(SUITE_OUT) --junit-xml $(SUITE_XML) $(SUITE_ARGS)

# --- either tier ----------------------------------------------------------------------------------

test-list: ## List the suite: tier, kind, whether each member needs a GPU or a policy server
	$(PYTHON) $(SUITE) --list

test-report: ## Re-print the table from the last run's JSON. Runs nothing.
	$(PYTHON) $(SUITE) --report --out $(SUITE_OUT)

# --- container and assets -------------------------------------------------------------------------

build-docker: ## docker build -t realm:latest from .docker/realm.Dockerfile
	./setup.sh --docker --force-build

build-apptainer: ## apptainer build realm.sif from .docker/realm.def (SIF=path to override)
	./setup.sh --apptainer --force-build $(if $(SIF),--sif-path $(SIF),)

fetch-assets: ## download the SimReady packages the catalogue references into $REALM_DATA_PATH/realm_assets
	./setup.sh --assets $(if $(DATA),--data-path $(DATA),)

# Copyright 2025 The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Setting SHELL to bash allows bash commands to be executed by recipes.
# This is a requirement for 'setup-envtest.sh' in the test target.
# Options are set to exit when a recipe line exits non-zero or a piped command fails.
SHELL = /usr/bin/env bash -o pipefail
.SHELLFLAGS = -ec

PROJECT_DIR := $(shell dirname $(abspath $(lastword $(MAKEFILE_LIST))))
VENV_DIR := $(PROJECT_DIR)/.venv

# Location to install E2E tool binaries to
LOCALBIN ?= $(PROJECT_DIR)/bin

# Tool versions
K8S_VERSION ?= 1.37.0
KIND_VERSION ?= v0.33.0
HELM_VERSION ?= v3.20.2
# Keep in sync with the shfmt/shellcheck revs in .pre-commit-config.yaml.
SHFMT_VERSION ?= v3.13.1
SHELLCHECK_VERSION ?= v0.11.0

# Tool binaries
KIND ?= $(LOCALBIN)/kind
KUBECTL ?= $(LOCALBIN)/kubectl
HELM ?= $(LOCALBIN)/helm
SHFMT ?= $(LOCALBIN)/shfmt-$(SHFMT_VERSION)
SHELLCHECK ?= $(LOCALBIN)/shellcheck-$(SHELLCHECK_VERSION)

# Host platform in the form used by the kubectl release downloads.
HOST_OS := $(shell uname -s | tr '[:upper:]' '[:lower:]')
HOST_ARCH := $(shell uname -m | sed -e 's/x86_64/amd64/' -e 's/aarch64/arm64/')
SHA256SUM := $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo "shasum -a 256")

# Setting SED for compatibility with macOS
ifeq ($(shell command -v gsed 2>/dev/null),)
    SED ?= $(shell command -v sed 2>/dev/null)
else
    SED ?= $(shell command -v gsed 2>/dev/null)
endif

##@ General

# The help target prints out all targets with their descriptions organized
# beneath their categories. The categories are represented by '##@' and the
# target descriptions by '##'. The awk commands is responsible for reading the
# entire set of makefiles included in this invocation, looking for lines of the
# file as xyz: ## something, and then pretty-format the target and help. Then,
# if there's a line with ##@ something, that gets pretty-printed as a category.
# More info on the usage of ANSI control characters for terminal formatting:
# https://en.wikipedia.org/wiki/ANSI_escape_code#SGR_parameters
# More info on the awk command:
# http://linuxcommand.org/lc3_adv_awk.php

help: ## Display this help.
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

.PHONY: uv
uv: ## Install UV
	@command -v uv &> /dev/null || { \
	  curl -LsSf https://astral.sh/uv/install.sh | sh; \
	  echo "✅ uv has been installed."; \
	}

.PHONY: verify
verify: install-dev  ## install all required tools
	@uv lock --check
	@uv run ruff check --show-fixes --output-format=github .
	@uv run ruff format --check kubeflow
	@uv run ty check kubeflow/hub

.PHONY: uv-venv
uv-venv:  ## Create uv virtual environment
	@if [ ! -d "$(VENV_DIR)" ]; then \
		echo "Creating uv virtual environment in $(VENV_DIR)..."; \
		uv venv; \
	else \
		echo "uv virtual environment already exists in $(VENV_DIR)."; \
	fi

.PHONY: release
release: ## Create a release commit. Usage: make release VERSION=X.Y.Z GITHUB_TOKEN=<token>
	@if [ -z "$(VERSION)" ] || ! echo "$(VERSION)" | grep -E -q '^[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$$'; then \
		echo "Error: VERSION must be set in X.Y.Z or X.Y.ZrcN format. Usage: make release VERSION=X.Y.Z[rcN]"; \
		exit 1; \
	fi; \
	SED="$(SED)"; \
	if [ -z "$$SED" ] || ! "$$SED" --version 2>&1 | grep -q GNU; then \
		echo "Error: GNU sed is required for make release. On macOS, install it with 'brew install gnu-sed'."; \
		exit 1; \
	fi; \
	"$$SED" -i 's/^__version__ = ".*"/__version__ = "$(VERSION)"/' kubeflow/__init__.py; \
	if echo "$(VERSION)" | grep -E -q 'rc[0-9]+$$'; then \
		echo "Skipping changelog generation for RC release $(VERSION)"; \
	else \
		git fetch upstream --tags --prune; \
		MAJOR_MINOR=$$(echo "$(VERSION)" | cut -d. -f1,2); \
		CHANGELOG_PATH="CHANGELOG/CHANGELOG-$$MAJOR_MINOR.md"; \
		RELEASE_BRANCH="release-$$MAJOR_MINOR"; \
		RELEASE_SHA=$$(git rev-parse --verify --quiet "refs/remotes/upstream/$$RELEASE_BRANCH" || true); \
		if [ -z "$$RELEASE_SHA" ]; then \
			if [ -f "$$CHANGELOG_PATH" ]; then \
				echo "Error: branch $$RELEASE_BRANCH not found on upstream, but $$CHANGELOG_PATH exists. Run: git fetch upstream $$RELEASE_BRANCH"; \
				exit 1; \
			fi; \
			RELEASE_SHA=$$(git rev-parse HEAD); \
			echo "Branch $$RELEASE_BRANCH does not exist yet (new release line $$MAJOR_MINOR, created by the release workflow); using HEAD"; \
		fi; \
		PATCH=$$(echo "$(VERSION)" | cut -d. -f3); \
		if [ "$$PATCH" -gt 0 ]; then \
			PREV_TAG="$$(echo "$(VERSION)" | cut -d. -f1,2).$$((PATCH - 1))"; \
		else \
			PREV_MINOR=$$(( $$(echo "$(VERSION)" | cut -d. -f2) - 1 )); \
			PREV_TAG=$$(git tag --list "$$(echo "$(VERSION)" | cut -d. -f1).$$PREV_MINOR.*" | grep -vE -- '(rc)' | sort -t. -k3,3nr | head -1 || true); \
		fi; \
		if [ -z "$$PREV_TAG" ]; then \
			echo "Error: cannot determine the previous release tag for $(VERSION)"; \
			exit 1; \
		fi; \
		echo "Generating changelog for $(VERSION) (range: $$PREV_TAG..$$RELEASE_SHA)"; \
		touch "$$CHANGELOG_PATH"; \
		docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -e GITHUB_TOKEN \
			-v $(PROJECT_DIR):/app -w /app ghcr.io/orhun/git-cliff/git-cliff:latest \
			"$$PREV_TAG..$$RELEASE_SHA" --tag $(VERSION) --prepend "$$CHANGELOG_PATH"; \
		echo "Changelog generated at $$CHANGELOG_PATH"; \
	fi; \
	echo ""; \
	echo "Release commit for $(VERSION) is ready."; \
	echo "Review the changelog changes if needed, then commit with:"; \
	echo "git add -A && git commit -s -m 'Prepare Release $(VERSION)'"



 # make test-python will produce html coverage by default. Run with `make test-python report=xml` to produce xml report.
.PHONY: test-python
test-python: uv-venv  ## Run Python unit tests
	@uv sync --extra spark
	@uv run coverage run --source=kubeflow -m pytest ./kubeflow/
	@uv run coverage report --omit='*_test.py' --skip-covered --skip-empty
ifeq ($(report),xml)
	@uv run coverage xml
else
	@uv run coverage html
endif

##@ Dependencies

$(LOCALBIN):
	@mkdir -p $(LOCALBIN)

.PHONY: kind
kind: $(LOCALBIN) ## Download Kind binary if required.
	GOBIN=$(LOCALBIN) go install sigs.k8s.io/kind@$(KIND_VERSION)

.PHONY: kubectl
kubectl: $(LOCALBIN) ## Download kubectl binary matching K8S_VERSION if required.
	@if ! $(KUBECTL) version --client -o yaml 2>/dev/null | grep -q "gitVersion: v$(K8S_VERSION)$$"; then \
		set -eu; \
		echo "Installing kubectl v$(K8S_VERSION) into $(LOCALBIN)"; \
		tmp_dir=$$(mktemp -d); trap 'rm -rf "$$tmp_dir"' EXIT; \
		url=https://dl.k8s.io/release/v$(K8S_VERSION)/bin/$(HOST_OS)/$(HOST_ARCH)/kubectl; \
		curl -sSfLo "$$tmp_dir/kubectl" "$$url"; \
		sum=$$(curl -sSfL "$$url.sha256"); \
		[ -n "$$sum" ] && echo "$$sum  $$tmp_dir/kubectl" | $(SHA256SUM) -c - >/dev/null; \
		chmod +x "$$tmp_dir/kubectl"; mv "$$tmp_dir/kubectl" $(KUBECTL); \
	fi

.PHONY: helm
helm: $(LOCALBIN) ## Download Helm binary if required.
	GOBIN=$(LOCALBIN) go install helm.sh/helm/v3/cmd/helm@$(HELM_VERSION)

# Prebuilt shfmt/shellcheck release binaries exist only for these platforms.
SHELL_TOOLS_PLATFORMS := linux/amd64 linux/arm64 darwin/amd64 darwin/arm64

$(SHFMT): | $(LOCALBIN)
	@case " $(SHELL_TOOLS_PLATFORMS) " in *" $(HOST_OS)/$(HOST_ARCH) "*) ;; \
	  *) echo "Unsupported platform for shfmt: $(HOST_OS)/$(HOST_ARCH)" >&2; exit 1 ;; esac; \
	url="https://github.com/mvdan/sh/releases/download/$(SHFMT_VERSION)/shfmt_$(SHFMT_VERSION)_$(HOST_OS)_$(HOST_ARCH)"; \
	echo "Downloading $$url"; \
	tmp=$$(mktemp); trap 'rm -f "$$tmp"' EXIT; \
	curl -fsSL -o "$$tmp" "$$url"; \
	chmod +x "$$tmp"; \
	"$$tmp" --version > /dev/null || { echo "Downloaded shfmt binary does not run" >&2; exit 1; }; \
	mv "$$tmp" "$(SHFMT)"

$(SHELLCHECK): | $(LOCALBIN)
	@case " $(SHELL_TOOLS_PLATFORMS) " in *" $(HOST_OS)/$(HOST_ARCH) "*) ;; \
	  *) echo "Unsupported platform for shellcheck: $(HOST_OS)/$(HOST_ARCH)" >&2; exit 1 ;; esac; \
	case "$(HOST_ARCH)" in arm64) arch=aarch64 ;; *) arch=x86_64 ;; esac; \
	url="https://github.com/koalaman/shellcheck/releases/download/$(SHELLCHECK_VERSION)/shellcheck-$(SHELLCHECK_VERSION).$(HOST_OS).$$arch.tar.gz"; \
	echo "Downloading $$url"; \
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	curl -fsSL "$$url" | tar -xz -C "$$tmp"; \
	bin="$$tmp/shellcheck-$(SHELLCHECK_VERSION)/shellcheck"; \
	"$$bin" --version > /dev/null || { echo "Downloaded shellcheck binary does not run" >&2; exit 1; }; \
	mv "$$bin" "$(SHELLCHECK)"

##@ Shell Linting

# shfmt options: 2-space indent, indent switch cases, space after redirect operators.
# Keep in sync with the shfmt hook args in .pre-commit-config.yaml.
SHFMT_OPTIONS ?= --indent 2 --case-indent --space-redirects

# Extra shellcheck options, e.g. SHELLCHECK_OPTIONS=--severity=warning to ignore info/style findings.
SHELLCHECK_OPTIONS ?=

# All tracked shell scripts, NUL-delimited so paths with spaces are handled.
LIST_SHELL_SCRIPTS := git ls-files -z '*.sh'

.PHONY: shell-fmt
shell-fmt: $(SHFMT) ## Format shell scripts with shfmt.
	@$(LIST_SHELL_SCRIPTS) | xargs -0 -r $(SHFMT) --write --list $(SHFMT_OPTIONS)

.PHONY: shell-fmt-check
shell-fmt-check: $(SHFMT) ## Check shell script formatting without modifying files.
	@$(LIST_SHELL_SCRIPTS) | xargs -0 -r $(SHFMT) --diff $(SHFMT_OPTIONS)

.PHONY: shell-lint
shell-lint: $(SHELLCHECK) ## Lint shell scripts with shellcheck.
	@$(LIST_SHELL_SCRIPTS) | xargs -0 -r $(SHELLCHECK) $(SHELLCHECK_OPTIONS)

##@ E2E Testing

.PHONY: test-e2e-setup-cluster
test-e2e-setup-cluster: kind kubectl helm ## Setup Kind cluster for Spark E2E tests
	@echo "Setting up E2E test cluster..."
	@K8S_VERSION=$(K8S_VERSION) \
	 SPARK_TEST_CLUSTER=$(SPARK_TEST_CLUSTER) \
	 SPARK_TEST_NAMESPACE=$(SPARK_TEST_NAMESPACE) \
	 SPARK_OPERATOR_NAMESPACE=$(SPARK_OPERATOR_NAMESPACE) \
	 ./hack/e2e-setup-cluster.sh

.PHONY: test-e2e-delete-cluster
test-e2e-delete-cluster: kind ## Delete the Kind cluster used for Spark E2E tests
	@SPARK_TEST_CLUSTER=$(SPARK_TEST_CLUSTER) ./hack/e2e-setup-cluster.sh --delete

.PHONY: test-scripts
test-scripts: uv-venv  ## Run GitHub Actions script tests
	@uv sync
	@uv run pytest .github/scripts/test_scripts.py -v
.PHONY: install-dev
install-dev: uv uv-venv  ## Install uv, create .venv, sync deps. Accepts extras="..." and groups="...".
	@echo "Using virtual environment at: $(VENV_DIR)"
	@echo "Syncing dependencies with uv..."
	@uv sync $(addprefix --extra ,$(extras)) $(groups)
	@echo "Environment is ready."

## Documentation

.PHONY: docs
docs:  ## Build documentation
	@uv sync --group docs
	@uv run sphinx-build -b html docs/source docs/_build/html

.PHONY: docs-clean
docs-clean:  ## Clean documentation build
	@rm -rf docs/_build

.PHONY: docs-serve
docs-serve:  ## Build and serve docs with live reload
	@uv sync --group docs
	@uv pip install sphinx-autobuild
	@uv run sphinx-autobuild docs/source docs/_build/html

# Input and output location for Notebooks executed with Papermill.
NOTEBOOK_INPUT=$(PROJECT_DIR)/examples/spark/spark_connect_simple.ipynb
NOTEBOOK_OUTPUT=$(PROJECT_DIR)/artifacts/notebooks/out.ipynb
PAPERMILL_PARAMS=
PAPERMILL_TIMEOUT=900
.PHONY: test-e2e-notebook
test-e2e-notebook: kubectl ## Run Jupyter Notebook with Papermill.
	PATH="$(LOCALBIN):$$PATH" NOTEBOOK_INPUT=$(NOTEBOOK_INPUT) NOTEBOOK_OUTPUT=$(NOTEBOOK_OUTPUT) PAPERMILL_PARAMS="$(PAPERMILL_PARAMS)" PAPERMILL_TIMEOUT=$(PAPERMILL_TIMEOUT) ./hack/e2e-run-notebook.sh

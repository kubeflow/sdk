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

## Tool versions
SHFMT_VERSION ?= v3.13.1
SHELLCHECK_VERSION ?= v0.11.0
ACTIONLINT_VERSION ?= v1.7.12

## Tool binaries
SHFMT ?= $(LOCALBIN)/shfmt-$(SHFMT_VERSION)
SHELLCHECK ?= $(LOCALBIN)/shellcheck-$(SHELLCHECK_VERSION)
ACTIONLINT ?= $(LOCALBIN)/actionlint-$(ACTIONLINT_VERSION)

# Location to install E2E tool binaries to
LOCALBIN ?= $(PROJECT_DIR)/bin

# Tool versions
K8S_VERSION ?= 1.37.0
KIND_VERSION ?= v0.33.0
HELM_VERSION ?= v3.20.2

# Tool binaries
KIND ?= $(LOCALBIN)/kind
KUBECTL ?= $(LOCALBIN)/kubectl
HELM ?= $(LOCALBIN)/helm

# Host platform in the form used by the kubectl release downloads.
HOST_OS := $(shell uname -s | tr '[:upper:]' '[:lower:]')
HOST_ARCH := $(shell uname -m | sed -e 's/x86_64/amd64/' -e 's/aarch64/arm64/')
SHA256SUM := $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo "shasum -a 256")

# Setting SED for compatibility with macos
ifeq ($(shell command -v gsed 2>/dev/null),)
    SED ?= $(shell command -v sed)
else
    SED ?= $(shell command -v gsed)
endif
ifeq ($(shell ${SED} --version 2>&1 | grep -q GNU; echo $$?),1)
    $(error !!! GNU sed is required. If on OS X, use 'brew install gnu-sed'.)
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
	fi
	@$(SED) -i 's/^__version__ = ".*"/__version__ = "$(VERSION)"/' kubeflow/__init__.py
	@if echo "$(VERSION)" | grep -E -q 'rc[0-9]+$$'; then \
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
	fi
	@echo ""
	@echo "Release commit for $(VERSION) is ready."
	@echo "Review the changelog changes if needed, then commit with:"
	@echo "git add -A && git commit -s -m 'Prepare Release $(VERSION)'"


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

##@ Shell Linting

# Shell scripts to format and lint (all tracked *.sh files).
SHELL_SCRIPTS = $(shell git ls-files '*.sh')

# shfmt options: 2-space indent, indent switch cases, space after redirect operators.
SHFMT_OPTIONS ?= --indent 2 --case-indent --space-redirects

# Extra shellcheck options, e.g. set SHELLCHECK_OPTIONS=--severity=warning to only fail on warnings.
SHELLCHECK_OPTIONS ?=

# ponytail: actionlint embeds shellcheck on workflow run: scripts; severity=error avoids failing on
# pre-existing style/info findings across unrelated workflows until those are cleaned up separately.
ACTIONLINT_SHELLCHECK_OPTS ?= --severity=error

.PHONY: shell-fmt
shell-fmt: $(SHFMT) ## Format shell scripts with shfmt.
	@if [ -z "$(SHELL_SCRIPTS)" ]; then echo "No shell scripts found (not a git repo?)" >&2; exit 1; fi
	@echo "Running shfmt..."
	@$(SHFMT) --write --list $(SHFMT_OPTIONS) $(SHELL_SCRIPTS)

.PHONY: shell-fmt-check
shell-fmt-check: $(SHFMT) ## Check shell script formatting (read-only).
	@if [ -z "$(SHELL_SCRIPTS)" ]; then echo "No shell scripts found (not a git repo?)" >&2; exit 1; fi
	@echo "Checking shfmt..."
	@$(SHFMT) --diff $(SHFMT_OPTIONS) $(SHELL_SCRIPTS)

.PHONY: shell-lint
shell-lint: $(SHELLCHECK) ## Lint shell scripts with shellcheck.
	@if [ -z "$(SHELL_SCRIPTS)" ]; then echo "No shell scripts found (not a git repo?)" >&2; exit 1; fi
	@echo "Running shellcheck..."
	@$(SHELLCHECK) $(SHELLCHECK_OPTIONS) $(SHELL_SCRIPTS)

.PHONY: actionlint
actionlint: $(ACTIONLINT) $(SHELLCHECK) ## Lint GitHub Actions workflows (including run: shell).
	@echo "Running actionlint..."
	@SHELLCHECK_OPTS="$(ACTIONLINT_SHELLCHECK_OPTS)" $(ACTIONLINT) -shellcheck="$(SHELLCHECK)"
##@ Dependencies

$(LOCALBIN):
	@mkdir -p $(LOCALBIN)

$(SHFMT): | $(LOCALBIN)
	@[ -f "$(SHFMT)" ] || { \
	set -e; \
	os=$$(uname -s | tr '[:upper:]' '[:lower:]'); \
	arch=$$(uname -m); \
	case "$$arch" in \
	  x86_64|amd64) arch=amd64 ;; \
	  arm64|aarch64) arch=arm64 ;; \
	  *) echo "Unsupported architecture: $$arch" >&2; exit 1 ;; \
	esac; \
	url="https://github.com/mvdan/sh/releases/download/$(SHFMT_VERSION)/shfmt_$(SHFMT_VERSION)_$${os}_$${arch}"; \
	echo "Downloading $${url}"; \
	tmp=$$(mktemp); \
	curl -fsSL -o "$${tmp}" "$${url}"; \
	chmod +x "$${tmp}"; \
	"$${tmp}" --version > /dev/null 2>&1 || { echo "Downloaded shfmt binary is corrupt" >&2; rm -f "$${tmp}"; exit 1; }; \
	mv "$${tmp}" "$(SHFMT)"; \
	}

$(SHELLCHECK): | $(LOCALBIN)
	@[ -f "$(SHELLCHECK)" ] || { \
	set -e; \
	os=$$(uname -s | tr '[:upper:]' '[:lower:]'); \
	arch=$$(uname -m); \
	case "$$arch" in \
	  x86_64|amd64) arch=x86_64 ;; \
	  arm64|aarch64) arch=aarch64 ;; \
	  *) echo "Unsupported architecture: $$arch" >&2; exit 1 ;; \
	esac; \
	archive="shellcheck-$(SHELLCHECK_VERSION).$${os}.$${arch}.tar.gz"; \
	url="https://github.com/koalaman/shellcheck/releases/download/$(SHELLCHECK_VERSION)/$${archive}"; \
	echo "Downloading $${url}"; \
	tmp=$$(mktemp -d); \
	trap "rm -rf $${tmp}" EXIT; \
	curl -fsSL "$${url}" | tar -xz -C "$${tmp}"; \
	extracted="$${tmp}/shellcheck-$(SHELLCHECK_VERSION)/shellcheck"; \
	[ -f "$${extracted}" ] || { echo "shellcheck binary not found in archive" >&2; exit 1; }; \
	chmod +x "$${extracted}"; \
	"$${extracted}" --version > /dev/null 2>&1 || { echo "Downloaded shellcheck binary is corrupt" >&2; exit 1; }; \
	mv "$${extracted}" "$(SHELLCHECK)"; \
	}

$(ACTIONLINT): | $(LOCALBIN)
	@[ -f "$(ACTIONLINT)" ] || { \
	set -e; \
	os=$$(uname -s | tr '[:upper:]' '[:lower:]'); \
	arch=$$(uname -m); \
	case "$$arch" in \
	  x86_64|amd64) arch=amd64 ;; \
	  arm64|aarch64) arch=arm64 ;; \
	  *) echo "Unsupported architecture: $$arch" >&2; exit 1 ;; \
	esac; \
	ver="$(ACTIONLINT_VERSION)"; \
	ver=$${ver#v}; \
	url="https://github.com/rhysd/actionlint/releases/download/$(ACTIONLINT_VERSION)/actionlint_$${ver}_$${os}_$${arch}.tar.gz"; \
	echo "Downloading $${url}"; \
	tmp=$$(mktemp -d); \
	trap "rm -rf $${tmp}" EXIT; \
	curl -fsSL "$${url}" | tar -xz -C "$${tmp}"; \
	extracted="$${tmp}/actionlint"; \
	[ -f "$${extracted}" ] || { echo "actionlint binary not found in archive" >&2; exit 1; }; \
	chmod +x "$${extracted}"; \
	"$${extracted}" -version > /dev/null 2>&1 || { echo "Downloaded actionlint binary is corrupt" >&2; exit 1; }; \
	mv "$${extracted}" "$(ACTIONLINT)"; \
	}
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

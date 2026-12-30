# Contributing to the Kubeflow SDK

This guide explains how to contribute to the Kubeflow SDK project.
For the Kubeflow SDK documentation, please check [the official Kubeflow documentation](https://www.kubeflow.org/docs/components/).

## AI Assistant Tooling

The Kubeflow community allows the use of AI assistant tooling for contributions.
Before using AI agents, please review the
[Kubeflow AI Policy](https://www.kubeflow.org/docs/about/ai_policy/) to understand
the guidelines and responsibilities for such contributions.

## Requirements
- [Supported Python version](./pyproject.toml#L4)
- [pre-commit](https://pre-commit.com/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)


## Development

The Kubeflow SDK project includes a Makefile with several helpful commands to streamline your development workflow.

To install all dependencies (including dev tools) and create virtual environment, run

```sh
make install-dev
```

### Coding Style
Make sure to install [pre-commit](https://pre-commit.com/) (`uv pip install pre-commit`) and run `pre-commit install` from the root of the repository at least once before creating git commits.

The pre-commit hooks ensure code quality and consistency. They are executed in CI. PRs that fail to comply with the hooks will not be able to pass the corresponding CI gate. The hooks are only executed against staged files unless you run `pre-commit run --all`, in which case, they'll be executed against every file in the repository.

Specific programmatically generated files listed in the `exclude` field in [.pre-commit-config.yaml](.pre-commit-config.yaml) are deliberately excluded from the hooks.

To check formatting:

```shell
make verify
```

### Spark Development

To work on SparkClient features, install the optional `spark` dependencies:

```sh
uv pip install -e '.[spark]'
```

This installs `pyspark-client` (Spark Connect client) and the other Spark-related
extras declared in `pyproject.toml`.

For ready-to-run examples, see the [Spark examples](./examples/spark/) directory
and its [README](./examples/spark/README.md).

## Testing

The Kubeflow SDK project includes several types of tests to ensure code quality and functionality.

### Unit Testing
To run unit tests locally use the following make command:

```shell
make test-python
```

To run only the Spark unit tests:

```shell
uv run pytest -q kubeflow/spark/
```

### E2E Tests
E2E test run in CI on a kind cluster using [Kubeflow Trainer E2E Scripts](https://github.com/kubeflow/trainer/blob/master/CONTRIBUTING.md#e2e-tests).
Clone the `Kubeflow Trainer` repo and run the provided commands against `Trainer` Makefile.
For more details check [the Kubeflow Trainer Contributing Guide](https://github.com/kubeflow/trainer/blob/master/CONTRIBUTING.md#e2e-tests).


## Best Practices

### Pull Request Title Conventions

We enforce a pull request (PR) title convention to quickly indicate the type and scope of a PR.
The PR titles are used to generated changelog for releases.

PR titles must:

- Follow the [Conventional Commits specification](https://www.conventionalcommits.org/en/v1.0.0/).
- Have an appropriate [type and scope](./.github/workflows/check-pr-title.yaml)

Examples:

- fix: Check empty value for ml_policy
- chore(ci): Remove unused scripts
- feat(docs): Create guide for LLM Fine-Tuning

### Opening a Pull Request

PRs from contributors not listed in an `OWNERS` file must close an issue in this repository that is
labeled `ready-for-pr`. Otherwise, the PR is closed automatically.

- Before opening a PR, ask a maintainer listed in an `OWNERS` file to comment `/ready-for-pr` on the issue.
- Link the issue in the PR description with a closing keyword, e.g. `Fixes #123`. Other mentions, e.g.
  `Related: #123`, do not count.

Please check [these guidelines](https://www.kubeflow.org/docs/about/contributing/#when-creating-a-pull-request)
before opening a PR.

### Requesting Pull Request Reviews

Please check [these guidelines to request PR reviews](https://www.kubeflow.org/docs/about/contributing/#requesting-pull-request-reviews).

### Kubeflow Enhancement Proposal (KEP)

For any significant features or enhancement for Kubeflow SDK project we follow the
[Kubeflow Enhancement Proposal process](https://github.com/kubeflow/community/tree/master/proposals).

If you want to submit a significant change to the Kubeflow Trainer, please submit a new KEP under
[./proposals](./proposals/) directory.

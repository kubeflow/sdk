# Trainer Examples

This directory contains examples for using the Kubeflow Trainer SDK. More training examples live in the [Kubeflow Trainer repository](https://github.com/kubeflow/trainer/tree/master/examples).

## Examples

- **workspace_snapshot.ipynb** - Ship a local project (helper modules and config files) with the `Workspace` option. Run it on the LocalProcess backend first, then make the same call on Kubernetes and check that the same snapshot ran.

## Prerequisites

```bash
uv sync --group notebooks
```

The Kubernetes part needs a cluster with Kubeflow Trainer and the `torch-distributed` runtime installed.

## Running Examples

```bash
# Run from repository root
jupyter lab examples/trainer/
```

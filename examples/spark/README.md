# Spark Examples

This directory contains examples for using the Kubeflow Spark SDK.

The Spark SDK supports two ways to run Spark, matching the [Spark SDK documentation](https://sdk.kubeflow.org/en/latest/spark/index.html):

- **Interactive Sessions** - Connect to Spark from a notebook or script using Spark Connect.
- **Batch Jobs** - Submit Spark applications as managed Kubernetes workloads.

For the full documentation, see [Interactive Sessions](https://sdk.kubeflow.org/en/latest/spark/sessions.html), [Batch Jobs](https://sdk.kubeflow.org/en/latest/spark/batch-jobs.html), and [Job Lifecycle](https://sdk.kubeflow.org/en/latest/spark/lifecycle.html).

## Examples

### Interactive Sessions

- **spark_connect_simple.ipynb** - Basic SparkClient usage with simple API
- **spark_advanced_options.ipynb** - Advanced configuration with Driver/Executor objects
- **demo_existing_sparkconnect.ipynb** - Create, inspect, list, read logs from, and delete SparkConnect sessions
- **connect_existing_session.ipynb** - Connect to an existing Spark Connect session through `base_url`

### Batch Jobs

- **batch_job_lifecycle.ipynb** - Submit a `FileJob` and exercise the batch job lifecycle (`get_job`, `list_jobs`, `get_job_logs`, `delete_job`)
- **batch_func_job_lifecycle.ipynb** - Submit a `FuncJob` and exercise the batch job lifecycle
- **batch_failed_job.ipynb** - Submit a `FileJob` expected to fail and inspect the `FAILED` state
- **batch_job_options.ipynb** - Submit a batch job with Kubernetes options (labels, annotations, node selector, tolerations, custom name)
  See the [Options Reference](https://sdk.kubeflow.org/en/latest/spark/options.html) for details on Kubernetes options.
- **batch_job_s3a.ipynb** - Submit a `FileJob` referencing an application script stored in S3 (`s3a://` URI)
- **spark_job.py** - A simple Spark application used as the remote `file_source` for the batch job examples

### Kubeflow Pipelines

[Train on Spark aggregates](spark_trainer_pipeline.py) uses Spark Connect to
summarize 10,000 synthetic trips by distance. The next step passes the 20
distance and mean duration pairs to a one-node CPU TrainJob. For larger
datasets, write the data to shared storage and pass its URI instead of
collecting it into a pipeline parameter.

Before compiling, set `SPARK_URL` in the example to a trusted Spark Connect
service, such as `sc://spark-connect.team-a.svc:15002`. The compiler embeds
the address in the pipeline. Run parameters cannot override it. Keep
credentials out of the URL. Compile from the repository root without a cluster.

```bash
uv run --extra pipelines python examples/spark/spark_trainer_pipeline.py
```

To run the YAML, use a cluster with Kubeflow Pipelines, a Spark Connect
4.2 server reachable from the pipeline pods, and Kubeflow Trainer with a
`torch-distributed` runtime using Python 3.10 or later. On shared clusters,
restrict the Spark pod's egress to the approved service and required
dependencies such as DNS and package downloads. The component pods install
their dependencies from PyPI.

Grant the training step's service account `get` on `trainingruntimes`,
`create` and `get` on `trainjobs`, and `list` on `pods` in the run namespace.
For a cluster-scoped runtime, also grant `get` on `clustertrainingruntimes`
at cluster scope. The SDK checks the namespace first and falls back only
when the named runtime is absent. A permission error stops the lookup.

1. Upload `spark_trainer_pipeline.yaml` in the Pipelines UI.
2. Start a run. Training runs uncached and prints the TrainJob name before
   waiting up to ten minutes. The job name is also the pipeline output.
3. Look for `Predicted minutes = 5.00 + 2.00 * km` in the training pod logs.
   The Spark step closes its session and leaves the shared server running.
4. After inspecting the job, delete it with
   `kubectl delete trainjob <job-name> -n <run-namespace>`. If the wait
   times out, check the job by its logged name before submitting another run.

## Prerequisites

Install spark and notebook dependencies:
```bash
uv sync --extra spark --group notebooks
```

The Spark examples run against a Kubernetes cluster with the Spark Operator installed. The SDK does not set a ServiceAccount on the driver spec, so the Spark Operator must be configured with a fallback ServiceAccount that can create executor pods in the target namespace (`controller.defaultServiceAccount` in the Helm chart). See the [Spark SDK docs](https://sdk.kubeflow.org/en/latest/spark/index.html) for prerequisites.


## Running Examples

```bash
# Run from repository root

# Launch Jupyter to explore and run the interactive notebooks:
jupyter lab examples/spark/

# Or execute headlessly with papermill:
uv run papermill examples/spark/spark_connect_simple.ipynb /dev/null
```

## Interactive Session APIs

Interactive session examples use `SparkClient` and `connect()`:

- `SparkClient()` - Create a client for the Kubernetes cluster
- `connect()` - Create a new Spark Connect session, or connect to an existing server when `base_url` is provided
- `list_sessions()` / `get_session()` - Inspect Spark Connect sessions
- `get_session_logs()` - Read session logs
- `delete_session()` - Delete a Spark Connect session when you are done with it

See the [Spark SDK API reference](https://sdk.kubeflow.org/en/latest/spark/api.html) for the current API surface.

## Batch Job APIs

Batch job examples use `submit_job()` with either `FileJob` or `FuncJob`, then manage the job with the lifecycle APIs:

- `submit_job()` - Submit a Spark application as a managed Kubernetes workload
- `get_job()` / `list_jobs()` - Inspect batch jobs
- `wait_for_job_status()` - Wait for a job to reach a target `SparkJobStatus`
- `get_job_logs()` - Read driver pod logs
- `delete_job()` - Delete a batch job

See the [Spark SDK API reference](https://sdk.kubeflow.org/en/latest/spark/api.html) for the current API surface.

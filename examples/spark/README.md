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
- **iceberg_seaweedfs.ipynb** - Read and write Iceberg tables in the shared SeaweedFS object store (experimental with Spark 4.2)

### Batch Jobs

- **batch_job_lifecycle.ipynb** - Submit a `FileJob` and exercise the batch job lifecycle (`get_job`, `list_jobs`, `get_job_logs`, `delete_job`)
- **batch_func_job_lifecycle.ipynb** - Submit a `FuncJob` and exercise the batch job lifecycle
- **batch_failed_job.ipynb** - Submit a `FileJob` expected to fail and inspect the `FAILED` state
- **batch_job_options.ipynb** - Submit a batch job with Kubernetes options (labels, annotations, node selector, tolerations, custom name)
  See the [Options Reference](https://sdk.kubeflow.org/en/latest/spark/options.html) for details on Kubernetes options.
- **batch_job_s3a.ipynb** - Submit a `FileJob` referencing an application script stored in S3 (`s3a://` URI)
- **spark_job.py** - A simple Spark application used as the remote `file_source` for the batch job examples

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

### Iceberg with SeaweedFS

`iceberg_seaweedfs.ipynb` uses the shared E2E object-store fixture and a Hadoop Iceberg
catalog, so it does not need a separate REST catalog. Set up the Kind cluster and create
the `e2e` bucket before running the notebook:

```bash
E2E_OBJECT_STORE=seaweedfs E2E_S3_BUCKETS=e2e make test-e2e-setup-cluster
uv run papermill examples/spark/iceberg_seaweedfs.ipynb /tmp/iceberg_seaweedfs.ipynb
```

The notebook accepts `S3_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_SECRET_NAME`, and
`ICEBERG_RUNTIME_JAR` Papermill parameters. The SDK uses Spark 4.2.1, but the latest
Iceberg release does not publish a Spark 4.2 runtime. The example therefore pins an
Apache Iceberg 1.13.0 snapshot JAR built for Spark 4.2. Apache snapshots can be removed
before the final release, so this remains experimental. The cluster must be able to reach
Apache's snapshot repository and Maven Central to resolve the JARs.

## Batch Job APIs

Batch job examples use `submit_job()` with either `FileJob` or `FuncJob`, then manage the job with the lifecycle APIs:

- `submit_job()` - Submit a Spark application as a managed Kubernetes workload
- `get_job()` / `list_jobs()` - Inspect batch jobs
- `wait_for_job_status()` - Wait for a job to reach a target `SparkJobStatus`
- `get_job_logs()` - Read driver pod logs
- `delete_job()` - Delete a batch job

See the [Spark SDK API reference](https://sdk.kubeflow.org/en/latest/spark/api.html) for the current API surface.

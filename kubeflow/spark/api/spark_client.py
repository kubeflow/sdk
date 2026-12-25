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

"""SparkClient for Kubeflow SDK."""

from collections.abc import Iterator

from pyspark.sql import SparkSession

from kubeflow.common.types import KubernetesBackendConfig
import kubeflow.common.utils as common_utils
from kubeflow.spark.backends.kubernetes import KubernetesBackend
from kubeflow.spark.backends.kubernetes.utils import (
    add_spark_connect_token,
    validate_spark_connect_url,
)
from kubeflow.spark.types.types import (
    ConcurrencyPolicy,
    Driver,
    Executor,
    FileJob,
    FuncJob,
    ScheduledSparkJob,
    SparkConnectInfo,
    SparkJob,
    SparkJobStatus,
)


class SparkClient:
    """Stateless Spark client for Kubeflow."""

    def __init__(self, backend_config: KubernetesBackendConfig | None = None):
        """Initialize the Spark client.

        Args:
            backend_config: Kubernetes backend configuration. If not provided, the default
                configuration is used.

        Raises:
            ValueError:
                If backend_config is not a KubernetesBackendConfig instance.
        """
        if backend_config is None:
            backend_config = KubernetesBackendConfig()

        if isinstance(backend_config, KubernetesBackendConfig):
            self.backend = KubernetesBackend(backend_config)
        else:
            raise ValueError(f"Invalid backend config: {type(backend_config)}")

    # ------------------------------------------------------------------
    # Spark Connect sessions
    # ------------------------------------------------------------------

    def connect(
        self,
        base_url: str | None = None,
        token: str | None = None,
        num_executors: int | None = None,
        resources_per_executor: dict | None = None,
        spark_conf: dict[str, str] | None = None,
        driver: Driver | None = None,
        executor: Executor | None = None,
        options: list | None = None,
        timeout: int = 300,
        connect_timeout: int = 120,
    ) -> SparkSession:
        """Connect to or create a SparkConnect session.

        This method supports two modes based on parameters:
        - **Connect mode**: When `base_url` is provided, connects to an existing Spark Connect server
        - **Create mode**: When `base_url` is not provided, creates a new Spark Connect session

        Args:
            base_url: Optional URL to existing Spark Connect server (e.g., "sc://server:15002").
                 If provided, connects to existing server. If None, creates new session.
            token: Optional authentication token for existing server. It's added to `base_url`
                as the token parameter, so PySpark connects with TLS unless the host is
                localhost.
            num_executors: Number of executor instances (create mode only).
            resources_per_executor: Resource requirements per executor as dict.
                Format: `{"cpu": "5", "memory": "10Gi"}` (create mode only).
            spark_conf: Spark configuration dictionary (create mode only).
            driver: Driver configuration object (create mode only).
            executor: Executor configuration object (create mode only).
            options: List of configuration options (create mode only).
                Use Name option for custom session name.
            timeout: Timeout in seconds to wait for session ready.
            connect_timeout: Timeout in seconds for SparkSession.getOrCreate() (create mode only).

        Returns:
            SparkSession connected to Spark (self-managing).

        Raises:
            ValueError: If base_url is invalid or the provided resource configuration is invalid.
            TimeoutError: If creating a Spark Connect session or connecting to it times out.
            RuntimeError: If the Spark Connect session cannot be created or connected to.

        Note:
            Server port defaults to 15002 (Spark Connect gRPC). PySpark and server Spark
            major.minor should match; see constants and pyproject.toml [spark].
        """
        if base_url:
            validate_spark_connect_url(base_url)
            if token:
                base_url = add_spark_connect_token(base_url, token)
            return SparkSession.builder.remote(base_url).getOrCreate()

        return self.backend.create_and_connect(
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            spark_conf=spark_conf,
            driver=driver,
            executor=executor,
            options=options,
            timeout=timeout,
            connect_timeout=connect_timeout,
        )

    def list_sessions(self) -> list[SparkConnectInfo]:
        """List SparkConnect sessions.

        Returns:
            List of SparkConnectInfo objects.
        """
        return self.backend.list_sessions()

    def get_session(self, name: str) -> SparkConnectInfo:
        """Get information about a SparkConnect session.

        Args:
            name:
                Name of the SparkConnect session.

        Returns:
            SparkConnectInfo containing information about the SparkConnect session.
        """
        return self.backend.get_session(name)

    def delete_session(self, name: str) -> None:
        """Delete a SparkConnect session.

        Args:
            name:
                Name of the SparkConnect session to delete.
        """
        self.backend.delete_session(name)

    def get_session_logs(self, name: str, follow: bool = False) -> Iterator[str]:
        """Get logs from a SparkConnect session.

        Args:
            name:
                Name of the SparkConnect session.

            follow:
                Whether to stream logs continuously.

        Returns:
            Iterator of log lines from the SparkConnect driver pod.
        """
        return self.backend.get_session_logs(name, follow=follow)

    # ------------------------------------------------------------------
    # Spark batch jobs
    # ------------------------------------------------------------------

    def submit_job(
        self,
        job: FileJob | FuncJob,
        num_executors: int | None = None,
        resources_per_executor: dict | None = None,
        spark_conf: dict[str, str] | None = None,
        options: list | None = None,
    ) -> str:
        """Submit a batch Spark job.

        This method supports two job types:

        - **FileJob**: Submit a Spark application referenced by a local
        or remote file source.
        - **FuncJob**: Submit a Python function as a Spark batch job.

        Args:
            job:
                Job definition describing the workload to execute.
                Supports either ``FileJob`` or ``FuncJob``.

            num_executors:
                Number of executor instances.

            resources_per_executor:
                Resource requirements per executor.
                Format: ``{"cpu": "5", "memory": "10Gi"}``.

            spark_conf:
                Spark configuration properties.

            options:
                List of additional Spark configuration options.

        Raises:
            ValueError:
                If unsupported Phase 1 features are requested or the job definition is invalid.

            TypeError:
                If the job type is invalid.

            NotImplementedError:
                If unsupported features are requested.
        """

        return self.backend.submit_job(
            job=job,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            options=options,
            spark_conf=spark_conf,
        ).name

    def get_job(self, name: str) -> SparkJob:
        """Get information about a Spark job.

        Args:
            name:
                Name of the Spark job.

        Returns:
            SparkJob containing information about the Spark job.
        """

        return self.backend.get_job(name)

    def list_jobs(
        self,
        status: set[SparkJobStatus] | None = None,
    ) -> list[SparkJob]:
        """List Spark jobs.

        Args:
            status:
                Optional set of job statuses to filter the returned jobs.

        Returns:
            List of SparkJob objects.
        """
        return self.backend.list_jobs(status=status)

    def delete_job(self, name: str) -> None:
        """Delete a Spark job.

        Args:
            name:
                Name of the Spark job to delete.
        """
        self.backend.delete_job(name)

    def wait_for_job_status(
        self,
        name: str,
        status: set[SparkJobStatus] = {SparkJobStatus.COMPLETED},
        timeout: int = 600,
        polling_interval: int = 2,
    ) -> SparkJob:
        """Wait for a Spark job to reach one of the target states.
        Args:
            name: Job name.
            status: Target job state(s).
            timeout: Maximum wait time in seconds. Default 600.
            polling_interval: Time in seconds between status checks.

        Returns:
            Spark job information after reaching one of the target statuses.

        Raises:
            ValueError:
                If the polling interval or timeout values are invalid.
        """
        common_utils.validate_wait_for_job_status(
            polling_interval,
            timeout,
        )

        return self.backend.wait_for_job_status(
            name=name,
            status=status,
            timeout=timeout,
            polling_interval=polling_interval,
        )

    def get_job_logs(
        self,
        name: str,
        follow: bool = False,
    ) -> Iterator[str]:
        """Get logs from a Spark job.

        Args:
            name: Spark job name.
            follow: Whether to stream logs in realtime.

        Returns:
            Iterator of log lines.
        """
        return self.backend.get_job_logs(
            name=name,
            follow=follow,
        )

    # ------------------------------------------------------------------
    # Scheduled Spark batch jobs
    # ------------------------------------------------------------------

    def schedule_job(
        self,
        job: FileJob | FuncJob,
        schedule: str,
        time_zone: str | None = None,
        concurrency_policy: ConcurrencyPolicy | str | None = None,
        suspend: bool | None = None,
        num_executors: int | None = None,
        resources_per_executor: dict | None = None,
        spark_conf: dict[str, str] | None = None,
        options: list | None = None,
    ) -> str:
        """Run a batch Spark job on a cron schedule.

        The job is created as a ``ScheduledSparkApplication``. Each run is a regular
        Spark job, so it can be inspected with ``get_job()``, ``get_job_logs()`` and
        ``wait_for_job_status()``. The name of the most recent run is available as
        ``get_scheduled_job(name).last_run_name``.

        The schedule and time zone are validated by the Spark Operator. If they are
        invalid, ``get_scheduled_job()`` returns a ``schedule_state`` of
        ``FailedValidation`` with the error in ``reason``.

        The name, from the ``Name`` option or generated, must be at most 43 characters,
        because each run is named ``<name>-<timestamp>``. Annotations set through options
        stay on the schedule and are not copied to its runs; use ``Labels`` for metadata
        that runs need.

        Args:
            job:
                Job definition describing the workload to execute on each run.
                Supports either ``FileJob`` or ``FuncJob``.

            schedule:
                Cron schedule on which the job runs, for example ``"0 2 * * *"``.

            time_zone:
                Time zone in which the schedule is interpreted, for example ``"UTC"``.
                If not set, the Spark Operator default (``Local``) is used.

            concurrency_policy:
                What to do when a run is due while the previous run is still running.
                One of ``ConcurrencyPolicy.ALLOW``, ``FORBID`` or ``REPLACE``.
                Defaults to ``ALLOW``.

            suspend:
                Whether subsequent runs are suspended.

            num_executors:
                Number of executor instances.

            resources_per_executor:
                Resource requirements per executor.
                Format: ``{"cpu": "5", "memory": "10Gi"}``.

            spark_conf:
                Spark configuration properties.

            options:
                List of additional Spark configuration options.

        Returns:
            Name of the scheduled Spark job.

        Raises:
            ValueError:
                If the job definition or concurrency policy is invalid, or the name is
                longer than 43 characters.

            TypeError:
                If the job type is invalid.
        """
        return self.backend.schedule_job(
            job=job,
            schedule=schedule,
            time_zone=time_zone,
            concurrency_policy=concurrency_policy,
            suspend=suspend,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            options=options,
            spark_conf=spark_conf,
        ).name

    def get_scheduled_job(self, name: str) -> ScheduledSparkJob:
        """Get information about a scheduled Spark job.

        Args:
            name:
                Name of the scheduled Spark job.

        Returns:
            ScheduledSparkJob with the schedule, its state and the last and next runs.
        """
        return self.backend.get_scheduled_job(name)

    def list_scheduled_jobs(self) -> list[ScheduledSparkJob]:
        """List scheduled Spark jobs.

        Returns:
            List of ScheduledSparkJob objects.
        """
        return self.backend.list_scheduled_jobs()

    def delete_scheduled_job(self, name: str) -> None:
        """Delete a scheduled Spark job.

        Args:
            name:
                Name of the scheduled Spark job to delete.
        """
        self.backend.delete_scheduled_job(name)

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

"""Kubernetes backend for Spark operations."""

from collections.abc import Iterator
import contextlib
import inspect
import logging
import math
import multiprocessing
import os
import random
import socket
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

from kubeflow_spark_api import models
from kubernetes import client, config
from pyspark.sql import SparkSession

from kubeflow.common import constants as common_constants, utils
from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.common.utils import validate_python_function
from kubeflow.spark.backends.base import RuntimeBackend
from kubeflow.spark.backends.kubernetes import constants
from kubeflow.spark.backends.kubernetes.utils import (
    build_service_url,
    build_spark_connect_cr,
    generate_job_name,
    generate_session_name,
    get_scheduled_spark_application_cr,
    get_scheduled_spark_job_from_cr,
    get_spark_application_cr_from_file_job,
    get_spark_application_cr_from_func_job,
    get_spark_application_info_from_cr,
    get_spark_connect_info_from_cr,
    read_pod_logs,
)
from kubeflow.spark.types.types import (
    ConcurrencyPolicy,
    Driver,
    Executor,
    FileJob,
    FuncJob,
    ScheduledSparkJob,
    SparkConnectInfo,
    SparkConnectState,
    SparkJob,
    SparkJobStatus,
)

logger = logging.getLogger(__name__)

_spark_debug_logging_enabled = False


def _enable_spark_debug_logging() -> None:
    """Enable INFO-level logging for the ``kubeflow.spark`` logger.

    This helper is intended for E2E debugging and configures logging only once.

    Returns:
        None.
    """
    global _spark_debug_logging_enabled
    if _spark_debug_logging_enabled:
        return
    _spark_debug_logging_enabled = True
    root = logging.getLogger("kubeflow.spark")
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setLevel(logging.INFO)
        root.addHandler(h)


class KubernetesBackend(RuntimeBackend):
    """Kubernetes backend for managing SparkConnect sessions and Spark batch jobs."""

    def __init__(self, backend_config: KubernetesBackendConfig):
        """Initialize the Kubernetes Spark backend.

        Args:
            backend_config: Kubernetes backend configuration.

        Raises:
            ConfigException:
                If the Kubernetes configuration cannot be loaded.
        """
        self.namespace = backend_config.namespace or "default"

        if backend_config.config_file:
            config.load_kube_config(config_file=backend_config.config_file)
        elif backend_config.context:
            config.load_kube_config(context=backend_config.context)
        else:
            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()

        self.custom_api = client.CustomObjectsApi()
        self.core_api = client.CoreV1Api()
        self.verify_backend()

    def verify_backend(self) -> None:
        """Verify that the Spark Operator control plane exposes version metadata.

        This check only ensures that the public control-plane ConfigMap exists
        and contains a ``kubeflow_spark_version`` field. It does not
        enforce version compatibility and never raises.
        """
        system_namespace = utils.get_component_namespace(
            common_constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR,
            default="kubeflow-system",
        )
        config_map_name = "kubeflow-spark-public"

        try:
            _ = self.core_api.read_namespaced_config_map(
                name=config_map_name,
                namespace=system_namespace,
            ).data["kubeflow_spark_version"]
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Spark Operator control-plane version info is not available: "
                f"unable to read 'kubeflow_spark_version' from ConfigMap "
                f"'{config_map_name}' in namespace '{system_namespace}': {e}. "
                "If your Spark Operator control-plane is installed in a different namespace, "
                f"set the {common_constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR} environment variable accordingly."
            )
            return

    # ------------------------------------------------------------------
    # Spark Connect sessions
    # ------------------------------------------------------------------

    def _create_session(
        self,
        num_executors: int | None = None,
        resources_per_executor: dict[str, str] | None = None,
        spark_conf: dict[str, str] | None = None,
        driver: Driver | None = None,
        executor: Executor | None = None,
        options: list | None = None,
    ) -> SparkConnectInfo:
        """Create a SparkConnect session.

        Args:
            num_executors: Number of executor instances.
            resources_per_executor: Resource requirements per executor.
            spark_conf: Spark configuration properties.
            driver: Driver configuration.
            executor: Executor configuration.
            options: List of configuration options.

        Returns:
            Information about the created SparkConnect session.

        Raises:
            TimeoutError:
                If creating the SparkConnect resource times out.
            RuntimeError:
                If the SparkConnect resource cannot be created.
        """
        name = generate_session_name()

        spark_connect = build_spark_connect_cr(
            name=name,
            namespace=self.namespace,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            spark_conf=spark_conf,
            driver=driver,
            executor=executor,
            options=options,
            backend=self,  # Pass backend for option validation
        )

        logger.info("Creating SparkConnect session '%s'", name)

        try:
            thread = self.custom_api.create_namespaced_custom_object(
                group=constants.SPARK_CONNECT_GROUP,
                version=constants.SPARK_CONNECT_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_CONNECT_PLURAL,
                body=spark_connect.to_dict(),
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to create {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to create {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e

        spark_connect_cr = models.SparkV1alpha1SparkConnect.from_dict(response)
        return get_spark_connect_info_from_cr(spark_connect_cr)

    def get_session(self, name: str) -> SparkConnectInfo:
        """Get information about a SparkConnect session.

        Args:
            name: Name of the SparkConnect session.

        Returns:
            Information about the SparkConnect session.

        Raises:
            TimeoutError:
                If getting the SparkConnect resource times out.
            RuntimeError:
                If the SparkConnect resource cannot be retrieved.
        """
        try:
            thread = self.custom_api.get_namespaced_custom_object(
                group=constants.SPARK_CONNECT_GROUP,
                version=constants.SPARK_CONNECT_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_CONNECT_PLURAL,
                name=name,
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)

            spark_connect_cr = models.SparkV1alpha1SparkConnect.from_dict(response)
            return get_spark_connect_info_from_cr(spark_connect_cr)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e
        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(
                    f"{constants.SPARK_CONNECT_KIND} not found: {self.namespace}/{name}"
                ) from e
            raise RuntimeError(
                f"Failed to get {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to get {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e

    def list_sessions(self) -> list[SparkConnectInfo]:
        """List SparkConnect sessions.

        Returns:
            List of SparkConnect session information objects.

        Raises:
            TimeoutError:
                If listing SparkConnect resources times out.
            RuntimeError:
                If the SparkConnect resources cannot be listed.
        """
        try:
            thread = self.custom_api.list_namespaced_custom_object(
                group=constants.SPARK_CONNECT_GROUP,
                version=constants.SPARK_CONNECT_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_CONNECT_PLURAL,
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {constants.SPARK_CONNECT_KIND}s in namespace: {self.namespace}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to list {constants.SPARK_CONNECT_KIND}s in namespace: {self.namespace}"
            ) from e

        spark_connect_list = models.SparkV1alpha1SparkConnectList.from_dict(response)
        return [get_spark_connect_info_from_cr(sc) for sc in spark_connect_list.items]

    def delete_session(self, name: str) -> None:
        """Delete a SparkConnect session.

        Args:
            name: Name of the SparkConnect session to delete.

        Raises:
            TimeoutError:
                If deleting the SparkConnect resource times out.
            RuntimeError:
                If the SparkConnect resource cannot be deleted.
        """
        try:
            thread = self.custom_api.delete_namespaced_custom_object(
                group=constants.SPARK_CONNECT_GROUP,
                version=constants.SPARK_CONNECT_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_CONNECT_PLURAL,
                name=name,
                async_req=True,
            )
            thread.get(common_constants.DEFAULT_TIMEOUT)
            logger.info("Deleted SparkConnect session '%s'", name)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to delete {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e
        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(
                    f"{constants.SPARK_CONNECT_KIND} not found: {self.namespace}/{name}"
                ) from e
            raise RuntimeError(
                f"Failed to delete {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            ) from e

    def _wait_for_session_ready(
        self,
        name: str,
        timeout: int = 300,
        polling_interval: int = 2,
    ) -> SparkConnectInfo:
        """Wait for a SparkConnect session to become ready.

        Args:
            name:
                Name of the SparkConnect session.

            timeout:
                Maximum time in seconds to wait.

            polling_interval:
                Time in seconds between status checks.

        Returns:
            SparkConnectInfo containing information about the ready session.

        Raises:
            RuntimeError:
                If the SparkConnect session reaches the failed state.

            TimeoutError:
                If the session does not become ready within the timeout.

            Exception:
                If getting the session fails with a non-transient error.
        """
        start_time = time.monotonic()
        last_log_time = start_time
        deadline = start_time + timeout

        while True:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(
                    f"Timeout waiting for {constants.SPARK_CONNECT_KIND} to be ready: "
                    f"{self.namespace}/{name} (timeout: {timeout}s)"
                )

            try:
                info = self.get_session(name)
            except TimeoutError as e:
                # The request itself timed out. This is transient, so retry
                # as long as the overall wait deadline has not expired.
                logger.warning(
                    "Timeout getting session %s/%s, retrying: %s",
                    self.namespace,
                    name,
                    e,
                )
            except RuntimeError as e:
                # get_session wraps ApiException in RuntimeError, so inspect the cause.
                cause = e.__cause__
                if not isinstance(cause, client.ApiException) or cause.status not in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:
                    raise

                logger.warning(
                    "Transient HTTP %s getting session %s/%s, retrying: %s",
                    cause.status,
                    self.namespace,
                    name,
                    e,
                )
            else:
                if info.state == SparkConnectState.READY:
                    logger.info(
                        "Session ready: %s/%s state=%s serviceName=%s (%.0fs)",
                        self.namespace,
                        name,
                        info.state,
                        info.service_name,
                        time.monotonic() - start_time,
                    )
                    return info

                if info.state == SparkConnectState.FAILED:
                    raise RuntimeError(
                        f"{constants.SPARK_CONNECT_KIND} failed: {self.namespace}/{name}"
                    )

                now = time.monotonic()
                if now - last_log_time >= 10.0:
                    logger.info(
                        "Waiting for session: %s/%s state=%s serviceName=%s elapsed=%.0fs",
                        self.namespace,
                        name,
                        info.state,
                        info.service_name,
                        now - start_time,
                    )
                    last_log_time = now

                if now >= deadline:
                    raise TimeoutError(
                        f"Timeout waiting for {constants.SPARK_CONNECT_KIND} to be ready: "
                        f"{self.namespace}/{name} (timeout: {timeout}s)"
                    )

            # Don't sleep beyond the overall deadline.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timeout waiting for {constants.SPARK_CONNECT_KIND} to be ready: "
                    f"{self.namespace}/{name} (timeout: {timeout}s)"
                )

            time.sleep(min(polling_interval, remaining))

    def _wait_for_connect_port(
        self, host: str, port: int, timeout_sec: int = 60, interval_sec: float = 2.0
    ) -> bool:
        """Wait until a Spark Connect server becomes reachable.

        Args:
            host: Hostname or IP address of the Spark Connect server.
            port: TCP port of the Spark Connect server.
            timeout_sec: Maximum time in seconds to wait.
            interval_sec: Time in seconds between connection attempts.

        Returns:
            True if the server becomes reachable before the timeout, otherwise False.
        """
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, port), timeout=2):
                    return True
            except OSError:
                time.sleep(interval_sec)
        return False

    def get_connect_url(
        self, info: SparkConnectInfo, local_port: int | None = None
    ) -> tuple[str, subprocess.Popen | None]:
        """Build connect URL; when running outside cluster, start port-forward and return localhost URL.

        When KUBERNETES_SERVICE_HOST is not set (e.g. local E2E), starts kubectl port-forward
        so the client can reach the Connect service via localhost.

        Args:
            info: Session info with service_name and namespace.
            local_port: Local port for port-forward (default: SPARK_CONNECT_PORT or env SPARK_CONNECT_LOCAL_PORT).

        Returns:
            (connect_url, port_forward_process or None). Caller may keep process reference;
            process exits when the Python process exits.

        Raises:
            RuntimeError: If the session reports no port-forward target, if
                build_service_url cannot resolve an in-cluster host, or if
                port-forward fails for every candidate.
        """
        if os.environ.get("KUBERNETES_SERVICE_HOST"):
            url = build_service_url(info)
            logger.info("In-cluster connect URL: %s", url)
            return (url, None)
        port = local_port
        if port is None:
            port_str = os.environ.get("SPARK_CONNECT_LOCAL_PORT")
            port = int(port_str) if port_str else random.randint(15002, 16002)
        # Prefer pod when available (bypasses Service/EndpointSlice); then try svc name
        candidates: list[tuple[str, str]] = []
        if info.driver_pod_name:
            candidates.append(("pod", info.driver_pod_name))
        if info.service_name:
            candidates.append(("svc", info.service_name))
        if not candidates:
            raise RuntimeError(
                f"No port-forward target for {info.namespace}/{info.name}: neither "
                "status.server.podName nor status.server.serviceName is populated. "
                "The session is not ready."
            )
        for kind, target in candidates:
            key = f"{kind}/{target}"
            # Use 127.0.0.1 instead of localhost to force IPv4 (gRPC may prefer IPv6 which can fail)
            url = f"sc://127.0.0.1:{port}"
            cmd = [
                "kubectl",
                "port-forward",
                key,
                f"{port}:{constants.SPARK_CONNECT_PORT}",
                "-n",
                info.namespace,
            ]
            logger.info(
                "Port-forward command: %s (connect_url=%s)",
                " ".join(cmd),
                url,
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            time.sleep(3.0)  # Allow port-forward to fully establish
            if proc.poll() is not None:
                stderr = (proc.stderr and proc.stderr.read()) or b""
                err_msg = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
                logger.warning(
                    "Port-forward to %s failed (exit %s): %s",
                    key,
                    proc.returncode,
                    err_msg,
                )
                continue
            if self._wait_for_connect_port("127.0.0.1", port, timeout_sec=90):
                # Final verification: ensure process is still alive after port check
                if proc.poll() is not None:
                    stderr = (proc.stderr and proc.stderr.read()) or b""
                    err_msg = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
                    logger.warning(
                        "Port-forward to %s died after port check (exit %s): %s",
                        key,
                        proc.returncode,
                        err_msg,
                    )
                    continue
                logger.info(
                    "Connect URL: %s | port-forward: %s -> localhost:%s | namespace=%s",
                    url,
                    key,
                    port,
                    info.namespace,
                )
                return (url, proc)
            proc.terminate()
            proc.wait(timeout=5)
            logger.warning("Port %s did not become reachable in time for %s", port, key)
        raise RuntimeError(f"Port-forward failed for all candidates in {info.namespace}")

    def connect(
        self,
        info: SparkConnectInfo,
        connect_timeout: int = 120,
        grpc_ready_delay: int | None = None,
    ) -> SparkSession:
        """Connect to a Spark Connect session and return a SparkSession.

        This method handles all the connection logic including:
        - Getting the connect URL (with port-forwarding if needed)
        - Waiting for gRPC server readiness
        - Creating the SparkSession with timeout handling

        Args:
            info: SparkConnectInfo for the session to connect to.
            connect_timeout: Timeout in seconds for SparkSession.getOrCreate().
            grpc_ready_delay: Delay in seconds to wait for gRPC server readiness.
                If None, uses SPARK_CONNECT_READY_DELAY_SEC env var or default (3s).

        Returns:
            Connected SparkSession.

        Raises:
            TimeoutError: If connection times out.
            RuntimeError: If port-forward fails.
        """
        # Get connect URL (handles port-forwarding for local development)
        connect_url, pf_proc = self.get_connect_url(info)
        # Track local port for reconnection attempts
        local_port = int(connect_url.split(":")[-1]) if pf_proc else None

        # Check port-forward process status
        if pf_proc is not None and pf_proc.poll() is not None:
            stderr_b = pf_proc.stderr.read() if pf_proc.stderr else b""
            stderr_str = stderr_b.decode("utf-8", errors="replace").strip() if stderr_b else ""
            raise RuntimeError(
                f"Port-forward process exited with code {pf_proc.returncode} "
                f"before connect. stderr: {stderr_str}"
            )

        # Log connection info
        try:
            import pyspark as _pyspark

            logger.info(
                "Connect URL: %s | PySpark client version: %s | connect_timeout=%ss",
                connect_url,
                getattr(_pyspark, "__version__", "unknown"),
                connect_timeout,
            )
        except Exception:
            logger.info("Connect URL: %s | connect_timeout=%ss", connect_url, connect_timeout)

        # Determine gRPC readiness delay
        delay_sec = grpc_ready_delay
        if delay_sec is None:
            delay_env = os.environ.get("SPARK_CONNECT_READY_DELAY_SEC")
            if delay_env is not None:
                with contextlib.suppress(ValueError):
                    delay_sec = int(delay_env)
            if delay_sec is None:
                delay_sec = 5 if os.environ.get("SPARK_E2E_DEBUG") else 3

        if delay_sec > 0:
            logger.info("Waiting %ss for Spark Connect server gRPC readiness", delay_sec)
            # Use active probing instead of blind sleep to detect port-forward death early
            probe_start = time.monotonic()
            while time.monotonic() - probe_start < delay_sec:
                # Check if port-forward process died
                if pf_proc is not None and pf_proc.poll() is not None:
                    logger.warning("Port-forward died during gRPC ready wait, restarting...")
                    connect_url, pf_proc = self.get_connect_url(info, local_port=local_port)
                    local_port = int(connect_url.split(":")[-1]) if pf_proc else None
                # Verify port is still reachable
                if local_port and not self._wait_for_connect_port(
                    "127.0.0.1", local_port, timeout_sec=1, interval_sec=0.5
                ):
                    logger.warning("Port %s not reachable during gRPC ready wait", local_port)
                time.sleep(1)

        # Final port-forward health check before connection attempt
        if pf_proc is not None and pf_proc.poll() is not None:
            logger.warning("Port-forward died before connect, restarting...")
            connect_url, pf_proc = self.get_connect_url(info, local_port=local_port)

        # Create SparkSession with timeout
        result: list = []
        exc_holder: list = []

        def _get_or_create() -> None:
            try:
                session = SparkSession.builder.remote(connect_url).getOrCreate()
                result.append(session)
            except Exception as e:
                exc_holder.append(e)

        thread = threading.Thread(target=_get_or_create, daemon=True)
        thread.start()
        thread.join(timeout=connect_timeout)

        try:
            if not thread.is_alive():
                if exc_holder:
                    raise exc_holder[0]
                if result:
                    return result[0]

            # Connection timed out
            base_msg = (
                f"Spark Connect connection to {connect_url} did not complete "
                f"within {connect_timeout}s. "
                "Verify: (1) port-forward target is the Spark Connect server pod, "
                "(2) PySpark and server Spark major.minor match, "
                "(3) driver pod logs for gRPC/auth errors; "
                "see Spark sql/connect for server config."
            )
            if pf_proc is not None and pf_proc.poll() is not None:
                stderr_b = pf_proc.stderr.read() if pf_proc.stderr else b""
                stderr_str = stderr_b.decode("utf-8", errors="replace").strip() if stderr_b else ""
                base_msg += (
                    f" Port-forward process exited during connect "
                    f"(code={pf_proc.returncode}). stderr: {stderr_str}"
                )
            raise TimeoutError(base_msg)
        except Exception:
            if pf_proc is not None and pf_proc.poll() is None:
                pf_proc.terminate()
                with contextlib.suppress(Exception):
                    pf_proc.wait(timeout=2)
            raise

    def create_and_connect(
        self,
        num_executors: int | None = None,
        resources_per_executor: dict[str, str] | None = None,
        spark_conf: dict[str, str] | None = None,
        driver: Driver | None = None,
        executor: Executor | None = None,
        options: list | None = None,
        timeout: int = 300,
        connect_timeout: int = 120,
    ) -> SparkSession:
        """Create a new SparkConnect session and connect to it.

        This method handles the full session lifecycle:
        1. Creates a new session via _create_session
        2. Waits for session to become ready
        3. Connects to the session and returns SparkSession

        Args:
            num_executors: Number of executor instances.
            resources_per_executor: Resource requirements per executor.
            spark_conf: Spark configuration properties.
            driver: Driver configuration.
            executor: Executor configuration.
            options: List of configuration options (use Name option for custom name).
            timeout: Timeout in seconds to wait for session ready.
            connect_timeout: Timeout in seconds for SparkSession.getOrCreate().

        Returns:
            Connected SparkSession.

        Raises:
            TimeoutError: If session creation or connection times out.
            RuntimeError: If session creation or connection fails.
        """
        if os.environ.get("SPARK_E2E_DEBUG"):
            _enable_spark_debug_logging()

        info = self._create_session(
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            spark_conf=spark_conf,
            driver=driver,
            executor=executor,
            options=options,
        )
        logger.info(
            "Created session %s/%s, waiting for ready (timeout=%ss)",
            info.namespace,
            info.name,
            timeout,
        )

        success = False

        try:
            info = self._wait_for_session_ready(info.name, timeout=timeout)

            logger.info(
                "Session ready, connecting (service_name=%s)",
                info.service_name,
            )

            session = self.connect(
                info,
                connect_timeout=connect_timeout,
            )

            success = True
            return session

        finally:
            if not success:
                logger.warning(
                    "Failed to setup or connect to SparkConnect session %s/%s. "
                    "Cleaning up SparkConnect session.",
                    info.namespace,
                    info.name,
                )

                try:
                    self.delete_session(info.name)
                except Exception:
                    logger.exception(
                        "Failed to clean up SparkConnect session %s/%s",
                        info.namespace,
                        info.name,
                    )

    def get_session_logs(
        self,
        name: str,
        follow: bool = False,
    ) -> Iterator[str]:
        """Get logs from a SparkConnect session.

        Logs are retrieved from the Kubernetes driver pod associated with the
        SparkConnect session. Log retrieval is only available while the driver
        pod exists.

        Args:
            name:
                Name of the SparkConnect session.

            follow:
                Whether to stream logs continuously.

        Yields:
            Log lines from the SparkConnect driver pod.

        Raises:
            RuntimeError:
                If the driver pod does not exist or logs cannot be retrieved.

            TimeoutError:
                If retrieving the driver pod logs times out.
        """
        info = self.get_session(name)

        if not info.driver_pod_name:
            raise RuntimeError(
                f"No driver pod for {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
            )

        def _stream() -> Iterator[str]:
            try:
                yield from read_pod_logs(
                    core_api=self.core_api,
                    namespace=self.namespace,
                    pod_name=info.driver_pod_name,
                    follow=follow,
                )

            except TimeoutError as e:
                raise TimeoutError(
                    f"Timeout to get logs for {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
                ) from e

            except RuntimeError as e:
                raise RuntimeError(
                    f"Failed to get logs for {constants.SPARK_CONNECT_KIND}: {self.namespace}/{name}"
                ) from e

        return _stream()

    # ------------------------------------------------------------------
    # Spark batch jobs
    # ------------------------------------------------------------------

    def _validate_job(
        self,
        job: FileJob | FuncJob,
    ) -> None:
        """Validate a Spark job.

        Args:
            job: Spark job definition to validate.

        Raises:
            TypeError: If job is not an instance of FileJob or FuncJob.
        """

        if isinstance(job, FileJob):
            self._validate_file_job(job)
            return

        if isinstance(job, FuncJob):
            self._validate_func_job(job)
            return

        raise TypeError("job must be an instance of FileJob or FuncJob.")

    def _validate_file_job(
        self,
        job: FileJob,
    ) -> None:
        """Validate a file-based Spark job.

        Args:
            job: File-based Spark job definition to validate.

        Raises:
            ValueError: If file_source is empty, args is not a list of strings.
        """

        if not isinstance(job.file_source, str) or not job.file_source.strip():
            raise ValueError("`job.file_source` must be a non-empty string.")

        if job.args is not None:
            if not isinstance(job.args, list):
                raise ValueError("`job.args` must be a list of strings.")

            if not all(isinstance(arg, str) for arg in job.args):
                raise ValueError("All `job.args` must be strings.")

    def _is_supported_func_arg(
        self,
        value: Any,
    ) -> bool:
        """Return whether a FuncJob argument value is supported."""

        if value is None:
            return True

        if isinstance(value, (str, int, bool)):
            return True

        if isinstance(value, float):
            return math.isfinite(value)

        if isinstance(value, (list, tuple)):
            return all(self._is_supported_func_arg(v) for v in value)

        if isinstance(value, dict):
            return all(
                isinstance(k, str) and self._is_supported_func_arg(v) for k, v in value.items()
            )

        return False

    def _validate_func_job(
        self,
        job: FuncJob,
    ) -> None:
        """Validate a function-based Spark job.

        Args:
            job: Function-based Spark job definition.

        Raises:
            ValueError:
                If the function or function arguments are invalid.
        """

        # Validate generic Python function properties.
        validate_python_function(job.func)

        # Get the function source for Spark-specific validation.
        func_source = textwrap.dedent(inspect.getsource(job.func))

        # Ensure the function source does not contain the reserved heredoc delimiter.
        if any(
            line.strip() == constants.FUNC_JOB_SCRIPT_DELIMITER for line in func_source.splitlines()
        ):
            raise ValueError(
                "`job.func` source contains the reserved heredoc delimiter "
                f"{constants.FUNC_JOB_SCRIPT_DELIMITER!r}, which is not supported."
            )

        if job.func_args is not None:
            if not isinstance(job.func_args, dict):
                raise ValueError("`job.func_args` must be a dictionary.")

            if not all(isinstance(key, str) for key in job.func_args):
                raise ValueError("All `job.func_args` keys must be strings.")

            if not all(self._is_supported_func_arg(value) for value in job.func_args.values()):
                raise ValueError(
                    "`job.func_args` values must contain only JSON-like primitive types."
                )

            try:
                inspect.signature(job.func).bind(**job.func_args)
            except TypeError as e:
                raise ValueError(f"Invalid `job.func_args`: {e}") from e

    def _build_spark_application(
        self,
        job: FileJob | FuncJob,
        num_executors: int | None = None,
        resources_per_executor: dict[str, str] | None = None,
        options: list | None = None,
        spark_conf: dict[str, str] | None = None,
    ) -> models.SparkV1beta2SparkApplication:
        """Validate a job and build its SparkApplication custom resource.

        Args:
            job: File-based or function-based Spark workload definition.
            num_executors: Number of executor instances.
            resources_per_executor: Resource requirements per executor.
            options: List of additional Spark configuration options.
            spark_conf: Spark configuration properties to set on the SparkApplication.

        Returns:
            SparkApplication custom resource model.

        Raises:
            ValueError: If job validation fails.
            TypeError: If the job type is invalid.
        """
        self._validate_job(job)

        job_name = generate_job_name()

        if isinstance(job, FileJob):
            return get_spark_application_cr_from_file_job(
                name=job_name,
                namespace=self.namespace,
                main_file=job.file_source,
                arguments=job.args,
                num_executors=num_executors,
                resources_per_executor=resources_per_executor,
                options=options,
                backend=self,
                spark_conf=spark_conf,
            )

        return get_spark_application_cr_from_func_job(
            name=job_name,
            namespace=self.namespace,
            func=job.func,
            func_args=job.func_args,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            options=options,
            backend=self,
            spark_conf=spark_conf,
        )

    def submit_job(
        self,
        job: FileJob | FuncJob,
        num_executors: int | None = None,
        resources_per_executor: dict[str, str] | None = None,
        options: list | None = None,
        spark_conf: dict[str, str] | None = None,
    ) -> SparkJob:
        """Submit a SparkApplication for batch execution.

        Args:
            job:
                File-based or function-based Spark workload definition.

            num_executors:
                Number of executor instances.

            resources_per_executor:
                Resource requirements per executor.

            options:
                List of additional Spark configuration options.
            spark_conf:
                Spark configuration properties to set on the SparkApplication.

        Returns:
            SparkJob information object.

        Raises:
            ValueError:
                If job validation fails.

            TimeoutError:
                If SparkApplication creation times out.

            RuntimeError:
                If SparkApplication creation fails.
        """
        spark_application = self._build_spark_application(
            job=job,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            options=options,
            spark_conf=spark_conf,
        )

        # The Name option may override the auto-generated name.
        job_name = spark_application.metadata.name

        logger.info(
            "Submitting SparkApplication '%s'",
            job_name,
        )

        try:
            thread = self.custom_api.create_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_APPLICATION_PLURAL,
                body=spark_application.to_dict(),
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(f"Timeout creating Spark job: {self.namespace}/{job_name}") from e

        except Exception as e:
            raise RuntimeError(
                f"Failed to create Spark job: {self.namespace}/{job_name}: {e}"
            ) from e

        cr = models.SparkV1beta2SparkApplication.from_dict(response)

        return get_spark_application_info_from_cr(cr)

    def get_job(self, name: str) -> SparkJob:
        """Get information about a Spark job.

        Args:
            name:
                Name of the SparkApplication.

        Returns:
            SparkJob information object.

        Raises:
            TimeoutError: If retrieving the SparkApplication times out.
            RuntimeError: If the SparkApplication is not found or cannot be retrieved.
        """

        try:
            thread = self.custom_api.get_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_APPLICATION_PLURAL,
                name=name,
                async_req=True,
            )

            response = thread.get(common_constants.DEFAULT_TIMEOUT)

            spark_application = models.SparkV1beta2SparkApplication.from_dict(response)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(f"Timeout to get Spark job: {self.namespace}/{name}") from e

        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(f"Spark job not found: {self.namespace}/{name}") from e

            raise RuntimeError(f"Failed to get Spark job: {self.namespace}/{name}: {e}") from e

        except Exception as e:
            raise RuntimeError(f"Failed to get Spark job: {self.namespace}/{name}") from e
        return get_spark_application_info_from_cr(spark_application)

    def list_jobs(
        self,
        status: set[SparkJobStatus] | None = None,
    ) -> list[SparkJob]:
        """List Spark jobs.

        Args:
            status:
                Optional set of job statuses to filter the returned jobs.

        Returns:
            List of SparkJob information objects.

        Raises:
            TimeoutError: If listing SparkApplications times out.
            RuntimeError: If the SparkApplications cannot be listed.
        """

        try:
            thread = self.custom_api.list_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_APPLICATION_PLURAL,
                async_req=True,
            )

            response = thread.get(
                common_constants.DEFAULT_TIMEOUT,
            )

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {constants.SPARK_APPLICATION_KIND}s "
                f"in namespace: {self.namespace}"
            ) from e

        except Exception as e:
            raise RuntimeError(
                f"Failed to list {constants.SPARK_APPLICATION_KIND}s in namespace: {self.namespace}"
            ) from e

        spark_application_list = models.SparkV1beta2SparkApplicationList.from_dict(
            response,
        )

        jobs = [get_spark_application_info_from_cr(app) for app in spark_application_list.items]

        if status:
            jobs = [job for job in jobs if job.status in status]

        return jobs

    def delete_job(self, name: str) -> None:
        """Delete a Spark job.

        Args:
            name:
                Name of the SparkApplication to delete.

        Raises:
            TimeoutError: If deleting the SparkApplication times out.
            RuntimeError: If the SparkApplication is not found or cannot be deleted.
        """

        try:
            thread = self.custom_api.delete_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SPARK_APPLICATION_PLURAL,
                name=name,
                async_req=True,
            )

            thread.get(common_constants.DEFAULT_TIMEOUT)

            logger.info("Deleted Spark job '%s'", name)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to delete {constants.SPARK_APPLICATION_KIND}: {self.namespace}/{name}"
            ) from e

        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(
                    f"{constants.SPARK_APPLICATION_KIND} not found: {self.namespace}/{name}"
                ) from e

            raise RuntimeError(
                f"Failed to delete {constants.SPARK_APPLICATION_KIND}: {self.namespace}/{name}"
            ) from e

        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {constants.SPARK_APPLICATION_KIND}: {self.namespace}/{name}"
            ) from e

    def wait_for_job_status(
        self,
        name: str,
        status: set[SparkJobStatus] = {SparkJobStatus.COMPLETED},
        timeout: int = 600,
        polling_interval: int = 2,
    ) -> SparkJob:
        """Wait for a Spark job to reach one of the target states.

        Args:
            name: Name of the SparkApplication.
            status: Target job statuses to wait for. Defaults to COMPLETED.
            timeout: Maximum time in seconds to wait.
            polling_interval: Time in seconds between status checks.

        Returns:
            SparkJob information object after the target status is reached.

        Raises:
            ValueError: If polling_interval is negative.
            RuntimeError: If the SparkApplication reaches the FAILED state before reaching
                one of the target statuses.
            TimeoutError: If the target status is not reached within the timeout.
        """
        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        if polling_interval <= 0:
            raise ValueError("polling_interval must be positive.")

        start_time = time.monotonic()
        last_log_time = start_time

        while True:
            job = self.get_job(name)

            if job.status in status:
                logger.info(
                    "Job reached target state: %s/%s status=%s (%.0fs)",
                    self.namespace,
                    name,
                    job.status,
                    time.monotonic() - start_time,
                )
                return job
            if job.status == SparkJobStatus.FAILED and SparkJobStatus.FAILED not in status:
                raise RuntimeError(
                    f"Spark job reached failed state: {self.namespace}/{name}(status={job.status})"
                )

            now = time.monotonic()

            if now - last_log_time >= 10.0:
                logger.info(
                    "Waiting for job: %s/%s status=%s elapsed=%.0fs",
                    self.namespace,
                    name,
                    job.status,
                    now - start_time,
                )
                last_log_time = now

            if now - start_time >= timeout:
                raise TimeoutError(
                    f"Timeout waiting for Spark job to reach "
                    f"{status}: {self.namespace}/{name} "
                    f"(timeout: {timeout}s)"
                )

            time.sleep(polling_interval)

    def get_job_logs(
        self,
        name: str,
        follow: bool = False,
    ) -> Iterator[str]:
        """Get logs from a Spark job.

        Logs are retrieved from the Kubernetes driver pod associated with the
        SparkApplication. Log retrieval is only available while the driver pod
        exists.

        Args:
            name: Name of the SparkApplication.
            follow: Whether to stream logs continuously.

        Yields:
            Log lines from the SparkApplication driver pod.

        Raises:
            RuntimeError: If the driver pod does not exist or logs cannot be retrieved.
            TimeoutError: If retrieving the driver pod logs times out.
        """

        job = self.get_job(name)

        if not job.driver_pod_name:
            raise RuntimeError(
                f"No driver pod for {constants.SPARK_APPLICATION_KIND}: {self.namespace}/{name}"
            )

        def _stream() -> Iterator[str]:
            try:
                yield from read_pod_logs(
                    core_api=self.core_api,
                    namespace=self.namespace,
                    pod_name=job.driver_pod_name,
                    follow=follow,
                )

            except TimeoutError as e:
                raise TimeoutError(
                    f"Timeout to get logs for "
                    f"{constants.SPARK_APPLICATION_KIND}: "
                    f"{self.namespace}/{name}"
                ) from e

            except RuntimeError as e:
                raise RuntimeError(
                    f"Failed to get logs for "
                    f"{constants.SPARK_APPLICATION_KIND}: "
                    f"{self.namespace}/{name}"
                ) from e

        return _stream()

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
        resources_per_executor: dict[str, str] | None = None,
        options: list | None = None,
        spark_conf: dict[str, str] | None = None,
    ) -> ScheduledSparkJob:
        """Create a ScheduledSparkApplication that runs a job on a cron schedule.

        Args:
            job: File-based or function-based Spark workload definition.
            schedule: Cron schedule on which the job runs, for example ``"0 2 * * *"``.
            time_zone: Time zone in which the schedule is interpreted.
            concurrency_policy: Policy for concurrent runs.
            suspend: Whether subsequent runs are suspended.
            num_executors: Number of executor instances.
            resources_per_executor: Resource requirements per executor.
            options: List of additional Spark configuration options.
            spark_conf: Spark configuration properties to set on each run.

        Returns:
            ScheduledSparkJob information object.

        Raises:
            ValueError: If job validation fails, the concurrency policy is unknown, or
                the name is too long for the names of its runs.
            TimeoutError: If ScheduledSparkApplication creation times out.
            RuntimeError: If ScheduledSparkApplication creation fails.
        """
        spark_application = self._build_spark_application(
            job=job,
            num_executors=num_executors,
            resources_per_executor=resources_per_executor,
            options=options,
            spark_conf=spark_conf,
        )

        scheduled_spark_application = get_scheduled_spark_application_cr(
            spark_application=spark_application,
            schedule=schedule,
            time_zone=time_zone,
            concurrency_policy=concurrency_policy,
            suspend=suspend,
        )

        name = scheduled_spark_application.metadata.name

        logger.info("Creating ScheduledSparkApplication '%s'", name)

        try:
            thread = self.custom_api.create_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SCHEDULED_SPARK_APPLICATION_PLURAL,
                body=scheduled_spark_application.to_dict(),
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout creating scheduled Spark job: {self.namespace}/{name}"
            ) from e

        except Exception as e:
            raise RuntimeError(
                f"Failed to create scheduled Spark job: {self.namespace}/{name}: {e}"
            ) from e

        cr = models.SparkV1beta2ScheduledSparkApplication.from_dict(response)

        return get_scheduled_spark_job_from_cr(cr)

    def get_scheduled_job(self, name: str) -> ScheduledSparkJob:
        """Get information about a scheduled Spark job.

        Args:
            name: Name of the ScheduledSparkApplication.

        Returns:
            ScheduledSparkJob information object.

        Raises:
            TimeoutError: If retrieving the ScheduledSparkApplication times out.
            RuntimeError: If the ScheduledSparkApplication is not found or cannot be retrieved.
        """
        try:
            thread = self.custom_api.get_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SCHEDULED_SPARK_APPLICATION_PLURAL,
                name=name,
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get scheduled Spark job: {self.namespace}/{name}"
            ) from e

        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(f"Scheduled Spark job not found: {self.namespace}/{name}") from e

            raise RuntimeError(
                f"Failed to get scheduled Spark job: {self.namespace}/{name}: {e}"
            ) from e

        except Exception as e:
            raise RuntimeError(f"Failed to get scheduled Spark job: {self.namespace}/{name}") from e

        cr = models.SparkV1beta2ScheduledSparkApplication.from_dict(response)

        return get_scheduled_spark_job_from_cr(cr)

    def list_scheduled_jobs(self) -> list[ScheduledSparkJob]:
        """List scheduled Spark jobs.

        Returns:
            List of ScheduledSparkJob information objects.

        Raises:
            TimeoutError: If listing ScheduledSparkApplications times out.
            RuntimeError: If the ScheduledSparkApplications cannot be listed.
        """
        try:
            thread = self.custom_api.list_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SCHEDULED_SPARK_APPLICATION_PLURAL,
                async_req=True,
            )
            response = thread.get(common_constants.DEFAULT_TIMEOUT)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {constants.SCHEDULED_SPARK_APPLICATION_KIND}s "
                f"in namespace: {self.namespace}"
            ) from e

        except Exception as e:
            raise RuntimeError(
                f"Failed to list {constants.SCHEDULED_SPARK_APPLICATION_KIND}s "
                f"in namespace: {self.namespace}"
            ) from e

        scheduled_list = models.SparkV1beta2ScheduledSparkApplicationList.from_dict(response)

        return [get_scheduled_spark_job_from_cr(cr) for cr in scheduled_list.items]

    def delete_scheduled_job(self, name: str) -> None:
        """Delete a scheduled Spark job.

        The Spark Operator also deletes the SparkApplications created by its runs.

        Args:
            name: Name of the ScheduledSparkApplication to delete.

        Raises:
            TimeoutError: If deleting the ScheduledSparkApplication times out.
            RuntimeError: If the ScheduledSparkApplication is not found or cannot be deleted.
        """
        kind = constants.SCHEDULED_SPARK_APPLICATION_KIND

        try:
            thread = self.custom_api.delete_namespaced_custom_object(
                group=constants.SPARK_APPLICATION_GROUP,
                version=constants.SPARK_APPLICATION_VERSION,
                namespace=self.namespace,
                plural=constants.SCHEDULED_SPARK_APPLICATION_PLURAL,
                name=name,
                async_req=True,
            )
            thread.get(common_constants.DEFAULT_TIMEOUT)

            logger.info("Deleted scheduled Spark job '%s'", name)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(f"Timeout to delete {kind}: {self.namespace}/{name}") from e

        except client.ApiException as e:
            if e.status == 404:
                raise RuntimeError(f"{kind} not found: {self.namespace}/{name}") from e

            raise RuntimeError(f"Failed to delete {kind}: {self.namespace}/{name}") from e

        except Exception as e:
            raise RuntimeError(f"Failed to delete {kind}: {self.namespace}/{name}") from e

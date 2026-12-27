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

"""Types for Kubeflow Spark SDK."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging
from typing import Any

import kubeflow.common.constants as common_constants

logger = logging.getLogger(__name__)


class SparkConnectState(str, Enum):
    """State of a SparkConnect session."""

    PROVISIONING = "Provisioning"
    READY = "Ready"
    NOT_READY = "NotReady"
    FAILED = "Failed"


@dataclass
class SparkConnectInfo:
    """Information about a SparkConnect session.

    Args:
        name: Name of the SparkConnect session.
        namespace: Kubernetes namespace. Included in SparkConnectInfo for standalone usage
            and passing info between components without requiring SparkClient context.
        state: Current state of the session.
        driver_pod_name: Name of the driver pod.
        pod_ip: IP address of the server pod.
        service_name: Name of the Kubernetes service.
        creation_timestamp: Timestamp when the session was created.
    """

    name: str
    namespace: str
    state: str = common_constants.UNKNOWN
    driver_pod_name: str | None = None
    pod_ip: str | None = None
    service_name: str | None = None
    creation_timestamp: datetime | None = None


@dataclass
class Driver:
    """Driver configuration for Spark Connect sessions and batch jobs.

    The Driver configuration allows fine-grained control over the Spark driver pod.
    All fields are optional, with sensible defaults applied by the backend.

    Args:
        image: Custom container image for the driver.
        resources: Resource requirements as dict (e.g., {"cpu": "2", "memory": "4Gi"}).
        java_options: Extra JVM options for the driver (e.g., "-XX:+UseG1GC -Dapp.env=prod").
            Do not pass ``-Xmx`` here; configure heap size via ``resources["memory"]`` instead.
        service_account: Kubernetes service account name for RBAC.

    Example::

        driver = Driver(
            resources={
                "cpu": "4",
                "memory": "8Gi",
            },
            service_account="spark-driver-prod",
        )

    Note:
        Supported keys in ``resources`` are ``"cpu"``, ``"memory"``, and at most one
        ``"<vendor>/gpu"`` resource (for example, ``"nvidia.com/gpu"`` or
        ``"amd.com/gpu"``). The GPU quantity must be a positive integer (``int`` or
        integer ``str``). Unsupported keys, multiple GPU keys, or invalid GPU
        quantities raise ``ValueError``.
    """

    image: str | None = None
    resources: dict | None = None
    java_options: str | None = None
    service_account: str | None = None


@dataclass
class Executor:
    """Executor configuration for Spark Connect sessions and batch jobs.

    The Executor configuration controls the worker pods that execute Spark tasks.
    All fields are optional, with sensible defaults applied by the backend.

    Args:
        num_instances: Number of executor instances (pods).
        resources_per_executor: Resource requirements per executor as dict
            (e.g., {"cpu": "4", "memory": "8Gi"}).
        java_options: Extra JVM options for executors (e.g., "-XX:+UseG1GC -Dexec.role=worker").
            Do not pass ``-Xmx`` here; configure heap size via
            ``resources_per_executor["memory"]`` instead.

    Example::

        executor = Executor(
            num_instances=20,
            resources_per_executor={
                "cpu": "8",
                "memory": "32Gi",
            },
        )

    Note:
        Supported keys in ``resources_per_executor`` are ``"cpu"``, ``"memory"``, and at
        most one ``"<vendor>/gpu"`` resource (for example, ``"nvidia.com/gpu"`` or
        ``"amd.com/gpu"``). The GPU quantity must be a positive integer (``int`` or
        integer ``str``). Unsupported keys, multiple GPU keys, or invalid GPU
        quantities raise ``ValueError``.
    """

    num_instances: int | None = None
    resources_per_executor: dict | None = None
    java_options: str | None = None


class SparkJobStatus(str, Enum):
    """State of a Spark batch job."""

    CREATED = "Created"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"

    @classmethod
    def from_operator_state(
        cls,
        raw_state: str | None,
    ) -> "SparkJobStatus":
        """Map a SparkApplication state to a SparkJobStatus.

        Args:
            raw_state: SparkApplication ``applicationState.state`` value.

        Returns:
            Corresponding SparkJobStatus.

        Note:
            Unknown SparkApplication states default to FAILED so newly
            introduced operator states are handled conservatively.
        """
        normalized_state = (raw_state or "").upper()

        status = _SDK_STATE_BY_OPERATOR_STATE.get(normalized_state)

        if status is None:
            logger.warning("Unknown SparkApplication state '%s'. Defaulting to FAILED.", raw_state)
            return cls.FAILED

        return status


_SDK_STATE_BY_OPERATOR_STATE: dict[str, SparkJobStatus] = {
    state: sdk_status
    for sdk_status, operator_states in {
        SparkJobStatus.CREATED: (
            "",
            "SUBMITTED",
        ),
        SparkJobStatus.RUNNING: (
            "RUNNING",
            "SUCCEEDING",
            "SUSPENDING",
            "SUSPENDED",
            "RESUMING",
        ),
        SparkJobStatus.COMPLETED: ("COMPLETED",),
        SparkJobStatus.FAILED: (
            "FAILED",
            "SUBMISSION_FAILED",
            "FAILING",
            "PENDING_RERUN",
            "INVALIDATING",
            "UNKNOWN",
        ),
    }.items()
    for state in operator_states
}


@dataclass
class SparkJob:
    """Information about a Spark batch job.

    Args:
        name: Name of the SparkApplication.
        namespace: Kubernetes namespace containing the SparkApplication.
            Included in SparkJob for standalone usage and passing job information
            between components without requiring SparkClient context.
        status: Current state of the Spark batch job.
        creation_timestamp: Timestamp when the SparkApplication was created.
        num_executors: Number of configured Spark executor instances.
        driver_pod_name: Name of the Spark driver pod, if available.
    """

    name: str
    namespace: str
    status: str = common_constants.UNKNOWN
    creation_timestamp: datetime | None = None
    num_executors: int | None = None
    driver_pod_name: str | None = None


@dataclass
class FileJob:
    """Spark application referenced by a local or remote file source.

    Args:
        file_source: Path or URI of the Spark application.
            Supports local paths available to the Spark cluster as well as
            remote URIs such as s3a://, gs://, hdfs:// and https://.
        args: Optional command-line arguments passed to the application.
    """

    file_source: str
    args: list[str] | None = None


@dataclass
class FuncJob:
    """Function-based Spark application.

    The provided function must be self-contained. Any required imports
    should be placed inside the function body. Module-level globals,
    closures, and decorated functions are not supported.

    Args:
        func: Python function executed as a Spark batch job.
        func_args: Optional keyword arguments passed to the function.
    """

    func: Callable
    func_args: dict[str, Any] | None = None

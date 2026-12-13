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
import ast
from collections.abc import Callable
import inspect
import multiprocessing
import os
import textwrap

from kubernetes import client, config

from kubeflow.common import constants
from kubeflow.common.types import Event


def is_running_in_k8s() -> bool:
    return os.path.isdir("/var/run/secrets/kubernetes.io/")


def get_default_target_namespace(context: str | None = None) -> str:
    if not is_running_in_k8s():
        try:
            all_contexts, current_context = config.list_kube_config_contexts()
            # If context is set, we should get namespace from it.
            if context:
                for c in all_contexts:
                    if isinstance(c, dict) and c.get("name") == context:
                        return c["context"]["namespace"]
            # Otherwise, try to get namespace from the current context.
            return current_context["context"]["namespace"]
        except Exception:
            return constants.DEFAULT_NAMESPACE
    with open("/var/run/secrets/kubernetes.io/serviceaccount/namespace") as f:
        return f.readline()


def validate_wait_for_job_status(polling_interval: int, timeout: int) -> None:
    """Validate polling_interval and timeout values used by wait_for_job_status methods.

    Args:
        polling_interval: The polling interval in seconds.
        timeout: The timeout in seconds.

    Raises:
        ValueError: If polling_interval or timeout are not positive, or if polling_interval
            is not strictly less than timeout.
    """
    if timeout <= 0:
        raise ValueError(f"Timeout must be a positive number, got timeout={timeout}")
    if polling_interval <= 0:
        raise ValueError(
            f"Polling interval must be a positive number, got polling_interval={polling_interval}"
        )
    if polling_interval >= timeout:
        raise ValueError(
            "Polling interval must be strictly less than timeout. "
            f"Received polling_interval={polling_interval}, timeout={timeout}"
        )


def validate_python_function(func: Callable) -> None:
    """Validate a Python function.

    Args:
        func: The Python function to validate.

    Raises:
        ValueError: If the function is not a Python function, is asynchronous,
            is a lambda function, is decorated, or its source cannot be
            inspected or parsed.
    """
    if not inspect.isfunction(func):
        raise ValueError("Function must be a Python function.")

    if inspect.iscoroutinefunction(func):
        raise ValueError("Async functions are not supported.")

    if func.__name__ == "<lambda>":
        raise ValueError("Lambda functions are not supported.")

    try:
        func_source = textwrap.dedent(inspect.getsource(func))
    except TypeError as e:
        raise ValueError(
            "Function must be a pure-Python function; built-in or "
            "C-implemented callables are not supported."
        ) from e
    except OSError as e:
        raise ValueError(
            "Function source could not be read. Functions defined interactively are not supported."
        ) from e

    try:
        func_tree = ast.parse(func_source)
    except SyntaxError as e:
        raise ValueError("Function source could not be parsed.") from e

    if any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list
        for node in func_tree.body
    ):
        raise ValueError("Decorated functions are not supported.")


def get_kubernetes_job_events(
    core_api: client.CoreV1Api,
    namespace: str,
    job_name: str,
    job_kind: str,
    resource_names: set[str],
    allowed_kinds: set[str],
    timeout: int = constants.DEFAULT_TIMEOUT,
) -> list[Event]:
    """Retrieve and filter Kubernetes events for a job and its related resources.

    Args:
        core_api: Kubernetes CoreV1Api client instance.
        namespace: Kubernetes namespace to query events in.
        job_name: Name of the job (used for timeout error context).
        job_kind: Kind of the job (used for timeout error context).
        resource_names: Set of Kubernetes object names related to the job.
        allowed_kinds: Set of Kubernetes object kinds to include.
        timeout: Timeout in seconds for the Kubernetes API call.

    Returns:
        List of Event objects sorted chronologically by event_time.

    Raises:
        TimeoutError: If retrieving events from Kubernetes times out."""

    events: list[Event] = []
    try:
        event_response: client.CoreV1EventList = core_api.list_namespaced_event(
            namespace=namespace,
            async_req=True,
        ).get(timeout)

        for event in event_response.items:
            if not (event.metadata and event.involved_object and event.first_timestamp):
                continue

            involved_object = event.involved_object
            if involved_object.kind in allowed_kinds and involved_object.name in resource_names:
                events.append(
                    Event(
                        involved_object_kind=involved_object.kind,
                        involved_object_name=involved_object.name,
                        message=event.message or "",
                        reason=event.reason or "",
                        event_time=event.first_timestamp,
                    )
                )
        events.sort(key=lambda e: e.event_time)
        return events
    except multiprocessing.TimeoutError as e:
        raise TimeoutError(f"Timeout getting {job_kind} events: {namespace}/{job_name}") from e

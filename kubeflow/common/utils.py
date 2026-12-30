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
import os
import textwrap
import time
from typing import TypeVar

from kubernetes import config

from kubeflow.common import constants

_T = TypeVar("_T")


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


def poll_until_status(
    get_job: Callable[[], _T],
    status_matches: Callable[[_T], bool],
    timeout: int,
    polling_interval: int,
    timeout_error: str,
    callbacks: list[Callable[[_T], None]] | None = None,
    on_poll: Callable[[_T], None] | None = None,
    check_failed: Callable[[_T], None] | None = None,
) -> _T:
    """Poll ``get_job`` using a monotonic deadline until ``status_matches`` returns True.

    Sleeps are clamped to the remaining time so a final status check runs once at the
    deadline boundary instead of stopping early due to ``round(timeout / polling_interval)``
    or oversleeping past ``timeout``.
    """
    end = time.monotonic() + timeout
    while True:
        job = get_job()
        if on_poll:
            on_poll(job)
        if callbacks:
            for callback in callbacks:
                callback(job)
        if check_failed:
            check_failed(job)
        if status_matches(job):
            return job

        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(polling_interval, remaining))

    raise TimeoutError(timeout_error)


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


def get_component_namespace(component_env_var: str, default: str = "kubeflow-system") -> str:
    """Get the namespace for a specific Kubeflow component control plane.

    Checks the component-specific environment variable first. If not found, falls back
    to the KUBEFLOW_SYSTEM_NAMESPACE environment variable.
    If neither is set, returns the provided default namespace.

    Args:
        component_env_var: The component-specific environment variable name.
        default: Default namespace if neither environment variable is set.

    Returns:
        The resolved Kubernetes namespace name.
    """
    if os.getenv(component_env_var):
        return os.environ[component_env_var]

    if os.getenv(constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR):
        return os.environ[constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR]

    return default

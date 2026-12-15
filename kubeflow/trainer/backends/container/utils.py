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

"""
Utility functions for the Container backend.
"""

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import shlex

from kubeflow.common.constants import UNKNOWN
from kubeflow.common.utils import validate_python_function
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types

logger = logging.getLogger(__name__)


def create_workdir(job_name: str) -> str:
    """
    Create per-job working directory on host.

    Working directories are created under ~/.kubeflow/trainer/containers/<job_name>

    Args:
        job_name: Name of the training job.

    Returns:
        Absolute path to the working directory.
    """
    home_base = Path.home() / ".kubeflow" / "trainer" / "containers"
    home_base.mkdir(parents=True, exist_ok=True)
    workdir = str((home_base / f"{job_name}").resolve())
    os.makedirs(workdir, exist_ok=True)
    return workdir


def get_training_script_code(trainer: types.CustomTrainer) -> str:
    """
    Generate the training script code from the trainer function.

    This extracts the function source and appends a function call,
    similar to how the Kubernetes backend handles training scripts.

    Args:
        trainer: CustomTrainer configuration.

    Returns:
        Complete Python code as a string to execute.
    """
    import inspect
    import textwrap

    validate_python_function(trainer.func)
    code = inspect.getsource(trainer.func)
    code = textwrap.dedent(code)
    if trainer.func_args is None:
        code += f"\n{trainer.func.__name__}()\n"
    else:
        code += f"\n{trainer.func.__name__}(**{trainer.func_args})\n"
    return code


def build_environment(trainer: types.CustomTrainer) -> dict[str, str]:
    """
    Build environment variables for containers.

    Args:
        trainer: CustomTrainer configuration.

    Returns:
        Dictionary of environment variables.
    """
    return dict(trainer.env or {})


def build_pip_install_cmd(trainer: types.CustomTrainer) -> str:
    """
    Build pip install command for packages.

    Generates a shell snippet that installs packages with retry logic and
    fallback from per-user to system-wide installation, matching the resilience
    of the Kubernetes backend's install script.

    Args:
        trainer: CustomTrainer configuration.

    Returns:
        Pip install command string (empty if no packages to install).
    """
    pkgs = trainer.packages_to_install or []
    if not pkgs:
        return ""

    index_urls = trainer.pip_index_urls or list(constants.DEFAULT_PIP_INDEX_URLS)
    main_idx = shlex.quote(index_urls[0])
    extras = " ".join(f"--extra-index-url {shlex.quote(u)}" for u in index_urls[1:])
    quoted = " ".join(shlex.quote(p) for p in pkgs)
    pip_env = "PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1"
    pip_base = f"python -m pip install --no-warn-script-location --index-url {main_idx} {extras}"
    log_file = "/tmp/pip_install.log"
    return (
        f"if {pip_env} {pip_base} --user {quoted} >{log_file} 2>&1; then "
        f'echo "Successfully installed Python packages (user): {quoted}"; '
        f"elif {pip_env} {pip_base} {quoted} >>{log_file} 2>&1; then "
        f'echo "Successfully installed Python packages (system-wide): {quoted}"; '
        f"else "
        f'echo "ERROR: Failed to install Python packages: {quoted}" >&2; '
        f"cat {log_file} >&2; exit 1; "
        f"fi && "
    )


def container_status_to_trainjob_status(status: str, exit_code: int) -> str:
    """
    Convert container status to TrainJob status.

    Args:
        status: Container status (e.g., "running", "exited", "created").
        exit_code: Container exit code.

    Returns:
        TrainJob status constant.
    """
    if status == "running":
        return constants.TRAINJOB_RUNNING
    if status == "created":
        return constants.TRAINJOB_CREATED
    if status == "exited":
        # Exit code 0 -> complete, else failed
        return constants.TRAINJOB_COMPLETE if exit_code == 0 else constants.TRAINJOB_FAILED
    return UNKNOWN


def aggregate_status_from_containers(container_statuses: list[str]) -> str:
    """
    Aggregate status from multiple container statuses.

    Args:
        container_statuses: List of container status strings.

    Returns:
        Aggregated TrainJob status.
    """
    if constants.TRAINJOB_FAILED in container_statuses:
        return constants.TRAINJOB_FAILED
    if constants.TRAINJOB_RUNNING in container_statuses:
        return constants.TRAINJOB_RUNNING
    known_statuses = [s for s in container_statuses if s != UNKNOWN]
    if known_statuses and all(s == constants.TRAINJOB_COMPLETE for s in known_statuses):
        return constants.TRAINJOB_COMPLETE
    if any(s == constants.TRAINJOB_CREATED for s in container_statuses):
        return constants.TRAINJOB_CREATED
    return UNKNOWN


def maybe_pull_image(adapter, image: str, pull_policy: str):
    """
    Pull image based on pull policy.

    Args:
        adapter: Container client adapter (DockerClientAdapter or PodmanClientAdapter).
        image: Container image name.
        pull_policy: Pull policy ("IfNotPresent", "Always", or "Never").

    Raises:
        RuntimeError: If image is not found or pull fails.
    """
    policy = pull_policy.lower()
    try:
        if policy == "never":
            if not adapter.image_exists(image):
                raise RuntimeError(f"Image '{image}' not found locally and pull policy is Never")
            return
        if policy == "always":
            logger.debug(f"Pulling image (Always): {image}")
            adapter.pull_image(image)
            return
        # IfNotPresent
        if not adapter.image_exists(image):
            logger.debug(f"Pulling image (IfNotPresent): {image}")
            adapter.pull_image(image)
    except Exception as e:
        raise RuntimeError(f"Failed to ensure image '{image}': {e}") from e


def get_container_status(adapter, container_id: str) -> str:
    """
    Get the TrainJob status of a container.

    Args:
        adapter: Container client adapter (DockerClientAdapter or PodmanClientAdapter).
        container_id: Container ID.

    Returns:
        TrainJob status constant.
    """
    try:
        status, exit_code = adapter.container_status(container_id)
        return container_status_to_trainjob_status(status, exit_code)
    except Exception:
        return UNKNOWN


def aggregate_container_statuses(adapter, containers: list[dict]) -> str:
    """
    Aggregate TrainJob status from container info dicts.

    Args:
        adapter: Container client adapter (DockerClientAdapter or PodmanClientAdapter).
        containers: List of container info dicts with 'id' key.

    Returns:
        Aggregated TrainJob status.
    """
    statuses = [get_container_status(adapter, c["id"]) for c in containers]
    return aggregate_status_from_containers(statuses)


@dataclass
class ContainerInitializer:
    """Internal type for container initializer configuration."""

    name: str
    image: str
    command: list[str]
    env: dict[str, str]


def get_optional_initializer_envs(
    initializer: types.BaseInitializer, required_fields: set[str]
) -> dict[str, str]:
    """
    Get optional environment variables from the initializer config.

    Iterates over dataclass fields and converts non-required, non-None values
    to environment variables with uppercase names.

    Args:
        initializer: Dataset or model initializer configuration.
        required_fields: Set of field names to skip (already handled).

    Returns:
        Dictionary of environment variables.
    """
    from dataclasses import fields

    env = {}
    for f in fields(initializer):
        if f.name not in required_fields:
            value = getattr(initializer, f.name)
            if value is not None:
                # Convert list values (like ignore_patterns) to comma-separated strings
                if isinstance(value, list):
                    value = ",".join(str(item) for item in value)
                env[f.name.upper()] = str(value)
    return env


def get_dataset_initializer(dataset: types.BaseInitializer, config) -> ContainerInitializer:
    """
    Get container initializer configuration for dataset initialization.

    Args:
        dataset: Dataset initializer configuration (HuggingFace or S3).
        config: ContainerBackendConfig with initializer image settings.

    Returns:
        ContainerInitializer with image, command, and environment variables.

    Raises:
        ValueError: If the dataset initializer type is not supported.
    """
    if not isinstance(dataset, (types.HuggingFaceDatasetInitializer, types.S3DatasetInitializer)):
        raise ValueError(
            f"Unsupported dataset initializer type: {type(dataset).__name__}. "
            "Supported types: HuggingFaceDatasetInitializer, S3DatasetInitializer"
        )

    env = {
        "STORAGE_URI": dataset.storage_uri,
        "OUTPUT_PATH": constants.DATASET_PATH,
    }
    env.update(get_optional_initializer_envs(dataset, required_fields={"storage_uri"}))

    return ContainerInitializer(
        name="dataset-initializer",
        image=config.dataset_initializer_image,
        command=["bash", "-c", "python -m pkg.initializers.dataset"],
        env=env,
    )


def get_model_initializer(model: types.BaseInitializer, config) -> ContainerInitializer:
    """
    Get container initializer configuration for model initialization.

    Args:
        model: Model initializer configuration (HuggingFace or S3).
        config: ContainerBackendConfig with initializer image settings.

    Returns:
        ContainerInitializer with image, command, and environment variables.

    Raises:
        ValueError: If the model initializer type is not supported.
    """
    if not isinstance(model, (types.HuggingFaceModelInitializer, types.S3ModelInitializer)):
        raise ValueError(
            f"Unsupported model initializer type: {type(model).__name__}. "
            "Supported types: HuggingFaceModelInitializer, S3ModelInitializer"
        )

    env = {
        "STORAGE_URI": model.storage_uri,
        "OUTPUT_PATH": constants.MODEL_PATH,
    }
    env.update(get_optional_initializer_envs(model, required_fields={"storage_uri"}))

    return ContainerInitializer(
        name="model-initializer",
        image=config.model_initializer_image,
        command=["bash", "-c", "python -m pkg.initializers.model"],
        env=env,
    )


# Memory quantities use the same suffixes as resources_per_node on the Kubernetes
# backend: Ki/Mi/Gi/Ti/Pi/Ei are powers of 1024 and k/M/G/T/P/E are powers of 1000.
# A plain number is a byte count. The container runtime itself only takes bytes,
# and it does not understand the Kubernetes spellings, so they are converted here.
_MEMORY_UNITS = {
    "": 1,
    "k": 10**3,
    "M": 10**6,
    "G": 10**9,
    "T": 10**12,
    "P": 10**15,
    "E": 10**18,
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
    "Pi": 2**50,
    "Ei": 2**60,
}
_MEMORY_QUANTITY_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)(Ki|Mi|Gi|Ti|Pi|Ei|k|M|G|T|P|E)?$")


def container_resource_limits(
    resources_per_node: dict | None,
) -> tuple[float | None, int | None]:
    """Translate ``resources_per_node`` into container runtime limits.

    The container backend runs training in a local container, so the ``cpu`` and
    ``memory`` entries of ``resources_per_node`` become that container's own
    limits rather than being dropped. ``cpu`` becomes a fractional CPU count and
    ``memory`` a byte count.

    Args:
        resources_per_node: The trainer's ``resources_per_node`` mapping, or None.

    Returns:
        A ``(cpus, mem_limit)`` tuple, where ``cpus`` is a fractional CPU count and
        ``mem_limit`` a byte count. An entry is None when that resource was not
        requested, so the caller can leave the runtime default in place.

    Raises:
        ValueError: If ``cpu`` or ``memory`` is present but cannot be interpreted.
    """
    if not resources_per_node:
        return None, None

    return (
        _parse_cpu_limit(resources_per_node.get("cpu")),
        _parse_memory_limit(resources_per_node.get("memory")),
    )


def _parse_cpu_limit(cpu: object) -> float | None:
    """Parse a cpu entry into a fractional CPU count."""
    if cpu is None:
        return None

    if isinstance(cpu, bool):
        raise ValueError(f"Invalid cpu resource: {cpu!r} is not a number of CPUs")

    if isinstance(cpu, int | float):
        try:
            cpus = float(cpu)
        except OverflowError as e:
            # An integer too large for a float is as unusable as inf, so it gets
            # the same error as the other non-finite values.
            raise ValueError(f"Invalid cpu resource: {cpu!r} is not a finite number of CPUs") from e
    elif isinstance(cpu, str):
        raw = cpu.strip()
        try:
            # Kubernetes-style millicores, for example "500m", are a thousandth
            # of a CPU.
            cpus = float(raw[:-1]) / 1000 if raw.endswith("m") else float(raw)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"Invalid cpu resource: {cpu!r} is not a number of CPUs") from e
    else:
        raise ValueError(f"Invalid cpu resource: {cpu!r} is not a number of CPUs")

    if not math.isfinite(cpus):
        # inf and nan would reach the adapter and raise OverflowError when it
        # converts to nano_cpus or a quota, so they are rejected here with the
        # same error as any other unreadable value.
        raise ValueError(f"Invalid cpu resource: {cpu!r} is not a finite number of CPUs")

    if cpus <= 0:
        raise ValueError(f"Invalid cpu resource: {cpu!r} must be greater than zero")
    return cpus


def _quantity_to_bytes(quantity: str, multiplier: int) -> int:
    """Scale a decimal quantity string to bytes with integer arithmetic.

    Multiplying Decimals would round the product to the caller's context
    precision, so ``1.001G`` could come back as 1000000000 bytes when a caller
    had lowered that precision. The digits are scaled by their own decimal
    places instead, which gives the same answer whatever the context is.
    """
    whole, _, fraction = quantity.partition(".")
    # Redundant zeros carry no value but do count towards the interpreter's
    # integer-conversion digit limit, so they are dropped before converting.
    fraction = fraction.rstrip("0")
    digits = (whole + fraction).lstrip("0") or "0"
    return (int(digits) * multiplier) // 10 ** len(fraction)


def _parse_memory_limit(memory: object) -> int | None:
    """Parse a memory entry into a byte count.

    Fractional quantities are converted with integer arithmetic rather than
    float or Decimal, so ``1.001G`` is exactly 1001000000 bytes whatever the
    caller's Decimal context is.
    """
    if memory is None:
        return None

    if isinstance(memory, bool):
        raise ValueError(f"Invalid memory resource: {memory!r} is not a byte size")

    if isinstance(memory, int):
        limit = memory
    elif isinstance(memory, str):
        match = _MEMORY_QUANTITY_PATTERN.match(memory.strip())
        if match is None:
            raise ValueError(
                f"Invalid memory resource: {memory!r} is not a byte size such as "
                "'2Gi', '10G' or '1024'"
            )
        limit = _quantity_to_bytes(match.group(1), _MEMORY_UNITS[match.group(2) or ""])
    else:
        raise ValueError(f"Invalid memory resource: {memory!r} is not a byte size")

    if limit <= 0:
        raise ValueError(f"Invalid memory resource: {memory!r} must be greater than zero")
    return limit

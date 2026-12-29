# Copyright 2024 The Kubeflow Authors.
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

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from datetime import datetime, timezone
import inspect
import logging
import os
import shlex
import textwrap
import threading
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from kubeflow_trainer_api import models
import requests

from kubeflow.common.utils import validate_python_function
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types

if TYPE_CHECKING:
    from requests import Session


def get_container_devices(
    resources: models.IoK8sApiCoreV1ResourceRequirements | None,
) -> tuple[str, str] | None:
    """
    Get the device type and device count for the given container.
    """

    # If containers resource limits are empty, return Unknown.
    if resources is None or resources.limits is None:
        return None

    # TODO (andreyvelich): We should discuss how to get container device type.
    # Potentially, we can use the trainer.kubeflow.org/device label from the runtime or
    # node types.
    if constants.GPU_LABEL in resources.limits:
        device = constants.GPU_LABEL.split("/")[1]
        device_count = resources.limits[constants.GPU_LABEL].actual_instance
    elif constants.TPU_LABEL in resources.limits:
        device = constants.TPU_LABEL.split("/")[1]
        device_count = resources.limits[constants.TPU_LABEL].actual_instance
    elif any(k.startswith(constants.GPU_MIG_PREFIX) for k in resources.limits):
        mig_keys = [k for k in resources.limits if k.startswith(constants.GPU_MIG_PREFIX)]
        if len(mig_keys) > 1:
            raise ValueError(f"Multiple MIG resource types are not supported yet: {mig_keys}")
        mig_key = mig_keys[0]
        device = mig_key.split("/")[1]
        device_count = resources.limits[mig_key].actual_instance
    elif constants.NPU_LABEL in resources.limits:
        # huawei.com/Ascend910 is the K8s extended resource key for Huawei's Ascend 910 NPU.
        # Unlike GPU/TPU, the suffix ("Ascend910") doesn't generically describe the device
        # type, so we explicitly return "npu" as the device string instead of deriving it
        # from the key.
        device = "npu"
        device_count = resources.limits[constants.NPU_LABEL].actual_instance
    elif constants.CPU_LABEL in resources.limits:
        device = constants.CPU_LABEL
        device_count = resources.limits[constants.CPU_LABEL].actual_instance
    else:
        raise Exception(f"Unknown device type in the container resources: {resources.limits}")
    if device_count is None:
        raise Exception(f"Failed to get device count for resources: {resources.limits}")

    return device, str(device_count)


def get_runtime_trainer_container(
    replicated_jobs: list[models.JobsetV1alpha2ReplicatedJob],
) -> models.IoK8sApiCoreV1Container | None:
    """
    Get the runtime node container from the given replicated jobs.
    """

    for rjob in replicated_jobs:
        if not (rjob.template.spec and rjob.template.spec.template.spec):
            raise Exception(f"Invalid ReplicatedJob template: {rjob}")
        # The ancestor label defines Trainer container in the ReplicatedJobs.
        if not (
            rjob.template.metadata
            and rjob.template.metadata.labels
            and constants.TRAINJOB_ANCESTOR_LABEL in rjob.template.metadata.labels
        ):
            continue

        for container in rjob.template.spec.template.spec.containers:
            if container.name == constants.NODE:
                return container

    return None


def get_runtime_trainer(
    framework: str,
    replicated_jobs: list[models.JobsetV1alpha2ReplicatedJob],
    ml_policy: models.TrainerV1alpha1MLPolicy,
) -> types.RuntimeTrainer:
    """
    Get the RuntimeTrainer object.
    """

    trainer_container = get_runtime_trainer_container(replicated_jobs)

    if not (trainer_container and trainer_container.image):
        raise Exception(f"Runtime doesn't have trainer container {replicated_jobs}")

    trainer = types.RuntimeTrainer(
        trainer_type=(
            types.TrainerType.BUILTIN_TRAINER
            if framework == types.TORCH_TUNE
            else types.TrainerType.CUSTOM_TRAINER
        ),
        framework=framework,
        image=trainer_container.image,
    )

    # Get the container devices.
    if devices := get_container_devices(trainer_container.resources):
        trainer.device, trainer.device_count = devices

    # MPI plugin overrides accelerator count.
    if ml_policy.mpi and ml_policy.mpi.num_proc_per_node:
        trainer.device_count = str(ml_policy.mpi.num_proc_per_node)

    # Multiply accelerator_count by the number of nodes.
    if trainer.device_count.isdigit() and ml_policy.num_nodes:
        trainer.device_count = str(int(trainer.device_count) * ml_policy.num_nodes)

    # Add number of training nodes.
    if ml_policy.num_nodes:
        trainer.num_nodes = ml_policy.num_nodes

    # Set the Trainer entrypoint.
    if framework == types.TORCH_TUNE:
        trainer.set_command(constants.TORCH_TUNE_COMMAND)
    elif ml_policy.torch is not None:
        trainer.set_command(constants.TORCH_COMMAND)
    elif ml_policy.mpi:
        trainer.set_command(constants.MPI_COMMAND)
    else:
        trainer.set_command(constants.DEFAULT_COMMAND)

    return trainer


def get_trainjob_initializer_step(
    pod_name: str,
    pod_spec: models.IoK8sApiCoreV1PodSpec,
    pod_status: models.IoK8sApiCoreV1PodStatus | None,
) -> types.Step:
    """
    Get the TrainJob initializer step from the given Pod name, spec, and status.
    """

    container = next(
        c
        for c in pod_spec.containers
        if c.name in {constants.DATASET_INITIALIZER, constants.MODEL_INITIALIZER}
    )

    step = types.Step(
        name=container.name,
        status=pod_status.phase if pod_status else None,
        pod_name=pod_name,
    )

    if devices := get_container_devices(container.resources):
        step.device, step.device_count = devices

    return step


def get_trainjob_node_step(
    pod_name: str,
    pod_spec: models.IoK8sApiCoreV1PodSpec,
    pod_status: models.IoK8sApiCoreV1PodStatus | None,
    trainjob_runtime: types.Runtime,
    replicated_job_name: str,
    job_index: int,
) -> types.Step:
    """
    Get the TrainJob trainer node step from the given Pod name, spec, and status.
    """

    container = next(c for c in pod_spec.containers if c.name == constants.NODE)

    step = types.Step(
        name=f"{constants.NODE}-{job_index}",
        status=pod_status.phase if pod_status else None,
        pod_name=pod_name,
    )

    if devices := get_container_devices(container.resources):
        step.device, step.device_count = devices

    # For the MPI use-cases, the launcher container is always node-0
    # Thus, we should increase the index for other nodes.
    if (
        trainjob_runtime.trainer.command[0] == "mpirun"
        and replicated_job_name != constants.LAUNCHER
    ):
        # TODO (andreyvelich): We should also override the device_count
        # based on OMPI_MCA_orte_set_default_slots value. Right now, it is hard to do
        # since we inject this env only to the Launcher Pod.
        step.name = f"{constants.NODE}-{job_index + 1}"

    if container.env:
        for env in container.env:
            if (
                env.value
                and env.value.isdigit()
                and env.name == constants.TORCH_ENV_NUM_PROC_PER_NODE
            ):
                step.device_count = env.value

    return step


def get_resources_per_node(
    resources_per_node: dict,
) -> models.IoK8sApiCoreV1ResourceRequirements:
    """
    Get the Trainer resources for the training node from the given dict.
    """

    # Convert only standard resource keys and aliases to lowercase.
    # Extended resources (e.g., "example.com/Custom-NPU") preserve their original case.
    standard_resources = {
        constants.CPU_LABEL,
        "memory",
        "gpu",
        "storage",
        "ephemeral-storage",
    }
    resource_aliases = {"gpu": "nvidia.com/gpu", "storage": "ephemeral-storage"}

    resources = {}
    for k, v in resources_per_node.items():
        key = k.lower() if k.lower() in standard_resources or k.lower().startswith("mig-") else k
        key = resource_aliases.get(key, key)
        resources[key] = models.IoK8sApimachineryPkgApiResourceQuantity(v)

    # Optional alias for MIG: "mig-<profile>" -> "nvidia.com/mig-<profile>"
    # Example: "mig-1g.5gb" -> "nvidia.com/mig-1g.5gb"
    mig_alias_keys = [k for k in resources if k.startswith("mig-")]
    for k in mig_alias_keys:
        resources[f"{constants.GPU_MIG_PREFIX}{k[len('mig-') :]}"] = resources.pop(k)

    mig_keys = [k for k in resources if k.startswith(constants.GPU_MIG_PREFIX)]
    if len(mig_keys) > 1:
        raise ValueError(f"Multiple MIG resource types are not supported: {mig_keys}")
    if mig_keys and "nvidia.com/gpu" in resources:
        raise ValueError(
            f"GPU (nvidia.com/gpu) and MIG ({mig_keys[0]}) cannot be requested together"
        )

    return models.IoK8sApiCoreV1ResourceRequirements(
        requests=resources,
        limits=resources,
    )


def get_script_for_python_packages(
    packages_to_install: list[str],
    pip_index_urls: list[str],
    install_log_file: str = "pip_install.log",
) -> str:
    """
    Get init script to install Python packages from the given pip index URLs.
    """
    # Quote package names and URLs with shlex.quote() to prevent shell injection.
    # Use a bash array so that quotes are interpreted during array initialization;
    # storing shlex-quoted values in a plain string variable breaks because bash
    # does not re-interpret quotes during variable expansion (e.g. packages with
    # extras like 'transformers[torch]' would be passed to pip with literal quotes).
    packages_str = " ".join(shlex.quote(pkg) for pkg in packages_to_install)

    # first url will be the index-url.
    options = [f"--index-url {shlex.quote(pip_index_urls[0])}"]
    options.extend(
        f"--extra-index-url {shlex.quote(extra_index_url)}"
        for extra_index_url in pip_index_urls[1:]
    )
    options_str = " ".join(options)

    header_script = textwrap.dedent(
        """
        if ! [ -x "$(command -v pip)" ]; then
            python -m ensurepip || python -m ensurepip --user || apt-get install python-pip
        fi

        """
    )

    # First try per-user installation, then fall back to system-wide installation.
    # Pip output is captured to a log file and only printed when both attempts fail;
    # on success we emit a single concise confirmation line.
    script_for_python_packages = header_script + textwrap.dedent(
        f"""
        PACKAGES=({packages_str})
        PIP_OPTS=({options_str})
        LOG_FILE="{install_log_file}"
        rm -f "$LOG_FILE"

        if PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install --quiet \\
            --no-warn-script-location "${{PIP_OPTS[@]}}" --user "${{PACKAGES[@]}}" >"$LOG_FILE" 2>&1; then
            echo "Successfully installed Python packages (user): ${{PACKAGES[*]}}"
        elif PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install --quiet \\
            --no-warn-script-location "${{PIP_OPTS[@]}}" "${{PACKAGES[@]}}" >>"$LOG_FILE" 2>&1; then
            echo "Successfully installed Python packages (system-wide): ${{PACKAGES[*]}}"
        else
            echo "ERROR: Failed to install Python packages: ${{PACKAGES[*]}}" >&2
            cat "$LOG_FILE" >&2
            exit 1
        fi

        """
    )

    return script_for_python_packages


def get_command_using_train_func(
    runtime: types.Runtime,
    train_func: Callable,
    train_func_parameters: dict[str, Any] | None,
    pip_index_urls: list[str],
    packages_to_install: list[str] | None,
) -> list[str]:
    """
    Get the Trainer container command from the given training function and parameters.
    """
    # Check if the runtime has a Trainer.
    if not runtime.trainer:
        raise ValueError(f"Runtime must have a trainer: {runtime}")

    # Check if training function is callable.
    validate_python_function(train_func)

    # Extract the function implementation.
    func_code = inspect.getsource(train_func)

    # Extract the file name where the function is defined.
    func_file = os.path.basename(inspect.getfile(train_func))

    # Function might be defined in some indented scope (e.g. in another function).
    # We need to dedent the function code.
    func_code = textwrap.dedent(func_code)

    # Wrap function code to execute it from the file. For example:
    # TODO (andreyvelich): Find a better way to run users' scripts.
    # def train(parameters):
    #   print('Start Training...')
    # train({'lr': 0.01})
    if train_func_parameters is None:
        func_call = f"{train_func.__name__}()"
    else:
        # Always unpack kwargs for training function calls.
        func_call = f"{train_func.__name__}(**{train_func_parameters})"

    # Combine everything into the final code string.
    func_code = f"{func_code}\n{func_call}\n"

    is_mpi = runtime.trainer.command[0] == "mpirun"
    # The default file location for OpenMPI is: /home/mpiuser/<FILE_NAME>.py
    if is_mpi:
        func_file = os.path.join(constants.DEFAULT_MPI_USER_HOME, func_file)
        install_log_file = os.path.join(constants.DEFAULT_MPI_USER_HOME, "pip_install.log")
    else:
        install_log_file = "pip_install.log"

    # Install Python packages if that is required.
    install_packages = ""
    if packages_to_install:
        install_packages = get_script_for_python_packages(
            packages_to_install,
            pip_index_urls,
            install_log_file=install_log_file,
        )

    # Add function code to the Trainer command.
    command = []
    for c in runtime.trainer.command:
        if "{func_file}" in c:
            exec_script = c.format(func_code=func_code, func_file=func_file)
            if install_packages:
                exec_script = install_packages + exec_script
            command.append(exec_script)
        else:
            command.append(c)

    return command


def get_trainer_cr_from_custom_trainer(
    runtime: types.Runtime,
    trainer: types.CustomTrainer | types.CustomTrainerContainer,
) -> models.TrainerV1alpha1Trainer:
    """
    Get the Trainer CR from the custom trainer.

    Args:
        runtime: The runtime configuration.
        trainer: The custom trainer or container configuration.
    """
    trainer_cr = models.TrainerV1alpha1Trainer()

    # Add number of nodes to the Trainer.
    if trainer.num_nodes:
        trainer_cr.num_nodes = trainer.num_nodes

    # Add resources per node to the Trainer.
    if trainer.resources_per_node:
        trainer_cr.resources_per_node = get_resources_per_node(trainer.resources_per_node)

    if isinstance(trainer, types.CustomTrainer):
        # If CustomTrainer is used, generate command from function.
        trainer_cr.command = get_command_using_train_func(
            runtime,
            trainer.func,
            trainer.func_args,
            trainer.pip_index_urls,
            trainer.packages_to_install,
        )

    # Set the TrainJob trainer image if that is set.
    if trainer.image:
        trainer_cr.image = trainer.image

    # Add environment variables to the Trainer.
    if trainer.env:
        trainer_cr.env = [
            models.IoK8sApiCoreV1EnvVar(name=key, value=value) for key, value in trainer.env.items()
        ]

    return trainer_cr


def get_trainer_cr_from_builtin_trainer(
    runtime: types.Runtime,
    trainer: types.BuiltinTrainer,
    initializer: types.Initializer | None = None,
) -> models.TrainerV1alpha1Trainer:
    """
    Get the Trainer CR from the builtin trainer.
    """
    if not isinstance(trainer.config, types.TorchTuneConfig):
        raise ValueError(f"The BuiltinTrainer config is invalid: {trainer.config}")

    trainer_cr = models.TrainerV1alpha1Trainer()

    # Add number of nodes to the Trainer.
    if trainer.config.num_nodes:
        trainer_cr.num_nodes = trainer.config.num_nodes

    # Add resources per node to the Trainer.
    if trainer.config.resources_per_node:
        trainer_cr.resources_per_node = get_resources_per_node(trainer.config.resources_per_node)

    trainer_cr.command = list(runtime.trainer.command)
    # Parse args in the TorchTuneConfig to the Trainer, preparing for the mutation of
    # the torchtune config in the runtime plugin.
    # Ref:https://github.com/kubeflow/trainer/tree/master/proposals/2401-llm-trainer-v2
    trainer_cr.args = get_args_using_torchtune_config(trainer.config, initializer)

    return trainer_cr


def get_args_using_torchtune_config(
    fine_tuning_config: types.TorchTuneConfig,
    initializer: types.Initializer | None = None,
) -> list[str]:
    """
    Get the Trainer args from the TorchTuneConfig.
    """
    args = []

    # Override the dtype if it is provided.
    if fine_tuning_config.dtype:
        if not isinstance(fine_tuning_config.dtype, types.DataType):
            raise ValueError(f"Invalid dtype: {fine_tuning_config.dtype}.")

        args.append(f"dtype={fine_tuning_config.dtype.value}")

    # Override the batch size if it is provided.
    if fine_tuning_config.batch_size:
        args.append(f"batch_size={fine_tuning_config.batch_size}")

    # Override the epochs if it is provided.
    if fine_tuning_config.epochs:
        args.append(f"epochs={fine_tuning_config.epochs}")

    # Override the loss if it is provided.
    if fine_tuning_config.loss:
        if not isinstance(fine_tuning_config.loss, types.Loss):
            raise ValueError(f"Invalid loss: {fine_tuning_config.loss}.")

        args.append(f"loss={fine_tuning_config.loss.value}")

    # Override the data dir or data files if it is provided.
    if isinstance(initializer, types.Initializer) and isinstance(
        initializer.dataset, types.HuggingFaceDatasetInitializer
    ):
        storage_uri = (
            "hf://" + initializer.dataset.storage_uri
            if not initializer.dataset.storage_uri.startswith("hf://")
            else initializer.dataset.storage_uri
        )
        storage_uri_parsed = urlparse(storage_uri)
        parts = storage_uri_parsed.path.strip("/").split("/")
        relative_path = "/".join(parts[1:]) if len(parts) > 1 else "."

        if relative_path != "." and "." in relative_path:
            args.append(f"dataset.data_files={os.path.join(constants.DATASET_PATH, relative_path)}")
        else:
            args.append(f"dataset.data_dir={os.path.join(constants.DATASET_PATH, relative_path)}")

    if fine_tuning_config.peft_config:
        args += get_args_from_peft_config(fine_tuning_config.peft_config)

    if fine_tuning_config.dataset_preprocess_config:
        args += get_args_from_dataset_preprocess_config(
            fine_tuning_config.dataset_preprocess_config
        )

    return args


def get_args_from_peft_config(peft_config: types.LoraConfig) -> list[str]:
    """
    Get the args from the given PEFT config.
    """
    args = []

    if not isinstance(peft_config, types.LoraConfig):
        raise ValueError(f"Invalid PEFT config type: {type(peft_config)}.")

    field_map = {
        "apply_lora_to_mlp": "model.apply_lora_to_mlp",
        "apply_lora_to_output": "model.apply_lora_to_output",
        "lora_rank": "model.lora_rank",
        "lora_alpha": "model.lora_alpha",
        "lora_dropout": "model.lora_dropout",
        "quantize_base": "model.quantize_base",
        "use_dora": "model.use_dora",
    }

    # Override the PEFT fields if they are provided.
    for field, arg_name in field_map.items():
        value = getattr(peft_config, field, None)
        if value is not None:
            args.append(f"{arg_name}={value}")

    # Override the LoRA attention modules if they are provided.
    if peft_config.lora_attn_modules:
        args.append(f"model.lora_attn_modules=[{','.join(peft_config.lora_attn_modules)}]")

    return args


def get_args_from_dataset_preprocess_config(
    dataset_preprocess_config: types.TorchTuneInstructDataset,
) -> list[str]:
    """
    Get the args from the given dataset preprocess config.
    """
    args = []

    if not isinstance(dataset_preprocess_config, types.TorchTuneInstructDataset):
        raise ValueError(
            f"Invalid dataset preprocess config type: {type(dataset_preprocess_config)}."
        )

    # Override the dataset type field in the torchtune config.
    args.append(f"dataset={constants.TORCH_TUNE_INSTRUCT_DATASET}")

    # Override the dataset source field if it is provided.
    if dataset_preprocess_config.source:
        if not isinstance(dataset_preprocess_config.source, types.DataFormat):
            raise ValueError(f"Invalid data format: {dataset_preprocess_config.source}.")

        args.append(f"dataset.source={dataset_preprocess_config.source.value}")

    # Override the split field if it is provided.
    if dataset_preprocess_config.split:
        args.append(f"dataset.split={dataset_preprocess_config.split}")

    # Override the train_on_input field if it is provided.
    if dataset_preprocess_config.train_on_input is not None:
        args.append(f"dataset.train_on_input={dataset_preprocess_config.train_on_input}")

    # Override the new_system_prompt field if it is provided.
    if dataset_preprocess_config.new_system_prompt:
        args.append(f"dataset.new_system_prompt={dataset_preprocess_config.new_system_prompt}")

    # Override the column_map field if it is provided.
    if dataset_preprocess_config.column_map:
        args.append(f"dataset.column_map={dataset_preprocess_config.column_map}")

    return args


def get_optional_initializer_envs(
    initializer: types.BaseInitializer, required_fields: set
) -> list[models.IoK8sApiCoreV1EnvVar]:
    """Get the optional envs from the initializer config"""
    envs = []
    for f in fields(initializer):
        if f.name not in required_fields:
            value = getattr(initializer, f.name)
            if value is not None:
                # Convert list values (like ignore_patterns) to comma-separated strings
                if isinstance(value, list):
                    value = ",".join(str(item) for item in value)
                envs.append(models.IoK8sApiCoreV1EnvVar(name=f.name.upper(), value=value))
    return envs


def get_dataset_initializer(
    dataset: (
        types.HuggingFaceDatasetInitializer
        | types.S3DatasetInitializer
        | types.DataCacheInitializer
    ),
) -> models.TrainerV1alpha1DatasetInitializer:
    """
    Get the TrainJob dataset initializer from the given config.
    """
    if isinstance(dataset, (types.HuggingFaceDatasetInitializer, types.S3DatasetInitializer)):
        return models.TrainerV1alpha1DatasetInitializer(
            storageUri=dataset.storage_uri,
            env=get_optional_initializer_envs(dataset, required_fields={"storage_uri"}),
        )

    elif isinstance(dataset, types.DataCacheInitializer):
        envs = [
            models.IoK8sApiCoreV1EnvVar(name="CLUSTER_SIZE", value=str(dataset.num_data_nodes + 1)),
            models.IoK8sApiCoreV1EnvVar(name="METADATA_LOC", value=dataset.metadata_loc),
        ]

        # Add env vars from optional fields (skip required fields)
        envs += get_optional_initializer_envs(
            dataset, {"storage_uri", "metadata_loc", "num_data_nodes"}
        )

        return models.TrainerV1alpha1DatasetInitializer(
            storageUri=dataset.storage_uri, env=envs if envs else None
        )

    raise ValueError(f"Dataset initializer type is invalid: {type(dataset)}")


def get_model_initializer(
    model: types.HuggingFaceModelInitializer | types.S3ModelInitializer,
) -> models.TrainerV1alpha1ModelInitializer:
    """
    Get the TrainJob model initializer from the given config.
    """
    if isinstance(model, (types.HuggingFaceModelInitializer, types.S3ModelInitializer)):
        return models.TrainerV1alpha1ModelInitializer(
            storageUri=model.storage_uri,
            env=get_optional_initializer_envs(model, required_fields={"storage_uri"}),
        )

    raise ValueError(f"Model initializer type is invalid: {type(model)}")


# ---------------------------------------------------------------------------
# TrainJob status reporting utilities
# ---------------------------------------------------------------------------

_logger = logging.getLogger(__name__)

_ENV_SERVER_URL = "KUBEFLOW_TRAINER_SERVER_URL"
_ENV_CA_CERT = "KUBEFLOW_TRAINER_SERVER_CA_CERT"
_ENV_TOKEN_PATH = "KUBEFLOW_TRAINER_SERVER_TOKEN"

_token_lock = threading.Lock()
_session_lock = threading.Lock()
_last_update_time: float = 0.0
_cached_token: str | None = None
_token_read_time: float = 0.0
_http_session: Session | None = None
_status_cond = threading.Condition()
_pending_status: dict | None = None
_status_worker: threading.Thread | None = None
_exit_send_used: bool = False

_MIN_UPDATE_INTERVAL_SECONDS = 5.0
_STATUS_POLL_SECONDS = 0.5
_TOKEN_CACHE_TTL_SECONDS = 300.0
_MAX_METRICS_COUNT = 256


def _get_status_session() -> Session:
    global _http_session
    with _session_lock:
        if _http_session is None:
            _http_session = requests.Session()
        return _http_session


def _get_cached_token(token_path: str | None) -> str | None:
    global _cached_token, _token_read_time

    now = time.monotonic()
    with _token_lock:
        if _cached_token and (now - _token_read_time) < _TOKEN_CACHE_TTL_SECONDS:
            return _cached_token

        if not token_path or not os.path.exists(token_path):
            return None

        try:
            with open(token_path) as f:
                _cached_token = f.read().strip()
                _token_read_time = now
                return _cached_token
        except OSError as e:
            _logger.warning("Unable to read token from %s: %s", token_path, e)
            return None


def _update_last_time() -> None:
    global _last_update_time
    _last_update_time = time.monotonic()


def update_trainjob_status(
    progress_percent: int | None = None,
    estimated_remaining_seconds: int | None = None,
    metrics: dict[str, float | int | str] | None = None,
) -> bool:
    """Report training progress to Kubeflow Trainer controller.

    Safe to call in any environment. Returns False silently if not running
    inside a Kubeflow TrainJob. Never raises exceptions.

    The update is sent in the background, so this call does not wait for the
    controller. At most 1 update is sent per 5 seconds to avoid overwhelming
    the controller: an update made sooner than that is held, replaced by any
    newer one, and sent when the 5 seconds are over or when the main thread
    exits, whichever comes first. The last update before a normal exit is
    therefore always attempted. It is lost if the process is killed or the
    request fails.

    Environment variables (injected by controller when TrainJobStatus feature gate is enabled):
        - KUBEFLOW_TRAINER_SERVER_URL: HTTPS endpoint URL for status updates
        - KUBEFLOW_TRAINER_SERVER_CA_CERT: Path to CA certificate for TLS verification
        - KUBEFLOW_TRAINER_SERVER_TOKEN: Path to projected service account token

    Args:
        progress_percent: Training completion percentage (0-100).
        estimated_remaining_seconds: ETA in seconds.
        metrics: Dict of metric name -> value. Values are converted to strings.
            Truncated to 256 entries by the SDK to avoid oversized payloads.

    Returns:
        True if the update was accepted for sending, False if not running inside
        a Kubeflow TrainJob. Failures to send are logged, not returned.
    """
    global _pending_status, _status_worker, _exit_send_used

    try:
        if not os.environ.get(_ENV_SERVER_URL):
            return False

        trainer_status: dict = {
            "lastUpdatedTime": datetime.now(timezone.utc).isoformat(),
        }

        if progress_percent is not None:
            trainer_status["progressPercentage"] = max(0, min(100, progress_percent))

        if estimated_remaining_seconds is not None:
            trainer_status["estimatedRemainingSeconds"] = max(0, estimated_remaining_seconds)

        if metrics:
            if len(metrics) > _MAX_METRICS_COUNT:
                _logger.warning(
                    "metrics dict has %d entries, truncating to %d (SDK limit)",
                    len(metrics),
                    _MAX_METRICS_COUNT,
                )
                metrics = dict(list(metrics.items())[:_MAX_METRICS_COUNT])
            trainer_status["metrics"] = [
                {"name": str(k), "value": str(v)} for k, v in metrics.items()
            ]

        main_thread = threading.main_thread()
        if not main_thread.is_alive() and threading.get_ident() == main_thread.ident:
            # Called from an atexit handler, when Python no longer waits for new threads.
            wait = _MIN_UPDATE_INTERVAL_SECONDS - (time.monotonic() - _last_update_time)
            if _exit_send_used and wait > 0:
                time.sleep(wait)
            _exit_send_used = True
            _send_status(trainer_status)
            return True

        with _status_cond:
            _pending_status = trainer_status
            if _status_worker is None or not _status_worker.is_alive():
                # Not a daemon, so the interpreter waits for it to send the last update.
                _status_worker = threading.Thread(
                    target=_run_status_worker, name="kubeflow-trainjob-status", daemon=False
                )
                _status_worker.start()
            _status_cond.notify()
        return True

    except Exception as e:
        _logger.warning("Unexpected error in update_trainjob_status: %s", e)
        return False


def _run_status_worker() -> None:
    """Send the pending update, at most one per throttle window, until the main thread exits."""
    global _pending_status, _status_worker, _exit_send_used

    while True:
        with _status_cond:
            exiting = not threading.main_thread().is_alive()
            wait = _MIN_UPDATE_INTERVAL_SECONDS - (time.monotonic() - _last_update_time)
            # One update may skip the throttle window at exit. Other threads can still report
            # after the main thread has exited, so later ones are throttled as usual.
            skip_wait = exiting and not _exit_send_used
            if _pending_status is None or (wait > 0 and not skip_wait):
                if exiting and _pending_status is None:
                    _status_worker = None
                    return
                # Wake up on a short cadence to notice that the main thread has exited.
                _status_cond.wait(
                    _STATUS_POLL_SECONDS
                    if _pending_status is None
                    else min(wait, _STATUS_POLL_SECONDS)
                )
                continue
            trainer_status, _pending_status = _pending_status, None
            _exit_send_used = exiting
        _send_status(trainer_status)


def _reset_status_after_fork() -> None:
    """Drop what a forked child cannot use: the parent's worker, held locks and connection."""
    global _status_cond, _token_lock, _session_lock
    global _pending_status, _status_worker, _http_session
    _status_cond = threading.Condition()
    _token_lock = threading.Lock()
    _session_lock = threading.Lock()
    _pending_status = None
    _status_worker = None
    _http_session = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_status_after_fork)


def _send_status(trainer_status: dict) -> bool:
    """POST one status update. Never raises."""
    try:
        url = os.environ.get(_ENV_SERVER_URL)
        if not url:
            return False

        ca_file = os.environ.get(_ENV_CA_CERT)
        token = _get_cached_token(os.environ.get(_ENV_TOKEN_PATH))
        if not token:
            _logger.debug("No authentication token available")
            return False

        session = _get_status_session()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        verify: bool | str = True
        if ca_file and os.path.exists(ca_file):
            verify = ca_file

        response = session.post(
            url,
            json={"trainerStatus": trainer_status},
            headers=headers,
            verify=verify,
            timeout=5,
        )

        if response.status_code == 200:
            _update_last_time()
            _logger.debug("Status update sent: %s%%", trainer_status.get("progressPercentage"))
            return True
        else:
            _logger.warning("Status update failed: HTTP %s", response.status_code)
            _logger.debug("Response body: %.500s", response.text)
            return False

    except requests.RequestException as e:
        _logger.warning("Failed to send status update: %s", e)
        return False
    except Exception as e:
        _logger.warning("Unexpected error sending status update: %s", e)
        return False


def get_tpu_num_nodes(num_slices: int, topology: str, chips_per_host: int = 4) -> int:
    """
    Compute the total number of nodes (hosts) required across all TPU slices.

    This utility function assists in configuring multi-slice TPU TrainJobs where the
    user wants to scale their training job across multiple physical TPU slices. It calculates
    the aggregate `num_nodes` based on the slice count and physical TPU topology dimensions.

    Args:
        num_slices: The number of TPU slices.
        topology: The TPU topology string (e.g., "2x2", "2x4", "2x2x2", "2x2x4", "4x4").
        chips_per_host: The number of TPU chips per VM host node. Defaults to 4.
            Note that this depends on the VM type: e.g., ct6e-standard-4t has 4 chips per host,
            and ct6e-standard-8t has 8 chips per host.

    Returns:
        The total number of nodes (hosts) across all slices.

    Raises:
        ValueError: If topology is empty, improperly formatted, or if the total chips
                    in a slice is not evenly divisible by the chips_per_host.
    """
    if num_slices <= 0:
        raise ValueError(f"num_slices must be positive, got: {num_slices}")

    if chips_per_host <= 0:
        raise ValueError(f"chips_per_host must be positive, got: {chips_per_host}")

    if not topology:
        raise ValueError("TPU topology must be specified.")

    # Parse the topology dimensions (e.g. "2x2" or "2x2x2")
    try:
        dims = [int(d) for d in topology.lower().split("x")]
    except ValueError:
        raise ValueError(
            f"Invalid topology format: '{topology}'. Must be formatted as 'AxB' or 'AxBxC' (e.g. '2x2', '2x2x2')."
        ) from None

    if len(dims) not in (2, 3):
        raise ValueError(
            f"Invalid topology format: '{topology}'. Must contain exactly 2 or 3 dimensions (e.g. '2x2', '2x2x2')."
        )

    if any(dim <= 0 for dim in dims):
        raise ValueError(f"TPU topology dimensions must be positive, got: '{topology}'.")

    # Calculate total TPU chips in a single slice
    chips_per_slice = 1
    for dim in dims:
        chips_per_slice *= dim

    # Validate and compute hosts per slice
    if chips_per_slice < chips_per_host:
        hosts_per_slice = 1
    else:
        # Multi-host slice (or full single-host slice) must be cleanly divisible
        if chips_per_slice % chips_per_host != 0:
            raise ValueError(
                f"Total TPU chips in slice ({chips_per_slice}) must be cleanly divisible by chips_per_host ({chips_per_host})."
            )
        hosts_per_slice = chips_per_slice // chips_per_host

    return num_slices * hosts_per_slice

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

"""Unit tests for the KubernetesBackend class in the Kubeflow Trainer SDK.

This module uses pytest and unittest.mock to simulate Kubernetes API interactions.
It tests KubernetesBackend's behavior across job listing, resource creation etc.
"""

import base64
import copy
from dataclasses import asdict
import datetime
import logging
import multiprocessing
import pathlib
import random
import string
from unittest.mock import Mock, patch
import uuid

from kubeflow_trainer_api import models
from kubernetes import client
import pytest

import kubeflow.common.constants as common_constants
from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.test.common import (
    DEFAULT_NAMESPACE,
    FAILED,
    RUNTIME,
    SUCCESS,
    TIMEOUT,
    TestCase,
)
from kubeflow.trainer.backends.kubernetes import workspace as k8s_workspace
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
import kubeflow.trainer.backends.kubernetes.utils as utils
from kubeflow.trainer.constants import constants
from kubeflow.trainer.options import (
    ActiveDeadlineSeconds,
    Annotations,
    ContainerPatch,
    JobSetSpecPatch,
    JobSetTemplatePatch,
    JobSpecPatch,
    JobTemplatePatch,
    Labels,
    Name,
    PodSpecPatch,
    PodTemplatePatch,
    ReplicatedJobPatch,
    RuntimePatch,
    TrainerCommand,
    TrainingRuntimeSpecPatch,
    Workspace,
)
from kubeflow.trainer.types import types
from kubeflow.trainer.workspace import packager
from kubeflow.trainer.workspace.types import WorkspaceError, WorkspaceRef

NOT_FOUND = "not_found"
FORBIDDEN = "forbidden"

# In all tests runtime name is equal to the framework name.
TORCH_RUNTIME = "torch"
TORCH_TUNE_RUNTIME = "torchtune"

# Device count = GPU resources per node (1) × num_nodes (2) = 2
RUNTIME_DEVICES = "2"

FAIL_LOGS = "fail_logs"
LIST_RUNTIMES = "list_runtimes"
BASIC_TRAIN_JOB_NAME = "basic-job"
JOB_WITH_POD_RESTARTS = "job-with-pod-restarts"
TRAIN_JOBS = "trainjobs"
TRAIN_JOB_WITH_BUILT_IN_TRAINER = "train-job-with-built-in-trainer"
TRAIN_JOB_WITH_CUSTOM_TRAINER = "train-job-with-custom-trainer"


# --------------------------
# Fixtures
# --------------------------


def sample_train_func() -> None:
    """Sample training function."""
    print("Hello World")


@pytest.fixture
def kubernetes_backend(request):
    """Provide a KubernetesBackend with mocked Kubernetes APIs."""
    with (
        patch("kubernetes.config.load_kube_config", return_value=None),
        patch(
            "kubernetes.client.CustomObjectsApi",
            return_value=Mock(
                create_namespaced_custom_object=Mock(side_effect=conditional_error_handler),
                patch_namespaced_custom_object=Mock(side_effect=conditional_error_handler),
                delete_namespaced_custom_object=Mock(side_effect=conditional_error_handler),
                get_namespaced_custom_object=Mock(
                    side_effect=get_namespaced_custom_object_response
                ),
                get_cluster_custom_object=Mock(side_effect=get_cluster_custom_object_response),
                list_namespaced_custom_object=Mock(
                    side_effect=list_namespaced_custom_object_response
                ),
                list_cluster_custom_object=Mock(side_effect=list_cluster_custom_object),
            ),
        ),
        patch(
            "kubernetes.client.CoreV1Api",
            return_value=Mock(
                list_namespaced_pod=Mock(side_effect=list_namespaced_pod_response),
                read_namespaced_pod_log=Mock(side_effect=mock_read_namespaced_pod_log),
                list_namespaced_event=Mock(side_effect=mock_list_namespaced_event),
            ),
        ),
    ):
        yield KubernetesBackend(KubernetesBackendConfig())


# --------------------------
# Mock Handlers
# --------------------------


def conditional_error_handler(*args, **kwargs):
    """Raise simulated errors based on resource name."""
    if args[2] == TIMEOUT:
        raise multiprocessing.TimeoutError()
    elif args[2] == RUNTIME:
        raise RuntimeError()


def list_namespaced_pod_response(*args, **kwargs):
    """Return a mock pod list response for the requested TrainJob."""
    label_selector = kwargs.get("label_selector", "")
    pod_list = (
        get_mock_pod_list_with_restarts()
        if JOB_WITH_POD_RESTARTS in label_selector
        else get_mock_pod_list()
    )
    mock_thread = Mock()
    mock_thread.get.return_value = pod_list
    return mock_thread


def get_mock_pod_list():
    """Create a mocked Kubernetes PodList object with pods for different training steps."""
    return models.IoK8sApiCoreV1PodList(
        items=[
            # Dataset initializer pod
            models.IoK8sApiCoreV1Pod(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name="dataset-initializer-pod",
                    namespace=DEFAULT_NAMESPACE,
                    labels={
                        constants.JOBSET_NAME_LABEL: BASIC_TRAIN_JOB_NAME,
                        constants.JOBSET_RJOB_NAME_LABEL: constants.DATASET_INITIALIZER,
                        constants.JOB_INDEX_LABEL: "0",
                    },
                ),
                spec=models.IoK8sApiCoreV1PodSpec(
                    containers=[
                        models.IoK8sApiCoreV1Container(
                            name=constants.DATASET_INITIALIZER,
                            image="dataset-initializer:latest",
                            command=["python", "-m", "dataset_initializer"],
                        )
                    ]
                ),
                status=models.IoK8sApiCoreV1PodStatus(phase="Running"),
            ),
            # Model initializer pod
            models.IoK8sApiCoreV1Pod(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name="model-initializer-pod",
                    namespace=DEFAULT_NAMESPACE,
                    labels={
                        constants.JOBSET_NAME_LABEL: BASIC_TRAIN_JOB_NAME,
                        constants.JOBSET_RJOB_NAME_LABEL: constants.MODEL_INITIALIZER,
                        constants.JOB_INDEX_LABEL: "0",
                    },
                ),
                spec=models.IoK8sApiCoreV1PodSpec(
                    containers=[
                        models.IoK8sApiCoreV1Container(
                            name=constants.MODEL_INITIALIZER,
                            image="model-initializer:latest",
                            command=["python", "-m", "model_initializer"],
                        )
                    ]
                ),
                status=models.IoK8sApiCoreV1PodStatus(phase="Running"),
            ),
            # Training node pod
            models.IoK8sApiCoreV1Pod(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name="node-0-pod",
                    namespace=DEFAULT_NAMESPACE,
                    labels={
                        constants.JOBSET_NAME_LABEL: BASIC_TRAIN_JOB_NAME,
                        constants.JOBSET_RJOB_NAME_LABEL: constants.NODE,
                        constants.JOB_INDEX_LABEL: "0",
                    },
                ),
                spec=models.IoK8sApiCoreV1PodSpec(
                    containers=[
                        models.IoK8sApiCoreV1Container(
                            name=constants.NODE,
                            image="trainer:latest",
                            command=["python", "-m", "trainer"],
                            resources=get_resource_requirements(),
                        )
                    ]
                ),
                status=models.IoK8sApiCoreV1PodStatus(phase="Running"),
            ),
        ]
    )


def get_mock_pod_list_with_restarts() -> models.IoK8sApiCoreV1PodList:
    """Create Pods where newer replacements share the same TrainJob component roles."""
    old_timestamp = datetime.datetime(2025, 6, 1, 10, 0, 0)
    new_timestamp = datetime.datetime(2025, 6, 1, 11, 0, 0)
    old_pods = get_mock_pod_list().items
    node_0_pod = next(
        pod
        for pod in old_pods
        if pod.metadata.labels[constants.JOBSET_RJOB_NAME_LABEL] == constants.NODE
    )
    node_1_pod = copy.deepcopy(node_0_pod)
    node_1_pod.metadata.name = "node-1-pod"
    node_1_pod.metadata.labels[constants.JOB_INDEX_LABEL] = "1"
    old_pods.append(node_1_pod)
    restarted_pods = []

    for old_pod in old_pods:
        old_pod.metadata.creation_timestamp = old_timestamp
        old_pod.metadata.labels[constants.JOBSET_NAME_LABEL] = JOB_WITH_POD_RESTARTS

    dataset_initializer_pod = next(
        pod
        for pod in old_pods
        if pod.metadata.labels[constants.JOBSET_RJOB_NAME_LABEL] == constants.DATASET_INITIALIZER
    )
    dataset_initializer_pod.metadata.creation_timestamp = None

    for old_pod in old_pods:
        restarted_pod = copy.deepcopy(old_pod)
        restarted_pod.metadata.name = f"{old_pod.metadata.name}-restarted"
        restarted_pod.metadata.creation_timestamp = new_timestamp
        restarted_pod.status.phase = constants.POD_PENDING
        restarted_pods.append(restarted_pod)

    return models.IoK8sApiCoreV1PodList(items=[*old_pods, *restarted_pods])


def get_resource_requirements() -> models.IoK8sApiCoreV1ResourceRequirements:
    """Create a mock ResourceRequirements object for testing."""
    return models.IoK8sApiCoreV1ResourceRequirements(
        requests={
            "nvidia.com/gpu": models.IoK8sApimachineryPkgApiResourceQuantity("1"),
            "memory": models.IoK8sApimachineryPkgApiResourceQuantity("2Gi"),
        },
        limits={
            "nvidia.com/gpu": models.IoK8sApimachineryPkgApiResourceQuantity("1"),
            "memory": models.IoK8sApimachineryPkgApiResourceQuantity("4Gi"),
        },
    )


def get_custom_trainer(
    env: list[models.IoK8sApiCoreV1EnvVar] | None = None,
    pip_index_urls: list[str] | None = constants.DEFAULT_PIP_INDEX_URLS,
    packages_to_install: list[str] = ["torch", "numpy"],
    image: str | None = None,
) -> models.TrainerV1alpha1Trainer:
    """
    Get the custom trainer for the TrainJob.
    """
    # Use the same helper as production code to build the pip install script so
    # tests stay in sync with the runtime behavior.
    install_script = utils.get_script_for_python_packages(
        packages_to_install=packages_to_install,
        pip_index_urls=pip_index_urls,
        install_log_file="pip_install.log",
    )

    # Append the embedded training function script that matches EXEC_FUNC_SCRIPT
    # with torchrun as the entrypoint and a fixed lambda for deterministic tests.
    func_script = (
        "\nread -r -d '' SCRIPT << EOM\n\n"
        "def sample_train_func() -> None:\n"
        '    """Sample training function."""\n'
        '    print("Hello World")\n\n'
        "sample_train_func(**{'learning_rate': 0.001, 'batch_size': 32})\n\n"
        'EOM\nprintf "%s" "$SCRIPT" > "backend_test.py"\n'
        'torchrun "backend_test.py"'
    )

    full_command = install_script + func_script

    return models.TrainerV1alpha1Trainer(
        command=[
            "bash",
            "-c",
            full_command,
        ],
        numNodes=2,
        env=env,
        image=image,
    )


def get_custom_trainer_container(
    image: str,
    num_nodes: int,
    resources_per_node: models.IoK8sApiCoreV1ResourceRequirements,
    env: list[models.IoK8sApiCoreV1EnvVar],
) -> models.TrainerV1alpha1Trainer:
    """
    Get the custom trainer container for the TrainJob.
    """

    return models.TrainerV1alpha1Trainer(
        image=image,
        numNodes=num_nodes,
        resourcesPerNode=resources_per_node,
        env=env,
    )


def _build_core_api_mock(
    config_map_data: dict | None = None,
    error: Exception | None = None,
):
    """Helper to construct a CoreV1Api mock for version checks."""

    core_api = Mock()

    if error is not None:
        core_api.read_namespaced_config_map.side_effect = error
    else:
        core_api.read_namespaced_config_map.return_value = Mock(data=config_map_data)

    return core_api


def get_builtin_trainer(
    args: list[str],
) -> models.TrainerV1alpha1Trainer:
    """
    Get the builtin trainer for the TrainJob.
    """
    return models.TrainerV1alpha1Trainer(
        args=args,
        command=["tune", "run"],
        numNodes=2,
    )


def get_train_job(
    runtime_name: str,
    train_job_name: str = BASIC_TRAIN_JOB_NAME,
    train_job_trainer: models.TrainerV1alpha1Trainer | None = None,
    labels: dict[str, str] | None = None,
    annotations: dict[str, str] | None = None,
    runtime_patches: list[models.TrainerV1alpha1RuntimePatch] | None = None,
    runtime_kind: types.RuntimeKind = types.RuntimeKind.TRAINING_RUNTIME,
    active_deadline_seconds: int | None = None,
) -> models.TrainerV1alpha1TrainJob:
    """
    Create a mock TrainJob object with optional trainer configurations.
    """
    train_job = models.TrainerV1alpha1TrainJob(
        apiVersion=constants.API_VERSION,
        kind=constants.TRAINJOB_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=train_job_name,
            labels=labels,
            annotations=annotations,
        ),
        spec=models.TrainerV1alpha1TrainJobSpec(
            runtimeRef=models.TrainerV1alpha1RuntimeRef(
                name=runtime_name,
                kind=runtime_kind.value,
            ),
            trainer=train_job_trainer,
            runtimePatches=runtime_patches,
            activeDeadlineSeconds=active_deadline_seconds,
        ),
    )

    return train_job


def get_cluster_custom_object_response(*args, **kwargs):
    """Return a mocked ClusterTrainingRuntime object."""
    mock_thread = Mock()
    if args[3] == TIMEOUT:
        raise multiprocessing.TimeoutError()
    if args[3] == RUNTIME:
        raise RuntimeError()
    if args[2] == constants.CLUSTER_TRAINING_RUNTIME_PLURAL:
        mock_thread.get.return_value = normalize_model(
            create_cluster_training_runtime(name=args[3]),
            models.TrainerV1alpha1ClusterTrainingRuntime,
        )

    return mock_thread


def get_namespaced_custom_object_response(*args, **kwargs):
    """Return a mocked TrainJob or TrainingRuntime object."""
    mock_thread = Mock()
    if args[2] == TIMEOUT or args[4] == TIMEOUT:
        raise multiprocessing.TimeoutError()
    if args[2] == RUNTIME or args[4] == RUNTIME:
        raise RuntimeError()
    if args[4] == NOT_FOUND:
        raise client.ApiException(status=404)
    if args[4] == FORBIDDEN:
        raise client.ApiException(status=403)
    if args[3] == TRAIN_JOBS:  # TODO: review this.
        mock_thread.get.return_value = add_status(create_train_job(train_job_name=args[4]))
    elif args[3] == constants.TRAINING_RUNTIME_PLURAL:
        # Return a namespaced TrainingRuntime for the requested name.
        mock_thread.get.return_value = normalize_model(
            create_training_runtime(name=args[4]),
            models.TrainerV1alpha1TrainingRuntime,
        )

    return mock_thread


def add_status(
    train_job: models.TrainerV1alpha1TrainJob,
) -> models.TrainerV1alpha1TrainJob:
    """
    Add status information to the train job.
    """
    # Set initial status to Created
    status = models.TrainerV1alpha1TrainJobStatus(
        conditions=[
            models.IoK8sApimachineryPkgApisMetaV1Condition(
                type="Complete",
                status="True",
                lastTransitionTime=datetime.datetime.now(),
                reason="JobCompleted",
                message="Job completed successfully",
            )
        ]
    )
    train_job.status = status
    return train_job


def list_namespaced_custom_object_response(*args, **kwargs):
    """Return a list of mocked TrainJob or TrainingRuntime objects."""
    mock_thread = Mock()
    if args[2] == TIMEOUT:
        raise multiprocessing.TimeoutError()
    if args[2] == RUNTIME:
        raise RuntimeError()
    if args[3] == constants.TRAINJOB_PLURAL:
        items = [
            add_status(create_train_job(train_job_name="basic-job-1")),
            add_status(create_train_job(train_job_name="basic-job-2")),
        ]
        mock_thread.get.return_value = normalize_model(
            models.TrainerV1alpha1TrainJobList(items=items),
            models.TrainerV1alpha1TrainJobList,
        )
    elif args[3] == constants.TRAINING_RUNTIME_PLURAL:
        # Added namespace-scoped runtimes for testing.
        items = [
            create_training_runtime(name="runtime-1"),
            create_training_runtime(name="ns-runtime-2"),
        ]
        mock_thread.get.return_value = normalize_model(
            models.TrainerV1alpha1TrainingRuntimeList(items=items),
            models.TrainerV1alpha1TrainingRuntimeList,
        )

    return mock_thread


def list_cluster_custom_object(*args, **kwargs):
    """Return a generic mocked response for cluster object listing."""
    mock_thread = Mock()
    if args[2] == TIMEOUT:
        raise multiprocessing.TimeoutError()
    if args[2] == RUNTIME:
        raise RuntimeError()
    if args[2] == constants.CLUSTER_TRAINING_RUNTIME_PLURAL:
        items = [
            create_cluster_training_runtime(name="runtime-1"),
            create_cluster_training_runtime(name="runtime-2"),
            create_cluster_training_runtime(name="runtime-3"),
        ]
        mock_thread.get.return_value = normalize_model(
            models.TrainerV1alpha1ClusterTrainingRuntimeList(items=items),
            models.TrainerV1alpha1ClusterTrainingRuntimeList,
        )

    return mock_thread


def mock_read_namespaced_pod_log(*args, **kwargs):
    """Simulate log retrieval from a pod."""
    if kwargs.get("namespace") == FAIL_LOGS:
        raise Exception("Failed to read logs")
    return "test log content"


def mock_list_namespaced_event(*args, **kwargs):
    """Simulate event listing from namespace."""
    namespace = kwargs.get("namespace")

    # Errors occur at call time, not during .get()
    if namespace == TIMEOUT:
        raise multiprocessing.TimeoutError()
    if namespace == RUNTIME:
        raise RuntimeError()

    mock_thread = Mock()
    mock_thread.get.return_value = models.IoK8sApiCoreV1EventList(
        items=[
            models.IoK8sApiCoreV1Event(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name="test-event-1",
                    namespace=DEFAULT_NAMESPACE,
                ),
                involvedObject=models.IoK8sApiCoreV1ObjectReference(
                    kind=constants.TRAINJOB_KIND,
                    name=BASIC_TRAIN_JOB_NAME,
                    namespace=DEFAULT_NAMESPACE,
                ),
                message="TrainJob created successfully",
                reason="Created",
                firstTimestamp=datetime.datetime(2025, 6, 1, 10, 30, 0),
            ),
            models.IoK8sApiCoreV1Event(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name="test-event-2",
                    namespace=DEFAULT_NAMESPACE,
                ),
                involvedObject=models.IoK8sApiCoreV1ObjectReference(
                    kind="Pod",
                    name="node-0-pod",
                    namespace=DEFAULT_NAMESPACE,
                ),
                message="Pod scheduled successfully",
                reason="Scheduled",
                firstTimestamp=datetime.datetime(2025, 6, 1, 10, 31, 0),
            ),
        ]
    )
    return mock_thread


def mock_watch(*args, **kwargs):
    """Simulate watch event"""
    if kwargs.get("timeout_seconds") == 1:
        raise TimeoutError("Watch timeout")

    events = [
        {
            "type": "MODIFIED",
            "object": {
                "metadata": {
                    "name": f"{BASIC_TRAIN_JOB_NAME}-node-0",
                    "labels": {
                        constants.JOBSET_NAME_LABEL: BASIC_TRAIN_JOB_NAME,
                        constants.JOBSET_RJOB_NAME_LABEL: constants.NODE,
                        constants.JOB_INDEX_LABEL: "0",
                    },
                },
                "spec": {"containers": [{"name": constants.NODE}]},
                "status": {"phase": "Running"},
            },
        }
    ]

    return iter(events)


def normalize_model(model_obj, model_class):
    # Simulate real api behavior
    # Converts model to raw dictionary, like a real API response
    # Parses dict and ensures correct model instantiation and type validation
    return model_class.from_dict(model_obj.to_dict())


def make_error_thread(exc_type):
    """Helper: return a mock thread whose .get() raises exc_type when called."""
    t = Mock()
    if exc_type is TIMEOUT:
        t.get.side_effect = multiprocessing.TimeoutError()
    elif exc_type is RUNTIME:
        t.get.side_effect = RuntimeError()
    else:
        # defensive: allow passing an exception class or instance
        if isinstance(exc_type, Exception):
            t.get.side_effect = exc_type
        else:
            t.get.side_effect = exc_type()
    return t


# --------------------------
# Object Creators
# --------------------------


def create_train_job(
    train_job_name: str = random.choice(string.ascii_lowercase) + uuid.uuid4().hex[:11],
    namespace: str = "default",
    image: str = "pytorch/pytorch:latest",
    initializer: types.Initializer | None = None,
    command: list | None = None,
    args: list | None = None,
) -> models.TrainerV1alpha1TrainJob:
    """Create a mock TrainJob object."""
    return models.TrainerV1alpha1TrainJob(
        apiVersion=constants.API_VERSION,
        kind=constants.TRAINJOB_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=train_job_name,
            namespace=namespace,
            creationTimestamp=datetime.datetime(2025, 6, 1, 10, 30, 0),
        ),
        spec=models.TrainerV1alpha1TrainJobSpec(
            runtimeRef=models.TrainerV1alpha1RuntimeRef(
                name=TORCH_RUNTIME, kind=types.RuntimeKind.TRAINING_RUNTIME.value
            ),
            trainer=None,
            initializer=(
                models.TrainerV1alpha1Initializer(
                    dataset=utils.get_dataset_initializer(initializer.dataset),
                    model=utils.get_model_initializer(initializer.model),
                )
                if initializer
                else None
            ),
        ),
    )


def create_cluster_training_runtime(
    name: str,
    namespace: str = "default",
) -> models.TrainerV1alpha1ClusterTrainingRuntime:
    """Create a mock ClusterTrainingRuntime object."""

    return models.TrainerV1alpha1ClusterTrainingRuntime(
        apiVersion=constants.API_VERSION,
        kind=types.RuntimeKind.CLUSTER_TRAINING_RUNTIME.value,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=name,
            namespace=namespace,
            labels={constants.RUNTIME_FRAMEWORK_LABEL: name},
        ),
        spec=models.TrainerV1alpha1TrainingRuntimeSpec(
            mlPolicy=models.TrainerV1alpha1MLPolicy(
                torch={},
                numNodes=2,
            ),
            template=models.TrainerV1alpha1JobSetTemplateSpec(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name=name,
                    namespace=namespace,
                ),
                spec=models.JobsetV1alpha2JobSetSpec(replicatedJobs=[get_replicated_job()]),
            ),
        ),
    )


def create_training_runtime(
    name: str,
    namespace: str = "default",
) -> models.TrainerV1alpha1TrainingRuntime:
    """Create a mock namespaced TrainingRuntime object (not cluster-scoped)."""
    return models.TrainerV1alpha1TrainingRuntime(
        apiVersion=constants.API_VERSION,
        kind=types.RuntimeKind.TRAINING_RUNTIME.value,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=name,
            namespace=namespace,
            labels={constants.RUNTIME_FRAMEWORK_LABEL: name},
        ),
        spec=models.TrainerV1alpha1TrainingRuntimeSpec(
            mlPolicy=models.TrainerV1alpha1MLPolicy(
                torch={},
                numNodes=2,
            ),
            template=models.TrainerV1alpha1JobSetTemplateSpec(
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name=name,
                    namespace=namespace,
                ),
                spec=models.JobsetV1alpha2JobSetSpec(replicatedJobs=[get_replicated_job()]),
            ),
        ),
    )


def get_replicated_job() -> models.JobsetV1alpha2ReplicatedJob:
    return models.JobsetV1alpha2ReplicatedJob(
        name="node",
        replicas=1,
        template=models.IoK8sApiBatchV1JobTemplateSpec(
            metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                labels={"trainer.kubeflow.org/trainjob-ancestor-step": "trainer"}
            ),
            spec=models.IoK8sApiBatchV1JobSpec(
                template=models.IoK8sApiCoreV1PodTemplateSpec(
                    spec=models.IoK8sApiCoreV1PodSpec(containers=[get_container()])
                )
            ),
        ),
    )


def get_container() -> models.IoK8sApiCoreV1Container:
    return models.IoK8sApiCoreV1Container(
        name="node",
        image="example.com/test-runtime",
        command=["echo", "Hello World"],
        resources=get_resource_requirements(),
    )


def create_runtime_type(
    name: str,
    kind: str | None = None,
) -> types.Runtime:
    """Create a mock Runtime object for testing."""
    trainer = types.RuntimeTrainer(
        trainer_type=types.TrainerType.CUSTOM_TRAINER,
        framework=name,
        num_nodes=2,
        device="gpu",
        device_count=RUNTIME_DEVICES,
        image="example.com/test-runtime",
    )
    trainer.set_command(constants.TORCH_COMMAND)

    if kind is None:
        kind = (
            types.RuntimeKind.TRAINING_RUNTIME
            if name in {TORCH_RUNTIME, "runtime-1", "ns-runtime-2"}
            else types.RuntimeKind.CLUSTER_TRAINING_RUNTIME
        )

    return types.Runtime(
        name=name,
        trainer=trainer,
        kind=kind,
    )


def get_train_job_data_type(
    runtime_name: str,
    train_job_name: str,
) -> types.TrainJob:
    """Create a mock TrainJob object with the expected structure for testing."""

    trainer = types.RuntimeTrainer(
        trainer_type=types.TrainerType.CUSTOM_TRAINER,
        framework=runtime_name,
        device="gpu",
        device_count=RUNTIME_DEVICES,
        num_nodes=2,
        image="example.com/test-runtime",
    )

    trainer.set_command(constants.TORCH_COMMAND)
    return types.TrainJob(
        name=train_job_name,
        creation_timestamp=datetime.datetime(2025, 6, 1, 10, 30, 0),
        runtime=types.Runtime(
            name=runtime_name,
            trainer=trainer,
            kind=types.RuntimeKind.TRAINING_RUNTIME,
        ),
        steps=[
            types.Step(
                name="dataset-initializer",
                status="Running",
                pod_name="dataset-initializer-pod",
                device="Unknown",
                device_count="Unknown",
            ),
            types.Step(
                name="model-initializer",
                status="Running",
                pod_name="model-initializer-pod",
                device="Unknown",
                device_count="Unknown",
            ),
            types.Step(
                name="node-0",
                status="Running",
                pod_name="node-0-pod",
                device="gpu",
                device_count="1",
            ),
        ],
        num_nodes=2,
        status="Complete",
    )


def get_train_job_with_restarted_pods_data_type(
    runtime_name: str,
    train_job_name: str,
) -> types.TrainJob:
    """Create the expected TrainJob after newer replacement Pods are selected."""
    train_job = get_train_job_data_type(runtime_name, train_job_name)

    for step in train_job.steps:
        step.pod_name = f"{step.pod_name}-restarted"
        step.status = constants.POD_PENDING

    node_0_step = next(step for step in train_job.steps if step.name == "node-0")
    node_1_step = copy.deepcopy(node_0_step)
    node_1_step.name = "node-1"
    node_1_step.pod_name = "node-1-pod-restarted"
    train_job.steps.append(node_1_step)

    return train_job


def _run_verify_backend_with_core_api(core_api: Mock) -> tuple[list[str], int]:
    """Helper to run verify_backend and capture warning logs."""

    logger_name = "kubeflow.trainer.backends.kubernetes.backend"
    logger_obj = logging.getLogger(logger_name)

    class _ListHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:  # type: ignore[override]
            self.records.append(record)

    handler = _ListHandler()
    logger_obj.addHandler(handler)
    previous_level = logger_obj.level
    logger_obj.setLevel(logging.WARNING)

    try:
        with (
            patch("kubernetes.config.load_kube_config", return_value=None),
            patch("kubeflow.common.utils.is_running_in_k8s", return_value=False),
            patch("kubernetes.client.ApiClient", return_value=Mock()),
            patch("kubernetes.client.CustomObjectsApi", return_value=Mock()),
            patch("kubernetes.client.CoreV1Api", return_value=core_api),
        ):
            KubernetesBackend(KubernetesBackendConfig())
    finally:
        logger_obj.removeHandler(handler)
        logger_obj.setLevel(previous_level)

    messages = [record.getMessage() for record in handler.records]
    call_count = core_api.read_namespaced_config_map.call_count
    return messages, call_count


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="version metadata present",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock({"kubeflow_trainer_version": "1.2.3"}),
                "expect_warning": False,
            },
        ),
        TestCase(
            name="ConfigMap read error logs warning",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock(None, Exception("ConfigMap not found")),
                "expect_warning": True,
                "must_contain": [
                    "Trainer control-plane version info is not available",
                    "kubeflow-trainer-public",
                    "ConfigMap not found",
                    "KUBEFLOW_SYSTEM_NAMESPACE",
                ],
            },
        ),
        TestCase(
            name="uses KUBEFLOW_SYSTEM_NAMESPACE when set",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock({"kubeflow_trainer_version": "1.0.0"}),
                "env_vars": {
                    common_constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR: "custom-system-ns",
                },
                "expected_namespace": "custom-system-ns",
            },
        ),
    ],
)
def test_verify_backend(test_case, monkeypatch):
    """Test KubernetesBackend.verify_backend across version metadata scenarios."""

    print("Executing test:", test_case.name)

    for key, value in test_case.config.get("env_vars", {}).items():
        monkeypatch.setenv(key, value)

    core_api: Mock = test_case.config["core_api"]
    expect_warning: bool = test_case.config.get("expect_warning", False)
    must_contain: list[str] = test_case.config.get("must_contain", [])
    expected_namespace: str | None = test_case.config.get("expected_namespace")

    warnings, call_count = _run_verify_backend_with_core_api(core_api)
    combined = "\n".join(warnings)

    assert call_count >= 1

    if expected_namespace:
        core_api.read_namespaced_config_map.assert_called_with(
            name="kubeflow-trainer-public",
            namespace=expected_namespace,
        )

    if expect_warning:
        assert warnings, "Expected warning logs but found none"
        for text in must_contain:
            assert text in combined
    else:
        assert "Trainer control-plane version info is not available" not in combined

    print("test execution complete")


# --------------------------
# Tests
# --------------------------


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": TORCH_RUNTIME},
            expected_output=create_runtime_type(
                name=TORCH_RUNTIME,
            ),
        ),
        TestCase(
            name="prefer namespaced TrainingRuntime when both TrainingRuntime and ClusterTrainingRuntime exist",
            expected_status=SUCCESS,
            config={"name": "runtime-1"},
            expected_output=create_runtime_type(
                name="runtime-1",
                kind=types.RuntimeKind.TRAINING_RUNTIME,
            ),
        ),
        TestCase(
            name="timeout error when getting runtime",
            expected_status=FAILED,
            config={"name": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when getting runtime",
            expected_status=FAILED,
            config={"name": RUNTIME},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="404 error (not found) when getting namespaced runtime -> fallback to cluster",
            expected_status=SUCCESS,
            config={"name": NOT_FOUND},
            expected_output=create_runtime_type(
                name=NOT_FOUND,
            ),
        ),
        TestCase(
            name="403 error (forbidden) when getting namespaced runtime -> raise RuntimeError",
            expected_status=FAILED,
            config={"name": FORBIDDEN},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_runtime(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_runtime with basic success path."""
    print("Executing test:", test_case.name)
    try:
        runtime = kubernetes_backend.get_runtime(**test_case.config)

        assert test_case.expected_status == SUCCESS
        assert isinstance(runtime, types.Runtime)
        assert asdict(runtime) == asdict(test_case.expected_output)

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        # happy path: both namespace + cluster succeed -> full set
        # skip runtime-1 cluster runtime to test deduplication logic
        # (same runtime in both namespace and cluster should only be returned once, with namespace scope)
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": LIST_RUNTIMES},
            expected_output=[
                create_runtime_type(name="runtime-1"),
                create_runtime_type(name="ns-runtime-2"),
                create_runtime_type(name="runtime-2"),
                create_runtime_type(name="runtime-3"),
            ],
        ),
        # namespace retrieval fails (timeout) -> expect TimeoutError (raised immediately)
        TestCase(
            name="namespace fails but cluster succeeds",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": LIST_RUNTIMES},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="namespace 404 but cluster succeeds",
            expected_status=SUCCESS,
            config={
                "namespace_error": client.ApiException(status=404),
                "name": LIST_RUNTIMES,
            },
            expected_output=[
                types.Runtime(
                    name="runtime-1",
                    trainer=create_runtime_type(name="runtime-1").trainer,
                    kind=types.RuntimeKind.CLUSTER_TRAINING_RUNTIME,
                ),
                create_runtime_type(name="runtime-2"),
                create_runtime_type(name="runtime-3"),
            ],
        ),
        # cluster retrieval fails (timeout) -> expect TimeoutError (raised immediately)
        TestCase(
            name="cluster fails but namespace succeeds",
            expected_status=FAILED,
            config={
                "namespace": DEFAULT_NAMESPACE,
                "name": LIST_RUNTIMES,
                "cluster_error": TIMEOUT,
            },
            expected_error=TimeoutError,
        ),
        # both fail with timeout -> expect TimeoutError (namespace raises first)
        TestCase(
            name="both fail with timeout",
            expected_status=FAILED,
            config={"namespace_error": TIMEOUT, "name": LIST_RUNTIMES, "cluster_error": TIMEOUT},
            expected_error=TimeoutError,
        ),
        # both fail with other errors -> expect RuntimeError (namespace raises first)
        TestCase(
            name="both fail with runtime error",
            expected_status=FAILED,
            config={"namespace_error": RUNTIME, "name": LIST_RUNTIMES, "cluster_error": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_list_runtimes(kubernetes_backend, test_case):
    """Test KubernetesBackend.list_runtimes with both success and error scenarios."""
    print("Executing test:", test_case.name)

    # --- Prepare namespace behavior ---
    ns_cfg = test_case.config.get(
        "namespace_error", test_case.config.get("namespace", DEFAULT_NAMESPACE)
    )

    # If tests passed a sentinel (TIMEOUT or RUNTIME) in `namespace`, don't set the backend
    # namespace to that sentinel (that causes the fixture helper to raise at call time).
    # Instead, keep a real namespace and inject a thread whose .get() raises as desired.
    if ns_cfg in {TIMEOUT, RUNTIME} or isinstance(ns_cfg, Exception):
        # keep a safe namespace for API call signatures
        kubernetes_backend.namespace = DEFAULT_NAMESPACE
        # inject mock thread that will raise on .get()
        kubernetes_backend.custom_api.list_namespaced_custom_object = Mock(
            return_value=make_error_thread(ns_cfg)
        )
    else:
        kubernetes_backend.namespace = ns_cfg

    # --- Prepare cluster behavior if test requests cluster_error ---
    if "cluster_error" in test_case.config:
        cluster_err = test_case.config["cluster_error"]
        kubernetes_backend.custom_api.list_cluster_custom_object = Mock(
            return_value=make_error_thread(cluster_err)
        )

    # Existing small compatibility hook: allow callers to set attributes on backend if needed
    if "cluster_runtimes" in test_case.config:
        # optional: let tests override cluster runtime list by assigning a mock thread
        mock_thread = Mock()
        mock_thread.get.return_value = test_case.config["cluster_runtimes"]
        kubernetes_backend.custom_api.list_cluster_custom_object = Mock(return_value=mock_thread)

    # --- Run assertion according to expected_status ---
    if test_case.expected_status == SUCCESS:
        runtimes = kubernetes_backend.list_runtimes()
        assert isinstance(runtimes, list)
        assert all(isinstance(r, types.Runtime) for r in runtimes)
        # Compare as dicts for stable ordering and equality semantics
        assert [asdict(r) for r in runtimes] == [asdict(r) for r in test_case.expected_output]
    else:
        with pytest.raises(test_case.expected_error):
            kubernetes_backend.list_runtimes()
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with custom trainer runtime",
            expected_status=SUCCESS,
            config={
                "runtime": create_runtime_type(
                    name=TORCH_RUNTIME,
                )
            },
        ),
        TestCase(
            name="value error with builtin trainer runtime",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name="torchtune-runtime",
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.BUILTIN_TRAINER,
                        framework="torchtune",
                        num_nodes=1,
                        device="cpu",
                        device_count="1",
                        image="example.com/image",
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                )
            },
            expected_error=ValueError,
        ),
    ],
)
def test_get_runtime_packages(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_runtime_packages with basic success path."""
    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        # get_runtime_packages runs a TrainJob and streams its logs; it does not
        # return a value, so a successful call completes without raising.
        assert kubernetes_backend.get_runtime_packages(**test_case.config) is None
    else:
        with pytest.raises(test_case.expected_error):
            kubernetes_backend.get_runtime_packages(**test_case.config)

    if test_case.expected_status == SUCCESS:
        kubernetes_backend.custom_api.delete_namespaced_custom_object.assert_called_once()
    else:
        kubernetes_backend.custom_api.delete_namespaced_custom_object.assert_not_called()

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={},
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
            ),
        ),
        TestCase(
            name="prefer namespaced TrainingRuntime when only namespaced TrainingRuntime exists",
            expected_status=SUCCESS,
            config={"runtime": "runtime-1"},
            expected_output=get_train_job(
                runtime_name="runtime-1",
                train_job_name=BASIC_TRAIN_JOB_NAME,
                runtime_kind=types.RuntimeKind.TRAINING_RUNTIME,
            ),
        ),
        TestCase(
            name="valid flow with built in trainer",
            expected_status=SUCCESS,
            config={
                "trainer": types.BuiltinTrainer(
                    config=types.TorchTuneConfig(
                        num_nodes=2,
                        batch_size=2,
                        epochs=2,
                        loss=types.Loss.CEWithChunkedOutputLoss,
                    )
                ),
                "runtime": TORCH_TUNE_RUNTIME,
            },
            expected_output=get_train_job(
                runtime_name=TORCH_TUNE_RUNTIME,
                train_job_name=TRAIN_JOB_WITH_BUILT_IN_TRAINER,
                train_job_trainer=get_builtin_trainer(
                    args=[
                        "batch_size=2",
                        "epochs=2",
                        "loss=torchtune.modules.loss.CEWithChunkedOutputLoss",
                    ],
                ),
            ),
        ),
        TestCase(
            name="valid flow with built in trainer and lora config",
            expected_status=SUCCESS,
            config={
                "trainer": types.BuiltinTrainer(
                    config=types.TorchTuneConfig(
                        num_nodes=2,
                        peft_config=types.LoraConfig(
                            apply_lora_to_mlp=True,
                            lora_rank=8,
                            lora_alpha=16,
                            lora_dropout=0.1,
                        ),
                    ),
                ),
                "runtime": TORCH_TUNE_RUNTIME,
            },
            expected_output=get_train_job(
                runtime_name=TORCH_TUNE_RUNTIME,
                train_job_name=TRAIN_JOB_WITH_BUILT_IN_TRAINER,
                train_job_trainer=get_builtin_trainer(
                    args=[
                        "model.apply_lora_to_mlp=True",
                        "model.lora_rank=8",
                        "model.lora_alpha=16",
                        "model.lora_dropout=0.1",
                        "model.lora_attn_modules=[q_proj,v_proj,output_proj]",
                    ],
                ),
            ),
        ),
        TestCase(
            name="valid flow with custom trainer",
            expected_status=SUCCESS,
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func,
                    func_args={"learning_rate": 0.001, "batch_size": 32},
                    packages_to_install=["torch", "numpy"],
                    pip_index_urls=constants.DEFAULT_PIP_INDEX_URLS,
                    num_nodes=2,
                )
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=TRAIN_JOB_WITH_CUSTOM_TRAINER,
                train_job_trainer=get_custom_trainer(
                    pip_index_urls=constants.DEFAULT_PIP_INDEX_URLS,
                    packages_to_install=["torch", "numpy"],
                ),
            ),
        ),
        TestCase(
            name="valid flow with custom trainer that has env and image",
            expected_status=SUCCESS,
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func,
                    func_args={"learning_rate": 0.001, "batch_size": 32},
                    packages_to_install=["torch", "numpy"],
                    pip_index_urls=constants.DEFAULT_PIP_INDEX_URLS,
                    num_nodes=2,
                    env={
                        "TEST_ENV": "test_value",
                        "ANOTHER_ENV": "another_value",
                    },
                    image="my-custom-image",
                )
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=TRAIN_JOB_WITH_CUSTOM_TRAINER,
                train_job_trainer=get_custom_trainer(
                    env=[
                        models.IoK8sApiCoreV1EnvVar(name="TEST_ENV", value="test_value"),
                        models.IoK8sApiCoreV1EnvVar(name="ANOTHER_ENV", value="another_value"),
                    ],
                    pip_index_urls=constants.DEFAULT_PIP_INDEX_URLS,
                    packages_to_install=["torch", "numpy"],
                    image="my-custom-image",
                ),
            ),
        ),
        TestCase(
            name="valid flow with custom trainer container",
            expected_status=SUCCESS,
            config={
                "trainer": types.CustomTrainerContainer(
                    image="example.com/my-image",
                    num_nodes=2,
                    resources_per_node={"cpu": 5, "gpu": 3},
                    env={
                        "TEST_ENV": "test_value",
                        "ANOTHER_ENV": "another_value",
                    },
                )
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=TRAIN_JOB_WITH_CUSTOM_TRAINER,
                train_job_trainer=get_custom_trainer_container(
                    image="example.com/my-image",
                    num_nodes=2,
                    resources_per_node=models.IoK8sApiCoreV1ResourceRequirements(
                        requests={
                            "cpu": models.IoK8sApimachineryPkgApiResourceQuantity(5),
                            "nvidia.com/gpu": models.IoK8sApimachineryPkgApiResourceQuantity(3),
                        },
                        limits={
                            "cpu": models.IoK8sApimachineryPkgApiResourceQuantity(5),
                            "nvidia.com/gpu": models.IoK8sApimachineryPkgApiResourceQuantity(3),
                        },
                    ),
                    env=[
                        models.IoK8sApiCoreV1EnvVar(name="TEST_ENV", value="test_value"),
                        models.IoK8sApiCoreV1EnvVar(name="ANOTHER_ENV", value="another_value"),
                    ],
                ),
            ),
        ),
        TestCase(
            name="timeout error when deleting job",
            expected_status=FAILED,
            config={
                "namespace": TIMEOUT,
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when deleting job",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="value error when runtime doesn't support CustomTrainer",
            expected_status=FAILED,
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func,
                    num_nodes=2,
                ),
                "runtime": TORCH_TUNE_RUNTIME,
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="train with metadata labels and annotations",
            expected_status=SUCCESS,
            config={
                "options": [
                    Labels({"team": "ml-platform"}),
                    Annotations({"created-by": "sdk"}),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                labels={"team": "ml-platform"},
                annotations={"created-by": "sdk"},
            ),
        ),
        TestCase(
            name="train with runtime patches",
            expected_status=SUCCESS,
            config={
                "options": [
                    RuntimePatch(
                        training_runtime_spec=TrainingRuntimeSpecPatch(
                            template=JobSetTemplatePatch(
                                spec=JobSetSpecPatch(
                                    replicated_jobs=[
                                        ReplicatedJobPatch(
                                            name="node",
                                            template=JobTemplatePatch(
                                                spec=JobSpecPatch(
                                                    template=PodTemplatePatch(
                                                        spec=PodSpecPatch(
                                                            node_selector={"node-type": "gpu-a100"},
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ],
                                ),
                            ),
                        ),
                    ),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                runtime_patches=[
                    models.TrainerV1alpha1RuntimePatch(
                        manager="trainer.kubeflow.org/kubeflow-sdk",
                        training_runtime_spec=models.TrainerV1alpha1TrainingRuntimeSpecPatch(
                            template=models.TrainerV1alpha1JobSetTemplatePatch(
                                spec=models.TrainerV1alpha1JobSetSpecPatch(
                                    replicated_jobs=[
                                        models.TrainerV1alpha1ReplicatedJobPatch(
                                            name="node",
                                            template=models.TrainerV1alpha1JobTemplatePatch(
                                                spec=models.TrainerV1alpha1JobSpecPatch(
                                                    template=models.TrainerV1alpha1PodTemplatePatch(
                                                        spec=models.TrainerV1alpha1PodSpecPatch(
                                                            node_selector={"node-type": "gpu-a100"},
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ],
                                ),
                            ),
                        ),
                    ),
                ],
            ),
        ),
        TestCase(
            name="train with scheduler_name and resource_claims in runtime patch",
            expected_status=SUCCESS,
            config={
                "runtime": TORCH_RUNTIME,
                "options": [
                    RuntimePatch(
                        training_runtime_spec=TrainingRuntimeSpecPatch(
                            template=JobSetTemplatePatch(
                                spec=JobSetSpecPatch(
                                    replicated_jobs=[
                                        ReplicatedJobPatch(
                                            name="node",
                                            template=JobTemplatePatch(
                                                spec=JobSpecPatch(
                                                    template=PodTemplatePatch(
                                                        spec=PodSpecPatch(
                                                            scheduler_name="volcano",
                                                            resource_claims=[
                                                                {
                                                                    "name": "gpu",
                                                                    "resourceClaimTemplateName": "gpu-template",
                                                                }
                                                            ],
                                                            containers=[
                                                                ContainerPatch(
                                                                    name="node",
                                                                    resources={
                                                                        "claims": [{"name": "gpu"}]
                                                                    },
                                                                )
                                                            ],
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ],
                                ),
                            ),
                        ),
                    ),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                runtime_patches=[
                    models.TrainerV1alpha1RuntimePatch(
                        manager="trainer.kubeflow.org/kubeflow-sdk",
                        training_runtime_spec=models.TrainerV1alpha1TrainingRuntimeSpecPatch(
                            template=models.TrainerV1alpha1JobSetTemplatePatch(
                                spec=models.TrainerV1alpha1JobSetSpecPatch(
                                    replicated_jobs=[
                                        models.TrainerV1alpha1ReplicatedJobPatch(
                                            name="node",
                                            template=models.TrainerV1alpha1JobTemplatePatch(
                                                spec=models.TrainerV1alpha1JobSpecPatch(
                                                    template=models.TrainerV1alpha1PodTemplatePatch(
                                                        spec=models.TrainerV1alpha1PodSpecPatch(
                                                            scheduler_name="volcano",
                                                            resource_claims=[
                                                                models.IoK8sApiCoreV1PodResourceClaim(
                                                                    name="gpu",
                                                                    resource_claim_template_name="gpu-template",
                                                                )
                                                            ],
                                                            containers=[
                                                                models.TrainerV1alpha1ContainerPatch(
                                                                    name="node",
                                                                    resources=models.IoK8sApiCoreV1ResourceRequirements(
                                                                        claims=[
                                                                            models.IoK8sApiCoreV1ResourceClaim(
                                                                                name="gpu"
                                                                            )
                                                                        ]
                                                                    ),
                                                                )
                                                            ],
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ],
                                ),
                            ),
                        ),
                    ),
                ],
            ),
        ),
        TestCase(
            name="train with active deadline seconds",
            expected_status=SUCCESS,
            config={
                "options": [
                    ActiveDeadlineSeconds(seconds=3600),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                active_deadline_seconds=3600,
            ),
        ),
        TestCase(
            name="train with active deadline seconds and labels",
            expected_status=SUCCESS,
            config={
                "options": [
                    ActiveDeadlineSeconds(seconds=600),
                    Labels({"team": "ml-platform"}),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                active_deadline_seconds=600,
                labels={"team": "ml-platform"},
            ),
        ),
        TestCase(
            name="train with metadata labels and runtime patches",
            expected_status=SUCCESS,
            config={
                "options": [
                    Labels({"owner": "ml-team"}),
                    Annotations({"description": "Fine-tuning job"}),
                    RuntimePatch(
                        training_runtime_spec=TrainingRuntimeSpecPatch(
                            template=JobSetTemplatePatch(
                                metadata={
                                    "labels": {
                                        "app": "training",
                                    },
                                },
                            ),
                        ),
                    ),
                ],
            },
            expected_output=get_train_job(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
                labels={"owner": "ml-team"},
                annotations={"description": "Fine-tuning job"},
                runtime_patches=[
                    models.TrainerV1alpha1RuntimePatch(
                        manager="trainer.kubeflow.org/kubeflow-sdk",
                        training_runtime_spec=models.TrainerV1alpha1TrainingRuntimeSpecPatch(
                            template=models.TrainerV1alpha1JobSetTemplatePatch(
                                metadata={
                                    "labels": {
                                        "app": "training",
                                    },
                                },
                            ),
                        ),
                    ),
                ],
            ),
        ),
    ],
)
def test_train(kubernetes_backend, test_case):
    """Test KubernetesBackend.train with basic success path."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        runtime = kubernetes_backend.get_runtime(test_case.config.get("runtime", TORCH_RUNTIME))

        options = test_case.config.get("options", [])

        train_job_name = kubernetes_backend.train(
            runtime=runtime,
            trainer=test_case.config.get("trainer", None),
            options=options,
        )

        assert test_case.expected_status == SUCCESS

        # This is to get around the fact that the train job name is dynamically generated
        # In the future name generation may be more deterministic, and we can revisit this approach
        expected_output = test_case.expected_output
        expected_output.metadata.name = train_job_name

        kubernetes_backend.custom_api.create_namespaced_custom_object.assert_called_with(
            constants.GROUP,
            constants.VERSION,
            DEFAULT_NAMESPACE,
            constants.TRAINJOB_PLURAL,
            expected_output.to_dict(),
        )

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": BASIC_TRAIN_JOB_NAME},
            expected_output=get_train_job_data_type(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
            ),
        ),
        TestCase(
            name="returns only the newest Pod for each TrainJob component",
            expected_status=SUCCESS,
            config={"name": JOB_WITH_POD_RESTARTS},
            expected_output=get_train_job_with_restarted_pods_data_type(
                runtime_name=TORCH_RUNTIME,
                train_job_name=JOB_WITH_POD_RESTARTS,
            ),
        ),
        TestCase(
            name="timeout error when getting job",
            expected_status=FAILED,
            config={"name": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when getting job",
            expected_status=FAILED,
            config={"name": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_job with basic success path."""
    print("Executing test:", test_case.name)
    try:
        job = kubernetes_backend.get_job(**test_case.config)

        assert test_case.expected_status == SUCCESS
        assert asdict(job) == asdict(test_case.expected_output)

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={},
            expected_output=[
                get_train_job_data_type(
                    runtime_name=TORCH_RUNTIME,
                    train_job_name="basic-job-1",
                ),
                get_train_job_data_type(
                    runtime_name=TORCH_RUNTIME,
                    train_job_name="basic-job-2",
                ),
            ],
        ),
        TestCase(
            name="timeout error when listing jobs",
            expected_status=FAILED,
            config={"namespace": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when listing jobs",
            expected_status=FAILED,
            config={"namespace": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_list_jobs(kubernetes_backend, test_case):
    """Test KubernetesBackend.list_jobs with basic success path."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        jobs = kubernetes_backend.list_jobs()

        assert test_case.expected_status == SUCCESS
        assert isinstance(jobs, list)
        assert len(jobs) == 2
        assert [asdict(j) for j in jobs] == [asdict(r) for r in test_case.expected_output]

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": BASIC_TRAIN_JOB_NAME},
            expected_output=["test log content"],
        ),
        TestCase(
            name="runtime error when getting logs",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "namespace": FAIL_LOGS},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_job_logs(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_job_logs with basic success path."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        logs = kubernetes_backend.get_job_logs(test_case.config.get("name"))
        # Convert iterator to list for comparison.
        logs_list = list(logs)
        assert test_case.expected_status == SUCCESS
        assert logs_list == test_case.expected_output
    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="wait for complete status (default)",
            expected_status=SUCCESS,
            config={"name": BASIC_TRAIN_JOB_NAME},
            expected_output=get_train_job_data_type(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
            ),
        ),
        TestCase(
            name="wait for multiple statuses",
            expected_status=SUCCESS,
            config={
                "name": BASIC_TRAIN_JOB_NAME,
                "status": {constants.TRAINJOB_RUNNING, constants.TRAINJOB_COMPLETE},
            },
            expected_output=get_train_job_data_type(
                runtime_name=TORCH_RUNTIME,
                train_job_name=BASIC_TRAIN_JOB_NAME,
            ),
        ),
        TestCase(
            name="invalid status set error",
            expected_status=FAILED,
            config={
                "name": BASIC_TRAIN_JOB_NAME,
                "status": {"InvalidStatus"},
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="polling interval is more than timeout error",
            expected_status=FAILED,
            config={
                "name": BASIC_TRAIN_JOB_NAME,
                "timeout": 1,
                "polling_interval": 2,
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="job failed when not expected",
            expected_status=FAILED,
            config={
                "name": "failed-job",
                "status": {constants.TRAINJOB_RUNNING},
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout error to wait for failed status",
            expected_status=FAILED,
            config={
                "name": BASIC_TRAIN_JOB_NAME,
                "status": {constants.TRAINJOB_FAILED},
                "polling_interval": 1,
                "timeout": 2,
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="polling_interval equal to timeout raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": 10},
            expected_error=ValueError,
        ),
        TestCase(
            name="zero polling_interval raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="negative polling_interval raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": -1},
            expected_error=ValueError,
        ),
    ],
)
def test_wait_for_job_status(kubernetes_backend, test_case):
    """Test KubernetesBackend.wait_for_job_status with various scenarios."""
    print("Executing test:", test_case.name)

    original_get_job = kubernetes_backend.get_job

    # TrainJob has unexpected failed status.
    def mock_get_job(name):
        job = original_get_job(name)
        if test_case.config.get("name") == "failed-job":
            job.status = constants.TRAINJOB_FAILED
        return job

    kubernetes_backend.get_job = mock_get_job

    try:
        job = kubernetes_backend.wait_for_job_status(**test_case.config)

        assert test_case.expected_status == SUCCESS
        assert isinstance(job, types.TrainJob)
        # Job status should be in the expected set.
        assert job.status in test_case.config.get("status", {constants.TRAINJOB_COMPLETE})

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": BASIC_TRAIN_JOB_NAME},
            expected_output=None,
        ),
        TestCase(
            name="timeout error when deleting job",
            expected_status=FAILED,
            config={"namespace": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when deleting job",
            expected_status=FAILED,
            config={"namespace": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_delete_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.delete_job with basic success path."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        kubernetes_backend.delete_job(test_case.config.get("name"))
        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get job events with valid trainjob",
            expected_status=SUCCESS,
            config={"name": BASIC_TRAIN_JOB_NAME},
            expected_output=[
                types.Event(
                    involved_object_kind=constants.TRAINJOB_KIND,
                    involved_object_name=BASIC_TRAIN_JOB_NAME,
                    message="TrainJob created successfully",
                    reason="Created",
                    event_time=datetime.datetime(2025, 6, 1, 10, 30, 0),
                ),
                types.Event(
                    involved_object_kind="Pod",
                    involved_object_name="node-0-pod",
                    message="Pod scheduled successfully",
                    reason="Scheduled",
                    event_time=datetime.datetime(2025, 6, 1, 10, 31, 0),
                ),
            ],
        ),
        TestCase(
            name="timeout error when getting job events",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": BASIC_TRAIN_JOB_NAME},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when getting job events",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "name": BASIC_TRAIN_JOB_NAME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_job_events(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_job_events with various scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        events = kubernetes_backend.get_job_events(test_case.config.get("name"))

        assert test_case.expected_status == SUCCESS
        assert isinstance(events, list)
        assert len(events) == len(test_case.expected_output)
        assert [asdict(e) for e in events] == [asdict(e) for e in test_case.expected_output]

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


# --------------------------
# Workspace
# --------------------------

WORKSPACE_JOB = "workspace-job"
WORKSPACE_JOB_UID = "8f9b3c1e-2d4a-4e5f-9a6b-7c8d9e0f1a2b"
WORKSPACE_CONFIG_MAP = f"{WORKSPACE_JOB}-workspace-a1b2c"
SDK_MANAGER = constants.RUNTIME_PATCH_MANAGER


def workspace_project(root: pathlib.Path) -> pathlib.Path:
    """Write a small local project with a module and a config file."""
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "params.yaml").write_text("lr: 0.1\n")
    (root / "helpers.py").write_text("def scaled_lr(lr, n):\n    return lr * n\n")
    return root


def mpi_runtime() -> types.Runtime:
    runtime = create_runtime_type(name="deepspeed")
    runtime.trainer.set_command(constants.MPI_COMMAND)
    return runtime


def workspace_mount_patch(rjob_names: list[str], config_map_name: str) -> dict:
    """The SDK runtime patch that mounts the snapshot ConfigMap on ``rjob_names``."""
    return {
        "manager": SDK_MANAGER,
        "trainingRuntimeSpec": {
            "template": {
                "spec": {
                    "replicatedJobs": [
                        {
                            "name": rjob,
                            "template": {
                                "spec": {
                                    "template": {
                                        "spec": {
                                            "volumes": [
                                                {
                                                    "name": "kubeflow-workspace",
                                                    "configMap": {
                                                        "name": config_map_name,
                                                        "items": [
                                                            {
                                                                "key": "workspace.tar.gz",
                                                                "path": "workspace.tar.gz",
                                                            }
                                                        ],
                                                        "defaultMode": 0o444,
                                                    },
                                                }
                                            ],
                                            "containers": [
                                                {
                                                    "name": "node",
                                                    "volumeMounts": [
                                                        {
                                                            "name": "kubeflow-workspace",
                                                            "mountPath": "/workspace/.snapshot",
                                                            "readOnly": True,
                                                        }
                                                    ],
                                                }
                                            ],
                                        }
                                    }
                                }
                            },
                        }
                        for rjob in rjob_names
                    ]
                }
            }
        },
    }


def created_config_map_name(backend: KubernetesBackend) -> str:
    """Return the name of the snapshot ConfigMap that ``backend`` created."""
    return backend.core_api.create_namespaced_config_map.call_args.kwargs["body"].metadata.name


@pytest.fixture
def workspace_backend(kubernetes_backend):
    """A KubernetesBackend whose API calls are recorded in order."""
    calls = []

    def record(call_name, result=None):
        def side_effect(*args, **kwargs):
            calls.append(call_name)
            return result

        return side_effect

    custom_api = kubernetes_backend.custom_api
    core_api = kubernetes_backend.core_api
    custom_api.create_namespaced_custom_object.side_effect = record(
        "create trainjob", {"metadata": {"name": WORKSPACE_JOB, "uid": WORKSPACE_JOB_UID}}
    )
    core_api.create_namespaced_config_map.side_effect = record("create configmap")
    core_api.patch_namespaced_config_map.side_effect = record("patch configmap")
    core_api.delete_namespaced_config_map.side_effect = record("delete configmap")
    kubernetes_backend.calls = calls
    return kubernetes_backend


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="torch CustomTrainer",
            config={"trainer": types.CustomTrainer(func=sample_train_func)},
            expected_output={
                "rjobs": ["node"],
                "workdir": "/workspace/code",
                "entrypoint": 'torchrun "/workspace/backend_test.py"',
            },
        ),
        TestCase(
            name="MPI runtime mounts the launcher and the nodes",
            config={
                "trainer": types.CustomTrainer(func=sample_train_func),
                "runtime": mpi_runtime(),
            },
            expected_output={
                "rjobs": ["launcher", "node"],
                "workdir": "/home/mpiuser/workspace",
                "entrypoint": 'python "/home/mpiuser/backend_test.py"',
            },
        ),
        TestCase(
            name="extraction directory from the trainer env",
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func, env={"KUBEFLOW_WORKSPACE_DIR": "/data/run/code"}
                ),
            },
            expected_output={
                "rjobs": ["node"],
                "workdir": "/data/run/code",
                "entrypoint": 'torchrun "/data/run/backend_test.py"',
            },
        ),
    ],
)
def test_train_with_workspace(workspace_backend, tmp_path, test_case):
    """The snapshot is stored, mounted, restored and recorded, in that order."""
    print("Executing test:", test_case.name)
    project = workspace_project(tmp_path)
    expected_sha256 = packager.pack(project).sha256

    name = workspace_backend.train(
        runtime=test_case.config.get("runtime", create_runtime_type(name=TORCH_RUNTIME)),
        trainer=test_case.config["trainer"],
        options=[Name(name=WORKSPACE_JOB), Workspace(path=project)],
    )

    assert name == WORKSPACE_JOB
    # The ConfigMap exists before the TrainJob, which then owns it.
    assert workspace_backend.calls == ["create configmap", "create trainjob", "patch configmap"]
    owner = workspace_backend.core_api.patch_namespaced_config_map.call_args.kwargs["body"]
    assert owner["metadata"]["ownerReferences"][0]["uid"] == WORKSPACE_JOB_UID

    config_map_name = created_config_map_name(workspace_backend)
    assert config_map_name.startswith(f"{WORKSPACE_JOB}-workspace")
    body = workspace_backend.custom_api.create_namespaced_custom_object.call_args.args[4]
    assert body["metadata"]["annotations"] == {
        "trainer.kubeflow.org/workspace-sha256": expected_sha256,
        "trainer.kubeflow.org/workspace-store": "configmap",
        "trainer.kubeflow.org/workspace-ref": config_map_name,
    }
    assert body["spec"]["runtimePatches"] == [
        workspace_mount_patch(test_case.expected_output["rjobs"], config_map_name)
    ]
    assert {"name": "KUBEFLOW_WORKSPACE_SHA256", "value": expected_sha256} in body["spec"][
        "trainer"
    ]["env"]

    # The restore runs first, then the training script, written outside the restored tree.
    script = body["spec"]["trainer"]["command"][-1]
    submission = created_config_map_name(workspace_backend).rsplit("-", 1)[1]
    restore = script.index(f'"{expected_sha256}" "{submission}")')
    assert f':-{test_case.expected_output["workdir"]}}}"' in script[:restore]
    assert script.index("read -r -d '' SCRIPT") > restore
    assert script.endswith(test_case.expected_output["entrypoint"])
    print("test execution complete")


def test_train_with_workspace_merges_runtime_patch(workspace_backend, tmp_path):
    """The workspace joins the user's RuntimePatch: the API allows one patch per manager."""
    user_patch = RuntimePatch(
        training_runtime_spec=TrainingRuntimeSpecPatch(
            template=JobSetTemplatePatch(
                spec=JobSetSpecPatch(
                    replicated_jobs=[
                        ReplicatedJobPatch(
                            name="node",
                            template=JobTemplatePatch(
                                spec=JobSpecPatch(
                                    template=PodTemplatePatch(
                                        spec=PodSpecPatch(node_selector={"pool": "gpu"})
                                    )
                                )
                            ),
                        )
                    ]
                )
            )
        )
    )
    workspace_backend.train(
        runtime=create_runtime_type(name=TORCH_RUNTIME),
        trainer=types.CustomTrainer(func=sample_train_func),
        options=[Name(name=WORKSPACE_JOB), user_patch, Workspace(path=workspace_project(tmp_path))],
    )

    body = workspace_backend.custom_api.create_namespaced_custom_object.call_args.args[4]
    expected = workspace_mount_patch(["node"], created_config_map_name(workspace_backend))
    pod_spec = expected["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"][
        "spec"
    ]["template"]["spec"]
    expected["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"]["spec"][
        "template"
    ]["spec"] = {"nodeSelector": {"pool": "gpu"}, **pod_spec}
    assert body["spec"]["runtimePatches"] == [expected]


def test_train_with_workspace_wraps_container_command(workspace_backend, tmp_path):
    workspace_backend.train(
        runtime=create_runtime_type(name=TORCH_RUNTIME),
        trainer=types.CustomTrainerContainer(image="example.com/trainer:latest"),
        options=[
            Name(name=WORKSPACE_JOB),
            Workspace(path=workspace_project(tmp_path)),
            TrainerCommand(command=["python", "train.py", "--lr", "0.1"]),
        ],
    )

    command = workspace_backend.custom_api.create_namespaced_custom_object.call_args.args[4][
        "spec"
    ]["trainer"]["command"]
    assert command[:2] == ["bash", "-c"]
    assert command[2].startswith("# Restore the Kubeflow workspace snapshot")
    assert command[2].endswith('exec "$@"')
    assert command[3:] == ["kubeflow-workspace", "python", "train.py", "--lr", "0.1"]


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="CustomTrainerContainer without TrainerCommand",
            expected_status=FAILED,
            config={"trainer": types.CustomTrainerContainer(image="example.com/trainer:latest")},
            expected_error=ValueError,
        ),
        TestCase(
            name="BuiltinTrainer",
            expected_status=FAILED,
            config={"trainer": types.BuiltinTrainer(config=types.TorchTuneConfig())},
            expected_error=ValueError,
        ),
        TestCase(
            name="annotation reserved for the workspace",
            expected_status=FAILED,
            config={
                "options": [Annotations({"trainer.kubeflow.org/workspace-sha256": "abc"})],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="volume name reserved for the workspace",
            expected_status=FAILED,
            config={
                "options": [
                    RuntimePatch(
                        training_runtime_spec=TrainingRuntimeSpecPatch(
                            template=JobSetTemplatePatch(
                                spec=JobSetSpecPatch(
                                    replicated_jobs=[
                                        ReplicatedJobPatch(
                                            name="node",
                                            template=JobTemplatePatch(
                                                spec=JobSpecPatch(
                                                    template=PodTemplatePatch(
                                                        spec=PodSpecPatch(
                                                            volumes=[
                                                                {
                                                                    "name": "kubeflow-workspace",
                                                                    "emptyDir": {},
                                                                }
                                                            ]
                                                        )
                                                    )
                                                )
                                            ),
                                        )
                                    ]
                                )
                            )
                        )
                    )
                ],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid extraction directory",
            expected_status=FAILED,
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func, env={"KUBEFLOW_WORKSPACE_DIR": "relative/dir"}
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="env variable reserved for the workspace",
            expected_status=FAILED,
            config={
                "trainer": types.CustomTrainer(
                    func=sample_train_func, env={"KUBEFLOW_WORKSPACE_SHA256": "abc"}
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="CustomTrainer on a BuiltinTrainer runtime",
            expected_status=FAILED,
            config={"runtime": create_runtime_type(name=TORCH_TUNE_RUNTIME)},
            expected_error=ValueError,
        ),
    ],
)
def test_train_with_workspace_validates_before_upload(workspace_backend, tmp_path, test_case):
    """Invalid jobs fail before the snapshot is stored, leaving nothing behind."""
    print("Executing test:", test_case.name)
    runtime = test_case.config.get("runtime", create_runtime_type(name=TORCH_RUNTIME))
    if runtime.name == TORCH_TUNE_RUNTIME:
        runtime.trainer.trainer_type = types.TrainerType.BUILTIN_TRAINER
    with pytest.raises(test_case.expected_error):
        workspace_backend.train(
            runtime=runtime,
            trainer=test_case.config.get("trainer", types.CustomTrainer(func=sample_train_func)),
            options=[
                Name(name=WORKSPACE_JOB),
                *test_case.config.get("options", []),
                Workspace(path=workspace_project(tmp_path)),
            ],
        )
    assert workspace_backend.calls == []
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="rejected TrainJob deletes the snapshot",
            config={"error": client.ApiException(status=422)},
            expected_output=["create configmap", "create trainjob", "delete configmap"],
            expected_error=RuntimeError,
        ),
        TestCase(
            name="TrainJob of another submission deletes the snapshot",
            config={"error": client.ApiException(status=503), "existing": "other"},
            expected_output=[
                "create configmap",
                "create trainjob",
                "read trainjob",
                "delete configmap",
            ],
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout and TrainJob not found keeps the snapshot",
            config={"error": multiprocessing.TimeoutError(), "existing": "not found"},
            expected_output=["create configmap", "create trainjob", "read trainjob"],
            expected_error=TimeoutError,
        ),
        TestCase(
            name="failed read-back keeps the snapshot",
            config={"error": client.ApiException(status=500), "existing": "read error"},
            expected_output=["create configmap", "create trainjob", "read trainjob"],
            expected_error=RuntimeError,
        ),
        TestCase(
            name="lost connection but the TrainJob exists with this snapshot",
            config={"error": ConnectionResetError(), "existing": "ours"},
            expected_output=[
                "create configmap",
                "create trainjob",
                "read trainjob",
                "patch configmap",
            ],
        ),
    ],
)
def test_train_with_workspace_creation_outcome(workspace_backend, tmp_path, test_case):
    """The snapshot is deleted only when the TrainJob is known not to use it."""
    print("Executing test:", test_case.name)
    calls = workspace_backend.calls

    def create_trainjob(*args, **kwargs):
        calls.append("create trainjob")
        raise test_case.config["error"]

    def read_trainjob(*args, **kwargs):
        calls.append("read trainjob")
        existing = test_case.config["existing"]
        if existing == "not found":
            raise client.ApiException(status=404)
        if existing == "read error":
            raise client.ApiException(status=500)
        ref = created_config_map_name(workspace_backend) if existing == "ours" else "other"
        return {
            "metadata": {
                "name": WORKSPACE_JOB,
                "uid": WORKSPACE_JOB_UID,
                "annotations": {"trainer.kubeflow.org/workspace-ref": ref},
            }
        }

    workspace_backend.custom_api.create_namespaced_custom_object.side_effect = create_trainjob
    workspace_backend.custom_api.get_namespaced_custom_object.side_effect = read_trainjob

    options = [Name(name=WORKSPACE_JOB), Workspace(path=workspace_project(tmp_path))]
    trainer = types.CustomTrainer(func=sample_train_func)
    runtime = create_runtime_type(name=TORCH_RUNTIME)
    if test_case.expected_error is None:
        assert workspace_backend.train(runtime=runtime, trainer=trainer, options=options)
    else:
        with pytest.raises(test_case.expected_error) as error:
            workspace_backend.train(runtime=runtime, trainer=trainer, options=options)
        # A kept snapshot is named, so that the user can find it.
        kept = "delete configmap" not in test_case.expected_output
        assert (created_config_map_name(workspace_backend) in str(error.value)) == kept
    assert calls == test_case.expected_output
    print("test execution complete")


def test_train_with_workspace_submit_deadline(workspace_backend, tmp_path):
    """No TrainJob is sent once the submit deadline after the upload has passed."""
    with (
        patch.object(k8s_workspace, "WORKSPACE_SUBMIT_DEADLINE_SECONDS", -1),
        pytest.raises(TimeoutError),
    ):
        workspace_backend.train(
            runtime=create_runtime_type(name=TORCH_RUNTIME),
            trainer=types.CustomTrainer(func=sample_train_func),
            options=[Name(name=WORKSPACE_JOB), Workspace(path=workspace_project(tmp_path))],
        )
    assert workspace_backend.calls == ["create configmap", "delete configmap"]


def test_train_with_workspace_without_owner_uid(workspace_backend, tmp_path, caplog):
    workspace_backend.custom_api.create_namespaced_custom_object.side_effect = None
    workspace_backend.custom_api.create_namespaced_custom_object.return_value = {}
    with caplog.at_level(logging.WARNING):
        workspace_backend.train(
            runtime=create_runtime_type(name=TORCH_RUNTIME),
            trainer=types.CustomTrainer(func=sample_train_func),
            options=[Name(name=WORKSPACE_JOB), Workspace(path=workspace_project(tmp_path))],
        )
    workspace_backend.core_api.patch_namespaced_config_map.assert_not_called()
    assert "deleted by delete_job()" in caplog.text


def stored_workspace(project: pathlib.Path) -> tuple[str, client.V1ConfigMap]:
    snapshot = packager.pack(project)
    return snapshot.sha256, client.V1ConfigMap(
        metadata=client.V1ObjectMeta(name=WORKSPACE_CONFIG_MAP),
        binary_data={"workspace.tar.gz": base64.b64encode(snapshot.archive).decode("ascii")},
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="restores the snapshot", config={}),
        TestCase(name="into an existing empty directory", config={"mkdir": True}),
        TestCase(
            name="TrainJob without a workspace",
            expected_status=FAILED,
            config={"annotations": {}},
            expected_error=ValueError,
        ),
        TestCase(
            name="unknown store",
            expected_status=FAILED,
            config={"store": "oci"},
            expected_error=ValueError,
        ),
        TestCase(
            name="directory not empty",
            expected_status=FAILED,
            config={"mkdir": True, "existing_file": True},
            expected_error=ValueError,
        ),
        TestCase(
            name="stored snapshot does not match the TrainJob",
            expected_status=FAILED,
            config={"sha256": "0" * 64},
            expected_error=WorkspaceError,
        ),
    ],
)
def test_get_job_workspace(workspace_backend, tmp_path, test_case):
    print("Executing test:", test_case.name)
    project = workspace_project(tmp_path / "project")
    sha256, config_map = stored_workspace(project)
    annotations = test_case.config.get(
        "annotations",
        {
            "trainer.kubeflow.org/workspace-sha256": test_case.config.get("sha256", sha256),
            "trainer.kubeflow.org/workspace-store": test_case.config.get("store", "configmap"),
            "trainer.kubeflow.org/workspace-ref": WORKSPACE_CONFIG_MAP,
        },
    )
    thread = Mock()
    thread.get.return_value = {"metadata": {"name": WORKSPACE_JOB, "annotations": annotations}}
    workspace_backend.custom_api.get_namespaced_custom_object.side_effect = None
    workspace_backend.custom_api.get_namespaced_custom_object.return_value = thread
    workspace_backend.core_api.read_namespaced_config_map.side_effect = None
    workspace_backend.core_api.read_namespaced_config_map.return_value = config_map

    dest = tmp_path / "restored"
    if test_case.config.get("mkdir"):
        dest.mkdir()
    if test_case.config.get("existing_file"):
        (dest / "notes.txt").write_text("keep me")

    try:
        snapshot = workspace_backend.get_job_workspace(WORKSPACE_JOB, dest)
        assert test_case.expected_status == SUCCESS
        assert snapshot.sha256 == sha256
        assert snapshot.files == ["configs/params.yaml", "helpers.py"]
        for file in snapshot.files:
            assert (dest / file).read_bytes() == (project / file).read_bytes()
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    if test_case.config.get("existing_file"):
        assert (dest / "notes.txt").read_text() == "keep me"
    print("test execution complete")


def test_get_job_exposes_workspace(kubernetes_backend):
    train_job = add_status(create_train_job(train_job_name=WORKSPACE_JOB))
    train_job.metadata.annotations = {
        "trainer.kubeflow.org/workspace-sha256": "a" * 64,
        "trainer.kubeflow.org/workspace-store": "configmap",
        "trainer.kubeflow.org/workspace-ref": WORKSPACE_CONFIG_MAP,
    }

    def get_object(*args, **kwargs):
        if args[3] != constants.TRAINJOB_PLURAL:
            return get_namespaced_custom_object_response(*args, **kwargs)
        return Mock(get=Mock(return_value=train_job))

    kubernetes_backend.custom_api.get_namespaced_custom_object.side_effect = get_object

    job = kubernetes_backend.get_job(WORKSPACE_JOB)

    assert job.workspace == WorkspaceRef(
        store="configmap",
        sha256="a" * 64,
        location=WORKSPACE_CONFIG_MAP,
        extra={"submission": "a1b2c"},
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="deletes the snapshot named by the TrainJob",
            config={"workspace_ref": WORKSPACE_CONFIG_MAP},
            expected_output=["delete trainjob", "delete configmap"],
        ),
        TestCase(
            name="TrainJob without a workspace",
            config={},
            expected_output=["delete trainjob"],
        ),
        TestCase(
            name="a failed cleanup only warns",
            config={
                "workspace_ref": WORKSPACE_CONFIG_MAP,
                "error": client.ApiException(status=403),
            },
            expected_output=["delete trainjob", "delete configmap"],
        ),
        TestCase(
            name="TrainJob that cannot be read",
            config={"read_error": client.ApiException(status=404)},
            expected_output=["delete trainjob"],
        ),
    ],
)
def test_delete_job_deletes_its_workspace(kubernetes_backend, caplog, test_case):
    """Only the snapshot named by the TrainJob is deleted, never others with its labels."""
    print("Executing test:", test_case.name)
    calls = []
    annotations = {}
    if "workspace_ref" in test_case.config:
        annotations = {
            "trainer.kubeflow.org/workspace-sha256": "a" * 64,
            "trainer.kubeflow.org/workspace-store": "configmap",
            "trainer.kubeflow.org/workspace-ref": test_case.config["workspace_ref"],
        }

    def read_trainjob(*args, **kwargs):
        if "read_error" in test_case.config:
            raise test_case.config["read_error"]
        return {"metadata": {"name": WORKSPACE_JOB, "annotations": annotations}}

    def delete_trainjob(*args, **kwargs):
        calls.append("delete trainjob")

    def delete_config_map(*args, **kwargs):
        calls.append("delete configmap")
        assert kwargs["name"] == test_case.config["workspace_ref"]
        if "error" in test_case.config:
            raise test_case.config["error"]

    kubernetes_backend.custom_api.get_namespaced_custom_object.side_effect = read_trainjob
    kubernetes_backend.custom_api.delete_namespaced_custom_object.side_effect = delete_trainjob
    kubernetes_backend.core_api.delete_namespaced_config_map.side_effect = delete_config_map

    with caplog.at_level(logging.WARNING):
        kubernetes_backend.delete_job(WORKSPACE_JOB)

    assert calls == test_case.expected_output
    kubernetes_backend.core_api.delete_collection_namespaced_config_map.assert_not_called()
    assert ("kubectl delete configmap" in caplog.text) == ("error" in test_case.config)
    print("test execution complete")

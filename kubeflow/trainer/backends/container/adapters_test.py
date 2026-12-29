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

"""Unit tests for the Docker and Podman adapters' create_and_start_container."""

from unittest.mock import MagicMock

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter

WSL2_KERNEL = "6.6.87.2-microsoft-standard-WSL2"

CONTAINER_ARGS = {
    "image": "pytorch/pytorch:latest",
    "command": ["python", "train.py"],
    "name": "job-node-0",
    "network_id": "job-net",
    "environment": {},
    "labels": {},
    "volumes": {},
    "working_dir": "/workspace",
}


def _podman_create(**kwargs):
    """Mimic podman-py's payload rendering, which iterates over `devices`."""
    for _ in kwargs.pop("devices", []):
        pass
    container = MagicMock()
    container.id = "podman-id"
    return container


def _adapter(adapter_cls, create_side_effect, kernel=""):
    # Skip __init__ so the tests don't need a running daemon or the podman package.
    adapter = adapter_cls.__new__(adapter_cls)
    adapter.client = MagicMock()
    adapter.client.containers.create.side_effect = create_side_effect
    adapter.client.info.return_value = {"host": {"kernel": kernel}}
    return adapter


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="podman without GPUs does not pass devices",
            expected_status=SUCCESS,
            config={"adapter": "podman", "gpu_ids": None},
            expected_output=None,
        ),
        TestCase(
            name="podman with GPUs passes CDI devices",
            expected_status=SUCCESS,
            config={"adapter": "podman", "gpu_ids": [2, 3]},
            expected_output=["nvidia.com/gpu=2", "nvidia.com/gpu=3"],
        ),
        TestCase(
            name="podman on WSL2 passes the all device and limits CUDA to the node's GPUs",
            expected_status=SUCCESS,
            config={
                "adapter": "podman",
                "gpu_ids": [2, 3],
                "kernel": WSL2_KERNEL,
                "expected_environment": {"CUDA_VISIBLE_DEVICES": "2,3"},
            },
            expected_output=["nvidia.com/gpu=all"],
        ),
        TestCase(
            name="podman on WSL2 overrides a user-set CUDA_VISIBLE_DEVICES",
            expected_status=SUCCESS,
            config={
                "adapter": "podman",
                "gpu_ids": [1],
                "kernel": WSL2_KERNEL,
                "environment": {"CUDA_VISIBLE_DEVICES": "0", "OTHER": "kept"},
                "expected_environment": {"CUDA_VISIBLE_DEVICES": "1", "OTHER": "kept"},
            },
            expected_output=["nvidia.com/gpu=all"],
        ),
        TestCase(
            name="podman on WSL2 without GPUs does not pass devices",
            expected_status=SUCCESS,
            config={"adapter": "podman", "gpu_ids": None, "kernel": WSL2_KERNEL},
            expected_output=None,
        ),
        TestCase(
            name="docker without GPUs does not pass device_requests",
            expected_status=SUCCESS,
            config={"adapter": "docker", "gpu_ids": None},
            expected_output=None,
        ),
        TestCase(
            name="docker with GPUs requests the given device IDs",
            expected_status=SUCCESS,
            config={"adapter": "docker", "gpu_ids": [2, 3]},
            expected_output=["2", "3"],
        ),
        TestCase(
            name="docker removes the container when start fails",
            expected_status=FAILED,
            config={"adapter": "docker", "gpu_ids": [0], "start_error": True},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="podman removes the container when start fails",
            expected_status=FAILED,
            config={"adapter": "podman", "gpu_ids": [0], "start_error": True},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="docker warns when the failed container cannot be removed",
            expected_status=FAILED,
            config={
                "adapter": "docker",
                "gpu_ids": [0],
                "start_error": True,
                "remove_error": True,
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="podman warns when the failed container cannot be removed",
            expected_status=FAILED,
            config={
                "adapter": "podman",
                "gpu_ids": [0],
                "start_error": True,
                "remove_error": True,
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_create_and_start_container(test_case, caplog):
    print("Executing test:", test_case.name)
    is_podman = test_case.config["adapter"] == "podman"
    if is_podman:
        kernel = test_case.config.get("kernel", "6.8.0-49-generic")
        adapter = _adapter(PodmanClientAdapter, _podman_create, kernel)
    else:
        container = MagicMock()
        container.id = "docker-id"
        adapter = _adapter(DockerClientAdapter, lambda **kwargs: container)

    if test_case.config.get("start_error"):
        started = MagicMock()
        started.id = "leftover-id"
        started.start.side_effect = RuntimeError("could not select device driver")
        if test_case.config.get("remove_error"):
            started.remove.side_effect = OSError("removal failed")
        adapter.client.containers.create.side_effect = None
        adapter.client.containers.create.return_value = started

    try:
        container_id = adapter.create_and_start_container(
            **{**CONTAINER_ARGS, "environment": test_case.config.get("environment", {})},
            gpu_ids=test_case.config["gpu_ids"],
        )

        assert test_case.expected_status == SUCCESS
        assert container_id in ("podman-id", "docker-id")
        kwargs = adapter.client.containers.create.call_args.kwargs
        if is_podman:
            assert kwargs.get("devices") == test_case.expected_output
            assert kwargs["environment"] == test_case.config.get("expected_environment", {})
        elif test_case.expected_output is None:
            assert "device_requests" not in kwargs
        else:
            (request,) = kwargs["device_requests"]
            assert request["DeviceIDs"] == test_case.expected_output
            assert request["Capabilities"] == [["gpu"]]
            assert "Count" not in request or request["Count"] in (None, 0)

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
        started.remove.assert_called_once_with(force=True)
        # The start error is raised either way; a leftover container must be reported.
        assert "could not select device driver" in str(e)
        assert ("leftover-id" in caplog.text) == test_case.config.get("remove_error", False)

    print("test execution complete")

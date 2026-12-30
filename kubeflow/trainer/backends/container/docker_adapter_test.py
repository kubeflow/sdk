# Copyright 2026 The Kubeflow Authors.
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

from unittest.mock import Mock, patch

import pytest

from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter


@pytest.fixture
def adapter() -> DockerClientAdapter:
    from docker.models.containers import ContainerCollection

    # Keep docker-py's run() behavior if the adapter delegates startup to it.
    with patch("docker.from_env"):
        adapter = DockerClientAdapter()
    adapter.client.containers = ContainerCollection(client=adapter.client)
    adapter.client.containers.create = Mock()
    return adapter


def _start(adapter: DockerClientAdapter) -> str:
    return adapter.create_and_start_container(
        image="busybox:1.36",
        command=["bash", "-lc", "echo hello"],
        name="test-node-0",
        network_id="test-net",
        environment={},
        labels={},
        volumes={},
        working_dir="/workspace",
    )


def test_start_returns_container_id(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.create.return_value
    container.id = "new-container"

    assert _start(adapter) == container.id
    container.start.assert_called_once_with()
    container.remove.assert_not_called()


def test_start_failure_removes_created_container(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.create.return_value
    container.start.side_effect = RuntimeError("bash not found")

    with pytest.raises(RuntimeError, match="bash not found"):
        _start(adapter)

    container.remove.assert_called_once_with(force=True)


def test_cleanup_failure_preserves_start_error(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.create.return_value
    container.start.side_effect = RuntimeError("bash not found")
    container.remove.side_effect = RuntimeError("daemon unreachable")

    with pytest.raises(RuntimeError, match="bash not found"):
        _start(adapter)

    container.remove.assert_called_once_with(force=True)


def test_create_conflict_leaves_existing_container_alone(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.create.side_effect = RuntimeError("name already in use")

    with patch.object(adapter.client.containers, "get") as get:
        with pytest.raises(RuntimeError, match="name already in use"):
            _start(adapter)
        get.assert_not_called()

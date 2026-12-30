# Copyright The Kubeflow Authors.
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

"""Tests for how PodmanClientAdapter creates and starts containers."""

from unittest.mock import MagicMock

import pytest

from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter


def test_container_joins_job_network_in_bridge_mode() -> None:
    """Containers must join the job network, or nodes can't reach each other when rootless."""
    adapter = PodmanClientAdapter.__new__(PodmanClientAdapter)
    adapter.client = MagicMock()

    adapter.create_and_start_container(
        image="img",
        command=["echo", "hi"],
        name="job-node-0",
        network_id="job-net",
        environment={},
        labels={},
        volumes={},
        working_dir="/workspace",
    )

    kwargs = adapter.client.containers.create.call_args.kwargs
    assert kwargs["networks"] == {"job-net": {}}
    assert kwargs["network_mode"] == "bridge"
    # podman-py ignores `network` when rootless, and newer versions reject it with `network_mode`.
    assert "network" not in kwargs


def test_container_is_removed_when_start_fails() -> None:
    """A container that can't start must be removed, and the start error must reach the caller."""
    adapter = PodmanClientAdapter.__new__(PodmanClientAdapter)
    adapter.client = MagicMock()
    container = adapter.client.containers.create.return_value
    container.start.side_effect = RuntimeError("start failed")
    container.remove.side_effect = RuntimeError("remove failed")

    with pytest.raises(RuntimeError, match="start failed"):
        adapter.create_and_start_container(
            image="img",
            command=["echo", "hi"],
            name="job-node-0",
            network_id="job-net",
            environment={},
            labels={},
            volumes={},
            working_dir="/workspace",
        )

    container.remove.assert_called_once_with(force=True)

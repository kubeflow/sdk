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
Tests that the adapters hand cpu and memory limits to the container runtime.

The runtime clients take the limits under their own keyword names, which differ
between docker-py and podman-py, so these tests pin the names and units that
actually reach ``containers.run``.
"""

from types import SimpleNamespace

from kubeflow.trainer.backends.container.adapters.base import BaseContainerClientAdapter
from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter


class RecordingContainers:
    """Stand-in for a runtime client's ``containers`` collection."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def run(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(id="container-id")


def make_adapter(
    adapter_class: type[BaseContainerClientAdapter],
) -> BaseContainerClientAdapter:
    # The adapters build their client in __init__, which needs a reachable
    # runtime. Only the client is replaced here, so no runtime is required.
    adapter = object.__new__(adapter_class)
    adapter.client = SimpleNamespace(containers=RecordingContainers())
    return adapter


def create_container(adapter: BaseContainerClientAdapter, **kwargs: object) -> str:
    return adapter.create_and_start_container(
        image="busybox",
        command=["true"],
        name="train-job-node-0",
        network_id="network-id",
        environment={},
        labels={},
        volumes={},
        working_dir="/workspace",
        **kwargs,
    )


def test_docker_adapter_passes_cpu_and_memory_limits() -> None:
    adapter = make_adapter(DockerClientAdapter)

    create_container(adapter, cpus=2.5, mem_limit=2 * 1024**3)

    call = adapter.client.containers.calls[0]
    # docker-py takes a CPU limit in nano_cpus and a memory limit in bytes.
    assert call["nano_cpus"] == 2_500_000_000
    assert call["mem_limit"] == 2 * 1024**3


def test_docker_adapter_omits_limits_that_were_not_requested() -> None:
    adapter = make_adapter(DockerClientAdapter)

    create_container(adapter)

    call = adapter.client.containers.calls[0]
    assert "nano_cpus" not in call
    assert "mem_limit" not in call


def test_podman_adapter_passes_cpu_and_memory_limits() -> None:
    adapter = make_adapter(PodmanClientAdapter)

    create_container(adapter, cpus=0.5, mem_limit=10 * 10**9)

    call = adapter.client.containers.calls[0]
    # podman-py caps CPUs with a quota over a period, and takes bytes for memory.
    assert call["cpu_period"] == 100_000
    assert call["cpu_quota"] == 50_000
    assert call["mem_limit"] == 10 * 10**9


def test_podman_adapter_omits_limits_that_were_not_requested() -> None:
    adapter = make_adapter(PodmanClientAdapter)

    create_container(adapter)

    call = adapter.client.containers.calls[0]
    assert "cpu_period" not in call
    assert "cpu_quota" not in call
    assert "mem_limit" not in call


def test_podman_adapter_keeps_a_quota_for_a_tiny_cpu_request() -> None:
    adapter = make_adapter(PodmanClientAdapter)

    create_container(adapter, cpus=1e-9)

    call = adapter.client.containers.calls[0]
    # A quota of 0 means "no limit" to the runtime, so the smallest positive
    # request must not round down to unlimited.
    assert call["cpu_quota"] == 1
    assert call["cpu_period"] == 100_000


def test_docker_adapter_keeps_a_limit_for_a_tiny_cpu_request() -> None:
    adapter = make_adapter(DockerClientAdapter)

    create_container(adapter, cpus=1e-12)

    call = adapter.client.containers.calls[0]
    # A limit of 0 means "no limit" to the runtime, so the smallest positive
    # request must not round down to unlimited.
    assert call["nano_cpus"] == 1

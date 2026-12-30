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

"""End-to-end tests of the Workspace option on a cluster running Kubeflow Trainer.

The training function imports a module and reads a config file of the local project in
``workspace_project/``, which is not part of the training image.

Run against the current kubeconfig context, after installing Kubeflow Trainer:

    uv run pytest -m integration test/e2e/trainer -v

Environment:
    E2E_NAMESPACE: Namespace of the TrainJobs (default: ``default``).
    E2E_RUNTIME: Torch runtime to use (default: ``torch-distributed``).
    E2E_MPI_RUNTIME: MPI runtime to use (default: ``deepspeed-distributed``).
    E2E_TRAINER_IMAGE: Optional trainer image, e.g. a CPU torch image built for the
        architecture of the cluster nodes.
"""

import os
import pathlib
import time

from kubernetes import client as k8s_client
import pytest

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.trainer import CustomTrainer, TrainerClient
from kubeflow.trainer.options import Workspace
from kubeflow.trainer.workspace import packager

pytestmark = pytest.mark.integration

PROJECT = pathlib.Path(__file__).parent / "workspace_project"
NAMESPACE = os.getenv("E2E_NAMESPACE", "default")
RUNTIME = os.getenv("E2E_RUNTIME", "torch-distributed")
MPI_RUNTIME = os.getenv("E2E_MPI_RUNTIME", "deepspeed-distributed")
IMAGE = os.getenv("E2E_TRAINER_IMAGE") or None
NUM_NODES = 2
TIMEOUT = 900


def train_fn():
    # helpers and configs/ are shipped by the Workspace option; they are not in the image.
    import os

    from helpers import scaled_lr  # ty: ignore[unresolved-import]
    import torch.distributed as dist  # ty: ignore[unresolved-import]
    import yaml

    with open("configs/params.yaml") as f:
        params = yaml.safe_load(f)

    dist.init_process_group(backend="gloo")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    lr = scaled_lr(params["lr"], world_size)
    print(f"workspace-e2e: rank={rank} world_size={world_size} lr={lr} cwd={os.getcwd()}")
    dist.destroy_process_group()


def mpi_train_fn():
    import os

    from helpers import scaled_lr  # ty: ignore[unresolved-import]

    with open("configs/params.yaml") as f:
        lr = next(float(line.split(":")[1]) for line in f if line.startswith("lr:"))

    rank = os.environ["OMPI_COMM_WORLD_RANK"]
    world_size = int(os.environ["OMPI_COMM_WORLD_SIZE"])
    print(f"workspace-e2e-mpi: rank={rank} lr={scaled_lr(lr, world_size)} cwd={os.getcwd()}")


@pytest.fixture(scope="module")
def client() -> TrainerClient:
    return TrainerClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))


def node_logs(client: TrainerClient, name: str) -> str:
    return "\n".join(
        line for node in range(NUM_NODES) for line in client.get_job_logs(name, step=f"node-{node}")
    )


def test_train_with_workspace(client: TrainerClient, tmp_path: pathlib.Path):
    expected = packager.pack(PROJECT)
    name = client.train(
        runtime=RUNTIME,
        trainer=CustomTrainer(func=train_fn, num_nodes=NUM_NODES, image=IMAGE),
        options=[Workspace(path=PROJECT)],
    )
    core_api = k8s_client.CoreV1Api()
    config_map_name = None
    try:
        job = client.wait_for_job_status(name, status={"Complete", "Failed"}, timeout=TIMEOUT)
        logs = node_logs(client, name)
        print(logs)
        assert job.status == "Complete", logs

        # Every node restored the snapshot, imported the helper and read the config.
        assert logs.count(f"kubeflow-workspace: sha256={expected.sha256}") == NUM_NODES
        for rank in range(NUM_NODES):
            assert (
                f"workspace-e2e: rank={rank} world_size={NUM_NODES} lr=0.2 cwd=/workspace/code"
            ) in logs

        # The TrainJob records the snapshot, which is owned by the TrainJob.
        assert job.workspace is not None
        assert job.workspace.sha256 == expected.sha256
        config_map_name = job.workspace.location
        assert config_map_name.startswith(f"{name}-workspace")
        config_map = core_api.read_namespaced_config_map(config_map_name, NAMESPACE)
        assert config_map.immutable
        assert [(o.kind, o.name) for o in config_map.metadata.owner_references] == [
            ("TrainJob", name)
        ]

        # What ran is exactly what can be downloaded.
        snapshot = client.get_job_workspace(name, tmp_path / "restored")
        assert snapshot.sha256 == expected.sha256
        assert snapshot.files == ["configs/params.yaml", "helpers.py"]
        for file in snapshot.files:
            assert (tmp_path / "restored" / file).read_bytes() == (PROJECT / file).read_bytes()
    finally:
        client.delete_job(name)

    # The snapshot goes away with the TrainJob.
    assert config_map_name is not None
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if not core_api.list_namespaced_config_map(
            NAMESPACE, field_selector=f"metadata.name={config_map_name}"
        ).items:
            break
        time.sleep(2)
    else:
        pytest.fail(f"ConfigMap {config_map_name} was not deleted with its TrainJob")


def test_train_with_workspace_mpi(client: TrainerClient):
    """MPI ranks start over SSH as the MPI user: each restores the snapshot it can write."""
    expected = packager.pack(PROJECT)
    name = client.train(
        runtime=MPI_RUNTIME,
        trainer=CustomTrainer(func=mpi_train_fn, num_nodes=NUM_NODES),
        options=[Workspace(path=PROJECT)],
    )
    try:
        job = client.wait_for_job_status(name, status={"Complete", "Failed"}, timeout=TIMEOUT)
        logs = "\n".join(client.get_job_logs(name))
        print(logs)
        assert job.status == "Complete", logs
        assert job.workspace is not None and job.workspace.sha256 == expected.sha256
        assert logs.count(f"kubeflow-workspace: sha256={expected.sha256}") == NUM_NODES
        for rank in range(NUM_NODES):
            assert f"workspace-e2e-mpi: rank={rank} lr=0.2 cwd=/home/mpiuser/workspace" in logs
    finally:
        client.delete_job(name)


def test_train_without_workspace_cannot_import(client: TrainerClient):
    """Control: without the Workspace option, the local module is missing on the nodes."""
    name = client.train(
        runtime=RUNTIME,
        trainer=CustomTrainer(func=train_fn, num_nodes=NUM_NODES, image=IMAGE),
    )
    error = "ModuleNotFoundError: No module named 'helpers'"
    try:
        # The nodes keep restarting until the runtime gives up, so read the logs of the
        # failing containers rather than waiting for the TrainJob to fail.
        deadline = time.monotonic() + TIMEOUT
        logs = ""
        while error not in logs:
            assert time.monotonic() < deadline, f"Timeout waiting for {error!r}"
            job = client.get_job(name)
            assert job.status != "Complete"
            assert job.workspace is None
            time.sleep(5)
            try:
                logs = node_logs(client, name)
            except RuntimeError:
                logs = ""  # The nodes are not created yet.
        print(logs)
    finally:
        client.delete_job(name)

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

"""Unit tests for the TrainJob wiring of workspace snapshots."""

import copy
import subprocess

from kubeflow_trainer_api import models
import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.kubernetes import workspace as k8s_workspace
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types
from kubeflow.trainer.types.types import CustomTrainer, CustomTrainerContainer
from kubeflow.trainer.workspace import constants as workspace_constants, packager
from kubeflow.trainer.workspace.types import WorkspaceRef

SHA256 = "a" * 64
REF = WorkspaceRef(
    store="configmap",
    sha256=SHA256,
    location="job-workspace-a1b2c",
    extra={"submission": "a1b2c"},
)
MANAGER = constants.RUNTIME_PATCH_MANAGER
VOLUME = {"name": "kubeflow-workspace", "configMap": {"name": "job-workspace-a1b2c"}}
MOUNT = {"name": "kubeflow-workspace", "mountPath": "/workspace/.snapshot", "readOnly": True}


def runtime(command: tuple[str, ...]) -> types.Runtime:
    trainer = types.RuntimeTrainer(
        trainer_type=types.TrainerType.CUSTOM_TRAINER,
        framework="torch",
        num_nodes=2,
        image="example.com/runtime",
    )
    trainer.set_command(command)
    return types.Runtime(
        name="torch-distributed",
        trainer=trainer,
        kind=types.RuntimeKind.CLUSTER_TRAINING_RUNTIME,
    )


TORCH_RUNTIME = runtime(constants.TORCH_COMMAND)
MPI_RUNTIME = runtime(constants.MPI_COMMAND)


def pod_patch(rjob: str, volumes: list[dict], containers: list[dict]) -> dict:
    return {
        "name": rjob,
        "template": {
            "spec": {"template": {"spec": {"volumes": volumes, "containers": containers}}}
        },
    }


def sdk_patch(*rjobs: dict) -> dict:
    return {
        "manager": MANAGER,
        "trainingRuntimeSpec": {"template": {"spec": {"replicatedJobs": list(rjobs)}}},
    }


NODE_PATCH = pod_patch("node", [VOLUME], [{"name": "node", "volumeMounts": [MOUNT]}])


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="no runtime patch",
            config={"patches": None, "rjobs": ["node"]},
            expected_output=[sdk_patch(NODE_PATCH)],
        ),
        TestCase(
            name="MPI launcher and node",
            config={"patches": [], "rjobs": ["launcher", "node"]},
            expected_output=[
                sdk_patch(
                    pod_patch("launcher", [VOLUME], [{"name": "node", "volumeMounts": [MOUNT]}]),
                    NODE_PATCH,
                )
            ],
        ),
        TestCase(
            name="merged into the user RuntimePatch",
            config={
                "patches": [
                    sdk_patch(
                        pod_patch(
                            "node",
                            [{"name": "data", "emptyDir": {}}],
                            [
                                {
                                    "name": "node",
                                    "volumeMounts": [{"name": "data", "mountPath": "/data"}],
                                },
                                {"name": "sidecar"},
                            ],
                        ),
                        {"name": "dataset-initializer"},
                    )
                ],
                "rjobs": ["node"],
            },
            expected_output=[
                sdk_patch(
                    pod_patch(
                        "node",
                        [{"name": "data", "emptyDir": {}}, VOLUME],
                        [
                            {
                                "name": "node",
                                "volumeMounts": [{"name": "data", "mountPath": "/data"}, MOUNT],
                            },
                            {"name": "sidecar"},
                        ],
                    ),
                    {"name": "dataset-initializer"},
                )
            ],
        ),
        TestCase(
            name="RuntimePatch with no training runtime spec",
            config={"patches": [{"manager": MANAGER}], "rjobs": ["node"]},
            expected_output=[sdk_patch(NODE_PATCH)],
        ),
        TestCase(
            name="patches of other managers are left alone",
            config={"patches": [{"manager": "example.com/other"}], "rjobs": ["node"]},
            expected_output=[{"manager": "example.com/other"}, sdk_patch(NODE_PATCH)],
        ),
        TestCase(
            name="reserved volume name",
            expected_status=FAILED,
            config={
                "patches": [sdk_patch(pod_patch("node", [{"name": "kubeflow-workspace"}], []))],
                "rjobs": ["node"],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="reserved mount path",
            expected_status=FAILED,
            config={
                "patches": [
                    sdk_patch(
                        pod_patch(
                            "node",
                            [],
                            [
                                {
                                    "name": "node",
                                    "volumeMounts": [
                                        {"name": "code", "mountPath": "/workspace/.snapshot"}
                                    ],
                                }
                            ],
                        )
                    )
                ],
                "rjobs": ["node"],
            },
            expected_error=ValueError,
        ),
    ],
)
def test_merge_runtime_patches(test_case):
    print("Executing test:", test_case.name)
    patches = test_case.config["patches"]
    original = copy.deepcopy(patches)
    try:
        merged = k8s_workspace.merge_runtime_patches(
            patches, test_case.config["rjobs"], [VOLUME], [MOUNT]
        )
        assert test_case.expected_status == SUCCESS
        assert merged == test_case.expected_output
        # A single SDK-managed patch, as the API requires.
        assert [p["manager"] for p in merged].count(MANAGER) == 1
        # The merged patch converts to the API model.
        for patch in merged:
            models.TrainerV1alpha1RuntimePatch.from_dict(patch)
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
        assert "reserved for the workspace snapshot" in str(e)
    assert patches == original
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="torch runtime",
            config={"runtime": TORCH_RUNTIME},
            expected_output=(False, "/workspace/code", "/workspace/train.py", ["node"]),
        ),
        TestCase(
            name="plain runtime",
            config={"runtime": runtime(constants.DEFAULT_COMMAND)},
            expected_output=(False, "/workspace/code", "/workspace/train.py", ["node"]),
        ),
        TestCase(
            name="MPI runtime",
            config={"runtime": MPI_RUNTIME},
            expected_output=(
                True,
                "/home/mpiuser/workspace",
                "/home/mpiuser/train.py",
                ["launcher", "node"],
            ),
        ),
        TestCase(
            name="directory set in the trainer env",
            config={
                "runtime": MPI_RUNTIME,
                "trainer": CustomTrainer(
                    func=lambda: None, env={"KUBEFLOW_WORKSPACE_DIR": "/scratch/project/"}
                ),
            },
            expected_output=(
                True,
                "/scratch/project/",
                "/scratch/train.py",
                ["launcher", "node"],
            ),
        ),
        TestCase(
            name="trainer env without the directory",
            config={
                "runtime": TORCH_RUNTIME,
                "trainer": CustomTrainerContainer(image="example.com/img", env={"A": "1"}),
            },
            expected_output=(False, "/workspace/code", "/workspace/train.py", ["node"]),
        ),
    ],
)
def test_runtime_layout(test_case):
    print("Executing test:", test_case.name)
    rt = test_case.config["runtime"]
    workdir = k8s_workspace.workspace_dir(rt, test_case.config.get("trainer"))
    restore = k8s_workspace.Restore(ref=REF, workdir=workdir)
    assert (
        k8s_workspace.is_mpi_runtime(rt),
        workdir,
        restore.entrypoint("train.py"),
        k8s_workspace.replicated_jobs(rt),
    ) == test_case.expected_output
    # The directory is rendered as a literal, since MPI ranks do not inherit the env.
    assert f"-{workdir}}}" in restore.bootstrap()
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="all annotations",
            config={"annotations": k8s_workspace.annotations(REF)},
            expected_output=REF,
        ),
        TestCase(
            name="with other annotations",
            config={"annotations": {"team": "ml", **k8s_workspace.annotations(REF)}},
            expected_output=REF,
        ),
        TestCase(name="no annotations", config={"annotations": None}, expected_output=None),
        TestCase(
            name="incomplete annotations",
            config={
                "annotations": {workspace_constants.WORKSPACE_SHA256_ANNOTATION: SHA256},
            },
            expected_output=None,
        ),
    ],
)
def test_ref_from_annotations(test_case):
    print("Executing test:", test_case.name)
    ref = k8s_workspace.ref_from_annotations(test_case.config["annotations"])
    assert ref == test_case.expected_output
    print("test execution complete")


def test_annotations():
    assert k8s_workspace.annotations(REF) == {
        "trainer.kubeflow.org/workspace-sha256": SHA256,
        "trainer.kubeflow.org/workspace-store": "configmap",
        "trainer.kubeflow.org/workspace-ref": "job-workspace-a1b2c",
    }


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="no trainer env",
            config={"env": None},
            expected_output=[("KUBEFLOW_WORKSPACE_SHA256", SHA256)],
        ),
        TestCase(
            name="appended to the trainer env",
            config={"env": [models.IoK8sApiCoreV1EnvVar(name="LR", value="0.1")]},
            expected_output=[("LR", "0.1"), ("KUBEFLOW_WORKSPACE_SHA256", SHA256)],
        ),
        TestCase(
            name="reserved variable",
            expected_status=FAILED,
            config={
                "env": [models.IoK8sApiCoreV1EnvVar(name="KUBEFLOW_WORKSPACE_SHA256", value="x")]
            },
            expected_error=ValueError,
        ),
    ],
)
def test_add_env(test_case):
    print("Executing test:", test_case.name)
    trainer_cr = models.TrainerV1alpha1Trainer(env=test_case.config["env"])
    try:
        k8s_workspace.add_env(trainer_cr, [{"name": "KUBEFLOW_WORKSPACE_SHA256", "value": SHA256}])
        assert test_case.expected_status == SUCCESS
        assert [(e.name, e.value) for e in trainer_cr.env or []] == test_case.expected_output
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


def test_wrap_container_command_keeps_argv(tmp_path):
    """The wrapped command receives its argv untouched, quotes and spaces included."""
    argv = ["printf", "[%s]\\n", "a b", "it's", '"q"', "$HOME", "*"]
    command = k8s_workspace.wrap_container_command(argv, f"cd {tmp_path}\n")
    assert command[:2] == ["bash", "-c"]
    assert command[3:] == ["kubeflow-workspace", *argv]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["[a b]", "[it's]", '["q"]', "[$HOME]", "[*]"]


def test_snapshot_from_archive(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "params.yaml").write_text("lr: 0.1\n")
    (tmp_path / "helpers.py").write_text("def f():\n    return 42\n")
    packed = packager.pack(tmp_path)
    snapshot = k8s_workspace.snapshot_from_archive(packed.archive, packed.sha256)
    assert snapshot == packed

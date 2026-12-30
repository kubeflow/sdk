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

"""Unit tests for the common options."""

import os
import pathlib
from unittest.mock import MagicMock, Mock

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container.backend import ContainerBackend
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
from kubeflow.trainer.backends.localprocess.backend import LocalProcessBackend
from kubeflow.trainer.options import Workspace
from kubeflow.trainer.options.common import WORKSPACE_KEY
from kubeflow.trainer.types.types import (
    BuiltinTrainer,
    CustomTrainer,
    CustomTrainerContainer,
    TorchTuneConfig,
)
from kubeflow.trainer.workspace import ConfigMapStore


def train_func():
    pass


CUSTOM_TRAINER = CustomTrainer(func=train_func)
CUSTOM_TRAINER_CONTAINER = CustomTrainerContainer(image="example.com/trainer:latest")


@pytest.fixture
def kubernetes_backend():
    backend = Mock(spec=KubernetesBackend)
    backend.__class__ = KubernetesBackend
    return backend


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="defaults", config={}),
        TestCase(
            name="all fields",
            config={
                "path": pathlib.Path("project"),
                "include": ["*.py"],
                "exclude": ["data/"],
                "store": ConfigMapStore(core_api=Mock()),
                "max_size_bytes": 1024,
            },
        ),
        TestCase(
            name="max size equal to the store limit",
            config={"store": ConfigMapStore(core_api=Mock()), "max_size_bytes": 900 * 1024},
        ),
        TestCase(
            name="empty path",
            expected_status=FAILED,
            config={"path": ""},
            expected_error=ValueError,
        ),
        TestCase(
            name="path of wrong type",
            expected_status=FAILED,
            config={"path": 42},
            expected_error=ValueError,
        ),
        TestCase(
            name="include is a string",
            expected_status=FAILED,
            config={"include": "*.py"},
            expected_error=ValueError,
        ),
        TestCase(
            name="exclude with a non-string pattern",
            expected_status=FAILED,
            config={"exclude": ["data/", 1]},
            expected_error=ValueError,
        ),
        TestCase(
            name="store of wrong type",
            expected_status=FAILED,
            config={"store": "configmap"},
            expected_error=ValueError,
        ),
        TestCase(
            name="zero max size",
            expected_status=FAILED,
            config={"max_size_bytes": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="boolean max size",
            expected_status=FAILED,
            config={"max_size_bytes": True},
            expected_error=ValueError,
        ),
        TestCase(
            name="max size above the store limit",
            expected_status=FAILED,
            config={"store": ConfigMapStore(core_api=Mock()), "max_size_bytes": 900 * 1024 + 1},
            expected_error=ValueError,
        ),
    ],
)
def test_workspace_validation(test_case):
    print("Executing test:", test_case.name)
    try:
        workspace = Workspace(**test_case.config)
        assert test_case.expected_status == SUCCESS
        for key, value in test_case.config.items():
            if key == "path":
                value = os.path.abspath(value)
            assert getattr(workspace, key) == value
        assert os.path.isabs(workspace.path)
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="store limit by default",
            config={"workspace": Workspace()},
            expected_output=900 * 1024,
        ),
        TestCase(
            name="smaller limit as a guardrail",
            config={"workspace": Workspace(max_size_bytes=4096)},
            expected_output=4096,
        ),
        TestCase(
            name="limit above the store limit",
            expected_status=FAILED,
            config={"workspace": Workspace(max_size_bytes=10 * 1024 * 1024)},
            expected_error=ValueError,
        ),
    ],
)
def test_workspace_size_limit(test_case):
    print("Executing test:", test_case.name)
    try:
        limit = test_case.config["workspace"].size_limit(ConfigMapStore(core_api=Mock()))
        assert test_case.expected_status == SUCCESS
        assert limit == test_case.expected_output
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="custom trainer", config={"trainer": CUSTOM_TRAINER}),
        TestCase(name="custom trainer container", config={"trainer": CUSTOM_TRAINER_CONTAINER}),
        TestCase(
            name="builtin trainer",
            expected_status=FAILED,
            config={"trainer": BuiltinTrainer(config=TorchTuneConfig())},
            expected_error=ValueError,
        ),
        TestCase(
            name="no trainer",
            expected_status=FAILED,
            config={"trainer": None},
            expected_error=ValueError,
        ),
        TestCase(
            name="second workspace option",
            expected_status=FAILED,
            config={"trainer": CUSTOM_TRAINER, "job_spec": {WORKSPACE_KEY: Workspace()}},
            expected_error=ValueError,
        ),
    ],
)
def test_workspace_application(test_case, kubernetes_backend):
    print("Executing test:", test_case.name)
    workspace = Workspace(path="project")
    job_spec = test_case.config.get("job_spec", {})
    try:
        workspace(job_spec, test_case.config["trainer"], kubernetes_backend)
        assert test_case.expected_status == SUCCESS
        # The option only records itself; the backend ships the workspace.
        assert job_spec == {WORKSPACE_KEY: workspace}
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


def test_workspace_resolves_path_when_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    workspace = Workspace(path="project")

    monkeypatch.chdir("/")

    assert workspace.path == str(tmp_path / "project")
    assert Workspace().path == "/"


@pytest.mark.parametrize("backend_class", [ContainerBackend, LocalProcessBackend])
def test_workspace_is_accepted_by_local_backends(backend_class):
    workspace = Workspace(path="project")
    job_spec = {}

    workspace(job_spec, CUSTOM_TRAINER, MagicMock(spec=backend_class))

    assert job_spec == {WORKSPACE_KEY: workspace}

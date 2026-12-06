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

"""
Unit tests for the LocalProcessBackend utils in the Kubeflow Trainer SDK.
"""

from pathlib import Path
import shutil
import sys

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess import utils as local_utils
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types

TORCH_RUNTIME = constants.DEFAULT_TRAINING_RUNTIME
BASIC_TRAIN_JOB_NAME = "test-job"


def dummy_training_function() -> None:
    """Dummy training function for testing."""
    print("Training started")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="venv created with the interpreter running the SDK",
            expected_status=SUCCESS,
            config={
                "sys_executable": "/sdk/.venv/bin/python",
                "path": {"python": "/opt/conda/bin/python", "python3": "/usr/bin/python3"},
            },
            expected_output="/sdk/.venv/bin/python",
        ),
        TestCase(
            name="interpreter path with a space is shell-quoted",
            expected_status=SUCCESS,
            config={
                "sys_executable": "/Users/John Doe/sdk/.venv/bin/python",
                "path": {"python": "/usr/bin/python"},
            },
            expected_output="'/Users/John Doe/sdk/.venv/bin/python'",
        ),
        TestCase(
            name="fall back to python on PATH when the interpreter is unknown",
            expected_status=SUCCESS,
            config={
                "sys_executable": "",
                "path": {"python": "/usr/bin/python", "python3": "/usr/bin/python3"},
            },
            expected_output="/usr/bin/python",
        ),
        TestCase(
            name="fall back to python3 on PATH when python is missing",
            expected_status=SUCCESS,
            config={
                "sys_executable": "",
                "path": {"python3": "/usr/bin/python3"},
            },
            expected_output="/usr/bin/python3",
        ),
        TestCase(
            name="no python interpreter found",
            expected_status=FAILED,
            config={"sys_executable": "", "path": {}},
            expected_error=ValueError,
        ),
    ],
)
def test_get_local_train_job_script_python_bin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_case: TestCase
) -> None:
    """Test which Python interpreter get_local_train_job_script() uses to create the venv."""
    print("Executing test:", test_case.name)

    monkeypatch.setattr(sys, "executable", test_case.config["sys_executable"])
    monkeypatch.setattr(shutil, "which", lambda name: test_case.config["path"].get(name))

    venv_dir = str(tmp_path)
    runtime = types.Runtime(
        name=TORCH_RUNTIME,
        trainer=local_utils.get_local_runtime_trainer(
            runtime_name=TORCH_RUNTIME,
            venv_dir=venv_dir,
            framework="torch",
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
    trainer = types.CustomTrainer(func=dummy_training_function)

    def get_script() -> tuple[str, str, str]:
        return local_utils.get_local_train_job_script(
            train_job_name=BASIC_TRAIN_JOB_NAME,
            venv_dir=venv_dir,
            trainer=trainer,
            runtime=runtime,
        )

    if test_case.expected_status == FAILED:
        assert test_case.expected_error is not None
        with pytest.raises(test_case.expected_error):
            get_script()
    else:
        _, _, script = get_script()
        assert f"{test_case.expected_output} -m venv --without-pip {venv_dir}" in script

    print("test execution complete")

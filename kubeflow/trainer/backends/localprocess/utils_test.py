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

"""Unit tests for LocalProcessBackend utility functions."""

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess import (
    constants as local_constants,
    utils as local_utils,
)
from kubeflow.trainer.backends.localprocess.types import LocalRuntimeTrainer
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types


def sample_train_func():
    print("Training without args")


def sample_train_func_with_args(lr: float, epochs: int):
    print(f"Training with lr={lr}, epochs={epochs}")


def _make_runtime(trainer_obj: types.RuntimeTrainer | None) -> types.Runtime:
    runtime = types.Runtime(
        name=constants.DEFAULT_TRAINING_RUNTIME,
        trainer=trainer_obj,  # type: ignore[arg-type]
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
    return runtime


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="no func args generates zero-arg call",
            expected_status=SUCCESS,
            config={
                "func": sample_train_func,
                "func_args": None,
                "has_trainer": True,
            },
            expected_output="sample_train_func()",
        ),
        TestCase(
            name="func args unpacks kwargs",
            expected_status=SUCCESS,
            config={
                "func": sample_train_func_with_args,
                "func_args": {"lr": 0.01, "epochs": 5},
                "has_trainer": True,
            },
            expected_output="sample_train_func_with_args(**{'lr': 0.01, 'epochs': 5})",
        ),
        TestCase(
            name="missing runtime trainer raises ValueError",
            expected_status=FAILED,
            config={
                "func": sample_train_func,
                "func_args": None,
                "has_trainer": False,
            },
            expected_error=ValueError,
            expected_output="Runtime must have a trainer",
        ),
    ],
)
def test_get_command_using_train_func(tmp_path, test_case: TestCase):
    """Test get_command_using_train_func script generation and kwargs unpacking."""
    runtime_trainer = None
    if test_case.config["has_trainer"]:
        runtime_trainer = types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image=local_constants.LOCAL_RUNTIME_IMAGE,
        )
        runtime_trainer.set_command(("python",))

    runtime = _make_runtime(runtime_trainer)
    job_name = "test-job"

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            local_utils.get_command_using_train_func(
                runtime=runtime,
                train_func=test_case.config["func"],
                train_func_parameters=test_case.config["func_args"],
                venv_dir=str(tmp_path),
                train_job_name=job_name,
            )
    else:
        entrypoint = local_utils.get_command_using_train_func(
            runtime=runtime,
            train_func=test_case.config["func"],
            train_func_parameters=test_case.config["func_args"],
            venv_dir=str(tmp_path),
            train_job_name=job_name,
        )

        script_path = tmp_path / local_constants.LOCAL_EXEC_FILENAME.format(job_name)
        assert script_path.exists()
        script_content = script_path.read_text()
        assert test_case.expected_output in script_content
        assert str(script_path) in entrypoint


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid local runtime trainer with func_args",
            expected_status=SUCCESS,
            config={
                "use_local_trainer": True,
                "func": sample_train_func_with_args,
                "func_args": {"lr": 0.001, "epochs": 3},
            },
            expected_output="sample_train_func_with_args(**{'lr': 0.001, 'epochs': 3})",
        ),
        TestCase(
            name="non-LocalRuntimeTrainer formats type in ValueError",
            expected_status=FAILED,
            config={
                "use_local_trainer": False,
                "func": sample_train_func,
                "func_args": None,
            },
            expected_error=ValueError,
            expected_output="Invalid Runtime Trainer type: <class 'kubeflow.trainer.types.types.RuntimeTrainer'>",
        ),
    ],
)
def test_get_local_train_job_script(tmp_path, test_case: TestCase):
    """Test get_local_train_job_script with valid and invalid runtime trainer types."""
    if test_case.config["use_local_trainer"]:
        runtime_trainer: types.RuntimeTrainer = LocalRuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image=local_constants.LOCAL_RUNTIME_IMAGE,
            packages=["torch"],
        )
    else:
        runtime_trainer = types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image=local_constants.LOCAL_RUNTIME_IMAGE,
        )
    runtime_trainer.set_command(("python",))

    runtime = _make_runtime(runtime_trainer)
    trainer = types.CustomTrainer(
        func=test_case.config["func"],
        func_args=test_case.config["func_args"],
    )
    job_name = "script-job"

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            local_utils.get_local_train_job_script(
                train_job_name=job_name,
                venv_dir=str(tmp_path),
                trainer=trainer,
                runtime=runtime,
            )
    else:
        cmd = local_utils.get_local_train_job_script(
            train_job_name=job_name,
            venv_dir=str(tmp_path),
            trainer=trainer,
            runtime=runtime,
        )
        assert cmd[0] == "bash"
        assert cmd[1] == "-c"
        script_path = tmp_path / local_constants.LOCAL_EXEC_FILENAME.format(job_name)
        assert test_case.expected_output in script_path.read_text()

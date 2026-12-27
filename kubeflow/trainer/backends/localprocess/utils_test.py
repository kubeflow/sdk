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

import builtins
from pathlib import Path
from typing import Any

import pytest

from kubeflow.test.common import SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess import utils
from kubeflow.trainer.backends.localprocess.constants import LOCAL_RUNTIME_IMAGE
from kubeflow.trainer.backends.localprocess.types import LocalRuntimeTrainer
from kubeflow.trainer.types import types


def _build_runtime() -> types.Runtime:
    trainer = LocalRuntimeTrainer(
        trainer_type=types.TrainerType.CUSTOM_TRAINER,
        framework="torch",
        image=LOCAL_RUNTIME_IMAGE,
    )
    trainer.set_command(("python",))
    return types.Runtime(
        name="test-runtime",
        trainer=trainer,
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )


def train_with_kwargs(lr: float, num_epochs: int) -> None:
    print(f"Training with lr={lr}, num_epochs={num_epochs}")


def train_with_no_args() -> None:
    print("Training with no arguments")


def train_with_cp1252_text() -> None:
    print("modèle prêt")


def train_with_non_cp1252_text() -> None:
    print("loss → 0.1 ✅")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="train func with parameters is called with kwargs unpacking",
            expected_status=SUCCESS,
            config={
                "train_func": train_with_kwargs,
                "train_func_parameters": {"lr": 0.01, "num_epochs": 5},
            },
            expected_output=f"{train_with_kwargs.__name__}(**{{'lr': 0.01, 'num_epochs': 5}})",
        ),
        TestCase(
            name="train func without parameters is called with no arguments",
            expected_status=SUCCESS,
            config={
                "train_func": train_with_no_args,
                "train_func_parameters": None,
            },
            expected_output=f"{train_with_no_args.__name__}()",
        ),
    ],
)
def test_get_command_using_train_func(test_case: TestCase, tmp_path: Path) -> None:
    runtime = _build_runtime()

    utils.get_command_using_train_func(
        runtime=runtime,
        train_func=test_case.config["train_func"],
        train_func_parameters=test_case.config["train_func_parameters"],
        venv_dir=str(tmp_path),
        train_job_name="test-job",
    )

    func_file = tmp_path / "train_test-job.py"
    generated_code = func_file.read_text()

    assert test_case.expected_output in generated_code
    # The generated call must be valid Python that we can actually compile and execute,
    # proving the training function receives its arguments as named parameters rather
    # than as a single positional dict.
    namespace: dict = {}
    exec(generated_code, namespace)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="cp1252 representable non-ASCII text is written as UTF-8",
            expected_status=SUCCESS,
            config={"train_func": train_with_cp1252_text},
            expected_output="modèle prêt",
        ),
        TestCase(
            name="non-cp1252 text is written as UTF-8",
            expected_status=SUCCESS,
            config={"train_func": train_with_non_cp1252_text},
            expected_output="loss → 0.1 ✅",
        ),
    ],
)
def test_get_command_using_train_func_writes_utf8(
    test_case: TestCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = builtins.open

    def cp1252_default_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "b" not in mode and "w" in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", cp1252_default_open)

    utils.get_command_using_train_func(
        runtime=_build_runtime(),
        train_func=test_case.config["train_func"],
        train_func_parameters=None,
        venv_dir=str(tmp_path),
        train_job_name="test-job",
    )

    func_file = tmp_path / "train_test-job.py"
    generated_code = func_file.read_text(encoding="utf-8")

    assert test_case.expected_output in generated_code
    compile(generated_code, str(func_file), "exec")

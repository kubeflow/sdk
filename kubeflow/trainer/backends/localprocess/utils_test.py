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


def train_with_unicode() -> None:
    print("Training progress: ██ 100%")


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
        TestCase(
            name="train func with unicode characters is written as utf-8",
            expected_status=SUCCESS,
            config={
                "train_func": train_with_unicode,
                "train_func_parameters": None,
            },
            expected_output="Training progress: ██ 100%",
        ),
    ],
)
def test_get_command_using_train_func(
    test_case: TestCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _build_runtime()
    real_open = open

    def _open_ascii_default(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "b" not in mode and "encoding" not in kwargs and len(args) < 2:
            kwargs["encoding"] = "ascii"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(utils, "open", _open_ascii_default, raising=False)

    utils.get_command_using_train_func(
        runtime=runtime,
        train_func=test_case.config["train_func"],
        train_func_parameters=test_case.config["train_func_parameters"],
        venv_dir=str(tmp_path),
        train_job_name="test-job",
    )

    func_file = tmp_path / "train_test-job.py"
    generated_code = func_file.read_text(encoding="utf-8")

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
            name="empty pip_index_urls omits index-url flags",
            expected_status=SUCCESS,
            config={
                "runtime_packages": [],
                "pip_index_urls": [],
                "trainer_packages": ["numpy"],
                "quiet": True,
            },
            expected_output={
                "must_contain": ["--quiet", '"numpy"'],
                "must_not_contain": ["--index-url", "--extra-index-url"],
            },
        ),
        TestCase(
            name="blank pip_index_urls entries are ignored",
            expected_status=SUCCESS,
            config={
                "runtime_packages": [],
                "pip_index_urls": ["", "   "],
                "trainer_packages": ["numpy"],
                "quiet": True,
            },
            expected_output={
                "must_contain": ["--quiet", '"numpy"'],
                "must_not_contain": ["--index-url", "--extra-index-url"],
            },
        ),
        TestCase(
            name="blank extra pip_index_url entries are skipped",
            expected_status=SUCCESS,
            config={
                "runtime_packages": [],
                "pip_index_urls": ["https://pypi.org/simple", ""],
                "trainer_packages": ["numpy"],
                "quiet": True,
            },
            expected_output={
                "must_contain": ["--quiet", "--index-url https://pypi.org/simple", '"numpy"'],
                "must_not_contain": ["--extra-index-url"],
            },
        ),
        TestCase(
            name="single pip_index_url sets --index-url",
            expected_status=SUCCESS,
            config={
                "runtime_packages": ["torch"],
                "pip_index_urls": ["https://pypi.org/simple"],
                "trainer_packages": ["numpy"],
                "quiet": True,
            },
            expected_output={
                "must_contain": [
                    "--quiet",
                    "--index-url https://pypi.org/simple",
                    '"torch" "numpy"',
                ],
                "must_not_contain": ["--extra-index-url"],
            },
        ),
        TestCase(
            name="multiple pip_index_urls set --index-url and --extra-index-url",
            expected_status=SUCCESS,
            config={
                "runtime_packages": [],
                "pip_index_urls": [
                    "https://pypi.org/simple",
                    "https://extra.example.com/simple",
                ],
                "trainer_packages": ["numpy"],
                "quiet": False,
            },
            expected_output={
                "must_contain": [
                    "--index-url https://pypi.org/simple",
                    "--extra-index-url https://extra.example.com/simple",
                    '"numpy"',
                ],
                "must_not_contain": ["--quiet"],
            },
        ),
    ],
)
def test_get_dependencies_command(test_case: TestCase) -> None:
    cmd = utils.get_dependencies_command(**test_case.config)

    for expected in test_case.expected_output["must_contain"]:
        assert expected in cmd
    for unexpected in test_case.expected_output["must_not_contain"]:
        assert unexpected not in cmd


def test_get_local_train_job_script_invalid_runtime_trainer(tmp_path: Path) -> None:
    invalid_runtime = types.Runtime(
        name="invalid-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image="python:3.12",
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
    trainer = types.CustomTrainer(func=train_with_no_args)

    with pytest.raises(
        ValueError, match=r"Invalid Runtime Trainer type: <class .*RuntimeTrainer'>"
    ):
        utils.get_local_train_job_script(
            train_job_name="test-job",
            venv_dir=str(tmp_path),
            trainer=trainer,
            runtime=invalid_runtime,
        )

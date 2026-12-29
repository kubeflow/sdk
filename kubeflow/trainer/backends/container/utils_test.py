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

import pytest

from kubeflow.common.constants import UNKNOWN
from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container import utils as container_utils
from kubeflow.trainer.backends.container.types import ContainerBackendConfig
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types


def simple_train_func():
    print("Training...")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="no packages returns empty string",
            expected_status=SUCCESS,
            config={"packages": None},
            expected_output="",
        ),
        TestCase(
            name="single package with defaults",
            expected_status=SUCCESS,
            config={"packages": ["torchvision"]},
            expected_output=(
                "if PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1"
                " python -m pip install --no-warn-script-location"
                " --index-url https://pypi.org/simple "
                " --user torchvision >/tmp/pip_install.log 2>&1; then"
                ' echo "Successfully installed Python packages (user): torchvision";'
                " elif PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1"
                " python -m pip install --no-warn-script-location"
                " --index-url https://pypi.org/simple "
                " torchvision >>/tmp/pip_install.log 2>&1; then"
                ' echo "Successfully installed Python packages (system-wide): torchvision";'
                " else"
                ' echo "ERROR: Failed to install Python packages: torchvision" >&2;'
                " cat /tmp/pip_install.log >&2; exit 1;"
                " fi && "
            ),
        ),
        TestCase(
            name="multiple packages with custom index",
            expected_status=SUCCESS,
            config={
                "packages": ["torchvision", "transformers[torch]"],
                "pip_index_urls": [
                    "https://pypi.org/simple",
                    "https://download.pytorch.org/whl/cpu",
                ],
            },
            expected_output=(
                "if PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1"
                " python -m pip install --no-warn-script-location"
                " --index-url https://pypi.org/simple"
                " --extra-index-url https://download.pytorch.org/whl/cpu"
                " --user torchvision 'transformers[torch]'"
                " >/tmp/pip_install.log 2>&1; then"
                ' echo "Successfully installed Python packages (user):'
                " torchvision 'transformers[torch]'\";"
                " elif PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1"
                " python -m pip install --no-warn-script-location"
                " --index-url https://pypi.org/simple"
                " --extra-index-url https://download.pytorch.org/whl/cpu"
                " torchvision 'transformers[torch]'"
                " >>/tmp/pip_install.log 2>&1; then"
                ' echo "Successfully installed Python packages (system-wide):'
                " torchvision 'transformers[torch]'\";"
                " else"
                ' echo "ERROR: Failed to install Python packages:'
                " torchvision 'transformers[torch]'\" >&2;"
                " cat /tmp/pip_install.log >&2; exit 1;"
                " fi && "
            ),
        ),
    ],
)
def test_build_pip_install_cmd(test_case: TestCase):
    """Test pip install command generation."""
    print("Executing test:", test_case.name)
    try:
        trainer = types.CustomTrainer(
            func=simple_train_func,
            packages_to_install=test_case.config.get("packages"),
            pip_index_urls=test_case.config.get("pip_index_urls"),
        )
        result = container_utils.build_pip_install_cmd(trainer)

        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="empty list is not complete",
            expected_status=SUCCESS,
            config={"statuses": []},
            expected_output=UNKNOWN,
        ),
        TestCase(
            name="all unknown is not complete",
            expected_status=SUCCESS,
            config={"statuses": [UNKNOWN, UNKNOWN]},
            expected_output=UNKNOWN,
        ),
        TestCase(
            name="all complete is complete",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_COMPLETE, constants.TRAINJOB_COMPLETE]},
            expected_output=constants.TRAINJOB_COMPLETE,
        ),
        TestCase(
            name="complete with unknown is not complete",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_COMPLETE, UNKNOWN]},
            expected_output=UNKNOWN,
        ),
        TestCase(
            name="failed takes precedence",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_COMPLETE, constants.TRAINJOB_FAILED]},
            expected_output=constants.TRAINJOB_FAILED,
        ),
        TestCase(
            name="running takes precedence over complete",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_RUNNING, constants.TRAINJOB_COMPLETE]},
            expected_output=constants.TRAINJOB_RUNNING,
        ),
        TestCase(
            name="created with unknown is created",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_CREATED, UNKNOWN]},
            expected_output=constants.TRAINJOB_CREATED,
        ),
    ],
)
def test_aggregate_status_from_containers(test_case: TestCase):
    """Test aggregation of container statuses into a TrainJob status."""
    print("Executing test:", test_case.name)
    result = container_utils.aggregate_status_from_containers(test_case.config["statuses"])
    assert result == test_case.expected_output
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid function",
            expected_status=SUCCESS,
            config={"func": simple_train_func},
        ),
        TestCase(
            name="non python function",
            expected_status=FAILED,
            config={"func": "not_a_function"},
            expected_error=ValueError,
            expected_output="Function must be a Python function.",
        ),
        TestCase(
            name="lambda function",
            expected_status=FAILED,
            config={"func": lambda: None},
            expected_error=ValueError,
            expected_output="Lambda functions are not supported.",
        ),
    ],
)
def test_get_training_script_code(test_case: TestCase):
    """Test training script generation."""

    trainer = types.CustomTrainer(func=test_case.config["func"])

    if test_case.expected_status == SUCCESS:
        code = container_utils.get_training_script_code(trainer)

        assert "def simple_train_func" in code
        assert "simple_train_func()" in code
    else:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            container_utils.get_training_script_code(trainer)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="Kaggle dataset initializer with access token",
            expected_status=SUCCESS,
            config={
                "get_initializer": container_utils.get_dataset_initializer,
                "initializer": types.KaggleDatasetInitializer(
                    storage_uri="kaggle://datasets/uciml/iris", access_token="kaggle-token"
                ),
            },
            expected_output={
                "name": "dataset-initializer",
                "env": {
                    "STORAGE_URI": "kaggle://datasets/uciml/iris",
                    "OUTPUT_PATH": constants.DATASET_PATH,
                    "ACCESS_TOKEN": "kaggle-token",
                },
            },
        ),
        TestCase(
            name="Kaggle model initializer without access token",
            expected_status=SUCCESS,
            config={
                "get_initializer": container_utils.get_model_initializer,
                "initializer": types.KaggleModelInitializer(
                    storage_uri="kaggle://models/google/bert/tensorFlow2/answer-equivalence-bem"
                ),
            },
            expected_output={
                "name": "model-initializer",
                "env": {
                    "STORAGE_URI": "kaggle://models/google/bert/tensorFlow2/answer-equivalence-bem",
                    "OUTPUT_PATH": constants.MODEL_PATH,
                },
            },
        ),
    ],
)
def test_get_kaggle_initializer(test_case: TestCase) -> None:
    """Test that Kaggle initializers pass the storage URI and token to the container."""
    print("Executing test:", test_case.name)

    container = test_case.config["get_initializer"](
        test_case.config["initializer"], ContainerBackendConfig()
    )

    assert test_case.expected_status == SUCCESS
    assert container.name == test_case.expected_output["name"]
    assert container.env == test_case.expected_output["env"]
    print("test execution complete")

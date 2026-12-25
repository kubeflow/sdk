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

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from kubeflow.common.constants import UNKNOWN
from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container import utils as container_utils
from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter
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
            name="pull succeeds when the stream has no error",
            expected_status=SUCCESS,
            config={
                "image": "pytorch/pytorch:2.5.1",
                "events": [{"status": "Pulling fs layer"}, {"status": "Pull complete"}],
                "present_after_pull": True,
            },
            expected_output=("pytorch/pytorch", "2.5.1"),
        ),
        TestCase(
            name="image without a tag pulls latest",
            expected_status=SUCCESS,
            config={
                "image": "localhost:5000/busybox",
                "events": [],
                "present_after_pull": True,
            },
            expected_output=("localhost:5000/busybox", "latest"),
        ),
        TestCase(
            name="error in the pull stream is raised with its message",
            expected_status=FAILED,
            config={
                "image": "localhost:5000/busybox:broken",
                "events": [
                    {"status": "Pulling fs layer"},
                    {"error": "short read: expected 2206402 bytes but got 0: unexpected EOF"},
                ],
                "present_after_pull": False,
            },
            expected_error=RuntimeError,
            expected_output="short read: expected 2206402 bytes but got 0: unexpected EOF",
        ),
        TestCase(
            name="stream that ends without an error or the image fails",
            expected_status=FAILED,
            config={
                "image": "localhost:5000/busybox:aborted",
                "events": [{"status": "Pulling fs layer"}],
                "present_after_pull": False,
            },
            expected_error=RuntimeError,
            expected_output="image not present after pull",
        ),
    ],
)
@pytest.mark.parametrize("pull_policy", ["IfNotPresent", "Always"])
@pytest.mark.parametrize("adapter_class", [DockerClientAdapter, PodmanClientAdapter])
def test_maybe_pull_image_stream(
    adapter_class: type[DockerClientAdapter] | type[PodmanClientAdapter],
    pull_policy: str,
    test_case: TestCase,
) -> None:
    """Test that pull errors and missing images are reported for both runtimes."""
    print("Executing test:", test_case.name)
    image = test_case.config["image"]
    is_docker = adapter_class is DockerClientAdapter
    adapter = adapter_class.__new__(adapter_class)
    adapter.client = MagicMock()
    pull = adapter.client.api.pull if is_docker else adapter.client.images.pull
    pulled = []

    def stream_events(*args: object, **kwargs: object) -> Iterator[dict[str, str]]:
        yield from test_case.config["events"]
        pulled.append(True)

    def get_image(name: str) -> MagicMock:
        if pulled and test_case.config["present_after_pull"]:
            return MagicMock()
        raise Exception("No such image")

    pull.side_effect = stream_events
    adapter.client.images.get.side_effect = get_image

    if test_case.expected_status == SUCCESS:
        container_utils.maybe_pull_image(adapter, image, pull_policy)
        if is_docker:
            repository, tag = test_case.expected_output
            pull.assert_called_once_with(repository, tag=tag, stream=True, decode=True)
        else:
            pull.assert_called_once_with(image, stream=True, decode=True)
    else:
        with pytest.raises(test_case.expected_error) as exc_info:
            container_utils.maybe_pull_image(adapter, image, pull_policy)
        assert test_case.expected_output in str(exc_info.value)
        assert "No such image" not in str(exc_info.value)
    print("test execution complete")


def test_podman_pull_image_error_detail_only() -> None:
    """Test that a Podman error event with only errorDetail is reported."""
    adapter = PodmanClientAdapter.__new__(PodmanClientAdapter)
    adapter.client = MagicMock()
    adapter.client.images.pull.return_value = iter(
        [
            {"status": "Pulling fs layer", "progressDetail": {}, "id": "25f1d6b1951a"},
            {"progressDetail": {}, "errorDetail": {"message": "blob unknown to registry"}},
        ]
    )

    with pytest.raises(RuntimeError, match="blob unknown to registry"):
        adapter.pull_image("localhost:5000/busybox:broken")

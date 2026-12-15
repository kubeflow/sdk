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

import decimal

import pytest

from kubeflow.common.constants import UNKNOWN
from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container import utils as container_utils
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
            name="complete with unknown is complete",
            expected_status=SUCCESS,
            config={"statuses": [constants.TRAINJOB_COMPLETE, UNKNOWN]},
            expected_output=constants.TRAINJOB_COMPLETE,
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
    "resources_per_node,expected",
    [
        (None, (None, None)),
        ({}, (None, None)),
        ({"gpu": 1}, (None, None)),
        ({"cpu": 5}, (5.0, None)),
        ({"cpu": "5"}, (5.0, None)),
        ({"cpu": 2.5}, (2.5, None)),
        ({"cpu": "500m"}, (0.5, None)),
        ({"memory": "10G"}, (None, 10 * 10**9)),
        ({"memory": "2Gi"}, (None, 2 * 1024**3)),
        ({"memory": "512Mi"}, (None, 512 * 1024**2)),
        ({"memory": "1.5Gi"}, (None, 3 * 1024**3 // 2)),
        ({"memory": 1024}, (None, 1024)),
        ({"cpu": 2, "memory": "2Gi"}, (2.0, 2 * 1024**3)),
        ({"gpu": 4, "cpu": 8, "memory": "32G"}, (8.0, 32 * 10**9)),
    ],
)
def test_container_resource_limits(
    resources_per_node: dict | None, expected: tuple[float | None, int | None]
):
    assert container_utils.container_resource_limits(resources_per_node) == expected


@pytest.mark.parametrize(
    "resources_per_node",
    [
        {"cpu": "two"},
        {"cpu": "5x"},
        {"cpu": 0},
        {"cpu": -1},
        {"cpu": True},
        {"memory": "10 gigabytes"},
        {"memory": "2g"},
        {"memory": "2GB"},
        {"memory": "Gi"},
        {"memory": 0},
        {"memory": True},
    ],
)
def test_container_resource_limits_rejects_unparseable_values(resources_per_node: dict):
    # A value the runtime cannot apply must not be dropped silently: that is the
    # bug this translation exists to fix.
    with pytest.raises(ValueError):
        container_utils.container_resource_limits(resources_per_node)


@pytest.mark.parametrize(
    "cpu",
    [float("inf"), float("-inf"), float("nan"), "inf", "nan", "Infinity", 10**400],
)
def test_container_resource_limits_rejects_non_finite_cpu(cpu: object) -> None:
    # A non-finite value would reach the adapter and raise OverflowError when it
    # converts to nano_cpus or a quota, so it is rejected here with the same
    # error as any other unreadable value.
    with pytest.raises(ValueError, match="not a finite number of CPUs"):
        container_utils.container_resource_limits({"cpu": cpu})


@pytest.mark.parametrize(
    "memory,expected_bytes",
    [
        ("1.001G", 1_001_000_000),
        ("2.5G", 2_500_000_000),
        ("0.1k", 100),
        ("1.5Gi", 1_610_612_736),
    ],
)
def test_container_resource_limits_converts_fractional_memory_exactly(
    memory: str, expected_bytes: int
) -> None:
    # float arithmetic turns 1.001G into 1000999999, a byte count nobody asked
    # for; the conversion has to be exact.
    assert container_utils.container_resource_limits({"memory": memory}) == (None, expected_bytes)


def test_container_resource_limits_ignores_decimal_context() -> None:
    # The conversion must not depend on the caller's Decimal context: at a
    # precision of 3 the product would round to 1000000000 bytes.
    with decimal.localcontext() as context:
        context.prec = 3
        assert container_utils.container_resource_limits({"memory": "1.001G"}) == (
            None,
            1_001_000_000,
        )
        # Thirty-one significant digits would round up to the next byte under
        # the default precision.
        assert container_utils.container_resource_limits(
            {"memory": "0.99999999999999999999999999999G"}
        ) == (None, 999_999_999)


def test_container_resource_limits_accepts_padded_memory_quantity() -> None:
    # A long run of zeros carries no value, but it would still count towards the
    # interpreter's integer-conversion digit limit if it reached int().
    padded = "1." + "0" * 5000 + "G"
    assert container_utils.container_resource_limits({"memory": padded}) == (None, 10**9)

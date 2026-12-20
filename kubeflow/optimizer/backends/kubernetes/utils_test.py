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

from kubeflow_katib_api import models
import pytest

from kubeflow.optimizer.backends.kubernetes.utils import (
    convert_value,
    get_algorithm_from_katib_spec,
    get_objectives_from_katib_spec,
)
from kubeflow.optimizer.types.algorithm_types import GridSearch, RandomSearch
from kubeflow.optimizer.types.optimization_types import Direction, Objective
from kubeflow.test.common import FAILED, SUCCESS, TestCase


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="int", config={"args": ("42", int)}, expected_output=42),
        TestCase(name="float", config={"args": ("3.14", float)}, expected_output=3.14),
        TestCase(name="bool-1", config={"args": ("1", bool)}, expected_output=True),
        TestCase(name="bool-0", config={"args": ("0", bool)}, expected_output=False),
        TestCase(name="bool-true", config={"args": ("true", bool)}, expected_output=True),
        TestCase(name="bool-false", config={"args": ("false", bool)}, expected_output=False),
        TestCase(name="unhandled-type", config={"args": ("hello", list)}, expected_output="hello"),
        TestCase(name="single-type-union", config={"args": ("42", int | None)}, expected_output=42),
        TestCase(
            name="multi-type-union", config={"args": ("42", int | str | None)}, expected_output="42"
        ),
    ],
)
def test_convert_value(test_case: TestCase):
    """Test convert_value handles both basic types and T | None syntax."""
    print("Executing test:", test_case.name)
    try:
        result = convert_value(*test_case.config["args"])
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)
    else:
        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output
        assert isinstance(result, type(test_case.expected_output))
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="grid-search",
            config={"algorithm": models.V1beta1AlgorithmSpec(algorithmName="grid")},
            expected_output=GridSearch(),
        ),
        TestCase(
            name="random-search-with-setting",
            config={
                "algorithm": models.V1beta1AlgorithmSpec(
                    algorithmName="random",
                    algorithmSettings=[
                        models.V1beta1AlgorithmSetting(name="random_state", value="42")
                    ],
                )
            },
            expected_output=RandomSearch(random_state=42),
        ),
        TestCase(
            name="random-search-default",
            config={"algorithm": models.V1beta1AlgorithmSpec(algorithmName="random")},
            expected_output=RandomSearch(random_state=None),
        ),
        TestCase(
            name="random-search-none-setting",
            config={
                "algorithm": models.V1beta1AlgorithmSpec(
                    algorithmName="random",
                    algorithmSettings=[
                        models.V1beta1AlgorithmSetting(name="random_state", value=None)
                    ],
                )
            },
            expected_output=RandomSearch(random_state=None),
        ),
        TestCase(
            name="unsupported-algorithm",
            config={
                "algorithm": models.V1beta1AlgorithmSpec(algorithmName="bayesianoptimization"),
                "error_msg": "Kubeflow SDK doesn't support bayesianoptimization algorithm.",
            },
            expected_status=FAILED,
            expected_error=ValueError,
        ),
        TestCase(
            name="missing-algorithm-name",
            config={
                "algorithm": models.V1beta1AlgorithmSpec(algorithmName=None),
                "error_msg": "Kubeflow SDK doesn't support None algorithm.",
            },
            expected_status=FAILED,
            expected_error=ValueError,
        ),
    ],
)
def test_get_algorithm_from_katib_spec(test_case: TestCase):
    """Test get_algorithm_from_katib_spec parses supported and unsupported specs."""
    print("Executing test:", test_case.name)
    try:
        result = get_algorithm_from_katib_spec(test_case.config["algorithm"])
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)
        assert test_case.config["error_msg"] in str(e)
    else:
        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="single-objective",
            config={
                "objective": models.V1beta1ObjectiveSpec(
                    objectiveMetricName="loss",
                    type="minimize",
                )
            },
            expected_output=[Objective(metric="loss", direction=Direction.MINIMIZE)],
        ),
        TestCase(
            name="objective-with-additional-metrics",
            config={
                "objective": models.V1beta1ObjectiveSpec(
                    objectiveMetricName="accuracy",
                    additionalMetricNames=["f1", "precision"],
                    type="maximize",
                )
            },
            expected_output=[
                Objective(metric="accuracy", direction=Direction.MAXIMIZE),
                Objective(metric="f1", direction=Direction.MAXIMIZE),
                Objective(metric="precision", direction=Direction.MAXIMIZE),
            ],
        ),
        TestCase(
            name="missing-objective-metric",
            config={
                "objective": models.V1beta1ObjectiveSpec(
                    objectiveMetricName=None,
                    type="minimize",
                ),
                "error_msg": "Objective metric name cannot be empty",
            },
            expected_status=FAILED,
            expected_error=ValueError,
        ),
    ],
)
def test_get_objectives_from_katib_spec(test_case: TestCase):
    """Test get_objectives_from_katib_spec handles metrics and missing metric names."""
    print("Executing test:", test_case.name)
    try:
        result = get_objectives_from_katib_spec(test_case.config["objective"])
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)
        assert test_case.config["error_msg"] in str(e)
    else:
        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output
    print("test execution complete")

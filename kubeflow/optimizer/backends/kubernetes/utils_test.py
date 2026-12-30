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
    get_search_space_from_katib_spec,
)
from kubeflow.optimizer.constants import constants
from kubeflow.optimizer.types.algorithm_types import RandomSearch
from kubeflow.optimizer.types.search_types import CategoricalSearchSpace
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
            name="unsupported-algorithm",
            config={"algorithm": models.V1beta1AlgorithmSpec(algorithm_name="unsupported-algo")},
            expected_status=FAILED,
            expected_error=ValueError,
        ),
        TestCase(
            name="random-search-with-settings",
            config={
                "algorithm": models.V1beta1AlgorithmSpec(
                    algorithm_name="random",
                    algorithm_settings=[
                        models.V1beta1AlgorithmSetting(name="random_state", value="42")
                    ],
                )
            },
            expected_output=RandomSearch(random_state=42),
        ),
    ],
)
def test_get_algorithm_from_katib_spec(test_case: TestCase):
    """Test get_algorithm_from_katib_spec handles unsupported algorithms and settings."""
    try:
        result = get_algorithm_from_katib_spec(test_case.config["algorithm"])
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)
    else:
        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output


def test_get_objectives_from_katib_spec_empty_metric():
    """Test get_objectives_from_katib_spec raises ValueError when metric name is empty."""
    objective = models.V1beta1ObjectiveSpec(type="maximize", objective_metric_name=None)
    with pytest.raises(ValueError, match="Objective metric name cannot be empty"):
        get_objectives_from_katib_spec(objective)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid-categorical",
            config={
                "parameters": [
                    models.V1beta1ParameterSpec(
                        name="optimizer",
                        parameter_type=constants.CATEGORICAL_PARAMETERS,
                        feasible_space=models.V1beta1FeasibleSpace(list=["adam", "sgd"]),
                    )
                ]
            },
            expected_output={"optimizer": CategoricalSearchSpace(choices=["adam", "sgd"])},
        ),
        TestCase(
            name="invalid-categorical-missing-list",
            config={
                "parameters": [
                    models.V1beta1ParameterSpec(
                        name="optimizer",
                        parameter_type=constants.CATEGORICAL_PARAMETERS,
                        feasible_space=models.V1beta1FeasibleSpace(),
                    )
                ]
            },
            expected_status=FAILED,
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid-continuous-missing-bounds",
            config={
                "parameters": [
                    models.V1beta1ParameterSpec(
                        name="lr",
                        parameter_type=constants.DOUBLE_PARAMETER,
                        feasible_space=models.V1beta1FeasibleSpace(min="0.01"),
                    )
                ]
            },
            expected_status=FAILED,
            expected_error=ValueError,
        ),
    ],
)
def test_get_search_space_from_katib_spec(test_case: TestCase):
    """Test get_search_space_from_katib_spec handles categorical and invalid parameters."""
    try:
        result = get_search_space_from_katib_spec(test_case.config["parameters"])
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)
    else:
        assert test_case.expected_status == SUCCESS
        assert result == test_case.expected_output

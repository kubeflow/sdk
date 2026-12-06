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

from dataclasses import dataclass

from kubeflow_katib_api import models
import pytest

from kubeflow.optimizer.types.algorithm_types import (
    ALGORITHM_REGISTRY,
    BaseAlgorithm,
    GridSearch,
    RandomSearch,
    algorithm_to_katib_spec,
)
from kubeflow.test.common import FAILED, SUCCESS, TestCase


@dataclass
class _DummyAlgorithm(BaseAlgorithm):
    count: int = 0
    enabled: bool = False
    label: str = ""
    optional_note: str | None = None

    @property
    def algorithm_name(self) -> str:
        return "dummy"

    def _to_katib_spec(self):
        return algorithm_to_katib_spec(self)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="grid-search-default",
            config={"algorithm": GridSearch()},
            expected_output=models.V1beta1AlgorithmSpec(
                algorithmName="grid",
                algorithmSettings=None,
            ),
        ),
        TestCase(
            name="random-search-unset-state",
            config={"algorithm": RandomSearch()},
            expected_output=models.V1beta1AlgorithmSpec(
                algorithmName="random",
                algorithmSettings=None,
            ),
        ),
        TestCase(
            name="random-search-zero-state-preserved",
            config={"algorithm": RandomSearch(random_state=0)},
            expected_output=models.V1beta1AlgorithmSpec(
                algorithmName="random",
                algorithmSettings=[
                    models.V1beta1AlgorithmSetting(name="random_state", value="0"),
                ],
            ),
        ),
        TestCase(
            name="random-search-positive-state-stringified",
            config={"algorithm": RandomSearch(random_state=42)},
            expected_output=models.V1beta1AlgorithmSpec(
                algorithmName="random",
                algorithmSettings=[
                    models.V1beta1AlgorithmSetting(name="random_state", value="42"),
                ],
            ),
        ),
        TestCase(
            name="falsy-values-kept-none-skipped",
            config={"algorithm": _DummyAlgorithm()},
            expected_output=models.V1beta1AlgorithmSpec(
                algorithmName="dummy",
                algorithmSettings=[
                    models.V1beta1AlgorithmSetting(name="count", value="0"),
                    models.V1beta1AlgorithmSetting(name="enabled", value="False"),
                    models.V1beta1AlgorithmSetting(name="label", value=""),
                ],
            ),
        ),
        TestCase(
            name="non-dataclass-raises-type-error",
            config={"algorithm": object()},
            expected_status=FAILED,
            expected_error=TypeError,
        ),
    ],
)
def test_algorithm_to_katib_spec(test_case: TestCase):
    """Test conversion of algorithm dataclasses to Katib V1beta1AlgorithmSpec."""
    algo = test_case.config["algorithm"]
    try:
        spec = algorithm_to_katib_spec(algo)
        if isinstance(algo, BaseAlgorithm):
            assert algo._to_katib_spec() == spec
    except Exception as exc:
        assert test_case.expected_status == FAILED
        assert isinstance(exc, test_case.expected_error)
    else:
        assert test_case.expected_status == SUCCESS
        assert spec == test_case.expected_output


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="grid-registered",
            config={"key": "grid"},
            expected_output=GridSearch,
        ),
        TestCase(
            name="random-registered",
            config={"key": "random"},
            expected_output=RandomSearch,
        ),
    ],
)
def test_algorithm_registry(test_case: TestCase):
    """Test ALGORITHM_REGISTRY maps algorithm names to their classes."""
    key = test_case.config["key"]
    cls = ALGORITHM_REGISTRY[key]
    assert cls is test_case.expected_output
    instance = cls()
    assert isinstance(instance, BaseAlgorithm)
    assert instance.algorithm_name == key


def test_base_algorithm_is_abstract():
    """Verify BaseAlgorithm cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseAlgorithm()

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

"""Unit tests for the search algorithm types in the Kubeflow Optimizer SDK.

These types translate the SDK's algorithm dataclasses into Katib AlgorithmSpec objects.
The tests pin the translation rules that the Katib API depends on: setting values are
serialized as strings, only explicitly set fields are sent, and an algorithm without
settings omits `algorithmSettings` instead of sending an empty list.
"""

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
from kubeflow.test.common import FAILED, TestCase


@dataclass
class _StubAlgorithm(BaseAlgorithm):
    """Multi-field algorithm used to exercise the generic conversion helper.

    The built-in algorithms expose at most one setting, so a stub is needed to cover
    field ordering and mixed value types.
    """

    first: float | None = None
    flag: bool | None = None
    second: int | None = None

    @property
    def algorithm_name(self) -> str:
        return "stub"

    def _to_katib_spec(self) -> models.V1beta1AlgorithmSpec:
        return algorithm_to_katib_spec(self)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="grid search reports no algorithm settings",
            config={"algorithm": GridSearch()},
            expected_output=("grid", None),
        ),
        TestCase(
            name="random search omits settings when random_state is unset",
            config={"algorithm": RandomSearch()},
            expected_output=("random", None),
        ),
        TestCase(
            name="random search serializes random_state as a string",
            config={"algorithm": RandomSearch(random_state=42)},
            expected_output=("random", [("random_state", "42")]),
        ),
        TestCase(
            name="random search keeps a zero random_state",
            config={"algorithm": RandomSearch(random_state=0)},
            expected_output=("random", [("random_state", "0")]),
        ),
        TestCase(
            name="stub algorithm serializes every set field in declaration order",
            config={"algorithm": _StubAlgorithm(first=0.5, flag=False, second=3)},
            expected_output=("stub", [("first", "0.5"), ("flag", "False"), ("second", "3")]),
        ),
        TestCase(
            name="stub algorithm drops unset fields and keeps a false flag",
            config={"algorithm": _StubAlgorithm(flag=True)},
            expected_output=("stub", [("flag", "True")]),
        ),
        TestCase(
            name="stub algorithm omits settings when no field is set",
            config={"algorithm": _StubAlgorithm()},
            expected_output=("stub", None),
        ),
    ],
)
def test_algorithm_to_katib_spec(test_case: TestCase) -> None:
    """Test that algorithms convert to the AlgorithmSpec that Katib expects.

    Settings are serialized with str() because the Katib API models every setting value
    as a string. Fields are filtered on `is not None` rather than on truthiness, so a
    falsy but meaningful value such as a zero seed or a False flag is still sent, while
    unset fields are dropped so Katib applies its own defaults.
    """
    print("Executing test:", test_case.name)

    spec = test_case.config["algorithm"]._to_katib_spec()
    expected_name, expected_settings = test_case.expected_output

    assert isinstance(spec, models.V1beta1AlgorithmSpec)
    assert spec.algorithm_name == expected_name

    if expected_settings is None:
        # An empty settings list is normalized to None so the field is omitted entirely.
        assert spec.algorithm_settings is None
    else:
        assert [(s.name, s.value) for s in spec.algorithm_settings] == expected_settings
        # Katib rejects non-string setting values, so guard the str() conversion.
        for setting in spec.algorithm_settings:
            assert isinstance(setting.value, str)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="none", expected_status=FAILED, config={"obj": None}, expected_error=TypeError
        ),
        TestCase(name="int", expected_status=FAILED, config={"obj": 42}, expected_error=TypeError),
        TestCase(
            name="str", expected_status=FAILED, config={"obj": "grid"}, expected_error=TypeError
        ),
        TestCase(
            name="plain object",
            expected_status=FAILED,
            config={"obj": object()},
            expected_error=TypeError,
        ),
    ],
)
def test_algorithm_to_katib_spec_rejects_non_dataclass(test_case: TestCase) -> None:
    """Test that converting a non-dataclass fails loudly.

    The helper reads dataclass fields, so a non-dataclass must raise rather than produce
    an AlgorithmSpec with no settings that Katib would silently accept.
    """
    print("Executing test:", test_case.name)

    with pytest.raises(test_case.expected_error):
        algorithm_to_katib_spec(test_case.config["obj"])

    print("test execution complete")


def test_algorithm_name_is_not_an_algorithm_setting() -> None:
    """Test that the algorithm name is not duplicated into the settings list.

    `algorithm_name` is a property rather than a dataclass field, which keeps it out of
    the converted settings. Turning it into a field would leak it into every spec.
    """
    spec = RandomSearch(random_state=7)._to_katib_spec()

    assert spec.algorithm_name == "random"
    assert [s.name for s in spec.algorithm_settings] == ["random_state"]


def test_algorithm_registry() -> None:
    """Test that every registered algorithm is keyed by its own Katib algorithm name.

    The registry rebuilds the SDK algorithm object from an existing Katib Experiment, so
    a key that disagrees with the class's own `algorithm_name`, or an instance stored
    where a class is expected, would make an OptimizationJob unreadable.
    """
    assert set(ALGORITHM_REGISTRY) == {"grid", "random"}

    for name, algorithm_class in ALGORITHM_REGISTRY.items():
        assert isinstance(algorithm_class, type)
        assert issubclass(algorithm_class, BaseAlgorithm)
        assert algorithm_class().algorithm_name == name


def test_base_algorithm_cannot_be_instantiated() -> None:
    """Test that BaseAlgorithm stays abstract.

    BaseAlgorithm only declares the contract every algorithm implements, so creating one
    directly must fail rather than yield an algorithm with no Katib name.
    """
    with pytest.raises(TypeError):
        BaseAlgorithm()

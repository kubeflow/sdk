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
from collections import OrderedDict, defaultdict
from pathlib import Path
import warnings

import pytest

from kubeflow.common import constants, utils
from kubeflow.test.common import SUCCESS, TestCase

# --------------------------
# Test Helpers
# --------------------------


def sample_function() -> None:
    """Sample function for testing."""
    print("Hello World")


async def sample_async_function() -> None:
    """Sample async function for testing."""
    pass


def sample_decorator(func):
    """Pass-through decorator for testing."""
    return func


@sample_decorator
def sample_decorated_function() -> None:
    """Sample decorated function."""
    pass


# --------------------------
# Tests
# --------------------------


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid polling_interval and timeout",
            expected_status=SUCCESS,
            config={"polling_interval": 2, "timeout": 600},
        ),
        TestCase(
            name="timeout is zero",
            expected_status=SUCCESS,
            config={"polling_interval": 2, "timeout": 0},
            expected_error=ValueError,
            expected_output="Timeout must be a positive number",
        ),
        TestCase(
            name="polling_interval is zero",
            expected_status=SUCCESS,
            config={"polling_interval": 0, "timeout": 600},
            expected_error=ValueError,
            expected_output="Polling interval must be a positive number",
        ),
        TestCase(
            name="polling_interval is negative",
            expected_status=SUCCESS,
            config={"polling_interval": -5, "timeout": 600},
            expected_error=ValueError,
            expected_output="Polling interval must be a positive number",
        ),
        TestCase(
            name="polling_interval equals timeout",
            expected_status=SUCCESS,
            config={"polling_interval": 10, "timeout": 10},
            expected_error=ValueError,
            expected_output="Polling interval must be strictly less than timeout",
        ),
    ],
)
def test_validate_wait_for_job_status(test_case):
    """Test validate_wait_for_job_status across valid and invalid inputs."""
    print("Executing test:", test_case.name)

    polling_interval = test_case.config["polling_interval"]
    timeout = test_case.config["timeout"]

    if test_case.expected_error:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            utils.validate_wait_for_job_status(polling_interval, timeout)
    else:
        utils.validate_wait_for_job_status(polling_interval, timeout)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid function",
            expected_status=SUCCESS,
            config={"func": sample_function},
        ),
        TestCase(
            name="not a function",
            expected_status=SUCCESS,
            config={"func": "not a function"},
            expected_error=ValueError,
            expected_output="Function must be a Python function.",
        ),
        TestCase(
            name="lambda function",
            expected_status=SUCCESS,
            config={"func": lambda: None},
            expected_error=ValueError,
            expected_output="Lambda functions are not supported.",
        ),
        TestCase(
            name="async function",
            expected_status=SUCCESS,
            config={"func": sample_async_function},
            expected_error=ValueError,
            expected_output="Async functions are not supported.",
        ),
        TestCase(
            name="decorated function",
            expected_status=SUCCESS,
            config={"func": sample_decorated_function},
            expected_error=ValueError,
            expected_output="Decorated functions are not supported.",
        ),
    ],
)
def test_validate_python_function(test_case):
    """Test validate_python_function with valid and invalid functions."""
    print("Executing test:", test_case.name)

    func = test_case.config["func"]

    if test_case.expected_error:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            utils.validate_python_function(func)
    else:
        utils.validate_python_function(func)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="component env var set takes precedence without warning",
            expected_status=SUCCESS,
            config={
                "env": {
                    constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR: "custom-spark-ns",
                    constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR: "deprecated-ns",
                },
                "kwargs": {
                    "component_env_var": constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR,
                },
                "expected_namespace": "custom-spark-ns",
                "expect_warning": False,
            },
        ),
        TestCase(
            name="system env var fallback resolves without warning",
            expected_status=SUCCESS,
            config={
                "env": {
                    constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR: "system-ns",
                },
                "kwargs": {
                    "component_env_var": constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR,
                },
                "expected_namespace": "system-ns",
                "expect_warning": False,
            },
        ),
        TestCase(
            name="default namespace when no env var is set",
            expected_status=SUCCESS,
            config={
                "env": {},
                "kwargs": {
                    "component_env_var": constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR,
                },
                "expected_namespace": "kubeflow-system",
                "expect_warning": False,
            },
        ),
        TestCase(
            name="custom default namespace override when no env var is set",
            expected_status=SUCCESS,
            config={
                "env": {},
                "kwargs": {
                    "component_env_var": constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR,
                    "default": "custom-default",
                },
                "expected_namespace": "custom-default",
                "expect_warning": False,
            },
        ),
    ],
)
def test_get_component_namespace(test_case, monkeypatch):
    """Test get_component_namespace resolution hierarchy and deprecation warnings."""
    monkeypatch.delenv(constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR, raising=False)
    monkeypatch.delenv(constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR, raising=False)

    for k, v in test_case.config["env"].items():
        monkeypatch.setenv(k, v)

    kwargs = test_case.config["kwargs"]
    expected_ns = test_case.config["expected_namespace"]

    if test_case.config["expect_warning"]:
        with pytest.warns(DeprecationWarning, match="KUBEFLOW_SYSTEM_NAMESPACE is deprecated"):
            ns = utils.get_component_namespace(**kwargs)
    else:
        with warnings.catch_warnings(record=True) as recorded_warnings:
            warnings.simplefilter("always")
            ns = utils.get_component_namespace(**kwargs)
            assert len(recorded_warnings) == 0

    assert ns == expected_ns


@pytest.mark.parametrize(
    "func_args, expected",
    [
        (None, "train()"),
        ({}, "train(**{})"),
        (
            {"lr": 0.01, "epochs": 2, "name": "run", "flag": True, "none": None},
            "train(**{'lr': 0.01, 'epochs': 2, 'name': 'run', 'flag': True, 'none': None})",
        ),
        (
            {"layers": [1, 2], "shape": (3, 4), "opts": {"a": 1}, "tags": {"x"}, "raw": b"b"},
            "train(**{'layers': [1, 2], 'shape': (3, 4), 'opts': {'a': 1}, 'tags': {'x'}, "
            "'raw': b'b'})",
        ),
        # Optimizer placeholders are plain strings.
        ({"lr": "${trialParameters.lr}"}, "train(**{'lr': '${trialParameters.lr}'})"),
        # dict subclasses are written as plain dicts, since the script does not import them.
        (OrderedDict(lr=0.01), "train(**{'lr': 0.01})"),
        (defaultdict(int, {"epochs": 2}), "train(**{'epochs': 2})"),
    ],
)
def test_get_func_call(func_args: dict | None, expected: str) -> None:
    """get_func_call renders a call whose arguments read back as the same values."""
    call = utils.get_func_call("train", func_args)
    assert call == expected

    captured = {}

    def train(**kwargs: object) -> None:
        captured.update(kwargs)

    exec(call, {"train": train})
    assert captured == (func_args or {})


class _BadRepr:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


class _Truthless:
    def __bool__(self) -> bool:
        raise RuntimeError("no truth value")


class _BadEq:
    def __repr__(self) -> str:
        return "1"

    def __eq__(self, other: object) -> _Truthless:  # type: ignore[override]
        return _Truthless()


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    "func_args, match",
    [
        ({"out": Path("/tmp/out")}, r"func_args\['out'\] = .*Path"),
        ({"lr": float("inf")}, r"func_args\['lr'\] = inf \(float\)"),
        ({"lr": float("nan")}, r"func_args\['lr'\] = nan \(float\)"),
        ({"layers": [1, Path("/tmp")]}, r"func_args\['layers'\]"),
        ({"opts": {"x": object()}}, r"func_args\['opts'\]"),
        ({1: "a"}, "func_args keys must be strings, got 1"),
        ({"x": _BadRepr()}, r"func_args\['x'\] = <unrepresentable> \(_BadRepr\)"),
        ({"x": _BadEq()}, r"func_args\['x'\] = 1 \(_BadEq\)"),
        ({"x": _nested(100_000)}, r"func_args\['x'\] = <unrepresentable> \(list\)"),
    ],
)
def test_get_func_call_rejects_non_literal_values(func_args: dict, match: str) -> None:
    """Values whose repr is not a literal would raise NameError in the generated script."""
    with pytest.raises(ValueError, match=match):
        utils.get_func_call("train", func_args)


class _ItemsLie(dict):
    """A dict whose items() reports a literal while the stored value is not one."""

    def items(self):  # type: ignore[override]
        return [("lr", 1)]


class _ChangingRepr:
    """A value whose repr is a literal the first time and an undefined name afterwards."""

    def __init__(self) -> None:
        self.calls = 0

    def __repr__(self) -> str:
        self.calls += 1
        return "1" if self.calls == 1 else "undefined_name"

    def __eq__(self, other: object) -> bool:
        return other == 1

    __hash__ = None  # type: ignore[assignment]


class _BadReprKey:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


class _BadReprStrKey(str):
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


def test_get_func_call_validates_what_it_renders() -> None:
    """The rendered call uses the same snapshot and repr that passed validation."""
    with pytest.raises(ValueError, match="cannot be passed"):
        utils.get_func_call("train", _ItemsLie(lr=object()))

    call = utils.get_func_call("train", {"lr": _ChangingRepr()})
    assert call == "train(**{'lr': 1})"


def test_get_func_call_error_survives_bad_key_repr() -> None:
    """A key whose __repr__ raises still produces the ValueError."""
    with pytest.raises(ValueError, match="keys must be strings"):
        utils.get_func_call("train", {_BadReprKey(): 1})
    with pytest.raises(ValueError, match="func_args\\['lr'\\]"):
        utils.get_func_call("train", {_BadReprStrKey("lr"): object()})
    assert utils.get_func_call("train", {_BadReprStrKey("lr"): 1}) == "train(**{'lr': 1})"


class _CommentRepr(str):
    def __repr__(self) -> str:
        return "'hello' # comment"


class _FormatsDifferently(str):
    def __format__(self, spec: str) -> str:
        return "1}); import os  #"


class _FormatReprInt(int):
    def __repr__(self) -> str:
        return _FormatsDifferently("1")


def test_get_func_call_renders_the_literal_read_back() -> None:
    """The call holds the literal literal_eval read, not text a __repr__ added around it."""
    call = utils.get_func_call("train", {"msg": _CommentRepr("hello")})
    assert call == "train(**{'msg': 'hello'})"
    compile(call, "<func_call>", "eval")

    call = utils.get_func_call("train", {"lr": _FormatReprInt(1)})
    assert call == "train(**{'lr': 1})"

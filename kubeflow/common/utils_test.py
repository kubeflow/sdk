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
import importlib.util
import sys

import pytest

from kubeflow.common import utils
from kubeflow.test.common import SUCCESS, TestCase

# --------------------------
# Test Helpers
# --------------------------


def sample_function() -> None:
    """Sample function for testing."""
    print("Hello World")


def sample_function_with_args(name: str, count: int = 1) -> None:
    """Sample function with a required argument for testing."""
    print(name * count)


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
        TestCase(
            name="function with its required argument",
            expected_status=SUCCESS,
            config={"func": sample_function_with_args, "func_args": {"name": "a"}},
        ),
        TestCase(
            name="function without its required argument",
            expected_status=SUCCESS,
            config={"func": sample_function_with_args},
            expected_error=ValueError,
            expected_output="missing a required argument: 'name'",
        ),
        TestCase(
            name="function with an unknown argument",
            expected_status=SUCCESS,
            config={"func": sample_function, "func_args": {"name": "a"}},
            expected_error=ValueError,
            expected_output="got an unexpected keyword argument 'name'",
        ),
        TestCase(
            name="arguments are not checked when check_args is False",
            expected_status=SUCCESS,
            config={"func": sample_function_with_args, "check_args": False},
        ),
        TestCase(
            name="function arguments that are not a dictionary",
            expected_status=SUCCESS,
            config={"func": sample_function_with_args, "func_args": ["a"]},
            expected_error=ValueError,
            expected_output="`func_args` must be a dictionary.",
        ),
    ],
)
def test_validate_python_function(test_case):
    """Test validate_python_function with valid and invalid functions."""
    print("Executing test:", test_case.name)

    func = test_case.config["func"]
    func_args = test_case.config.get("func_args")
    check_args = test_case.config.get("check_args", True)

    if test_case.expected_error:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            utils.validate_python_function(func, func_args=func_args, check_args=check_args)
    else:
        utils.validate_python_function(func, func_args=func_args, check_args=check_args)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="annotations are lazy from Python 3.14")
def test_validate_python_function_lazy_annotations(tmp_path):
    """Test that an annotation naming a module imported in the function body is not evaluated."""
    module_file = tmp_path / "train_module.py"
    module_file.write_text(
        "def train(model: torch.nn.Module = None, lr: float = 0.1):\n"
        "    import torch\n"
        "\n"
        "    print(model, lr)\n"
    )
    spec = importlib.util.spec_from_file_location("train_module", module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    utils.validate_python_function(module.train, func_args={"lr": 0.2})

    with pytest.raises(ValueError, match="unexpected keyword argument 'epochs'"):
        utils.validate_python_function(module.train, func_args={"epochs": 1})

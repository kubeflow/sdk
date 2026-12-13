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
from dataclasses import asdict
from datetime import datetime
import multiprocessing
from unittest.mock import MagicMock

import pytest

from kubeflow.common import utils
from kubeflow.common.types import Event
from kubeflow.test.common import DEFAULT_NAMESPACE, FAILED, SUCCESS, TestCase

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


def make_k8s_event(
    kind: str | None = "Pod",
    name: str | None = "pod-1",
    message: str | None = " Scheduled",
    reason: str | None = "Scheduled",
    first_timestamp: datetime | None = datetime(2025, 6, 1, 10, 0, 0),
    has_metadata: bool = True,
    has_involved_object: bool = True,
) -> MagicMock:
    event = MagicMock()
    event.metadata = MagicMock() if has_metadata else None
    if has_involved_object:
        event.involved_object = MagicMock(kind=kind)
        event.involved_object.name = name
    else:
        event.involved_object = None
    event.message = message
    event.reason = reason
    event.first_timestamp = first_timestamp
    return event


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="filters by kind/name and sorts chronologically",
            expected_status=SUCCESS,
            config={
                "items": [
                    make_k8s_event(
                        "Pod", "job-pod-0", "Later", "Started", datetime(2025, 6, 1, 10, 5, 0)
                    ),
                    make_k8s_event(
                        "TrainJob", "my-job", "Earlier", "Created", datetime(2025, 6, 1, 10, 0, 0)
                    ),
                    make_k8s_event(
                        "Pod",
                        "other-job-pod",
                        "Wrong name",
                        "Ignored",
                        datetime(2025, 6, 1, 10, 1, 0),
                    ),
                    make_k8s_event(
                        "Service", "my-job", "Wrong kind", "Ignored", datetime(2025, 6, 1, 10, 2, 0)
                    ),
                ],
            },
            expected_output=[
                Event("TrainJob", "my-job", "Earlier", "Created", datetime(2025, 6, 1, 10, 0, 0)),
                Event("Pod", "job-pod-0", "Later", "Started", datetime(2025, 6, 1, 10, 5, 0)),
            ],
        ),
        TestCase(
            name="skips incomplete events and defaults None message/reason",
            expected_status=SUCCESS,
            config={
                "items": [
                    make_k8s_event("TrainJob", "my-job", has_metadata=False),
                    make_k8s_event("TrainJob", "my-job", has_involved_object=False),
                    make_k8s_event("TrainJob", "my-job", first_timestamp=None),
                    make_k8s_event("TrainJob", "my-job", message=None, reason=None),
                ],
            },
            expected_output=[
                Event("TrainJob", "my-job", "", "", datetime(2025, 6, 1, 10, 0, 0)),
            ],
        ),
        TestCase(
            name="raises TimeoutError on multiprocessing.TimeoutError",
            expected_status=FAILED,
            config={"side_effect": multiprocessing.TimeoutError()},
            expected_error=TimeoutError,
            expected_output="Timeout getting TrainJob events: default/my-job",
        ),
    ],
)
def test_get_kubernetes_job_events(test_case):
    """Test get_kubernetes_job_events filtering, sorting, and error handling."""
    core_api = MagicMock()
    async_result = core_api.list_namespaced_event.return_value
    if "side_effect" in test_case.config:
        async_result.get.side_effect = test_case.config["side_effect"]
    else:
        async_result.get.return_value = MagicMock(items=test_case.config["items"])

    kwargs = {
        "core_api": core_api,
        "namespace": DEFAULT_NAMESPACE,
        "job_name": "my-job",
        "job_kind": "TrainJob",
        "resource_names": {"my-job", "job-pod-0"},
        "allowed_kinds": {"TrainJob", "Pod"},
        "timeout": 30,
    }

    if test_case.expected_error:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            utils.get_kubernetes_job_events(**kwargs)
    else:
        events = utils.get_kubernetes_job_events(**kwargs)
        assert [asdict(e) for e in events] == [asdict(e) for e in test_case.expected_output]

    core_api.list_namespaced_event.assert_called_once_with(
        namespace=DEFAULT_NAMESPACE, async_req=True
    )
    async_result.get.assert_called_once_with(30)

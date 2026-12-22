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

"""Tests for PodmanClientAdapter.container_logs return types without following."""

from unittest.mock import MagicMock

import pytest

from kubeflow.test.common import SUCCESS, TestCase
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter


def _adapter_returning(logs):
    """Build an adapter whose container.logs() returns the given object."""
    adapter = PodmanClientAdapter.__new__(PodmanClientAdapter)
    container = MagicMock()
    container.logs.return_value = logs
    adapter.get_container = MagicMock(return_value=container)  # type: ignore[method-assign]
    return adapter, container


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="bytes are decoded",
            expected_status=SUCCESS,
            config={"logs": b"line one\nline two\n"},
            expected_output=["line one\nline two\n"],
        ),
        TestCase(
            name="str is passed through",
            expected_status=SUCCESS,
            config={"logs": "line one\nline two\n"},
            expected_output=["line one\nline two\n"],
        ),
        TestCase(
            name="generator of byte frames is joined and decoded",
            expected_status=SUCCESS,
            config={"logs": (frame for frame in [b"line one\n", b"line two\n"])},
            expected_output=["line one\nline two\n"],
        ),
        TestCase(
            name="multi-byte character split across frames is decoded intact",
            expected_status=SUCCESS,
            config={"logs": (frame for frame in [b"caf\xc3", b"\xa9\n"])},
            expected_output=["caf\u00e9\n"],
        ),
        TestCase(
            name="empty generator yields a single empty string",
            expected_status=SUCCESS,
            config={"logs": iter(())},
            expected_output=[""],
        ),
    ],
)
def test_container_logs_without_follow(test_case):
    """container_logs(follow=False) must yield decoded text, never a generator repr."""
    print("Executing test:", test_case.name)
    adapter, container = _adapter_returning(test_case.config["logs"])

    result = list(adapter.container_logs("c1", follow=False))

    assert result == test_case.expected_output
    container.logs.assert_called_once_with(stream=False, follow=False)
    print("test execution complete")

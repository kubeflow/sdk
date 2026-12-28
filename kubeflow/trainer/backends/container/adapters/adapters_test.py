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

"""Unit tests for container client adapters."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter


def _make_adapter(adapter_cls, wait_mock: Mock):
    adapter = object.__new__(adapter_cls)
    mock_container = Mock()
    mock_container.wait = wait_mock
    adapter.client = Mock()
    adapter.client.containers.get.return_value = mock_container
    return adapter


def _wrapped_read_timeout() -> RuntimeError:
    cause = requests.exceptions.ReadTimeout("Read timed out.")
    err = RuntimeError("wait call failed")
    err.__cause__ = cause
    return err


@pytest.mark.parametrize(
    "adapter_cls,wait_return,expected_code",
    [
        (DockerClientAdapter, {"StatusCode": 0}, 0),
        (DockerClientAdapter, {"StatusCode": 2}, 2),
        (PodmanClientAdapter, 0, 0),
        (PodmanClientAdapter, 2, 2),
    ],
)
def test_wait_for_container_returns_exit_code(adapter_cls, wait_return, expected_code):
    """Test wait_for_container extracts exit codes for Docker and Podman."""
    wait_mock = Mock(return_value=wait_return)
    adapter = _make_adapter(adapter_cls, wait_mock)

    assert adapter.wait_for_container("container-1", timeout=30) == expected_code
    wait_mock.assert_called_once_with(timeout=30)


@pytest.mark.parametrize("adapter_cls", [DockerClientAdapter, PodmanClientAdapter])
@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.ReadTimeout("Read timed out."),
        requests.exceptions.ConnectTimeout("Connection timed out."),
        TimeoutError("timed out"),
        RuntimeError("Read timed out"),
        RuntimeError("Operation timeout"),
        _wrapped_read_timeout(),
    ],
)
def test_wait_for_container_raises_timeout_error(adapter_cls, exc):
    """Test wait_for_container translates HTTP and socket timeouts into TimeoutError."""
    adapter = _make_adapter(adapter_cls, Mock(side_effect=exc))

    with pytest.raises(TimeoutError, match="did not exit within 10 seconds"):
        adapter.wait_for_container("container-1", timeout=10)


@pytest.mark.parametrize("adapter_cls", [DockerClientAdapter, PodmanClientAdapter])
def test_wait_for_container_re_raises_non_timeout_errors(adapter_cls):
    """Test wait_for_container preserves non-timeout exceptions."""
    adapter = _make_adapter(adapter_cls, Mock(side_effect=RuntimeError("container not found")))

    with pytest.raises(RuntimeError, match="container not found"):
        adapter.wait_for_container("container-1", timeout=10)

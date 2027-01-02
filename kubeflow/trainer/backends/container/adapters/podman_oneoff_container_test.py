# Copyright The Kubeflow Authors.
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

"""Tests for PodmanClientAdapter.run_oneoff_container."""

from unittest.mock import MagicMock

import pytest

from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter


@pytest.fixture
def adapter() -> PodmanClientAdapter:
    adapter = PodmanClientAdapter.__new__(PodmanClientAdapter)
    adapter.client = MagicMock()
    return adapter


def test_run_oneoff_container_returns_output_and_removes_container(
    adapter: PodmanClientAdapter,
) -> None:
    """podman-py returns an iterator of frames from logs() and ignores remove in create()."""
    print("Executing test: output is decoded and the container is removed")
    container = adapter.client.containers.create.return_value
    container.logs.return_value = iter([b"Python: 3.12\ncaf\xc3", b"\xa9\n"])

    assert adapter.run_oneoff_container("img", ["echo"]) == "Python: 3.12\ncaf\u00e9\n"
    container.remove.assert_called_once_with(force=True)
    print("test execution complete")


def test_run_oneoff_container_removes_container_on_failure(adapter: PodmanClientAdapter) -> None:
    """The container is removed even if it can't be started."""
    print("Executing test: the container is removed on failure")
    container = adapter.client.containers.create.return_value
    container.start.side_effect = Exception("boom")

    with pytest.raises(RuntimeError, match="boom"):
        adapter.run_oneoff_container("img", ["echo"])
    container.remove.assert_called_once_with(force=True)
    print("test execution complete")


def test_run_oneoff_container_cleanup_failure_keeps_run_error(adapter: PodmanClientAdapter) -> None:
    """A failed cleanup does not hide why the run failed."""
    print("Executing test: the run error is reported when cleanup also fails")
    container = adapter.client.containers.create.return_value
    container.start.side_effect = Exception("start failed")
    container.remove.side_effect = Exception("remove failed")

    with pytest.raises(RuntimeError, match="start failed"):
        adapter.run_oneoff_container("img", ["echo"])
    print("test execution complete")


def test_run_oneoff_container_cleanup_failure_keeps_output(adapter: PodmanClientAdapter) -> None:
    """A failed cleanup does not discard the output of a successful run."""
    print("Executing test: the output is returned when cleanup fails")
    container = adapter.client.containers.create.return_value
    container.logs.return_value = iter([b"ok"])
    container.remove.side_effect = Exception("remove failed")

    assert adapter.run_oneoff_container("img", ["echo"]) == "ok"
    print("test execution complete")

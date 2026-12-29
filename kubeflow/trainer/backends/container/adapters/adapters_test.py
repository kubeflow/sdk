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

from unittest.mock import Mock

import pytest

from kubeflow.trainer.backends.container.adapters.base import decode_log_stream
from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter
from kubeflow.trainer.backends.container.adapters.podman import PodmanClientAdapter

LINE = "█ 50% ✓\n"
DATA = LINE.encode()


@pytest.mark.parametrize(
    "chunks, expected",
    [
        ([DATA], LINE),
        ([DATA[:1], DATA[1:]], LINE),
        ([DATA[:2], DATA[2:4], DATA[4:]], LINE),
        ([bytes([b]) for b in DATA], LINE),
        (["already text\n"], "already text\n"),
        ([b"ok \xff\n"], "ok \n"),
        ([b"cut \xe2\x96"], "cut "),
        ([DATA[:3], "X", DATA[3:]], "█X 50% ✓\n"),
        ([b"\xe2\x96", "X", b"\x88\n"], "X\n"),
    ],
)
def test_decode_log_stream(chunks, expected):
    """Characters split across chunks are kept; invalid or truncated bytes are dropped."""
    assert "".join(decode_log_stream(chunks)) == expected


@pytest.mark.parametrize("adapter_cls", [DockerClientAdapter, PodmanClientAdapter])
def test_container_logs_follow_keeps_split_characters(adapter_cls):
    """Streamed logs decode to the same text as the full log."""
    adapter = adapter_cls.__new__(adapter_cls)
    container = Mock()
    container.logs.return_value = iter([DATA[:2], DATA[2:9], DATA[9:]])
    adapter.client = Mock()
    adapter.client.containers.get.return_value = container

    assert "".join(adapter.container_logs("job-node-0", follow=True)) == LINE
    container.logs.assert_called_once_with(stream=True, follow=True)

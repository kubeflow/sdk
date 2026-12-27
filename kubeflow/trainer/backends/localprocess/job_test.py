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

import os
from pathlib import Path
import sys

import pytest

from kubeflow.trainer.backends.localprocess.job import LocalJob


@pytest.mark.parametrize("output", ["loss=0.42", "loss=0.42\n", ""])
def test_completion_message_starts_on_own_line(tmp_path: Path, output: str) -> None:
    job = LocalJob(
        name="trainer",
        command=[sys.executable, "-c", f"import sys; sys.stdout.write({output!r})"],
        execution_dir=str(tmp_path),
        env=os.environ.copy(),
    )
    job.start()
    job.join(timeout=15)
    assert not job.is_alive()
    assert job.success, job.stdout
    lines = job.logs()
    assert lines[:-1] == output.splitlines()
    assert lines[-1].startswith("[trainer] Completed with code 0")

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

"""Unit tests for LocalJob."""

import os
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from kubeflow.trainer.backends.localprocess.job import LocalJob
from kubeflow.trainer.constants import constants


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")
def test_job_runs_in_execution_dir_without_changing_process_cwd(tmp_path: Path) -> None:
    execution_dir = tmp_path / "job"
    execution_dir.mkdir()
    cwd = os.getcwd()

    with patch("os.chdir") as chdir:
        job = LocalJob(
            name="test", command=["bash", "-c", "pwd -P"], execution_dir=str(execution_dir)
        )
        job.start()
        job.join(timeout=30)

    chdir.assert_not_called()
    assert os.getcwd() == cwd
    assert job.status == constants.TRAINJOB_COMPLETE
    assert job.stdout.splitlines()[0] == str(execution_dir.resolve())

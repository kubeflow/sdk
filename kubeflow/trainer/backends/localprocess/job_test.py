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

"""Unit tests for LocalJob in the localprocess backend."""

import io
import logging
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from kubeflow.test.common import SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess.job import LocalJob
from kubeflow.trainer.constants import constants


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="debug logging formats output on successful job",
            expected_status=SUCCESS,
            config={
                "stdout_lines": ["training line 1\n", ""],
                "returncode": 0,
                "expected_job_status": constants.TRAINJOB_COMPLETE,
                "expected_success": True,
            },
        ),
        TestCase(
            name="debug logging formats output on failed job",
            expected_status=SUCCESS,
            config={
                "stdout_lines": ["error line\n", ""],
                "returncode": 1,
                "expected_job_status": constants.TRAINJOB_FAILED,
                "expected_success": False,
            },
        ),
    ],
)
def test_local_job_run_debug_logging(
    test_case: TestCase,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that LocalJob.run formats debug output without logging errors."""
    mock_process = Mock()
    mock_process.stdout.readline.side_effect = test_case.config["stdout_lines"]
    mock_process.poll.return_value = test_case.config["returncode"]
    mock_process.wait.return_value = test_case.config["returncode"]
    mock_process.returncode = test_case.config["returncode"]

    job_logger = logging.getLogger("kubeflow.trainer.backends.localprocess.job")
    log_stream = io.StringIO()
    stream_handler = logging.StreamHandler(log_stream)
    stream_handler.setLevel(logging.DEBUG)
    job_logger.addHandler(stream_handler)

    try:
        with (
            caplog.at_level(logging.DEBUG, logger=job_logger.name),
            patch(
                "kubeflow.trainer.backends.localprocess.job.subprocess.Popen",
                return_value=mock_process,
            ),
        ):
            job = LocalJob(
                name="test-job",
                command=["python", "-c", "print('hello')"],
                execution_dir=str(tmp_path),
            )
            job.run()
    finally:
        job_logger.removeHandler(stream_handler)

    captured = capsys.readouterr()
    assert "--- Logging error ---" not in captured.err
    assert "TypeError" not in captured.err
    assert "Job output: " in log_stream.getvalue()
    assert any("Job output: " in record.getMessage() for record in caplog.records)
    assert job.status == test_case.config["expected_job_status"]
    assert job.success is test_case.config["expected_success"]
    assert job.returncode == test_case.config["returncode"]
    assert test_case.config["stdout_lines"][0].strip() in job.stdout

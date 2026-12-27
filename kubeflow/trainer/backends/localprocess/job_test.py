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

import sys

from kubeflow.trainer.backends.localprocess.job import LocalJob

# A child process started by LocalJob prints two environment variables: one that
# exists only in the parent process, and one supplied through ``env``.
_PRINT_ENV_SCRIPT = (
    "import os; "
    "print(os.environ.get('KUBEFLOW_SDK_TEST_PARENT_VAR', '<missing>')); "
    "print(os.environ.get('KUBEFLOW_SDK_TEST_CUSTOM_VAR', '<missing>'))"
)


def _run_env_job(env: dict[str, str] | None) -> str:
    job = LocalJob(
        name="env-test",
        command=[sys.executable, "-c", _PRINT_ENV_SCRIPT],
        env=env,
    )
    job.start()
    job.join(timeout=30)
    assert job.success, f"job did not succeed: {job.stdout!r}"
    return job.stdout


def test_localjob_inherits_parent_environment(monkeypatch):
    """User-provided env vars are layered on top of the inherited environment."""
    monkeypatch.setenv("KUBEFLOW_SDK_TEST_PARENT_VAR", "from-parent")

    out = _run_env_job({"KUBEFLOW_SDK_TEST_CUSTOM_VAR": "from-user"})

    # The parent variable is inherited (not wiped out by the user-provided env),
    # and the user-provided variable is present too.
    assert "from-parent" in out
    assert "from-user" in out


def test_localjob_inherits_parent_environment_when_env_is_none(monkeypatch):
    """With no env override, the subprocess still inherits the parent environment."""
    monkeypatch.setenv("KUBEFLOW_SDK_TEST_PARENT_VAR", "from-parent")

    out = _run_env_job(None)

    assert "from-parent" in out

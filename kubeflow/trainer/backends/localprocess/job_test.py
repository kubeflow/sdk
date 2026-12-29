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

import pytest

from kubeflow.trainer.backends.localprocess.job import LocalJob

# Environment variable the child process reports back, so the tests can assert
# on the environment the subprocess actually ran with (rather than LocalJob
# internals).
_VAR = "KUBEFLOW_SDK_TEST_VAR"


def _print_var_script(var: str) -> str:
    """Build a Python one-liner that prints ``<var>=[<value or MISSING>]``."""
    return f"import os; print('{var}=[' + os.environ.get('{var}', '<MISSING>') + ']')"


def _run(command_env: dict[str, str] | None, var: str = _VAR) -> str:
    job = LocalJob(
        name="env-test",
        command=[sys.executable, "-c", _print_var_script(var)],
        env=command_env,
    )
    job.start()
    job.join(timeout=30)
    assert job.success, f"job did not succeed: {job.stdout!r}"
    return job.stdout


def test_localjob_inherits_parent_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The subprocess sees both parent-only and user-only variables."""
    monkeypatch.setenv(_VAR, "from-parent")
    user_env = {"KUBEFLOW_SDK_TEST_OTHER": "from-user"}

    assert f"{_VAR}=[from-parent]" in _run(user_env)
    assert "KUBEFLOW_SDK_TEST_OTHER=[from-user]" in _run(user_env, "KUBEFLOW_SDK_TEST_OTHER")


def test_localjob_inherits_parent_environment_when_env_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no env override, the subprocess still inherits the parent env."""
    monkeypatch.setenv(_VAR, "from-parent")

    out = _run(None)

    assert f"{_VAR}=[from-parent]" in out


def test_localjob_user_env_overrides_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the same key is set in both, the user-provided value wins."""
    monkeypatch.setenv(_VAR, "from-parent")

    out = _run({_VAR: "from-user"})

    assert f"{_VAR}=[from-user]" in out
    assert "from-parent" not in out


def test_localjob_empty_user_value_overrides_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit empty user value overrides the parent (it does not fall back).

    This pins the current contract: `env={"VAR": ""}` clears the variable for the
    child rather than inheriting the parent's value.
    """
    monkeypatch.setenv(_VAR, "from-parent")

    out = _run({_VAR: ""})

    assert f"{_VAR}=[]" in out


def test_localjob_reads_environment_at_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """os.environ is read at start() time, so a variable set after the job is
    constructed but before it starts is still inherited by the subprocess."""
    job = LocalJob(
        name="env-test",
        command=[sys.executable, "-c", _print_var_script(_VAR)],
        env=None,
    )
    # Set the variable only after the job object exists.
    monkeypatch.setenv(_VAR, "set-after-construction")

    job.start()
    job.join(timeout=30)

    assert job.success, f"job did not succeed: {job.stdout!r}"
    assert f"{_VAR}=[set-after-construction]" in job.stdout


def test_localjob_does_not_inherit_pip_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inherited PIP_USER would make pip fail inside the job's venv."""
    monkeypatch.setenv("PIP_USER", "1")

    assert "PIP_USER=[<MISSING>]" in _run(None, "PIP_USER")
    assert "PIP_USER=[0]" in _run({"PIP_USER": "0"}, "PIP_USER")

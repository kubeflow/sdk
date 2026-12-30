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

"""Unit tests for LocalJob lifecycle and cancellation."""

from datetime import datetime
import os
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest

from kubeflow.trainer.backends.localprocess import job as job_module
from kubeflow.trainer.backends.localprocess.backend import LocalProcessBackend
from kubeflow.trainer.backends.localprocess.constants import LOCAL_RUNTIME_IMAGE
from kubeflow.trainer.backends.localprocess.job import LocalJob, _terminate_process
from kubeflow.trainer.backends.localprocess.types import (
    LocalBackendJobs,
    LocalBackendStep,
    LocalProcessBackendConfig,
)
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_cancel_terminates_silent_running_subprocess():
    """cancel() must terminate a running subprocess even when stdout is idle."""
    script = "import time; print('ready', flush=True); time.sleep(60)"
    job = LocalJob(name="silent-cancel-job", command=[sys.executable, "-c", script])
    job.start()

    try:
        assert _wait_until(lambda: "ready" in job.stdout), "Subprocess did not become ready in time"
        job.cancel()
        job.join(timeout=5.0)

        assert not job.is_alive(), "LocalJob thread stayed blocked after cancel()"
        assert job.status == constants.TRAINJOB_FAILED
        assert job.success is False
        assert "[JobCancelled]" in job.stdout
        assert job.returncode is not None
    finally:
        if job.is_alive():
            if job._process is not None and job._process.poll() is None:
                job._process.kill()
            job.join(timeout=5.0)


def test_cancel_before_run_skips_spawning_subprocess(monkeypatch):
    """If cancel() runs before start/run, Popen must never be invoked."""
    popen_mock = Mock(side_effect=AssertionError("subprocess.Popen should not be called"))
    monkeypatch.setattr(subprocess, "Popen", popen_mock)

    job = LocalJob(name="pre-cancelled-job", command=[sys.executable, "-c", "print('ran')"])
    job.cancel()
    job.run()

    popen_mock.assert_not_called()
    assert job.status == constants.TRAINJOB_FAILED
    assert job.success is False
    assert "[JobCancelled]" in job.stdout


def test_cancel_while_waiting_on_dependency_skips_spawning_subprocess(monkeypatch):
    """If cancel() is requested while a dependency is joining, skip spawning Popen."""
    popen_mock = Mock(side_effect=AssertionError("subprocess.Popen should not be called"))
    monkeypatch.setattr(subprocess, "Popen", popen_mock)

    job_holder: list[LocalJob] = []

    class CancellingDependency:
        name = "dep-step"
        success = True

        def join(self) -> None:
            job_holder[0].cancel()

    job = LocalJob(
        name="dep-cancelled-job",
        command=[sys.executable, "-c", "print('ran')"],
        dependencies=[CancellingDependency()],
    )
    job_holder.append(job)
    job.run()

    popen_mock.assert_not_called()
    assert job.status == constants.TRAINJOB_FAILED
    assert job.success is False
    assert "[JobCancelled]" in job.stdout


def test_cancel_concurrent_with_popen_creation_terminates_process(monkeypatch):
    """cancel() racing with subprocess.Popen creation must still terminate the child."""
    real_popen = subprocess.Popen
    spawn_entered = threading.Event()
    allow_popen_return = threading.Event()
    spawned_procs: list[subprocess.Popen] = []

    def slow_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned_procs.append(proc)
        spawn_entered.set()
        allow_popen_return.wait(timeout=5.0)
        return proc

    monkeypatch.setattr(subprocess, "Popen", slow_popen)

    script = "import time; time.sleep(60)"
    job = LocalJob(name="race-cancel-job", command=[sys.executable, "-c", script])
    job.start()

    try:
        assert spawn_entered.wait(timeout=5.0)
        cancel_thread = threading.Thread(target=job.cancel)
        cancel_thread.start()
        # Let cancel_thread reach the process lock before Popen returns.
        time.sleep(0.05)
        allow_popen_return.set()

        cancel_thread.join(timeout=5.0)
        job.join(timeout=5.0)

        assert not cancel_thread.is_alive()
        assert not job.is_alive()
        assert job.status == constants.TRAINJOB_FAILED
        assert job.success is False
        assert "[JobCancelled]" in job.stdout
        assert spawned_procs and spawned_procs[0].poll() is not None
    finally:
        allow_popen_return.set()
        for proc in spawned_procs:
            if proc.poll() is None:
                proc.kill()
        if job.is_alive():
            job.join(timeout=5.0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups only")
def test_cancel_terminates_shell_and_grandchild_process(tmp_path):
    """On POSIX, cancelling a shell job stops grandchild processes holding stdout."""
    marker_file = tmp_path / "grandchild_ran_to_end"
    job = LocalJob(
        name="shell-grandchild-job",
        command=["sh", "-c", f"echo ready; sleep 30; touch {marker_file}"],
    )
    job.start()

    try:
        assert _wait_until(lambda: "ready" in job.stdout)
        job.cancel()
        job.join(timeout=5.0)

        assert not job.is_alive()
        assert job.status == constants.TRAINJOB_FAILED
        assert "[JobCancelled]" in job.stdout
        assert not marker_file.exists()
    finally:
        if job.is_alive():
            if job._process is not None and job._process.poll() is None:
                job._process.kill()
            job.join(timeout=5.0)


def test_delete_job_terminates_running_local_job():
    """LocalProcessBackend.delete_job() must terminate a running silent LocalJob."""
    backend = LocalProcessBackend(LocalProcessBackendConfig())
    job = LocalJob(
        name="backend-delete-job-train",
        command=[sys.executable, "-c", "import time; print('alive', flush=True); time.sleep(60)"],
    )
    runtime = types.Runtime(
        name=constants.DEFAULT_TRAINING_RUNTIME,
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image=LOCAL_RUNTIME_IMAGE,
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
    backend._LocalProcessBackend__local_jobs.append(
        LocalBackendJobs(
            name="backend-delete-job",
            runtime=runtime,
            created=datetime.now(),
            steps=[LocalBackendStep(step_name="train", job=job)],
        )
    )
    job.start()

    try:
        assert _wait_until(lambda: "alive" in job.stdout)
        backend.delete_job("backend-delete-job")
        job.join(timeout=5.0)

        assert not job.is_alive()
        assert job.status == constants.TRAINJOB_FAILED
        assert "[JobCancelled]" in job.stdout
        assert backend.list_jobs() == []
    finally:
        if job.is_alive():
            if job._process is not None and job._process.poll() is None:
                job._process.kill()
            job.join(timeout=5.0)


def test_cancel_after_completion_is_safe_noop():
    """Calling cancel() after a job already succeeded must not fail or alter state."""
    job = LocalJob(name="completed-job", command=[sys.executable, "-c", "print('done')"])
    job.run()

    assert job.status == constants.TRAINJOB_COMPLETE
    assert job.success is True

    job.cancel()
    assert job.status == constants.TRAINJOB_COMPLETE
    assert job.success is True


def test_terminate_process_signals_child_pgid_only(monkeypatch):
    """_terminate_process signals process groups only when distinct from the runner pgid."""
    monkeypatch.setattr("kubeflow.trainer.backends.localprocess.job.os.name", "posix")
    monkeypatch.setattr(
        "kubeflow.trainer.backends.localprocess.job.os.getpgrp", lambda: 1000, raising=False
    )
    monkeypatch.setattr(
        "kubeflow.trainer.backends.localprocess.job.os.getpgid",
        lambda pid: 2000 if pid == 2000 else 1000,
        raising=False,
    )
    killpg_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "kubeflow.trainer.backends.localprocess.job.os.killpg",
        lambda pgid, sig: killpg_calls.append((pgid, int(sig))),
        raising=False,
    )

    isolated_proc = Mock(pid=2000)
    isolated_proc.poll.return_value = None
    _terminate_process(isolated_proc, pgid=2000)
    assert len(killpg_calls) == 1 and killpg_calls[0][0] == 2000
    isolated_proc.terminate.assert_not_called()

    # Even if the parent already exited (poll() is not None), an explicit isolated pgid is signalled.
    exited_parent = Mock(pid=2000)
    exited_parent.poll.return_value = 0
    _terminate_process(exited_parent, pgid=2000, force=True)
    assert len(killpg_calls) == 2 and killpg_calls[1][0] == 2000

    # Shared pgid must NOT call os.killpg(runner_pgid); falls back to process.terminate().
    shared_proc = Mock(pid=3000)
    shared_proc.poll.return_value = None
    _terminate_process(shared_proc, pgid=1000)
    assert len(killpg_calls) == 2
    shared_proc.terminate.assert_called_once()


def test_cancel_force_kills_when_wait_times_out(monkeypatch):
    """If cancelled subprocess ignores SIGTERM beyond wait timeout, run() escalates to kill()."""
    fake_proc = Mock()
    fake_proc.poll.return_value = None
    fake_proc.stdout.closed = False
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="fake", timeout=5), -9]

    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=fake_proc))

    job = LocalJob(name="stubborn-job", command=["fake"])
    fake_proc.stdout.readline.side_effect = lambda: (job.cancel(), "")[1]
    job.run()

    fake_proc.terminate.assert_called()
    fake_proc.kill.assert_called_once()
    assert job.returncode == -9
    assert job.status == constants.TRAINJOB_FAILED
    assert job.success is False
    assert "[JobCancelled]" in job.stdout


def test_exception_after_cancel_force_kills_and_reaps_before_timer_cancel(monkeypatch):
    """If run() errors after cancel(), finally must force-kill and reap before timer cancel."""
    events: list[str] = []
    fake_proc = Mock()
    fake_proc.poll.return_value = None
    fake_proc.stdout.closed = False
    fake_proc.kill.side_effect = lambda: events.append("kill")
    fake_proc.wait.side_effect = lambda **kwargs: events.append("wait") or -9

    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=fake_proc))

    job = LocalJob(name="error-after-cancel-job", command=["fake"])
    original_timer_cls = threading.Timer

    class TrackedTimer:
        def __init__(self, interval, fn):
            self._inner = original_timer_cls(interval, fn)

        @property
        def daemon(self):
            return self._inner.daemon

        @daemon.setter
        def daemon(self, value):
            self._inner.daemon = value

        def start(self):
            self._inner.start()

        def cancel(self):
            events.append("cancel_timer")
            self._inner.cancel()

    monkeypatch.setattr(threading, "Timer", TrackedTimer)

    def failing_readline():
        job.cancel()
        raise OSError("broken pipe")

    fake_proc.stdout.readline.side_effect = failing_readline
    job.run()

    fake_proc.terminate.assert_called_once()
    fake_proc.kill.assert_called_once()
    fake_proc.wait.assert_called_once()
    assert events == ["kill", "wait", "cancel_timer"]
    assert job._force_kill_timer is None
    assert job.status == constants.TRAINJOB_FAILED
    assert job.success is False
    assert "Exception: broken pipe" in job.stdout
    assert "[JobCancelled]" in job.stdout


def test_cancel_force_kills_blocked_readline_via_timer(monkeypatch):
    """When stdout.readline() stays blocked after SIGTERM, cancel() timer escalates to kill()."""
    monkeypatch.setattr(job_module, "_CANCEL_GRACE_PERIOD_SECONDS", 0.1)

    killed = threading.Event()
    reading = threading.Event()
    fake_proc = Mock()
    fake_proc.stdout.closed = False

    def fake_poll():
        return -9 if killed.is_set() else None

    def blocking_readline():
        reading.set()
        killed.wait(timeout=5.0)
        return ""

    def fake_kill():
        killed.set()

    fake_proc.poll.side_effect = fake_poll
    fake_proc.stdout.readline.side_effect = blocking_readline
    fake_proc.kill.side_effect = fake_kill
    fake_proc.wait.return_value = -9

    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=fake_proc))

    job = LocalJob(name="blocked-readline-job", command=["fake"])
    job.start()
    try:
        assert reading.wait(timeout=5.0)
        job.cancel()
        job.join(timeout=5.0)

        assert not job.is_alive()
        fake_proc.terminate.assert_called()
        fake_proc.kill.assert_called_once()
        assert job.status == constants.TRAINJOB_FAILED
        assert job.success is False
        assert "[JobCancelled]" in job.stdout
    finally:
        killed.set()
        if job.is_alive():
            job.join(timeout=5.0)


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM cannot be trapped cleanly on Windows")
def test_cancel_force_kills_sigterm_ignoring_subprocess(monkeypatch):
    """On POSIX, a child that traps SIGTERM must be killed by SIGKILL after grace period."""
    monkeypatch.setattr(job_module, "_CANCEL_GRACE_PERIOD_SECONDS", 0.2)

    script = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); "
        "time.sleep(60)"
    )
    job = LocalJob(name="sigterm-ignored-job", command=[sys.executable, "-c", script])
    job.start()

    try:
        assert _wait_until(lambda: "ready" in job.stdout), "Subprocess did not become ready in time"
        job.cancel()
        job.join(timeout=5.0)

        assert not job.is_alive()
        assert job.status == constants.TRAINJOB_FAILED
        assert job.success is False
        assert "[JobCancelled]" in job.stdout
        assert job.returncode is not None
    finally:
        if job.is_alive():
            if job._process is not None and job._process.poll() is None:
                job._process.kill()
            job.join(timeout=5.0)

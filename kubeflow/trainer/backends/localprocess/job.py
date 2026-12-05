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
import contextlib
from datetime import datetime
import logging
import os
import signal
import subprocess
import threading
from typing import Any

from kubeflow.trainer.constants import constants

logger = logging.getLogger(__name__)

_CANCEL_GRACE_PERIOD_SECONDS = 5.0


def _terminate_process(process: Any, *, pgid: int | None = None, force: bool = False) -> None:
    """Terminate or forcibly kill a running subprocess and any isolated POSIX process group."""
    sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
    if (
        pgid is not None
        and os.name != "nt"
        and hasattr(os, "killpg")
        and (not hasattr(os, "getpgrp") or pgid != os.getpgrp())
    ):
        try:
            os.killpg(pgid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass

    if process.poll() is not None:
        return

    if (
        os.name != "nt"
        and hasattr(os, "killpg")
        and isinstance(getattr(process, "pid", None), int)
        and not isinstance(process.pid, bool)
    ):
        try:
            proc_pgid = os.getpgid(process.pid)
            if proc_pgid != os.getpgrp():
                os.killpg(proc_pgid, sig)
                return
        except (ProcessLookupError, PermissionError, OSError):
            pass

    with contextlib.suppress(OSError):
        if force:
            process.kill()
        else:
            process.terminate()


class LocalJob(threading.Thread):
    def __init__(
        self,
        name,
        command: list | tuple[str] | str,
        execution_dir: str = None,
        env: dict[str, str] = None,
        dependencies: list = None,
    ):
        """Creates a LocalJob.

        Creates a local subprocess with threading to allow users to create background jobs.

        Args:
            name (str): The name of the job.
            command (str): The command to run.
            execution_dir (str): The execution directory.
            env (Dict[str, str], optional): Environment variables. Defaults to None.
            dependencies (List[str], optional): List of dependencies. Defaults to None.
        """
        super().__init__()
        self.name = name
        self.command = command
        self._stdout = ""
        self._returncode = None
        self._success = False
        self._status = constants.TRAINJOB_CREATED
        self._lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._process = None
        self._process_pgid: int | None = None
        self._force_kill_timer: threading.Timer | None = None
        self._output_updated = threading.Event()
        self._cancel_requested = threading.Event()
        self._start_time = None
        self._end_time = None
        self.env = env or {}
        self.dependencies = dependencies or []
        self.execution_dir = execution_dir or os.getcwd()

    def _mark_cancelled(self) -> None:
        with self._lock:
            self._stdout += "[JobCancelled]\n"
            self._status = constants.TRAINJOB_FAILED
            self._success = False
            self._output_updated.set()

    def _force_terminate(self) -> None:
        """Escalate cancellation to SIGKILL / kill() if the subprocess is still active."""
        with self._process_lock:
            process = self._process
            pgid = self._process_pgid
            if process is not None:
                _terminate_process(process, pgid=pgid, force=True)

    def run(self):
        for dep in self.dependencies:
            if self._cancel_requested.is_set():
                self._mark_cancelled()
                return
            dep.join()
            if not dep.success:
                with self._lock:
                    self._stdout = f"Dependency {dep.name} failed. Skipping"
                return

        if self._cancel_requested.is_set():
            self._mark_cancelled()
            return

        current_dir = os.getcwd()
        process = None
        pgid: int | None = None
        reaped = False
        try:
            with self._process_lock:
                if self._cancel_requested.is_set():
                    self._mark_cancelled()
                    return

                self._start_time = datetime.now()
                _c = " ".join(self.command)
                logger.debug(f"[{self.name}] Started at {self._start_time} with command: \n {_c}")

                # change working directory to venv before executing script
                os.chdir(self.execution_dir)

                popen_kwargs: dict[str, Any] = {}
                if os.name != "nt":
                    popen_kwargs["start_new_session"] = True

                process = subprocess.Popen(
                    self.command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                    env=self.env,
                    **popen_kwargs,
                )
                if (
                    os.name != "nt"
                    and isinstance(getattr(process, "pid", None), int)
                    and not isinstance(process.pid, bool)
                ):
                    pgid = process.pid
                self._process = process
                self._process_pgid = pgid
                # set job status
                self._status = constants.TRAINJOB_RUNNING

            while True:
                if self._cancel_requested.is_set():
                    _terminate_process(process, pgid=pgid)
                    break

                # Read output line by line (for streaming)
                output_line = process.stdout.readline() if process.stdout is not None else ""
                with self._lock:
                    if output_line:
                        self._stdout += output_line
                        self._output_updated.set()

                if not output_line and process.poll() is not None:
                    break

            if process.stdout is not None:
                process.stdout.close()

            if self._cancel_requested.is_set():
                try:
                    self._returncode = process.wait(timeout=_CANCEL_GRACE_PERIOD_SECONDS)
                except subprocess.TimeoutExpired:
                    _terminate_process(process, pgid=pgid, force=True)
                    self._returncode = process.wait()
                # Ensure any backgrounded descendants in the isolated process group are gone too.
                if pgid is not None:
                    _terminate_process(process, pgid=pgid, force=True)
                reaped = True
                self._end_time = datetime.now()
                self._mark_cancelled()
                return

            self._returncode = process.wait()
            reaped = True
            with self._process_lock:
                self._process = None
                self._process_pgid = None
            self._end_time = datetime.now()
            self._success = self._returncode == 0
            msg = (
                f"[{self.name}] Completed with code {self._returncode}"
                f" in {self._end_time - self._start_time} seconds."
            )
            # set status based on success or failure
            self._status = (
                constants.TRAINJOB_COMPLETE if self._success else (constants.TRAINJOB_FAILED)
            )
            with self._lock:
                self._stdout += msg
                self._output_updated.set()
            logger.debug("Job output: ", self._stdout)

        except Exception as e:
            with self._lock:
                self._stdout += f"Exception: {e}\n"
                self._success = False
                self._status = constants.TRAINJOB_FAILED
                self._output_updated.set()
            if self._cancel_requested.is_set():
                self._mark_cancelled()
        finally:
            if process is not None and process.stdout is not None and not process.stdout.closed:
                with contextlib.suppress(OSError):
                    process.stdout.close()
            if process is not None and not reaped:
                _terminate_process(process, pgid=pgid, force=True)
                if process.poll() is None:
                    with contextlib.suppress(OSError, subprocess.SubprocessError):
                        process.wait(timeout=_CANCEL_GRACE_PERIOD_SECONDS)
            with self._process_lock:
                if self._force_kill_timer is not None:
                    self._force_kill_timer.cancel()
                    self._force_kill_timer = None
                self._process = None
                self._process_pgid = None
            os.chdir(current_dir)

    @property
    def stdout(self):
        with self._lock:
            return self._stdout

    @property
    def success(self):
        return self._success

    @property
    def status(self):
        return self._status

    def cancel(self) -> None:
        """Request cancellation and terminate any running subprocess."""
        with self._process_lock:
            self._cancel_requested.set()
            process = self._process
            pgid = self._process_pgid
            if process is not None:
                _terminate_process(process, pgid=pgid, force=False)
                if self._force_kill_timer is None:
                    timer = threading.Timer(_CANCEL_GRACE_PERIOD_SECONDS, self._force_terminate)
                    timer.daemon = True
                    self._force_kill_timer = timer
                    timer.start()

    @property
    def returncode(self):
        return self._returncode

    def logs(self, follow=False) -> list[str]:
        if not follow:
            return self._stdout.splitlines()

        try:
            for chunk in self.stream_logs():
                print(chunk, end="", flush=True)  # stream to console live
        except StopIteration:
            pass

        return self._stdout.splitlines()

    def stream_logs(self):
        """Generator that yields new output lines as they come in."""
        last_index = 0
        while self.is_alive() or last_index < len(self._stdout):
            self._output_updated.wait(timeout=1)
            with self._lock:
                data = self._stdout
                new_data = data[last_index:]
                last_index = len(data)
                self._output_updated.clear()
            if new_data:
                yield new_data

    @property
    def creation_time(self):
        return self._start_time

    @property
    def completion_time(self):
        return self._end_time

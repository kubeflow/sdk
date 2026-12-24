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
from collections.abc import Callable, Iterator
from datetime import datetime
import logging
import os
import random
import shutil
import string
import tempfile
import time
import uuid

from kubeflow.trainer.backends import local_workspace
from kubeflow.trainer.backends.base import RuntimeBackend
from kubeflow.trainer.backends.localprocess import utils as local_utils
from kubeflow.trainer.backends.localprocess.constants import local_runtimes
from kubeflow.trainer.backends.localprocess.job import LocalJob
from kubeflow.trainer.backends.localprocess.types import (
    LocalBackendJobs,
    LocalBackendStep,
    LocalProcessBackendConfig,
)
from kubeflow.trainer.constants import constants
from kubeflow.trainer.options.common import WORKSPACE_KEY
from kubeflow.trainer.types import types
from kubeflow.trainer.workspace.types import WorkspaceRef, WorkspaceSnapshot

logger = logging.getLogger(__name__)


class LocalProcessBackend(RuntimeBackend):
    def __init__(
        self,
        cfg: LocalProcessBackendConfig,
    ):
        # list of running subprocesses
        self.__local_jobs: list[LocalBackendJobs] = []
        self.cfg = cfg

    def list_runtimes(self) -> list[types.Runtime]:
        return [self.__convert_local_runtime_to_runtime(local_runtime=rt) for rt in local_runtimes]

    def get_runtime(self, name: str) -> types.Runtime:
        runtime = next(
            (
                self.__convert_local_runtime_to_runtime(rt)
                for rt in local_runtimes
                if rt.name == name
            ),
            None,
        )
        if not runtime:
            raise ValueError(f"Runtime '{name}' not found.")

        return runtime

    def get_runtime_packages(self, runtime: types.Runtime):
        local_runtime = next((rt for rt in local_runtimes if rt.name == runtime.name), None)
        if not local_runtime:
            raise ValueError(f"Runtime '{runtime.name}' not found.")

        return local_runtime.trainer.packages

    def train(
        self,
        runtime: str | types.Runtime | None = None,
        initializer: types.Initializer | None = None,
        trainer: types.CustomTrainer
        | types.CustomTrainerContainer
        | types.BuiltinTrainer
        | None = None,
        options: list | None = None,
    ) -> str:
        if runtime is None:
            runtime = self.get_runtime(constants.DEFAULT_TRAINING_RUNTIME)
        elif isinstance(runtime, str):
            runtime = self.get_runtime(runtime)

        # Process options to extract configuration
        name = None
        workspace = None
        if options:
            job_spec = {}
            for option in options:
                option(job_spec, trainer, self)

            metadata_section = job_spec.get("metadata", {})
            name = metadata_section.get("name")
            workspace = job_spec.get(WORKSPACE_KEY)

        # Generate train job name if not provided via options
        trainjob_name = name or (
            random.choice(string.ascii_lowercase)
            + uuid.uuid4().hex[: constants.JOB_NAME_UUID_LENGTH]
        )

        # localprocess backend only supports CustomTrainer
        if not isinstance(trainer, types.CustomTrainer):
            raise ValueError("CustomTrainer must be set with LocalProcessBackend")

        # Snapshot the workspace before creating anything, so that selection errors surface
        # without leaving a temp dir behind.
        snapshot = None
        if workspace is not None:
            snapshot = local_workspace.pack(
                workspace.path,
                include=workspace.include,
                exclude=workspace.exclude,
                max_size_bytes=workspace.max_size_bytes,
            )

        # create temp dir
        venv_dir = tempfile.mkdtemp(prefix=trainjob_name)
        logger.debug(f"operating in {venv_dir}")

        workspace_script = ""
        workspace_ref = None
        if snapshot is not None:
            workspace_dir = self.__install_workspace(snapshot, venv_dir)
            workspace_script = local_workspace.activate_script(workspace_dir, snapshot.sha256)
            workspace_ref = local_workspace.ref(snapshot.sha256, workspace_dir)

        # get local runtime trainer
        runtime.trainer = local_utils.get_local_runtime_trainer(
            runtime_name=runtime.name,
            venv_dir=venv_dir,
            framework=runtime.trainer.framework,
        )

        # build training job command
        training_command = local_utils.get_local_train_job_script(
            trainer=trainer,
            runtime=runtime,
            train_job_name=trainjob_name,
            venv_dir=venv_dir,
            cleanup_venv=self.cfg.cleanup_venv,
            workspace_script=workspace_script,
        )

        # set the command in the runtime trainer
        runtime.trainer.set_command(training_command)

        # create subprocess object
        train_job = LocalJob(
            name=f"{trainjob_name}-train",
            command=training_command,
            execution_dir=venv_dir,
            env=trainer.env,
            dependencies=[],
        )

        self.__register_job(
            train_job_name=trainjob_name,
            step_name="train",
            job=train_job,
            runtime=runtime,
            workspace=snapshot,
            workspace_ref=workspace_ref,
        )
        # start the job.
        train_job.start()

        return trainjob_name

    def list_jobs(self, runtime: types.Runtime | None = None) -> list[types.TrainJob]:
        result = []

        for _job in self.__local_jobs:
            if runtime and _job.runtime.name != runtime.name:
                continue
            result.append(
                types.TrainJob(
                    name=_job.name,
                    creation_timestamp=_job.created,
                    runtime=runtime,
                    num_nodes=1,
                    steps=[
                        types.Step(name=s.step_name, pod_name=s.step_name, status=s.job.status)
                        for s in _job.steps
                    ],
                    workspace=_job.workspace_ref,
                )
            )
        return result

    def get_job(self, name: str) -> types.TrainJob:
        _job = next((j for j in self.__local_jobs if j.name == name), None)
        if _job is None:
            raise ValueError(f"No TrainJob with name {name}")

        # check and set the correct job status to match `TrainerClient` supported statuses
        status = self.__get_job_status(_job)

        return types.TrainJob(
            name=_job.name,
            creation_timestamp=_job.created,
            steps=[
                types.Step(
                    name=_step.step_name,
                    pod_name=_step.step_name,
                    status=_step.job.status,
                )
                for _step in _job.steps
            ],
            runtime=_job.runtime,
            num_nodes=1,
            status=status,
            workspace=_job.workspace_ref,
        )

    def get_job_logs(
        self,
        name: str,
        follow: bool = False,
        step: str = constants.NODE + "-0",
    ) -> Iterator[str]:
        _job = [j for j in self.__local_jobs if j.name == name]
        if not _job:
            raise ValueError(f"No TrainJob with name {name}")

        want_all_steps = step == constants.NODE + "-0"

        for _step in _job[0].steps:
            if not want_all_steps and _step.step_name != step:
                continue
            # Flatten the generator and pass through flags so it behaves as expected
            # (adjust args if stream_logs has different signature)
            yield from _step.job.logs(follow=follow)

    def get_job_events(self, name: str) -> list[types.Event]:
        raise NotImplementedError()

    def wait_for_job_status(
        self,
        name: str,
        status: set[str] = {constants.TRAINJOB_COMPLETE},
        timeout: int = 600,
        polling_interval: int = 2,
        callbacks: list[Callable[[types.TrainJob], None]] | None = None,
    ) -> types.TrainJob:
        if polling_interval <= 0:
            raise ValueError(
                f"Polling interval must be a positive number, got polling_interval={polling_interval}"
            )
        if polling_interval >= timeout:
            raise ValueError(
                f"Polling interval must be strictly less than timeout. "
                f"Received polling_interval={polling_interval}, timeout={timeout}"
            )

        # find first match or fallback
        _job = next((_job for _job in self.__local_jobs if _job.name == name), None)

        if _job is None:
            raise ValueError(f"No TrainJob with name {name}")

        for _ in range(round(timeout / polling_interval)):
            # Get current job status
            trainjob = self.get_job(name)

            # Invoke callbacks if provided
            if callbacks:
                for callback in callbacks:
                    callback(trainjob)

            # Return if job has reached desired status
            if trainjob.status in status:
                return trainjob

            time.sleep(polling_interval)

        # Timeout reached
        raise TimeoutError(f"Timeout waiting for TrainJob {name} to reach status: {status}")

    def delete_job(self, name: str):
        # find job first.
        _job = next((j for j in self.__local_jobs if j.name == name), None)
        if _job is None:
            raise ValueError(f"No TrainJob with name {name}")

        # cancel all nested step jobs in target job
        _ = [step.job.cancel() for step in _job.steps]
        # remove the job from the list of jobs
        self.__local_jobs.remove(_job)

    def get_job_workspace(self, name: str, path: str | os.PathLike) -> WorkspaceSnapshot:
        _job = next((j for j in self.__local_jobs if j.name == name), None)
        if _job is None:
            raise ValueError(f"No TrainJob with name {name}")
        if _job.workspace is None:
            raise ValueError(f"TrainJob {name} was not created with a Workspace")

        # The archive is kept in memory: the job temp dir is removed when cleanup_venv is set.
        return local_workspace.restore(_job.workspace.archive, _job.workspace.sha256, path)

    def __get_job_status(self, job: LocalBackendJobs) -> str:
        if not job.steps:
            return constants.TRAINJOB_CREATED
        statuses = [_step.job.status for _step in job.steps]
        # if status is running or failed will take precedence over completed
        if constants.TRAINJOB_FAILED in statuses:
            status = constants.TRAINJOB_FAILED
        elif constants.TRAINJOB_RUNNING in statuses:
            status = constants.TRAINJOB_RUNNING
        elif constants.TRAINJOB_CREATED in statuses:
            status = constants.TRAINJOB_CREATED
        else:
            status = constants.TRAINJOB_COMPLETE

        return status

    def __register_job(
        self,
        train_job_name: str,
        step_name: str,
        job: LocalJob,
        runtime: types.Runtime,
        workspace: WorkspaceSnapshot | None = None,
        workspace_ref: WorkspaceRef | None = None,
    ):
        existing_jobs = [j for j in self.__local_jobs if j.name == train_job_name]
        if not existing_jobs:
            _job = LocalBackendJobs(
                name=train_job_name,
                runtime=runtime,
                created=datetime.now(),
                workspace=workspace,
                workspace_ref=workspace_ref,
            )
            self.__local_jobs.append(_job)
        else:
            _job = existing_jobs[0]

        existing_steps = [s for s in _job.steps if s.step_name == step_name]
        if not existing_steps:
            _step = LocalBackendStep(step_name=step_name, job=job)
            _job.steps.append(_step)
        else:
            logger.warning(f"Step '{step_name}' already registered.")

    @staticmethod
    def __install_workspace(snapshot: WorkspaceSnapshot, venv_dir: str) -> str:
        """Extract the snapshot into ``<venv_dir>/code`` and return that directory.

        The training function runs from there with it first on ``PYTHONPATH``, like on
        Kubernetes. Its entry file stays in ``venv_dir``, outside the user's tree. The temp
        dir is removed if the extraction fails.
        """
        try:
            workspace_dir = local_workspace.install(snapshot, venv_dir)
        except Exception:
            shutil.rmtree(venv_dir, ignore_errors=True)
            raise
        logger.debug(f"Workspace {snapshot.sha256} extracted into {workspace_dir}")
        return workspace_dir

    def __convert_local_runtime_to_runtime(self, local_runtime) -> types.Runtime:
        return types.Runtime(
            name=local_runtime.name,
            trainer=types.RuntimeTrainer(
                trainer_type=local_runtime.trainer.trainer_type,
                framework=local_runtime.trainer.framework,
                num_nodes=local_runtime.trainer.num_nodes,
                device_count=local_runtime.trainer.device_count,
                device=local_runtime.trainer.device,
                image=local_runtime.trainer.image,
            ),
            kind=types.RuntimeKind.TRAINING_RUNTIME,
        )

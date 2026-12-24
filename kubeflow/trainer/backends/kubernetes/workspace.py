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

"""Wire a workspace snapshot into the TrainJob created by the Kubernetes backend.

The functions here are pure: they compute the TrainJob fields that expose a stored snapshot
to the training containers. ``KubernetesBackend`` calls them and talks to the API server.
"""

import copy
from dataclasses import dataclass
import io
import posixpath
import tarfile
from typing import Any

from kubeflow_trainer_api import models

from kubeflow.trainer.constants import constants
from kubeflow.trainer.types import types
from kubeflow.trainer.workspace import bootstrap, constants as workspace_constants
from kubeflow.trainer.workspace.stores import ConfigMapStore
from kubeflow.trainer.workspace.types import WorkspaceRef, WorkspaceSnapshot

# MPI runtimes run the training as the MPI user, who may not be able to write to /workspace.
MPI_WORKSPACE_DIR = posixpath.join(constants.DEFAULT_MPI_USER_HOME, "workspace")

# The TrainJob is not created later than this after its snapshot is stored.
WORKSPACE_SUBMIT_DEADLINE_SECONDS = 300

# The orphan sweep only deletes snapshots older than this. It exceeds the submit deadline plus
# the API server request timeout (60s), so the snapshot of a live submission is never swept.
WORKSPACE_ORPHAN_GRACE_SECONDS = 900

# Name of the trainer container in the ReplicatedJobs of the Kubeflow runtimes.
TRAINER_CONTAINER = constants.NODE

# Annotations that record the snapshot on the TrainJob.
ANNOTATION_KEYS = (
    workspace_constants.WORKSPACE_SHA256_ANNOTATION,
    workspace_constants.WORKSPACE_STORE_ANNOTATION,
    workspace_constants.WORKSPACE_REF_ANNOTATION,
)


def is_mpi_runtime(runtime: types.Runtime) -> bool:
    """Return True if the runtime launches the training with ``mpirun``."""
    command = runtime.trainer.command if runtime.trainer else ()
    return bool(command) and command[0] == "mpirun"


def workspace_dir(
    runtime: types.Runtime,
    trainer: types.CustomTrainer | types.CustomTrainerContainer | None = None,
) -> str:
    """Return the directory the snapshot is extracted into.

    ``KUBEFLOW_WORKSPACE_DIR`` in the trainer env wins. It is rendered into the bootstrap
    rather than only set as env, because MPI ranks started over SSH do not inherit the
    container env.
    """
    env_dir = (trainer.env or {}).get(workspace_constants.WORKSPACE_DIR_ENV) if trainer else None
    if env_dir:
        return env_dir
    if is_mpi_runtime(runtime):
        return MPI_WORKSPACE_DIR
    return workspace_constants.DEFAULT_WORKSPACE_DIR


@dataclass(frozen=True)
class Restore:
    """How a trainer container restores a snapshot.

    Args:
        ref: The stored snapshot.
        workdir: The directory the snapshot is extracted into.
    """

    ref: WorkspaceRef
    workdir: str

    def bootstrap(self) -> str:
        """Return the bash snippet that restores the snapshot before the training command."""
        return bootstrap.render(self.ref, workdir=self.workdir)

    def entrypoint(self, func_file: str) -> str:
        """Return where the generated training script is written.

        The script goes next to the extracted tree, not into it, so it never overwrites a
        user module with the same name (e.g. a function defined in ``train.py``).
        """
        return posixpath.join(posixpath.dirname(self.workdir.rstrip("/")), func_file)


def replicated_jobs(runtime: types.Runtime) -> list[str]:
    """Return the ReplicatedJobs whose trainer container needs the snapshot.

    In MPI runtimes the launcher runs the command, and the nodes run the ranks it starts.
    """
    if is_mpi_runtime(runtime):
        return [constants.LAUNCHER, constants.NODE]
    return [constants.NODE]


def wrap_container_command(command: list[str], bootstrap_script: str) -> list[str]:
    """Run ``command`` after the bootstrap, keeping its exact argv.

    ``exec`` replaces the shell, so the user's process receives signals directly. The
    command is passed as positional parameters and is never re-quoted.
    """
    return ["bash", "-c", bootstrap_script + 'exec "$@"', "kubeflow-workspace", *command]


def annotations(ref: WorkspaceRef) -> dict[str, str]:
    """Return the TrainJob annotations that record the snapshot."""
    return dict(zip(ANNOTATION_KEYS, (ref.sha256, ref.store, ref.location), strict=True))


def ref_from_annotations(trainjob_annotations: dict[str, str] | None) -> WorkspaceRef | None:
    """Return the snapshot recorded on a TrainJob, or None if it was created without one."""
    sha256, store, location = ((trainjob_annotations or {}).get(key) for key in ANNOTATION_KEYS)
    if not (sha256 and store and location):
        return None
    ref = WorkspaceRef(store=store, sha256=sha256, location=location)
    # A ConfigMap snapshot is named <job>-workspace-<submission>.
    prefix, _, submission = location.rpartition("-")
    if store == ConfigMapStore.name and prefix.endswith(workspace_constants.CONFIGMAP_NAME_SUFFIX):
        ref.extra[workspace_constants.SUBMISSION_EXTRA_KEY] = submission
    return ref


def snapshot_from_archive(archive: bytes, sha256: str) -> WorkspaceSnapshot:
    """Describe a verified snapshot archive, as ``pack`` would have returned it."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        files = sorted(member.name for member in tar.getmembers() if member.isfile())
    return WorkspaceSnapshot(sha256=sha256, size_bytes=len(archive), files=files, archive=archive)


def add_env(trainer_cr: models.TrainerV1alpha1Trainer, env: list[dict[str, Any]]) -> None:
    """Append the store env to ``.spec.trainer.env``, the env of the trainer container.

    Raises:
        ValueError: The trainer already sets one of the variables.
    """
    if not env:
        return
    existing = {e.name for e in trainer_cr.env or []}
    for env_var in env:
        if env_var["name"] in existing:
            raise ValueError(
                f"Environment variable {env_var['name']} is reserved for the workspace "
                "snapshot; remove it from the trainer env"
            )
    trainer_cr.env = [
        *(trainer_cr.env or []),
        *(models.IoK8sApiCoreV1EnvVar(**e) for e in env),
    ]


def merge_runtime_patches(
    runtime_patches: list[dict[str, Any]] | None,
    rjob_names: list[str],
    volumes: list[dict[str, Any]],
    volume_mounts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add the snapshot volumes and mounts to the SDK-managed runtime patch.

    ``.spec.runtimePatches`` is a list keyed by ``manager``, so the workspace must go into
    the patch of the ``RuntimePatch`` option, if the user passed one, rather than into a
    second patch with the same manager. The input is not modified.

    Args:
        runtime_patches: Runtime patches built from the options, as API dictionaries.
        rjob_names: ReplicatedJobs whose trainer container mounts the snapshot.
        volumes: Pod volumes of the store.
        volume_mounts: Trainer container mounts of the store.

    Returns:
        The runtime patches with the workspace merged in.

    Raises:
        ValueError: A user patch already defines a volume or mount with a reserved name, or
            mounts something at the snapshot mount path.
    """
    patches = copy.deepcopy(runtime_patches or [])
    sdk_patch = next(
        (p for p in patches if p.get("manager") == constants.RUNTIME_PATCH_MANAGER), None
    )
    if sdk_patch is None:
        sdk_patch = {"manager": constants.RUNTIME_PATCH_MANAGER}
        patches.append(sdk_patch)

    jobset_spec = _child(_child(_child(sdk_patch, "trainingRuntimeSpec"), "template"), "spec")
    rjobs = jobset_spec.setdefault("replicatedJobs", [])
    for rjob_name in rjob_names:
        rjob = _named_item(rjobs, rjob_name)
        pod_spec = _child(_child(_child(_child(rjob, "template"), "spec"), "template"), "spec")
        _add_unique(pod_spec.setdefault("volumes", []), volumes, ("name",), rjob_name)
        container = _named_item(pod_spec.setdefault("containers", []), TRAINER_CONTAINER)
        _add_unique(
            container.setdefault("volumeMounts", []),
            volume_mounts,
            ("name", "mountPath"),
            rjob_name,
        )
    return patches


def _child(parent: dict[str, Any], key: str) -> dict[str, Any]:
    """Return ``parent[key]``, creating an empty dictionary if it is missing."""
    value = parent.get(key)
    if value is None:
        value = parent[key] = {}
    return value


def _named_item(items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Return the item of ``items`` called ``name``, appending it if it is missing."""
    for item in items:
        if item.get("name") == name:
            return item
    item = {"name": name}
    items.append(item)
    return item


def _add_unique(
    existing: list[dict[str, Any]],
    new: list[dict[str, Any]],
    unique_keys: tuple[str, ...],
    rjob_name: str,
) -> None:
    """Append ``new`` to ``existing``, refusing items that clash on any of ``unique_keys``."""
    for item in new:
        for key in unique_keys:
            if any(e.get(key) == item[key] for e in existing):
                raise ValueError(
                    f"RuntimePatch already defines {key} {item[key]!r} in the {rjob_name!r} "
                    "ReplicatedJob, which is reserved for the workspace snapshot"
                )
        existing.append(copy.deepcopy(item))

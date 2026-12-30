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

"""The interface every workspace snapshot store implements."""

import abc
from typing import Any, ClassVar

from kubeflow.trainer.workspace import constants
from kubeflow.trainer.workspace.types import WorkspaceError, WorkspaceRef, WorkspaceSnapshot


class WorkspaceStore(abc.ABC):
    """Stores workspace snapshots and makes them available to the training Pods.

    A store owns the whole lifecycle of a snapshot: ``upload`` it before the TrainJob is
    created, describe through ``pod_spec`` how the Pods get the archive at ``mount_path``,
    link the snapshot to the TrainJob with ``attach_owner`` so that it is garbage collected
    with it, and ``download`` or ``delete`` it later.

    Attributes:
        name: Short identifier of the store, recorded on the TrainJob (e.g. ``configmap``).
        max_size_bytes: Largest compressed archive the store accepts, or None if unbounded.
    """

    name: ClassVar[str]
    max_size_bytes: int | None = None

    @abc.abstractmethod
    def upload(self, snapshot: WorkspaceSnapshot, *, job_name: str, namespace: str) -> WorkspaceRef:
        """Store ``snapshot`` for the TrainJob ``job_name`` and return its reference.

        Every call creates a new stored object with its own ``location``; objects are never
        shared between submissions. ``location`` therefore identifies the submission, and
        the caller may delete the object if the submission fails. The reference carries the
        submission id in ``extra["submission"]`` (1 to 16 of ``[a-z0-9]``), which
        ``bootstrap.render`` requires.

        Raises:
            WorkspaceTooLargeError: The snapshot exceeds ``max_size_bytes``.
            WorkspaceError: The snapshot cannot be stored.
        """

    @abc.abstractmethod
    def pod_spec(
        self,
        ref: WorkspaceRef,
        *,
        mount_path: str = constants.SNAPSHOT_MOUNT_PATH,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Return the ``(volumes, volume_mounts, env)`` that expose the archive to a container
        as ``<mount_path>/workspace.tar.gz``, as Kubernetes API dictionaries."""

    @abc.abstractmethod
    def attach_owner(
        self, ref: WorkspaceRef, *, owner_uid: str, owner_name: str, namespace: str
    ) -> None:
        """Make the TrainJob ``owner_name`` own the stored snapshot, for garbage collection.

        This runs after the TrainJob was created, so it is best effort: failures are logged
        as warnings and never raised.
        """

    @abc.abstractmethod
    def download(self, ref: WorkspaceRef, *, namespace: str) -> bytes:
        """Return the archive bytes of the snapshot, verified against ``ref.sha256``."""

    @abc.abstractmethod
    def delete(self, ref: WorkspaceRef, *, namespace: str) -> None:
        """Delete the stored snapshot. Deleting a missing snapshot is not an error."""

    def _check_ref(self, ref: WorkspaceRef) -> None:
        """Raise WorkspaceError if ``ref`` was produced by another store."""
        if ref.store != self.name:
            raise WorkspaceError(
                f"Workspace snapshot {ref.location} belongs to the {ref.store!r} store, "
                f"not to {self.name!r}"
            )

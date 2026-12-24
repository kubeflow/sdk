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

"""Restore a workspace snapshot on the local machine, for the Container and LocalProcess
backends.

The local backends need no store: the archive is already on the machine that runs the job.
They lay it out in the job directory exactly like a training Pod does under ``/workspace``::

    <job dir>/.snapshot/workspace.tar.gz   the archive (SNAPSHOT_MOUNT_PATH in the Pod)
    <job dir>/code/                        the extracted files (DEFAULT_WORKSPACE_DIR)

and give the training command the same working directory, ``PYTHONPATH`` and environment as
``bootstrap.render`` does.
"""

import io
import logging
import os
import posixpath
import secrets
import shlex
import shutil
import tarfile
import zlib

from kubeflow.trainer.workspace import _extract, constants, packager
from kubeflow.trainer.workspace.types import (
    UnsafePathError,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceSnapshot,
)

logger = logging.getLogger(__name__)

# Names inside the job directory, kept in sync with the paths used in the Pods.
SNAPSHOT_DIRNAME = posixpath.basename(constants.SNAPSHOT_MOUNT_PATH)
CODE_DIRNAME = posixpath.basename(constants.DEFAULT_WORKSPACE_DIR)
# WorkspaceRef.store of snapshots kept by the local backends, which use no WorkspaceStore.
LOCAL_STORE = "local"


def pack(
    path: str | os.PathLike,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    max_size_bytes: int | None = None,
) -> WorkspaceSnapshot:
    """Snapshot a workspace for a local job, with the same selection rules as Kubernetes.

    Local jobs need no store, so the size is only limited by ``max_size_bytes``. A warning
    is logged when the snapshot would not fit the default Kubernetes store, so the limit
    shows up before the same call is moved to a cluster.
    """
    snapshot = packager.pack(path, include=include, exclude=exclude, max_size_bytes=max_size_bytes)
    if snapshot.size_bytes > constants.CONFIGMAP_MAX_SIZE_BYTES:
        logger.warning(
            f"Workspace snapshot of {path} is {snapshot.size_bytes} bytes. It runs locally, but "
            f"is larger than the {constants.CONFIGMAP_MAX_SIZE_BYTES}-byte limit of the default "
            "Kubernetes store; leave large files out with exclude or .kfignore."
        )
    return snapshot


def archive_path(job_dir: str | os.PathLike) -> str:
    """Return where the snapshot archive of a job is kept inside its job directory."""
    return os.path.join(job_dir, SNAPSHOT_DIRNAME, constants.ARCHIVE_FILENAME)


def code_dir(job_dir: str | os.PathLike) -> str:
    """Return the directory a job's snapshot is extracted into."""
    return os.path.join(job_dir, CODE_DIRNAME)


def install(snapshot: WorkspaceSnapshot, job_dir: str | os.PathLike) -> str:
    """Keep the snapshot archive in ``job_dir`` and extract it into ``job_dir/code``.

    The archive is verified against ``snapshot.sha256`` and restored with the same atomic,
    marker-based restore as the training Pods, so the extracted tree is identical to the one
    a Pod sees at ``/workspace/code``, with its marker and lock files next to it. A ``code``
    directory left in ``job_dir`` by an earlier job of the same name is replaced.

    Args:
        snapshot: The snapshot produced by ``packager.pack``.
        job_dir: Directory of the job. It is created if needed.

    Returns:
        The absolute path of the extracted workspace.

    Raises:
        WorkspaceError: The archive does not match its sha256, or cannot be written or
            extracted.
        UnsafePathError: A member would be written outside of the workspace directory.
    """
    path = archive_path(job_dir)
    dest = os.path.abspath(code_dir(job_dir))
    try:
        if os.path.lexists(dest):
            shutil.rmtree(dest)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(snapshot.archive)
        # Every job is its own submission, like every upload on Kubernetes.
        result = _extract.restore(path, dest, snapshot.sha256, _new_submission())
    except _extract.UnsafeMemberError as e:
        raise UnsafePathError(str(e)) from e
    except (_extract.ExtractError, tarfile.TarError, OSError) as e:
        raise WorkspaceError(f"Failed to install the workspace snapshot in {job_dir}: {e}") from e
    return result.directory


def _new_submission() -> str:
    return "".join(
        secrets.choice(constants.CONFIGMAP_RANDOM_SUFFIX_ALPHABET)
        for _ in range(constants.CONFIGMAP_RANDOM_SUFFIX_LENGTH)
    )


def activate_script(workspace_dir: str, sha256: str) -> str:
    """Render the bash lines that enter an extracted workspace before the training command.

    They have the same effect as the tail of ``bootstrap.render``: ``KUBEFLOW_WORKSPACE_DIR``
    points to the workspace, the command runs from it, and it comes first on ``PYTHONPATH``
    (without an empty trailing entry). ``KUBEFLOW_WORKSPACE_SHA256`` is exported too, as the
    Kubernetes backend sets it on the trainer.

    Args:
        workspace_dir: The extracted workspace, as seen by the training command.
        sha256: The sha256 of the snapshot.

    Returns:
        The bash lines, ending with a newline.
    """
    dir_var = f"${constants.WORKSPACE_DIR_ENV}"
    lines = [
        f"# Enter the Kubeflow workspace snapshot {sha256[:12]}.",
        f"export {constants.WORKSPACE_DIR_ENV}={shlex.quote(workspace_dir)}",
        f"export {constants.WORKSPACE_SHA256_ENV}={shlex.quote(sha256)}",
        f'cd "{dir_var}" || exit 1',
        f'export PYTHONPATH="{dir_var}${{PYTHONPATH:+:$PYTHONPATH}}"',
    ]
    return "\n".join(lines) + "\n"


def load(archive: bytes, expected_sha256: str) -> WorkspaceSnapshot:
    """Rebuild a ``WorkspaceSnapshot`` from stored archive bytes, verifying its sha256.

    Raises:
        WorkspaceError: The archive does not match ``expected_sha256`` or is unreadable.
    """
    try:
        _extract.verify_sha256(archive, expected_sha256)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            files = sorted(member.name for member in tar.getmembers() if member.isreg())
    # A truncated gzip stream raises EOFError, a corrupt one zlib.error.
    except (_extract.ExtractError, tarfile.TarError, OSError, EOFError, zlib.error) as e:
        raise WorkspaceError(f"Invalid workspace snapshot archive: {e}") from e
    return WorkspaceSnapshot(
        sha256=expected_sha256, size_bytes=len(archive), files=files, archive=archive
    )


def restore(archive: bytes, expected_sha256: str, path: str | os.PathLike) -> WorkspaceSnapshot:
    """Verify a stored snapshot archive, extract it into ``path`` and return the snapshot.

    This backs ``get_job_workspace()`` on the local backends. Like on Kubernetes, ``path``
    must be a new or empty directory, so restored files are never mixed with others.

    Raises:
        ValueError: ``path`` exists and is not an empty directory.
        WorkspaceError: The archive does not match ``expected_sha256`` or cannot be
            extracted.
        UnsafePathError: A member would be written outside of ``path``.
    """
    if os.path.exists(path) and (not os.path.isdir(path) or os.listdir(path)):
        raise ValueError(f"path must be a new or empty directory: {os.fspath(path)}")
    snapshot = load(archive, expected_sha256)
    packager.unpack(archive, path, expected_sha256)
    return snapshot


def ref(snapshot_sha256: str, workspace_dir: str) -> WorkspaceRef:
    """Describe a snapshot restored by a local backend, for ``TrainJob.workspace``.

    Args:
        snapshot_sha256: The sha256 of the snapshot.
        workspace_dir: Where the job's workspace was extracted on this machine.
    """
    return WorkspaceRef(store=LOCAL_STORE, sha256=snapshot_sha256, location=workspace_dir)

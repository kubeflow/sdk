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

"""Render the bash snippet that restores a workspace snapshot inside a training container."""

import functools
import inspect
import posixpath
import re

from kubeflow.trainer.workspace import _extract, constants
from kubeflow.trainer.workspace.types import WorkspaceRef

# Matched with fullmatch: "$" in re.match would also accept a trailing newline.
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
# Paths are embedded in the generated bash, so only allow characters that need no quoting,
# and in particular no whitespace or newline: the restored directory is read back by line.
_SAFE_PATH_PATTERN = re.compile(r"/[A-Za-z0-9._/-]*")
# Shell variable that holds the Python interpreter used to restore the snapshot.
_PYTHON_VAR = "KUBEFLOW_WORKSPACE_PYTHON"


@functools.cache
def _restore_program() -> str:
    """Return the source of the stdlib-only restore program, without its license header."""
    lines = inspect.getsource(_extract).splitlines()
    while lines and (not lines[0].strip() or lines[0].startswith("#")):
        lines.pop(0)
    program = "\n".join(lines)
    # The program is wrapped in single quotes; "$(" would be expanded by Kubernetes.
    if "'" in program or "$(" in program:
        raise RuntimeError("The workspace restore program cannot be embedded in bash")
    return program


def render(
    ref: WorkspaceRef,
    mount_path: str = constants.SNAPSHOT_MOUNT_PATH,
    workdir: str = constants.DEFAULT_WORKSPACE_DIR,
) -> str:
    """Render a bash snippet that restores the snapshot before the training command runs.

    The snippet verifies the sha256 of the archive mounted at ``mount_path`` and restores it
    into ``$KUBEFLOW_WORKSPACE_DIR`` (``workdir`` unless the variable is already set). If
    that directory already holds anything else, such as the tree of another submission on
    a shared volume (even of the same snapshot), it is left untouched and the snapshot goes
    to ``<dir>-<submission>`` instead. The snippet
    then exports the directory actually used as ``KUBEFLOW_WORKSPACE_DIR``, changes into it
    and puts it first on ``PYTHONPATH``. It exits with status 1 if anything fails, so the
    training command never runs against a missing or tampered workspace.

    The snippet is self-contained: the sha256, the submission id, the archive path and the
    default directory are rendered in as literals, so it works where the Pod environment is not inherited,
    such as MPI ranks started over SSH. Restores are serialized with a lock next to the
    target directory. A fresh restore extracts into a temporary sibling directory that is
    renamed into place. A repeated one of the same submission (another rank, a container
    restart) uses the tree as
    is: the snapshot is the initial state of the job, and the tree belongs to the job after
    that. Archived files that changed are only reported on stderr.

    It only needs ``bash`` and a Python 3.8+ interpreter with its standard library, which
    runs in isolated mode (``-I``) so nothing in the current directory or on ``PYTHONPATH``
    can shadow the modules it uses. It is meant to be prepended to a ``bash -c`` script after
    ``str.format`` has run, like the package installation script of
    ``get_script_for_python_packages``. It contains no ``$(``, which Kubernetes would try to
    expand in a container command: the restored directory is read through a process
    substitution instead of a command substitution.

    Args:
        ref: Reference of the stored snapshot. Its sha256 and its submission id,
            ``ref.extra["submission"]`` (set by ``WorkspaceStore.upload``), are used.
        mount_path: Directory where the store mounts the archive.
        workdir: Default extraction directory, e.g. a directory the MPI user can write to.

    Returns:
        The bash snippet, ending with a newline.

    Raises:
        ValueError: The sha256 is not a lowercase hex digest, the submission id is not 1
            to 16 lowercase letters or digits, or a path is not an absolute path made of
            letters, digits and ``._/-`` (so no whitespace or newline).
    """
    if not _SHA256_PATTERN.fullmatch(ref.sha256):
        raise ValueError(f"Invalid workspace sha256: {ref.sha256!r}")
    submission = ref.extra.get(constants.SUBMISSION_EXTRA_KEY, "")
    if not _extract.SUBMISSION_PATTERN.fullmatch(submission):
        raise ValueError(
            f"WorkspaceRef.extra[{constants.SUBMISSION_EXTRA_KEY!r}] must be 1 to 16 "
            f"lowercase letters or digits, got {submission!r}"
        )
    for arg_name, value in (("mount_path", mount_path), ("workdir", workdir)):
        if not _SAFE_PATH_PATTERN.fullmatch(value):
            raise ValueError(
                f"{arg_name} must be an absolute path made of letters, digits and ._/-, "
                f"got {value!r}"
            )

    archive_path = posixpath.join(mount_path, constants.ARCHIVE_FILENAME)
    dir_env = constants.WORKSPACE_DIR_ENV
    workspace_dir = f"${dir_env}"
    lines = [
        f"# Restore the Kubeflow workspace snapshot {ref.sha256[:12]}.",
        f'export {dir_env}="${{{dir_env}:-{workdir}}}"',
        "if command -v python3 >/dev/null 2>&1; then "
        f"{_PYTHON_VAR}=python3; else {_PYTHON_VAR}=python; fi",
        # The program prints the directory it restored into, which may be
        # <dir>-<submission>, and nothing on failure.
        f'IFS= read -r {dir_env} < <("${_PYTHON_VAR}" -I -c ' + f"'{_restore_program()}' \\",
        f'  "{archive_path}" "{workspace_dir}" "{ref.sha256}" "{submission}")',
        f'[ -n "{workspace_dir}" ] || exit 1',
        f"export {dir_env}",
        f'cd "{workspace_dir}" || exit 1',
        f'export PYTHONPATH="{workspace_dir}${{PYTHONPATH:+:$PYTHONPATH}}"',
    ]
    return "\n".join(lines) + "\n"

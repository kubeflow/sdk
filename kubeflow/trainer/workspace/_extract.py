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

"""Verify and safely extract a workspace snapshot archive.

The SDK (``packager.unpack``) and the training containers (``bootstrap.render``) share this
module: the bootstrap embeds its source verbatim in the container command and runs it with
``python -c``. It must therefore only use the standard library, run on any Python 3.8+
interpreter, and contain neither single quotes nor the two-character sequence of a dollar
sign followed by an opening parenthesis (which Kubernetes would try to expand).

Extraction never calls ``TarFile.extractall``. Members are validated up front and written
one by one, so the safety checks do not depend on the ``filter`` argument that only newer
Python versions have. Snapshots only hold regular files.
"""

import collections
import hashlib
import io
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile

try:
    import fcntl
except ImportError:  # Windows, where only the local backends restore snapshots.
    fcntl = None

# The marker recording which snapshot and submission a directory holds, as
# "<sha256> <submission>", and the lock that serializes restores live next to the target
# directory, never inside it, so no project file can collide with them:
# <dir>.kubeflow-sha256 and <dir>.kubeflow-lock.
MARKER_SUFFIX = ".kubeflow-sha256"
LOCK_SUFFIX = ".kubeflow-lock"
# A submission id: the random per-submission suffix chosen by the store. It scopes a
# restored tree to one submission, and names the fallback directory <dir>-<submission>.
SUBMISSION_PATTERN = re.compile("[a-z0-9]{1,16}")
# Limits against decompression bombs. The packager enforces the same limits through
# check_limits, so a snapshot that packs always restores.
MAX_MEMBERS = 100000
MAX_EXPANSION_RATIO = 64
MIN_EXPANSION_LIMIT = 1024 * 1024

_CHUNK_SIZE = 1024 * 1024
_TEMP_PREFIX = ".kubeflow-workspace-"
_CHANGED_FILES_SHOWN = 10

# directory: where the snapshot is installed. files: number of files in the snapshot.
# reused: True if the directory already held it. changed: when reused, the archived files
# that no longer match the archive; the tree belongs to the job and they are kept as is.
RestoreResult = collections.namedtuple("RestoreResult", ["directory", "files", "reused", "changed"])


class ExtractError(Exception):
    """The archive cannot be restored."""


class IntegrityError(ExtractError):
    """The archive does not match the expected sha256 digest."""


class UnsafeMemberError(ExtractError):
    """An archive member would be written outside the destination directory."""


class LimitError(ExtractError):
    """The archive exceeds the member count or expanded size limits."""


def max_uncompressed_size(archive_size: int) -> int:
    """Largest total file size accepted for an archive of ``archive_size`` bytes."""
    return max(MAX_EXPANSION_RATIO * archive_size, MIN_EXPANSION_LIMIT)


def check_limits(member_count: int, total_size: int, archive_size: int) -> None:
    """Raise LimitError if an archive of ``archive_size`` bytes holding ``member_count``
    members of ``total_size`` bytes in total would be refused by the restore."""
    if member_count > MAX_MEMBERS:
        raise LimitError(f"workspace archive has more than {MAX_MEMBERS} members")
    size_limit = max_uncompressed_size(archive_size)
    if total_size > size_limit:
        raise LimitError(f"workspace archive expands to more than {size_limit} bytes")


def verify_sha256(archive: bytes, expected_sha256: str) -> None:
    """Raise IntegrityError unless ``archive`` hashes to ``expected_sha256``."""
    actual = hashlib.sha256(archive).hexdigest()
    if actual != expected_sha256.lower():
        raise IntegrityError(
            f"workspace archive sha256 mismatch: expected {expected_sha256}, got {actual}"
        )


def _read_members(tar: tarfile.TarFile, archive_size: int) -> list:
    """Read and validate every member header before anything is written."""
    members = []
    total_size = 0
    for member in tar:
        members.append(member)
        name = member.name
        if any(part in ("", ".", "..") for part in name.split("/")):
            raise UnsafeMemberError(f"unsafe path in workspace archive: {name!r}")
        if not member.isreg():
            raise UnsafeMemberError(f"unsupported member type in workspace archive: {name!r}")
        total_size += member.size
        check_limits(len(members), total_size, archive_size)
    return members


def _target_path(dest_real: str, name: str) -> str:
    """Return the destination path of ``name`` after checking that its parent, with any
    symlinks already on disk resolved, stays inside ``dest_real``."""
    target = os.path.join(dest_real, *name.split("/"))
    parent_real = os.path.realpath(os.path.dirname(target))
    if os.path.commonpath([dest_real, parent_real]) != dest_real:
        raise UnsafeMemberError(f"path escapes the destination directory: {name!r}")
    return target


def _file_mode(member: tarfile.TarInfo) -> int:
    return 0o755 if member.mode & 0o111 else 0o644


def _write_file(tar: tarfile.TarFile, member: tarfile.TarInfo, target: str) -> None:
    # Replace, never write through, a symlink that already exists at the target.
    if os.path.islink(target):
        os.unlink(target)
    if os.path.isdir(target):
        raise ExtractError(f"cannot overwrite directory with file: {member.name!r}")
    mode = _file_mode(member)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    source = tar.extractfile(member)
    if source is None:
        raise ExtractError(f"cannot read archive member: {member.name!r}")
    with source, os.fdopen(os.open(target, flags, mode), "wb") as out:
        shutil.copyfileobj(source, out, _CHUNK_SIZE)
    os.chmod(target, mode)


def _open_archive(archive: bytes) -> tarfile.TarFile:
    return tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz")


def extract_bytes(archive: bytes, dest: str) -> int:
    """Safely extract an in-memory tar.gz archive into ``dest``.

    Returns:
        The number of files extracted.
    """
    with _open_archive(archive) as tar:
        members = _read_members(tar, len(archive))
        os.makedirs(dest, exist_ok=True)
        dest_real = os.path.realpath(dest)
        for member in members:
            target = _target_path(dest_real, member.name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            _write_file(tar, member, target)
    return len(members)


def _same_file(tar: tarfile.TarFile, member: tarfile.TarInfo, target: str) -> bool:
    """Return True if ``target`` is a regular file with the member content and mode."""
    try:
        st = os.lstat(target)
    except OSError:
        return False
    if (
        not stat.S_ISREG(st.st_mode)
        or st.st_size != member.size
        or stat.S_IMODE(st.st_mode) != _file_mode(member)
    ):
        return False
    source = tar.extractfile(member)
    if source is None:
        raise ExtractError(f"cannot read archive member: {member.name!r}")
    with source, open(target, "rb") as f:
        while True:
            expected = source.read(_CHUNK_SIZE)
            if expected != f.read(_CHUNK_SIZE):
                return False
            if not expected:
                return True


def changed_files(archive: bytes, dest: str) -> list:
    """Return the archived files that are missing or differ in ``dest``, without
    modifying anything. Files that are not in the archive are not reported."""
    changed = []
    with _open_archive(archive) as tar:
        members = _read_members(tar, len(archive))
        dest_real = os.path.realpath(dest)
        for member in members:
            try:
                target = _target_path(dest_real, member.name)
            except UnsafeMemberError:
                # A parent was replaced by a symlink leaving the tree: never read through it.
                changed.append(member.name)
                continue
            if not _same_file(tar, member, target):
                changed.append(member.name)
    return changed


def marker_content(sha256: str, submission: str) -> str:
    """Return what the marker of a directory restored by ``submission`` holds."""
    return f"{sha256} {submission}"


def _read_marker(directory: str) -> str:
    try:
        with open(directory + MARKER_SUFFIX) as f:
            return f.read().strip()
    except OSError:
        return ""


def _write_marker(directory: str, marker: str) -> None:
    fd, temp_path = tempfile.mkstemp(prefix=_TEMP_PREFIX, dir=os.path.dirname(directory))
    try:
        with os.fdopen(fd, "w") as f:
            f.write(marker)
        os.chmod(temp_path, 0o644)
        os.replace(temp_path, directory + MARKER_SUFFIX)
    except BaseException:
        if os.path.lexists(temp_path):
            os.unlink(temp_path)
        raise


def _is_empty_dir(path: str) -> bool:
    return os.path.isdir(path) and not os.listdir(path)


class _Lock:
    """Exclusive advisory lock on ``path`` (a no-op where fcntl is unavailable)."""

    def __init__(self, path: str):
        self._path = path
        self._fd = -1

    def __enter__(self):
        if fcntl is None:
            return self
        try:
            self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o666)
        except PermissionError:
            if not os.path.exists(self._path):
                raise
            # Created by another user on a shared volume: flock also works read-only.
            self._fd = os.open(self._path, os.O_RDONLY)
        fcntl.flock(self._fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc_info):
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def _install(archive: bytes, dest: str, marker: str) -> int:
    """Extract into a temporary sibling of ``dest``, rename it into place and write the
    marker. ``dest`` must be missing or an empty directory: nothing is ever renamed onto a
    non-empty directory."""
    staging = tempfile.mkdtemp(prefix=_TEMP_PREFIX, dir=os.path.dirname(dest))
    try:
        count = extract_bytes(archive, staging)
        # mkdtemp creates the directory with mode 0o700.
        os.chmod(staging, 0o755)
        try:
            # Atomic, and also replaces an existing empty directory.
            os.rename(staging, dest)
        except OSError:
            # An empty mount point cannot be replaced; fill it in place. The lock keeps
            # other restores out, and without a marker a partial tree is never reused.
            if not _is_empty_dir(dest):
                raise
            count = extract_bytes(archive, dest)
    finally:
        if os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)
    # Written last: a marker always describes a complete tree.
    _write_marker(dest, marker)
    return count


def _reuse(archive: bytes, directory: str) -> RestoreResult:
    with _open_archive(archive) as tar:
        files = len(_read_members(tar, len(archive)))
    return RestoreResult(directory, files, True, changed_files(archive, directory))


def _restore_submission_dir(archive: bytes, directory: str, marker: str) -> RestoreResult:
    """Restore into ``<dest>-<submission>``, which only ever holds this submission. A
    non-empty one without a matching marker is an interrupted restore: it is moved aside,
    the snapshot is restored again, then the old tree is removed."""
    with _Lock(directory + LOCK_SUFFIX):
        if os.path.isdir(directory) and _read_marker(directory) == marker:
            return _reuse(archive, directory)
        stale = None
        if os.path.lexists(directory) and not _is_empty_dir(directory):
            stale = tempfile.mkdtemp(prefix=_TEMP_PREFIX, dir=os.path.dirname(directory))
            os.rename(directory, os.path.join(stale, "interrupted"))
        try:
            files = _install(archive, directory, marker)
        finally:
            if stale is not None:
                shutil.rmtree(stale, ignore_errors=True)
    return RestoreResult(directory, files, False, [])


def restore(archive_path: str, dest: str, expected_sha256: str, submission: str) -> RestoreResult:
    """Verify the archive at ``archive_path`` and install it at ``dest``.

    The target is chosen under an exclusive lock on ``<dest>.kubeflow-lock``, and a
    restored tree is recorded in ``<dest>.kubeflow-sha256`` as
    ``<sha256> <submission>``. That makes the restore idempotent across container
    restarts and safe when several processes of one Pod (for example MPI ranks) race, while
    another submission never reuses the tree, even with the same snapshot:

    - If the marker matches both the sha256 and the submission, ``dest`` is used as is. The snapshot is only the initial state
      of the job: the tree is never modified again, so a rank that restores late cannot
      revert files that a running rank changed. Archived files that differ are reported.
    - If ``dest`` is missing or empty, the archive is extracted into a temporary sibling
      directory that is renamed into place, then the marker is written.
    - Otherwise ``dest`` holds something else, for example the tree of another submission
      on a shared volume. It is left untouched and the snapshot goes to
      ``<dest>-<submission>`` instead, with the same rules under a lock of its own.

    Returns:
        Where the snapshot is installed, its file count, whether that directory already
        held it, and the archived files that changed there since.
    """
    if not SUBMISSION_PATTERN.fullmatch(submission):
        raise ExtractError(f"invalid submission id {submission!r}: expected 1-16 of [a-z0-9]")
    dest = os.path.abspath(dest)
    with open(archive_path, "rb") as f:
        archive = f.read()
    verify_sha256(archive, expected_sha256)
    marker = marker_content(expected_sha256, submission)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with _Lock(dest + LOCK_SUFFIX):
        if os.path.isdir(dest) and _read_marker(dest) == marker:
            return _reuse(archive, dest)
        if not os.path.lexists(dest) or _is_empty_dir(dest):
            files = _install(archive, dest, marker)
            return RestoreResult(dest, files, False, [])
    return _restore_submission_dir(archive, f"{dest}-{submission}", marker)


def main(argv: list) -> int:
    """Entry point used inside the training containers: ARCHIVE DEST SHA256 SUBMISSION.

    On success, the directory holding the snapshot is the only line written to stdout.
    Progress and errors go to stderr.
    """
    if len(argv) != 4:
        print("usage: python -c <program> ARCHIVE DEST SHA256 SUBMISSION", file=sys.stderr)
        return 2
    archive_path, dest, expected_sha256, submission = argv
    try:
        result = restore(archive_path, dest, expected_sha256, submission)
    except (ExtractError, tarfile.TarError) as e:
        print(f"ERROR: Failed to restore the workspace snapshot: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(
            f"ERROR: Failed to restore the workspace snapshot: {e}. Set "
            "KUBEFLOW_WORKSPACE_DIR to a directory the container can write to",
            file=sys.stderr,
        )
        return 1
    print(
        f"kubeflow-workspace: sha256={expected_sha256} files={result.files} "
        f"-> {result.directory}" + (" (reused)" if result.reused else ""),
        file=sys.stderr,
    )
    if result.changed:
        shown = ", ".join(result.changed[:_CHANGED_FILES_SHOWN])
        more = len(result.changed) - _CHANGED_FILES_SHOWN
        print(
            f"WARNING: kubeflow-workspace: {len(result.changed)} archived files changed "
            f"since the restore and are kept as they are: {shown}"
            + (f" and {more} more" if more > 0 else ""),
            file=sys.stderr,
        )
    print(result.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

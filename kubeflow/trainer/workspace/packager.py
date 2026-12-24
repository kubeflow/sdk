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

"""Deterministic packing and safe unpacking of workspace snapshots."""

from dataclasses import dataclass
import gzip
import hashlib
import io
import logging
import os
import posixpath
import stat
import tarfile

from kubeflow.trainer.workspace import _extract, constants
from kubeflow.trainer.workspace._ignore import IgnoreSpec, RuleSet
from kubeflow.trainer.workspace.types import (
    UnsafePathError,
    WorkspaceError,
    WorkspaceSnapshot,
    WorkspaceTooLargeError,
)

logger = logging.getLogger(__name__)

# How many of the largest files to name when a snapshot is too large.
_LARGEST_FILES_HINT = 5


@dataclass(frozen=True)
class _Entry:
    """A regular file selected for the snapshot."""

    rel_path: str
    # Path the content is read from; for a symlink, the file it resolves to.
    abs_path: str
    size: int
    executable: bool


def pack(
    path: str | os.PathLike = ".",
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    max_size_bytes: int | None = None,
) -> WorkspaceSnapshot:
    """Snapshot a local directory into a deterministic, content-addressed tar.gz archive.

    The same tree always produces the same bytes, and therefore the same sha256, whatever
    the file timestamps, owners or walk order: entries are sorted, timestamps and owners are
    zeroed, modes are normalized to 0o644/0o755 and the gzip header carries no name or time.

    Files are selected with gitignore semantics. The ``.gitignore`` files of the workspace,
    its ``.kfignore`` file and ``exclude`` remove paths, in increasing order of precedence.
    ``.git/``, ``__pycache__/``, ``*.pyc`` and ``.ipynb_checkpoints/`` are always removed.
    Well-known secret files (``.env``, ``*.pem``, ``.ssh/`` ...) are removed unless
    ``include`` names them explicitly, in which case a warning is logged. When ``include``
    is set, only files matching it (or inside a directory matching it) are kept.

    The archive only holds regular files. A symlink that resolves inside the workspace is
    stored as the file, or the directory tree, it points to. The selection rules apply to
    both the link and its target, so ``config.txt -> .env`` is left out like ``.env`` unless
    ``include`` names the target.

    Args:
        path: Root directory of the workspace.
        include: Optional gitignore-style patterns that select the files to keep.
        exclude: Optional gitignore-style patterns of paths to leave out.
        max_size_bytes: Optional limit for the compressed archive size.

    Returns:
        The snapshot with its sha256, compressed size, file list and archive bytes.

    Raises:
        ValueError: The arguments are invalid.
        WorkspaceError: ``path`` is not a directory, no file is selected or a file cannot
            be read.
        UnsafePathError: A symlink points outside of the workspace or forms a cycle.
        WorkspaceTooLargeError: The archive exceeds ``max_size_bytes``, or the file count or
            expansion limits that the restore applies.
    """
    _validate_patterns("include", include)
    _validate_patterns("exclude", exclude)
    if max_size_bytes is not None and max_size_bytes <= 0:
        raise ValueError(f"max_size_bytes must be a positive integer, got {max_size_bytes}")

    root = os.path.realpath(path)
    if not os.path.isdir(root):
        raise WorkspaceError(f"Workspace path is not a directory: {path}")

    entries = _Collector(root, _build_ignore_spec(root, exclude), include).collect()
    if not entries:
        raise WorkspaceError(
            f"No files selected from workspace {root}. Check the include and exclude patterns, "
            f"{constants.GITIGNORE_FILENAME} and {constants.KFIGNORE_FILENAME}."
        )
    # Whatever packs must also restore: apply the restore limits before and after
    # compressing, the member count first since it needs no archive.
    _check_restore_limits(root, entries, archive_size=None)
    archive = _build_archive(root, entries, max_size_bytes)
    _check_restore_limits(root, entries, archive_size=len(archive))
    snapshot = WorkspaceSnapshot(
        sha256=hashlib.sha256(archive).hexdigest(),
        size_bytes=len(archive),
        files=[entry.rel_path for entry in entries],
        archive=archive,
    )
    logger.debug(
        f"Packed workspace {root}: {len(entries)} files, {snapshot.size_bytes} bytes, "
        f"sha256 {snapshot.sha256}"
    )
    return snapshot


def unpack(archive: bytes, dest: str | os.PathLike, expected_sha256: str) -> None:
    """Verify a snapshot archive and extract it into ``dest``.

    Every member is validated before anything is written, with the same checks as the
    in-pod bootstrap: only regular files and directories, no absolute paths or ``..``
    components, every path stays under ``dest`` (even through symlinks already on disk), and
    the member count and expanded size are capped.

    Args:
        archive: The tar.gz archive bytes.
        dest: Directory to extract into. It is created if needed.
        expected_sha256: The sha256 the archive must have.

    Raises:
        WorkspaceError: The archive does not match ``expected_sha256``, is not readable or
            exceeds the restore limits.
        UnsafePathError: A member would be written outside of ``dest``.
    """
    try:
        _extract.verify_sha256(archive, expected_sha256)
        _extract.extract_bytes(archive, os.fspath(dest))
    except _extract.UnsafeMemberError as e:
        raise UnsafePathError(str(e)) from e
    except (_extract.ExtractError, tarfile.TarError, OSError) as e:
        raise WorkspaceError(f"Failed to unpack workspace snapshot: {e}") from e


def _validate_patterns(arg_name: str, patterns: list[str] | None) -> None:
    if patterns is None:
        return
    # A bare string would silently be iterated character by character.
    if isinstance(patterns, str) or not all(isinstance(p, str) for p in patterns):
        raise ValueError(f"{arg_name} must be a list of glob patterns, got {patterns!r}")


def _build_ignore_spec(root: str, exclude: list[str] | None) -> IgnoreSpec:
    gitignore = RuleSet()
    gitignore.extend_from_file(os.path.join(root, constants.GITIGNORE_FILENAME))
    kfignore = RuleSet()
    kfignore.extend_from_file(os.path.join(root, constants.KFIGNORE_FILENAME))
    return IgnoreSpec(
        defaults=constants.DEFAULT_EXCLUDES,
        secrets=constants.SECRET_EXCLUDES,
        gitignore=gitignore,
        kfignore=kfignore,
        exclude=RuleSet(exclude or []),
    )


def _is_within(root: str, path: str) -> bool:
    return os.path.commonpath([root, path]) == root


class _Collector:
    """Walks a workspace and selects the files of its snapshot.

    Symlinks are resolved: a link to a file inside the workspace becomes that file, a link
    to a directory inside the workspace is walked like a directory. Links that leave the
    workspace or loop back to one of their own parent directories are rejected.

    A path reached through a symlink is checked twice: under the path it gets in the
    snapshot, and under its real path in the workspace. Otherwise a link would ship an
    ignored or secret file under an innocent name.
    """

    def __init__(self, root: str, spec: IgnoreSpec, include: list[str] | None):
        self._root = root
        self._spec = spec
        self._include = RuleSet(include) if include else None
        # Literal include patterns: the only way to ship a file that looks like a secret.
        self._named = {
            pattern.strip().strip("/")
            for pattern in include or []
            if pattern.strip() and not pattern.startswith("!")
        }
        self._entries: list[_Entry] = []
        # Directories whose .gitignore file was loaded, as ignore-rule bases.
        self._gitignore_bases = {""}

    def collect(self) -> list[_Entry]:
        self._walk(self._root, "", "", frozenset({self._root}))
        return sorted(self._entries, key=lambda entry: entry.rel_path)

    def _load_gitignore(self, abs_dir: str, base: str) -> None:
        # Nested .gitignore files apply to their own directory, like in git.
        if base not in self._gitignore_bases:
            self._gitignore_bases.add(base)
            self._spec.gitignore.extend_from_file(
                os.path.join(abs_dir, constants.GITIGNORE_FILENAME), base=base
            )

    def _walk(self, abs_dir: str, rel_dir: str, real_dir: str, ancestors: frozenset[str]) -> None:
        """Walk ``abs_dir``, shipped as ``rel_dir`` and found at ``real_dir`` in the root."""
        self._load_gitignore(abs_dir, rel_dir)
        if real_dir != rel_dir:
            self._load_gitignore(abs_dir, real_dir)
        with os.scandir(abs_dir) as it:
            names = sorted(entry.name for entry in it)
        for name in names:
            rel_path = f"{rel_dir}/{name}" if rel_dir else name
            real_path = f"{real_dir}/{name}" if real_dir else name
            self._visit(os.path.join(abs_dir, name), rel_path, real_path, ancestors)

    def _visit(
        self, abs_path: str, rel_path: str, real_path: str, ancestors: frozenset[str]
    ) -> None:
        mode = os.lstat(abs_path).st_mode
        if stat.S_ISLNK(mode):
            self._visit_symlink(abs_path, rel_path, real_path, ancestors)
        elif stat.S_ISDIR(mode):
            # Pruning a directory means, like in git, that nothing below it can be re-included.
            if not self._skipped(rel_path, real_path, is_dir=True):
                self._walk(abs_path, rel_path, real_path, ancestors | {abs_path})
        elif stat.S_ISREG(mode):
            if not self._skipped(rel_path, real_path, is_dir=False):
                self._add_file(abs_path, rel_path)
        else:
            logger.debug(f"Skipping {rel_path} in workspace: not a regular file")

    def _visit_symlink(
        self, abs_path: str, rel_path: str, real_path: str, ancestors: frozenset[str]
    ) -> None:
        target = os.path.realpath(abs_path)
        is_dir = os.path.isdir(target)
        # Check the ignore rules first: an excluded link may point anywhere.
        if self._skipped(rel_path, real_path, is_dir):
            return
        if not _is_within(self._root, target):
            raise UnsafePathError(
                f"Symlink {rel_path} -> {os.readlink(abs_path)} points outside of the workspace "
                f"{self._root}. Add it to exclude or to {constants.KFIGNORE_FILENAME}."
            )
        if not os.path.exists(target):
            logger.warning(f"Skipping {rel_path} in workspace: broken symlink")
            return
        if is_dir and target in ancestors:
            raise UnsafePathError(f"Symlink {rel_path} creates a directory cycle")
        target_path = os.path.relpath(target, self._root).replace(os.sep, "/")
        if self._target_excluded(rel_path, target_path, is_dir):
            return
        if is_dir:
            self._walk(target, rel_path, target_path, ancestors | {target})
        elif os.path.isfile(target):
            self._add_file(target, rel_path)
        else:
            logger.debug(f"Skipping {rel_path} in workspace: not a regular file")

    def _target_excluded(self, rel_path: str, real_path: str, is_dir: bool) -> bool:
        """Apply the ignore and secret rules to the real path of a symlink target and to
        each of its parent directories, which the walk may never have visited."""
        parts = real_path.split("/")
        for depth in range(1, len(parts) + 1):
            path = "/".join(parts[:depth])
            parent = "/".join(parts[: depth - 1])
            self._load_gitignore(os.path.join(self._root, *parts[: depth - 1]), parent)
            if self._excluded(path, is_dir=is_dir or depth < len(parts)):
                logger.debug(f"Skipping {rel_path} in workspace: its target {path} is excluded")
                return True
        return False

    def _skipped(self, rel_path: str, real_path: str, is_dir: bool) -> bool:
        """Return True if ``rel_path``, found at ``real_path``, is left out of the snapshot.

        The include patterns select snapshot paths, so they only apply to ``rel_path``.
        """
        if self._excluded(rel_path, is_dir):
            return True
        if real_path != rel_path and self._excluded(real_path, is_dir):
            return True
        return (
            not is_dir
            and self._include is not None
            and not self._include.match_path_or_parents(rel_path)
        )

    def _excluded(self, rel_path: str, is_dir: bool) -> bool:
        """Apply the built-in, ignore-file, ``exclude`` and secret rules to ``rel_path``."""
        if self._spec.is_ignored(rel_path, is_dir):
            return True
        if self._spec.is_secret(rel_path, is_dir):
            if not self._is_named(rel_path):
                logger.debug(f"Skipping {rel_path} in workspace: looks like a secret file")
                return True
            logger.warning(
                f"Including {rel_path} in the workspace snapshot although it looks like a "
                "secret file. Snapshots are stored unencrypted."
            )
        return False

    def _is_named(self, rel_path: str) -> bool:
        return rel_path in self._named or posixpath.basename(rel_path) in self._named

    def _add_file(self, abs_path: str, rel_path: str) -> None:
        st = os.stat(abs_path)
        self._entries.append(
            _Entry(
                rel_path=rel_path,
                abs_path=abs_path,
                size=st.st_size,
                executable=bool(st.st_mode & 0o111),
            )
        )


def _tar_info(entry: _Entry) -> tarfile.TarInfo:
    info = tarfile.TarInfo(entry.rel_path)
    info.size = entry.size
    info.mode = 0o755 if entry.executable else 0o644
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _build_archive(root: str, entries: list[_Entry], max_size_bytes: int | None) -> bytes:
    buffer = io.BytesIO()
    # filename="" and mtime=0 keep the gzip header free of anything machine or time specific.
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for entry in entries:
            try:
                with open(entry.abs_path, "rb") as f:
                    tar.addfile(_tar_info(entry), f)
            except OSError as e:
                raise WorkspaceError(f"Failed to read {entry.rel_path}: {e}") from e
            # Fail fast on large trees instead of compressing all of them first.
            if max_size_bytes is not None and buffer.tell() > max_size_bytes:
                raise _too_large(root, entries, max_size_bytes)

    archive = buffer.getvalue()
    if max_size_bytes is not None and len(archive) > max_size_bytes:
        raise _too_large(root, entries, max_size_bytes)
    return archive


def _check_restore_limits(root: str, entries: list[_Entry], archive_size: int | None) -> None:
    """Refuse workspaces that the restore would reject, with the restore's own check.

    With ``archive_size`` None, only the member count is checked.
    """
    total_size = sum(entry.size for entry in entries)
    try:
        if archive_size is None:
            _extract.check_limits(len(entries), 0, 0)
        else:
            _extract.check_limits(len(entries), total_size, archive_size)
    except _extract.LimitError as e:
        if len(entries) > _extract.MAX_MEMBERS:
            reason = f"has {len(entries)} files, more than the limit of {_extract.MAX_MEMBERS}"
        else:
            reason = (
                f"expands to {_human_size(total_size)}, more than "
                f"{_extract.MAX_EXPANSION_RATIO} times its compressed size "
                f"({_human_size(archive_size or 0)}). Largest files: {_largest_files(entries)}"
            )
        raise WorkspaceTooLargeError(
            f"Workspace {root} {reason}. The restore in the training Pods would refuse it. "
            f"Leave files out with exclude or {constants.KFIGNORE_FILENAME}."
        ) from e


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = size / 1024
    for unit in ("KiB", "MiB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _largest_files(entries: list[_Entry]) -> str:
    largest = sorted(entries, key=lambda entry: (-entry.size, entry.rel_path))
    return ", ".join(
        f"{entry.rel_path} ({_human_size(entry.size)})" for entry in largest[:_LARGEST_FILES_HINT]
    )


def _too_large(root: str, entries: list[_Entry], max_size_bytes: int) -> WorkspaceTooLargeError:
    return WorkspaceTooLargeError(
        f"Workspace snapshot of {root} exceeds the limit of {_human_size(max_size_bytes)} "
        f"compressed. Largest files: {_largest_files(entries)}. Leave out data, checkpoints "
        f"and virtual environments with exclude or {constants.KFIGNORE_FILENAME}, or use a "
        "store without this limit."
    )

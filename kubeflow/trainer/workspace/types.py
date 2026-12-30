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

"""Types and errors of the workspace snapshot feature."""

from dataclasses import dataclass, field


@dataclass
class WorkspaceSnapshot:
    """An immutable, content-addressed archive of a local project directory.

    Args:
        sha256: Hex sha256 digest of ``archive``. It identifies the snapshot.
        size_bytes: Size of ``archive`` in bytes (compressed).
        files: Sorted POSIX paths, relative to the workspace root, of every file and
            symlink in the archive.
        archive: Deterministic gzip-compressed tar archive of the workspace.
    """

    sha256: str
    size_bytes: int
    files: list[str]
    # The archive can be up to megabytes; keep it out of logs and tracebacks.
    archive: bytes = field(repr=False)


@dataclass
class WorkspaceRef:
    """Where a snapshot was stored, as recorded on the TrainJob.

    Args:
        store: Name of the ``WorkspaceStore`` that holds the snapshot (e.g. ``configmap``).
        sha256: Hex sha256 digest of the snapshot archive.
        location: Store-specific location (e.g. the ConfigMap name).
        extra: Optional attributes. ``extra["submission"]`` is the id of the submission
            that uploaded the snapshot (1 to 16 lowercase letters or digits); the bootstrap
            scopes the restored tree to it.
    """

    store: str
    sha256: str
    location: str
    extra: dict[str, str] = field(default_factory=dict)


class WorkspaceError(Exception):
    """Base error for workspace snapshot failures."""


class WorkspaceTooLargeError(WorkspaceError):
    """The workspace snapshot exceeds the size limit of the store."""


class UnsafePathError(WorkspaceError):
    """A path or archive member would escape the workspace root."""

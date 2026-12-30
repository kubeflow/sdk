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

"""Common options and helper classes used across multiple backends."""

from dataclasses import dataclass
import os
from typing import Any

from kubeflow.trainer.backends.base import RuntimeBackend
from kubeflow.trainer.types.types import BuiltinTrainer, CustomTrainer, CustomTrainerContainer
from kubeflow.trainer.workspace.stores import WorkspaceStore

# Key under which the Workspace option records itself in the job specification.
WORKSPACE_KEY = "workspace"


@dataclass
class Name:
    """Set a custom name for the TrainJob resource.

    This option works with all backends.

    Args:
        name: Custom name for the job. Must be a valid identifier.
    """

    name: str

    def __call__(
        self,
        job_spec: dict[str, Any],
        trainer: BuiltinTrainer | CustomTrainer | CustomTrainerContainer | None,
        backend: RuntimeBackend,
    ) -> None:
        """Apply custom name to the job specification.

        Args:
            job_spec: Job specification dictionary to modify.
            trainer: Optional trainer instance for context.
            backend: Backend instance for validation and context.
        """
        # Name option is generic - works with all backends
        metadata = job_spec.setdefault("metadata", {})
        metadata["name"] = self.name


@dataclass
class Workspace:
    """Ship a local project directory to every node of the TrainJob.

    The directory is packed into a deterministic, content-addressed archive (sha256), made
    available to the training Pods by a ``WorkspaceStore`` and extracted before the training
    command starts. The extracted directory becomes the working directory and is put first
    on ``PYTHONPATH``, so the training function can import the project's own modules and
    read its files with relative paths.

    Files ignored by ``.gitignore`` and ``.kfignore`` are not shipped, nor are ``.git/``,
    ``__pycache__/`` and well-known secret files such as ``.env`` or ``*.pem``.

    Supported backends:
        - Kubernetes

    Supported trainers:
        - CustomTrainer
        - CustomTrainerContainer, together with the ``TrainerCommand`` option

    Args:
        path: Directory to snapshot. Defaults to the current working directory. It is
            resolved to an absolute path when the option is created.
        include: Glob patterns of the files to ship. Defaults to every file not ignored.
        exclude: Glob patterns of files to leave out, on top of ``.gitignore`` and
            ``.kfignore``.
        store: Where to store the snapshot. Defaults to a ``ConfigMapStore`` in the
            TrainJob namespace.
        max_size_bytes: Largest compressed snapshot to accept. Defaults to the limit of
            the store (900 KiB for ConfigMaps) and cannot exceed it.
    """

    path: str | os.PathLike = "."
    include: list[str] | None = None
    exclude: list[str] | None = None
    store: WorkspaceStore | None = None
    max_size_bytes: int | None = None

    def __post_init__(self):
        """Validate the workspace configuration."""
        if not isinstance(self.path, (str, os.PathLike)) or not os.fspath(self.path):
            raise ValueError("path must be a non-empty string or path-like object")
        # Resolve now, so a later change of the working directory does not change what ships.
        self.path = os.path.abspath(self.path)

        for arg_name in ("include", "exclude"):
            patterns = getattr(self, arg_name)
            if patterns is not None and (
                not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns)
            ):
                raise ValueError(f"{arg_name} must be a list of glob pattern strings")

        if self.store is not None and not isinstance(self.store, WorkspaceStore):
            raise ValueError("store must be a WorkspaceStore instance")

        if self.max_size_bytes is not None:
            if (
                not isinstance(self.max_size_bytes, int)
                or isinstance(self.max_size_bytes, bool)
                or self.max_size_bytes < 1
            ):
                raise ValueError("max_size_bytes must be a positive integer")
            if self.store is not None:
                self.size_limit(self.store)

    def size_limit(self, store: WorkspaceStore) -> int | None:
        """Return the size limit of the snapshot in ``store``.

        Raises:
            ValueError: ``max_size_bytes`` exceeds the limit of the store.
        """
        if self.max_size_bytes is None:
            return store.max_size_bytes
        if store.max_size_bytes is not None and self.max_size_bytes > store.max_size_bytes:
            raise ValueError(
                f"max_size_bytes ({self.max_size_bytes}) exceeds the "
                f"{store.max_size_bytes}-byte limit of the {store.name} workspace store"
            )
        return self.max_size_bytes

    def __call__(
        self,
        job_spec: dict[str, Any],
        trainer: BuiltinTrainer | CustomTrainer | CustomTrainerContainer | None,
        backend: RuntimeBackend,
    ) -> None:
        """Record the workspace in the job specification for the backend to ship.

        Args:
            job_spec: Job specification dictionary to modify.
            trainer: Trainer of the job; must be a custom trainer.
            backend: Backend instance for validation.

        Raises:
            ValueError: The trainer is not a custom trainer, or several Workspace options
                are given.
            NotImplementedError: The backend does not support workspaces yet.
        """
        from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise NotImplementedError(
                f"Workspace option is not supported by {type(backend).__name__} yet. "
                "Supported backends: KubernetesBackend"
            )

        if not isinstance(trainer, (CustomTrainer, CustomTrainerContainer)):
            raise ValueError(
                "Workspace option can only be used with CustomTrainer or "
                "CustomTrainerContainer. BuiltinTrainer runs a pre-configured command."
            )

        if WORKSPACE_KEY in job_spec:
            raise ValueError("Only one Workspace option can be given")
        job_spec[WORKSPACE_KEY] = self

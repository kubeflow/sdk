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

"""Snapshot a local project directory and ship it to every node of a TrainJob.

``packager.pack`` turns a directory into a deterministic, content-addressed archive, a
``WorkspaceStore`` makes it available to the training Pods, and ``bootstrap.render`` produces
the shell snippet that verifies and extracts it before the training code starts.
"""

from kubeflow.trainer.workspace.stores import ConfigMapStore, WorkspaceStore
from kubeflow.trainer.workspace.types import (
    UnsafePathError,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceSnapshot,
    WorkspaceTooLargeError,
)

__all__ = [
    "ConfigMapStore",
    "UnsafePathError",
    "WorkspaceError",
    "WorkspaceRef",
    "WorkspaceSnapshot",
    "WorkspaceStore",
    "WorkspaceTooLargeError",
]

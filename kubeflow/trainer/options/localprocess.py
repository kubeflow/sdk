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

"""LocalProcess-specific training options for the Kubeflow Trainer SDK."""

from dataclasses import dataclass
import os
from typing import Any

from kubeflow.trainer.backends.base import RuntimeBackend
from kubeflow.trainer.backends.localprocess.backend import LocalProcessBackend
from kubeflow.trainer.types.types import BuiltinTrainer, CustomTrainer, CustomTrainerContainer


@dataclass
class WorkingDirectory:
    """Set a custom working directory for the local training process.

    This option only works with LocalProcessBackend.

    Args:
        path: Path to an existing directory where the training process runs.
    """

    path: str

    def __post_init__(self) -> None:
        """Validate the working directory path."""
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("Working directory path must be a non-empty string")
        if not os.path.isdir(self.path):
            raise ValueError(f"Working directory does not exist or is not a directory: {self.path}")

    def __call__(
        self,
        job_spec: dict[str, Any],
        trainer: BuiltinTrainer | CustomTrainer | CustomTrainerContainer | None,
        backend: RuntimeBackend,
    ) -> None:
        """Apply working directory to the job specification.

        Args:
            job_spec: Job specification dictionary to modify.
            trainer: Optional trainer instance for context.
            backend: Backend instance for validation and context.

        Raises:
            ValueError: If used with a non-LocalProcess backend.
        """
        if not isinstance(backend, LocalProcessBackend):
            raise ValueError(
                f"WorkingDirectory option is only compatible with LocalProcessBackend, "
                f"got {type(backend).__name__}"
            )

        localprocess_spec = job_spec.setdefault("localprocess", {})
        localprocess_spec["working_directory"] = self.path

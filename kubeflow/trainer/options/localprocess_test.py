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

"""Unit tests for LocalProcess-specific training options."""

from unittest.mock import Mock

import pytest

from kubeflow.trainer.backends.localprocess.backend import LocalProcessBackend
from kubeflow.trainer.backends.localprocess.types import LocalProcessBackendConfig
from kubeflow.trainer.options import WorkingDirectory


class TestWorkingDirectory:
    def test_valid_directory_sets_job_spec(self, tmp_path):
        backend = LocalProcessBackend(cfg=LocalProcessBackendConfig())
        option = WorkingDirectory(path=str(tmp_path))
        job_spec = {}

        option(job_spec, trainer=None, backend=backend)

        assert job_spec["localprocess"]["working_directory"] == str(tmp_path)

    def test_empty_path_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty string"):
            WorkingDirectory(path="   ")

    def test_nonexistent_directory_raises_value_error(self, tmp_path):
        missing = tmp_path / "does_not_exist"
        with pytest.raises(ValueError, match="does not exist"):
            WorkingDirectory(path=str(missing))

    def test_incompatible_backend_raises_value_error(self, tmp_path):
        fake_backend = Mock()
        option = WorkingDirectory(path=str(tmp_path))

        with pytest.raises(ValueError, match="LocalProcessBackend"):
            option({}, trainer=None, backend=fake_backend)

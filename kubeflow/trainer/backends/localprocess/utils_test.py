# Copyright 2026 The Kubeflow Authors.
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

"""
Unit tests for the LocalProcessBackend utils in the Kubeflow Trainer SDK.
"""

from unittest.mock import Mock

import pytest

from kubeflow.trainer.backends.localprocess import utils
from kubeflow.trainer.types import types


def test_get_local_train_job_script_rejects_non_local_runtime_trainer():
    runtime = Mock(spec=types.Runtime)
    runtime.trainer = Mock()

    with pytest.raises(ValueError) as exc_info:
        utils.get_local_train_job_script(
            train_job_name="test-job",
            venv_dir="/tmp/venv",
            trainer=types.CustomTrainer(func=lambda: None),
            runtime=runtime,
        )

    message = str(exc_info.value)
    assert message.startswith("Invalid Runtime Trainer type: <class ")
    assert "{" not in message

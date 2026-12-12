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

"""
Unit tests for the LocalProcessBackend utils in the Kubeflow Trainer SDK.
"""

import pytest

from kubeflow.test.common import SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess import utils as local_utils


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="torch job without env gets the loopback local address",
            expected_status=SUCCESS,
            config={"framework": "torch", "env": None},
            expected_output={"PET_LOCAL_ADDR": "127.0.0.1"},
        ),
        TestCase(
            name="torch job keeps the trainer's env next to the default",
            expected_status=SUCCESS,
            config={"framework": "torch", "env": {"OMP_NUM_THREADS": "4"}},
            expected_output={"PET_LOCAL_ADDR": "127.0.0.1", "OMP_NUM_THREADS": "4"},
        ),
        TestCase(
            name="local address set in the trainer's env takes precedence",
            expected_status=SUCCESS,
            config={"framework": "torch", "env": {"PET_LOCAL_ADDR": "::1"}},
            expected_output={"PET_LOCAL_ADDR": "::1"},
        ),
        TestCase(
            name="non-torch job gets the trainer's env unchanged",
            expected_status=SUCCESS,
            config={"framework": "deepspeed", "env": {"OMP_NUM_THREADS": "4"}},
            expected_output={"OMP_NUM_THREADS": "4"},
        ),
        TestCase(
            name="non-torch job without env gets no variables",
            expected_status=SUCCESS,
            config={"framework": "deepspeed", "env": None},
            expected_output={},
        ),
    ],
)
def test_get_local_train_job_env(test_case: TestCase) -> None:
    """Test the environment that get_local_train_job_env() builds for a local job."""
    print("Executing test:", test_case.name)

    env = test_case.config["env"]
    env_before = None if env is None else dict(env)

    job_env = local_utils.get_local_train_job_env(
        framework=test_case.config["framework"],
        env=env,
    )

    assert job_env == test_case.expected_output
    # The trainer's env must be left as the user passed it.
    assert env == env_before
    print("test execution complete")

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

import pytest

from kubeflow.optimizer.types.optimization_types import TrialConfig
from kubeflow.test.common import FAILED, SUCCESS, TestCase


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default trial config is valid",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="explicit trial config is valid",
            expected_status=SUCCESS,
            config={"num_trials": 5, "parallel_trials": 2, "max_failed_trials": 1},
        ),
        TestCase(
            name="zero num_trials raises ValueError",
            expected_status=FAILED,
            config={"num_trials": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="negative num_trials raises ValueError",
            expected_status=FAILED,
            config={"num_trials": -1},
            expected_error=ValueError,
        ),
        TestCase(
            name="zero parallel_trials raises ValueError",
            expected_status=FAILED,
            config={"parallel_trials": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="negative parallel_trials raises ValueError",
            expected_status=FAILED,
            config={"parallel_trials": -1},
            expected_error=ValueError,
        ),
        TestCase(
            name="zero max_failed_trials is valid",
            expected_status=SUCCESS,
            config={"max_failed_trials": 0},
        ),
        TestCase(
            name="negative max_failed_trials raises ValueError",
            expected_status=FAILED,
            config={"max_failed_trials": -1},
            expected_error=ValueError,
        ),
        TestCase(
            name="boolean num_trials raises TypeError",
            expected_status=FAILED,
            config={"num_trials": True},
            expected_error=TypeError,
        ),
        TestCase(
            name="boolean parallel_trials raises TypeError",
            expected_status=FAILED,
            config={"parallel_trials": True},
            expected_error=TypeError,
        ),
        TestCase(
            name="boolean max_failed_trials raises TypeError",
            expected_status=FAILED,
            config={"max_failed_trials": True},
            expected_error=TypeError,
        ),
        TestCase(
            name="float num_trials raises TypeError",
            expected_status=FAILED,
            config={"num_trials": 1.5},
            expected_error=TypeError,
        ),
    ],
)
def test_trial_config(test_case: TestCase):
    """Test TrialConfig validation of trial counts."""
    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        trial_config = TrialConfig(**test_case.config)
        for field_name, value in test_case.config.items():
            assert getattr(trial_config, field_name) == value
        if not test_case.config:
            assert trial_config.num_trials == 10
            assert trial_config.parallel_trials == 1
            assert trial_config.max_failed_trials is None
    else:
        with pytest.raises(test_case.expected_error):
            TrialConfig(**test_case.config)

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

"""Unit tests for the optimization types in the Kubeflow Optimizer SDK.

These dataclasses are the user-facing inputs to `optimize()` and the representation the
Kubernetes backend rebuilds from a Katib Experiment. The tests pin the parts of that
contract the backend relies on: `Objective.direction` is always a `Direction` by the time
the backend reads `direction.value`, `Direction`'s values are the strings the Katib
ObjectiveSpec type round-trips through, the `TrialConfig` defaults are the ones sent when
a user passes nothing, and `Trial.metrics` is not shared between instances.
"""

import datetime

from kubeflow_katib_api import models
import pytest

import kubeflow.common.constants as common_constants
from kubeflow.optimizer.types.algorithm_types import RandomSearch
from kubeflow.optimizer.types.optimization_types import (
    Direction,
    Metric,
    Objective,
    OptimizationJob,
    Result,
    Trial,
    TrialConfig,
)
from kubeflow.optimizer.types.search_types import (
    CategoricalSearchSpace,
    ContinuousSearchSpace,
    Distribution,
)
from kubeflow.test.common import FAILED, TestCase
from kubeflow.trainer.constants import constants as trainer_constants
from kubeflow.trainer.types import types as trainer_types
from kubeflow.trainer.types.types import Runtime, RuntimeTrainer, Step, TrainerType, TrainJob


def create_trainjob(name: str = "trial-0") -> TrainJob:
    """Create a minimal TrainJob to attach to a Trial."""
    trainer = RuntimeTrainer(
        trainer_type=TrainerType.CUSTOM_TRAINER,
        framework="torch",
        image="trainer:latest",
    )
    trainer.set_command(trainer_constants.TORCH_COMMAND)
    return TrainJob(
        name=name,
        creation_timestamp=datetime.datetime(2025, 6, 1, 10, 30, 0),
        runtime=Runtime(
            name="torch",
            trainer=trainer,
            kind=trainer_types.RuntimeKind.TRAINING_RUNTIME,
        ),
        steps=[Step(name="node-0", status="Running", pod_name=f"{name}-node-0-pod")],
        num_nodes=1,
        status=trainer_constants.TRAINJOB_COMPLETE,
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="defaults minimize the loss metric",
            config={},
            expected_output=("loss", Direction.MINIMIZE),
        ),
        TestCase(
            name="a Direction member is kept as it is",
            config={"direction": Direction.MAXIMIZE},
            expected_output=("loss", Direction.MAXIMIZE),
        ),
        TestCase(
            name="the maximize string is coerced to a Direction",
            config={"metric": "accuracy", "direction": "maximize"},
            expected_output=("accuracy", Direction.MAXIMIZE),
        ),
        TestCase(
            name="the minimize string is coerced to a Direction",
            config={"metric": "val_loss", "direction": "minimize"},
            expected_output=("val_loss", Direction.MINIMIZE),
        ),
    ],
)
def test_objective(test_case: TestCase) -> None:
    """Test that an Objective always ends up with a Direction member.

    The Kubernetes backend builds the Katib ObjectiveSpec from `objectives[0].direction.value`,
    so a direction left as a plain string would raise an AttributeError at submission time.
    `__post_init__` coerces it instead, which is what lets the documented `direction="maximize"`
    form work.
    """
    print("Executing test:", test_case.name)

    objective = Objective(**test_case.config)
    expected_metric, expected_direction = test_case.expected_output

    assert objective.metric == expected_metric
    assert objective.direction == expected_direction
    # The backend reads .value off the direction, so it must be an enum member by now.
    assert isinstance(objective.direction, Direction)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="unknown direction",
            expected_status=FAILED,
            config={"direction": "sideways"},
            expected_error=ValueError,
        ),
        TestCase(
            name="wrong case is not normalized",
            expected_status=FAILED,
            config={"direction": "MAXIMIZE"},
            expected_error=ValueError,
        ),
        TestCase(
            name="enum member name instead of its value",
            expected_status=FAILED,
            config={"direction": "Maximize"},
            expected_error=ValueError,
        ),
        TestCase(
            name="empty direction",
            expected_status=FAILED,
            config={"direction": ""},
            expected_error=ValueError,
        ),
    ],
)
def test_objective_rejects_invalid_direction(test_case: TestCase) -> None:
    """Test that an invalid direction fails when the Objective is created.

    Katib only accepts "maximize" and "minimize" for the ObjectiveSpec type. Raising in
    `__post_init__` surfaces a typo where the user wrote it, rather than as a rejected
    Experiment after the OptimizationJob is submitted.
    """
    print("Executing test:", test_case.name)

    with pytest.raises(test_case.expected_error):
        Objective(**test_case.config)

    print("test execution complete")


def test_direction_values_round_trip_through_katib() -> None:
    """Test that Direction's values are the strings Katib's ObjectiveSpec type uses.

    `get_objectives_from_katib_spec` rebuilds the direction with `Direction(objective.type)`
    from the value written by `type=objectives[0].direction.value`. Renaming either value
    would break that round trip and make an existing OptimizationJob unreadable.
    """
    assert {d.value for d in Direction} == {"maximize", "minimize"}

    for direction in Direction:
        spec = models.V1beta1ObjectiveSpec(objectiveMetricName="loss", type=direction.value)
        assert Direction(spec.type) is direction


def test_trial_config_defaults() -> None:
    """Test the TrialConfig defaults applied when a user passes no trial_config.

    The backend falls back to `TrialConfig()` and maps the fields straight onto the Katib
    Experiment spec, so these defaults are what an unconfigured OptimizationJob runs with.
    `max_failed_trials` stays None so Katib applies its own default instead of the SDK
    pinning one.
    """
    trial_config = TrialConfig()

    assert trial_config.num_trials == 10
    assert trial_config.parallel_trials == 1
    assert trial_config.max_failed_trials is None


def test_trial_metrics_are_not_shared_between_instances() -> None:
    """Test that each Trial gets its own metrics list.

    `metrics` is only populated for completed Trials, so it needs a default. A bare `[]`
    default would be created once and shared by every Trial, letting one Trial's metrics
    appear in another. `field(default_factory=list)` keeps them separate.
    """
    first = Trial(name="trial-0", parameters={"lr": "0.1"}, trainjob=create_trainjob("trial-0"))
    second = Trial(name="trial-1", parameters={"lr": "0.2"}, trainjob=create_trainjob("trial-1"))

    assert first.metrics == []
    assert second.metrics == []

    first.metrics.append(Metric(name="loss", min="0.1", max="0.9", latest="0.1"))

    assert len(first.metrics) == 1
    assert second.metrics == []


def test_optimization_job_defaults_to_an_unknown_status() -> None:
    """Test that an OptimizationJob without an explicit status reports Unknown.

    Status is derived from the Katib Experiment's conditions, which are absent on a
    freshly created Experiment. Defaulting to the shared UNKNOWN constant keeps that
    case distinguishable from a real status rather than reporting an empty string.
    """
    job = OptimizationJob(
        name="tune-0",
        search_space={
            "lr": ContinuousSearchSpace(min=0.01, max=0.1, distribution=Distribution.UNIFORM),
            "optimizer": CategoricalSearchSpace(choices=["sgd", "adam"]),
        },
        objectives=[Objective()],
        algorithm=RandomSearch(),
        trial_config=TrialConfig(),
        trials=[],
        creation_timestamp=datetime.datetime(2025, 6, 1, 10, 30, 0),
    )

    assert job.status == common_constants.UNKNOWN
    assert job.trials == []


def test_result_holds_the_best_parameters_and_metrics() -> None:
    """Test that a Result keeps parameters and metrics as given.

    Katib reports every parameter value and metric as a string, so Result carries them
    through unconverted; the metric names are what a user matches against their objective.
    """
    result = Result(
        parameters={"lr": "0.05", "optimizer": "adam"},
        metrics=[Metric(name="loss", min="0.10", max="0.90", latest="0.10")],
    )

    assert result.parameters == {"lr": "0.05", "optimizer": "adam"}
    assert [m.name for m in result.metrics] == ["loss"]
    assert result.metrics[0].latest == "0.10"

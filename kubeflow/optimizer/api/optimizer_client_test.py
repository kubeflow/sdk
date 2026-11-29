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

"""Unit tests for OptimizerClient API."""

from collections.abc import Iterator
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.optimizer.api.optimizer_client import OptimizerClient
from kubeflow.optimizer.constants import constants
from kubeflow.optimizer.types.algorithm_types import RandomSearch
from kubeflow.optimizer.types.optimization_types import (
    Direction,
    Metric,
    Objective,
    OptimizationJob,
    Result,
    TrialConfig,
)
from kubeflow.optimizer.types.search_types import Search
from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.types.types import CustomTrainer, Event, TrainJobTemplate


def _make_job(name: str) -> OptimizationJob:
    """Create a minimal OptimizationJob fixture."""
    return OptimizationJob(
        name=name,
        search_space={"lr": Search.uniform(0.001, 0.1)},
        objectives=[Objective()],
        algorithm=RandomSearch(),
        trial_config=TrialConfig(),
        trials=[],
        creation_timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


@pytest.fixture
def mock_client() -> Iterator[tuple[OptimizerClient, MagicMock]]:
    """Create an OptimizerClient with a mocked KubernetesBackend."""
    with patch("kubeflow.optimizer.api.optimizer_client.KubernetesBackend") as mock_backend_cls:
        client = OptimizerClient()
        yield client, mock_backend_cls.return_value


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default backend initialization",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="custom kubernetes backend config",
            expected_status=SUCCESS,
            config={"backend_config": KubernetesBackendConfig(namespace="optimizer")},
        ),
        TestCase(
            name="invalid backend config",
            expected_status=FAILED,
            config={"backend_config": "invalid"},
            expected_error=ValueError,
        ),
    ],
)
def test_optimizer_client_init(test_case: TestCase) -> None:
    """Test OptimizerClient initialization scenarios."""
    with patch("kubeflow.optimizer.api.optimizer_client.KubernetesBackend") as mock_backend_cls:
        if test_case.expected_status == FAILED:
            assert test_case.expected_error is not None
            with pytest.raises(test_case.expected_error):
                OptimizerClient(backend_config=test_case.config["backend_config"])
            mock_backend_cls.assert_not_called()
            return

        if "backend_config" in test_case.config:
            client = OptimizerClient(backend_config=test_case.config["backend_config"])
            mock_backend_cls.assert_called_once_with(test_case.config["backend_config"])
        else:
            client = OptimizerClient()
            mock_backend_cls.assert_called_once_with(KubernetesBackendConfig())

        assert client.backend is mock_backend_cls.return_value


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="optimize with minimal arguments",
            config={
                "trial_template": TrainJobTemplate(trainer=CustomTrainer(func=lambda: None)),
                "search_space": {"lr": Search.uniform(0.001, 0.1)},
                "trial_config": None,
                "objectives": None,
                "algorithm": None,
            },
            expected_output="opt-job-123",
        ),
        TestCase(
            name="optimize with all arguments",
            config={
                "trial_template": TrainJobTemplate(trainer=CustomTrainer(func=lambda: None)),
                "search_space": {"lr": Search.loguniform(0.001, 0.1)},
                "trial_config": TrialConfig(num_trials=4, parallel_trials=2),
                "objectives": [Objective(metric="accuracy", direction=Direction.MAXIMIZE)],
                "algorithm": RandomSearch(random_state=42),
            },
            expected_output="opt-job-456",
        ),
    ],
)
def test_optimize(
    mock_client: tuple[OptimizerClient, MagicMock],
    test_case: TestCase,
) -> None:
    """Test OptimizerClient.optimize delegates arguments to the backend."""
    client, backend = mock_client
    backend.optimize.return_value = test_case.expected_output

    job_name = client.optimize(
        trial_template=test_case.config["trial_template"],
        trial_config=test_case.config["trial_config"],
        search_space=test_case.config["search_space"],
        objectives=test_case.config["objectives"],
        algorithm=test_case.config["algorithm"],
    )

    assert job_name == test_case.expected_output
    backend.optimize.assert_called_once_with(
        trial_template=test_case.config["trial_template"],
        trial_config=test_case.config["trial_config"],
        objectives=test_case.config["objectives"],
        search_space=test_case.config["search_space"],
        algorithm=test_case.config["algorithm"],
    )


def test_list_jobs(mock_client: tuple[OptimizerClient, MagicMock]) -> None:
    """Test OptimizerClient.list_jobs delegates to the backend."""
    client, backend = mock_client
    expected_jobs = [_make_job("opt-1"), _make_job("opt-2")]
    backend.list_jobs.return_value = expected_jobs

    jobs = client.list_jobs()

    assert jobs == expected_jobs
    backend.list_jobs.assert_called_once_with()


def test_get_job(mock_client: tuple[OptimizerClient, MagicMock]) -> None:
    """Test OptimizerClient.get_job delegates to the backend."""
    client, backend = mock_client
    expected_job = _make_job("opt-1")
    backend.get_job.return_value = expected_job

    job = client.get_job("opt-1")

    assert job == expected_job
    backend.get_job.assert_called_once_with(name="opt-1")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default log arguments",
            config={"name": "opt-1"},
            expected_output=["line 1", "line 2"],
        ),
        TestCase(
            name="explicit trial name and follow",
            config={"name": "opt-1", "trial_name": "trial-1", "follow": True},
            expected_output=["stream 1"],
        ),
    ],
)
def test_get_job_logs(
    mock_client: tuple[OptimizerClient, MagicMock],
    test_case: TestCase,
) -> None:
    """Test OptimizerClient.get_job_logs delegates arguments to the backend."""
    client, backend = mock_client
    backend.get_job_logs.return_value = iter(test_case.expected_output)

    logs = list(client.get_job_logs(**test_case.config))

    assert logs == test_case.expected_output
    backend.get_job_logs.assert_called_once_with(
        name=test_case.config["name"],
        trial_name=test_case.config.get("trial_name"),
        follow=test_case.config.get("follow", False),
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="best result available",
            config={"name": "opt-1"},
            expected_output=Result(
                parameters={"lr": "0.01"},
                metrics=[Metric(name="loss", min="0.10", max="0.50", latest="0.12")],
            ),
        ),
        TestCase(
            name="no best result yet",
            config={"name": "opt-1"},
            expected_output=None,
        ),
    ],
)
def test_get_best_results(
    mock_client: tuple[OptimizerClient, MagicMock],
    test_case: TestCase,
) -> None:
    """Test OptimizerClient.get_best_results delegates to the backend."""
    client, backend = mock_client
    backend.get_best_results.return_value = test_case.expected_output

    result = client.get_best_results(test_case.config["name"])

    assert result == test_case.expected_output
    backend.get_best_results.assert_called_once_with(name=test_case.config["name"])


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default wait parameters",
            expected_status=SUCCESS,
            config={"name": "opt-1"},
        ),
        TestCase(
            name="custom wait parameters and callbacks",
            expected_status=SUCCESS,
            config={
                "name": "opt-1",
                "status": {constants.OPTIMIZATION_JOB_RUNNING},
                "timeout": 120,
                "polling_interval": 5,
                "callbacks": [lambda job: None],
            },
        ),
        TestCase(
            name="invalid polling interval",
            expected_status=FAILED,
            config={"name": "opt-1", "polling_interval": 0, "timeout": 60},
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid timeout",
            expected_status=FAILED,
            config={"name": "opt-1", "polling_interval": 2, "timeout": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="polling interval greater than or equal to timeout",
            expected_status=FAILED,
            config={"name": "opt-1", "polling_interval": 10, "timeout": 10},
            expected_error=ValueError,
        ),
    ],
)
def test_wait_for_job_status(
    mock_client: tuple[OptimizerClient, MagicMock],
    test_case: TestCase,
) -> None:
    """Test OptimizerClient.wait_for_job_status validation and backend delegation."""
    client, backend = mock_client
    expected_job = _make_job(test_case.config["name"])
    backend.wait_for_job_status.return_value = expected_job

    if test_case.expected_status == FAILED:
        assert test_case.expected_error is not None
        with pytest.raises(test_case.expected_error):
            client.wait_for_job_status(**test_case.config)
        backend.wait_for_job_status.assert_not_called()
        return

    job = client.wait_for_job_status(**test_case.config)

    assert job == expected_job
    backend.wait_for_job_status.assert_called_once_with(
        name=test_case.config["name"],
        status=test_case.config.get("status", {constants.OPTIMIZATION_JOB_COMPLETE}),
        timeout=test_case.config.get("timeout", 3600),
        polling_interval=test_case.config.get("polling_interval", 2),
        callbacks=test_case.config.get("callbacks"),
    )


def test_delete_job(mock_client: tuple[OptimizerClient, MagicMock]) -> None:
    """Test OptimizerClient.delete_job delegates to the backend."""
    client, backend = mock_client

    client.delete_job("opt-1")

    backend.delete_job.assert_called_once_with(name="opt-1")


def test_get_job_events(mock_client: tuple[OptimizerClient, MagicMock]) -> None:
    """Test OptimizerClient.get_job_events delegates to the backend."""
    client, backend = mock_client
    expected_events = [
        Event(
            involved_object_kind="Experiment",
            involved_object_name="opt-1",
            message="Experiment created",
            reason="Created",
            event_time=None,
        )
    ]
    backend.get_job_events.return_value = expected_events

    events = client.get_job_events("opt-1")

    assert events == expected_events
    backend.get_job_events.assert_called_once_with(name="opt-1")

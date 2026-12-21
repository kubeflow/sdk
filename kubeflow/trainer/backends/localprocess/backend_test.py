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

"""
Unit tests for the LocalProcessBackend class in the Kubeflow Trainer SDK.
"""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.localprocess.backend import LocalProcessBackend
from kubeflow.trainer.backends.localprocess.constants import LOCAL_RUNTIME_IMAGE
from kubeflow.trainer.backends.localprocess.types import (
    LocalProcessBackendConfig,
    LocalRuntimeTrainer,
)
from kubeflow.trainer.constants import constants
from kubeflow.trainer.options import (
    Annotations,
    Labels,
    Name,
    RuntimePatch,
)
from kubeflow.trainer.types import types

# Test constants
TORCH_RUNTIME = constants.DEFAULT_TRAINING_RUNTIME
BASIC_TRAIN_JOB_NAME = "test-job"


def dummy_training_function():
    """Dummy training function for testing."""
    print("Training started")
    return {"loss": 0.5, "accuracy": 0.95}


@pytest.fixture
def local_backend():
    """Create LocalProcessBackend for testing."""
    cfg = LocalProcessBackendConfig()
    backend = LocalProcessBackend(cfg)
    yield backend
    # Cleanup: Clear jobs to prevent test pollution
    backend._LocalProcessBackend__local_jobs.clear()


@pytest.fixture
def mock_train_environment():
    """Mock the training environment to avoid actual subprocess execution."""
    with (
        patch("kubeflow.trainer.backends.localprocess.job.LocalJob.start") as mock_start,
        patch(
            "kubeflow.trainer.backends.localprocess.utils.get_local_runtime_trainer"
        ) as mock_get_trainer,
        patch(
            "kubeflow.trainer.backends.localprocess.utils.get_local_train_job_script"
        ) as mock_get_script,
        patch("tempfile.mkdtemp") as mock_mkdtemp,
    ):
        # Setup mock return values
        mock_mkdtemp.return_value = "/tmp/test-venv"
        mock_get_script.return_value = ["/bin/bash", "-c", "echo 'training'"]

        mock_trainer = LocalRuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            num_nodes=1,
            device_count="1",
            device="cpu",
            packages=["torch"],
            image=LOCAL_RUNTIME_IMAGE,
        )
        mock_trainer.set_command = Mock()
        mock_get_trainer.return_value = mock_trainer

        yield {
            "start": mock_start,
            "get_trainer": mock_get_trainer,
            "get_script": mock_get_script,
            "mkdtemp": mock_mkdtemp,
        }


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="list_all_local_runtimes",
            expected_status=SUCCESS,
            config={},
        ),
    ],
)
def test_list_runtimes(local_backend, test_case):
    """Test LocalProcessBackend.list_runtimes()."""
    runtimes = local_backend.list_runtimes()
    assert len(runtimes) > 0
    assert all(isinstance(rt, types.Runtime) for rt in runtimes)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get_existing_runtime",
            expected_status=SUCCESS,
            config={"runtime_name": TORCH_RUNTIME},
        ),
        TestCase(
            name="get_nonexistent_runtime",
            expected_status=FAILED,
            config={"runtime_name": "nonexistent-runtime"},
            expected_error=ValueError,
        ),
    ],
)
def test_get_runtime(local_backend, test_case):
    """Test LocalProcessBackend.get_runtime()."""
    runtime_name = test_case.config.get("runtime_name")

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            local_backend.get_runtime(runtime_name)
    else:
        runtime = local_backend.get_runtime(runtime_name)
        assert runtime is not None
        assert runtime.name == runtime_name


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get_packages_for_existing_runtime",
            expected_status=SUCCESS,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
            },
        ),
        TestCase(
            name="get_packages_for_nonexistent_runtime",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name="nonexistent-runtime",
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
            },
            expected_error=ValueError,
        ),
    ],
)
def test_get_runtime_packages(local_backend, test_case):
    """Test LocalProcessBackend.get_runtime_packages()."""
    runtime = test_case.config.get("runtime")

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            local_backend.get_runtime_packages(runtime)
    else:
        packages = local_backend.get_runtime_packages(runtime)
        assert packages is not None
        assert isinstance(packages, list)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="train with basic custom trainer - no options",
            expected_status=SUCCESS,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                    packages_to_install=["numpy", "torch"],
                ),
                "options": [],
            },
        ),
        TestCase(
            name="train with custom trainer and environment variables",
            expected_status=SUCCESS,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                    packages_to_install=["torch"],
                    env={"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "4"},
                ),
                "options": [],
            },
        ),
        TestCase(
            name="train rejects kubernetes labels option",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                ),
                "options": [Labels({"app": "test"})],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="train rejects kubernetes annotations option",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                ),
                "options": [Annotations({"description": "test"})],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="train rejects pod template overrides option",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                ),
                "options": [RuntimePatch()],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="train fails without runtime",
            expected_status=FAILED,
            config={
                "runtime": None,
                "trainer": types.CustomTrainer(
                    func=dummy_training_function,
                ),
                "options": [],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="train fails without custom trainer",
            expected_status=FAILED,
            config={
                "runtime": types.Runtime(
                    name=TORCH_RUNTIME,
                    trainer=types.RuntimeTrainer(
                        trainer_type=types.TrainerType.CUSTOM_TRAINER,
                        framework="torch",
                        num_nodes=1,
                        image=LOCAL_RUNTIME_IMAGE,
                    ),
                    kind=types.RuntimeKind.TRAINING_RUNTIME,
                ),
                "trainer": None,
            },
            expected_error=ValueError,
        ),
    ],
)
def test_train(local_backend, mock_train_environment, test_case):
    """Test LocalProcessBackend.train() with success and failure cases."""
    runtime = test_case.config.get("runtime")
    trainer = test_case.config.get("trainer")
    options = test_case.config.get("options", [])

    mocks = mock_train_environment

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error) as exc_info:
            local_backend.train(
                runtime=runtime,
                trainer=trainer,
                options=options,
            )

        # Verify specific error messages
        error_msg = str(exc_info.value)
        if "rejects kubernetes" in test_case.name:
            assert "not compatible with" in error_msg
        elif "without runtime" in test_case.name:
            assert "Runtime must be provided" in error_msg
        elif "without custom trainer" in test_case.name:
            assert "CustomTrainer must be set" in error_msg
    else:
        train_job_name = local_backend.train(
            runtime=runtime,
            trainer=trainer,
            options=options,
        )

        assert train_job_name is not None
        assert len(train_job_name) > 0
        mocks["start"].assert_called_once()
        mocks["get_trainer"].assert_called_once()
        mocks["get_script"].assert_called_once()

        # Verify job is tracked
        jobs = local_backend.list_jobs(runtime=runtime)
        assert any(job.name == train_job_name for job in jobs)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get_nonexistent_job",
            expected_status=FAILED,
            config={"job_name": "nonexistent-job"},
            expected_error=ValueError,
        ),
    ],
)
def test_get_job(local_backend, test_case):
    """Test LocalProcessBackend.get_job()."""
    job_name = test_case.config.get("job_name")

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            local_backend.get_job(job_name)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="list_jobs_empty",
            expected_status=SUCCESS,
            config={"runtime": None},
        ),
    ],
)
def test_list_jobs(local_backend, test_case):
    """Test LocalProcessBackend.list_jobs()."""
    runtime = test_case.config.get("runtime")
    jobs = local_backend.list_jobs(runtime=runtime)
    assert isinstance(jobs, list)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get_logs_nonexistent_job",
            expected_status=FAILED,
            config={"job_name": "nonexistent-job", "step": "train"},
            expected_error=ValueError,
        ),
    ],
)
def test_get_job_logs(local_backend, test_case):
    """Test LocalProcessBackend.get_job_logs()."""
    job_name = test_case.config.get("job_name")
    step = test_case.config.get("step", "train")

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            list(local_backend.get_job_logs(job_name, step=step))


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="wait_for_nonexistent_job",
            expected_status=FAILED,
            config={"name": "nonexistent-job"},
            expected_error=ValueError,
        ),
        TestCase(
            name="polling_interval greater than timeout raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 1, "polling_interval": 2},
            expected_error=ValueError,
        ),
        TestCase(
            name="polling_interval equal to timeout raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": 10},
            expected_error=ValueError,
        ),
        TestCase(
            name="zero polling_interval raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="negative polling_interval raises ValueError",
            expected_status=FAILED,
            config={"name": BASIC_TRAIN_JOB_NAME, "timeout": 10, "polling_interval": -1},
            expected_error=ValueError,
        ),
    ],
)
def test_wait_for_job_status(local_backend, test_case):
    """Test LocalProcessBackend.wait_for_job_status()."""
    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            local_backend.wait_for_job_status(**test_case.config)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="delete_nonexistent_job",
            expected_status=FAILED,
            config={"job_name": "nonexistent-job"},
            expected_error=ValueError,
        ),
    ],
)
def test_delete_job(local_backend, test_case):
    """Test LocalProcessBackend.delete_job()."""
    job_name = test_case.config.get("job_name")

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error):
            local_backend.delete_job(job_name)


def test_name_option_sets_job_name(local_backend, mock_train_environment):
    """Test that Name option sets the custom job name."""
    custom_name = "my-custom-job-name"

    def dummy_func():
        pass

    runtime = types.Runtime(
        name=TORCH_RUNTIME,
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image=LOCAL_RUNTIME_IMAGE,
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )

    trainer = types.CustomTrainer(func=dummy_func)
    options = [Name(name=custom_name)]

    job_name = local_backend.train(
        runtime=runtime,
        trainer=trainer,
        options=options,
    )

    assert job_name == custom_name


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="all steps complete returns TRAINJOB_COMPLETE",
            expected_status=SUCCESS,
            config={
                "step_statuses": [constants.TRAINJOB_COMPLETE, constants.TRAINJOB_COMPLETE],
            },
            expected_output=constants.TRAINJOB_COMPLETE,
        ),
        TestCase(
            name="any step running returns TRAINJOB_RUNNING",
            expected_status=SUCCESS,
            config={
                "step_statuses": [constants.TRAINJOB_COMPLETE, constants.TRAINJOB_RUNNING],
            },
            expected_output=constants.TRAINJOB_RUNNING,
        ),
        TestCase(
            name="any step failed returns TRAINJOB_FAILED",
            expected_status=SUCCESS,
            config={
                "step_statuses": [constants.TRAINJOB_FAILED, constants.TRAINJOB_RUNNING],
            },
            expected_output=constants.TRAINJOB_FAILED,
        ),
        TestCase(
            name="any step created returns TRAINJOB_CREATED",
            expected_status=SUCCESS,
            config={
                "step_statuses": [constants.TRAINJOB_CREATED, constants.TRAINJOB_COMPLETE],
            },
            expected_output=constants.TRAINJOB_CREATED,
        ),
        TestCase(
            name="no steps registered returns TRAINJOB_CREATED",
            expected_status=SUCCESS,
            config={
                "step_statuses": [],
            },
            expected_output=constants.TRAINJOB_CREATED,
        ),
    ],
)
def test_get_job_status(local_backend, test_case):
    """Test LocalProcessBackend.__get_job_status() across all status scenarios."""
    step_statuses = test_case.config["step_statuses"]

    steps = []
    for s in step_statuses:
        step = Mock()
        step.job.status = s
        steps.append(step)

    job = Mock()
    job.steps = steps

    status = local_backend._LocalProcessBackend__get_job_status(job)
    assert status == test_case.expected_output


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="failure in get_local_runtime_trainer removes venv_dir",
            expected_status=FAILED,
            config={
                "cleanup_venv": True,
                "fail_step": "get_trainer",
                "error": ValueError("Runtime nonexistent not found"),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="failure in get_local_train_job_script removes venv_dir",
            expected_status=FAILED,
            config={
                "cleanup_venv": True,
                "fail_step": "get_script",
                "error": ValueError("Lambda functions are not supported."),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="failure during setup with cleanup_venv=False still removes venv_dir",
            expected_status=FAILED,
            config={
                "cleanup_venv": False,
                "fail_step": "get_script",
                "error": ValueError("Lambda functions are not supported."),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="failure in LocalJob.start removes venv_dir and leaves no registered job",
            expected_status=FAILED,
            config={
                "cleanup_venv": True,
                "fail_step": "start",
                "error": RuntimeError("can't start new thread"),
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_train_cleans_up_venv_on_setup_failure(
    tmp_path: Path,
    mock_train_environment: dict[str, Any],
    test_case: TestCase,
) -> None:
    """Test that LocalProcessBackend.train() removes venv_dir when setup fails before start."""
    backend = LocalProcessBackend(
        LocalProcessBackendConfig(cleanup_venv=test_case.config["cleanup_venv"])
    )
    venv_dir = tmp_path / "test-venv"
    venv_dir.mkdir()

    mocks = mock_train_environment
    mocks["mkdtemp"].return_value = str(venv_dir)
    error = test_case.config["error"]
    mocks[test_case.config["fail_step"]].side_effect = error

    runtime = types.Runtime(
        name=TORCH_RUNTIME,
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            num_nodes=1,
            image=LOCAL_RUNTIME_IMAGE,
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
    trainer = types.CustomTrainer(func=dummy_training_function)

    with pytest.raises(test_case.expected_error, match=str(error)):
        backend.train(runtime=runtime, trainer=trainer)

    assert not venv_dir.exists()
    assert backend.list_jobs() == []


def test_train_lambda_cleans_up_real_temp_dir(
    local_backend: LocalProcessBackend,
    tmp_path: Path,
) -> None:
    """End-to-end regression test: invalid lambda cleans up the created temp directory."""
    venv_dir = tmp_path / "lambda-venv"
    venv_dir.mkdir()

    with (
        patch("tempfile.mkdtemp", return_value=str(venv_dir)),
        pytest.raises(ValueError, match="Lambda functions are not supported"),
    ):
        local_backend.train(
            runtime=TORCH_RUNTIME,
            trainer=types.CustomTrainer(func=lambda: None),
        )

    assert not venv_dir.exists()
    assert local_backend.list_jobs() == []


def test_train_failure_before_mkdtemp_does_not_call_rmtree(
    local_backend: LocalProcessBackend,
) -> None:
    """Validation failures before temp dir creation should not call shutil.rmtree."""
    with (
        patch("kubeflow.trainer.backends.localprocess.backend.shutil.rmtree") as mock_rmtree,
        pytest.raises(ValueError, match="CustomTrainer must be set"),
    ):
        local_backend.train(runtime=TORCH_RUNTIME, trainer=None)

    mock_rmtree.assert_not_called()


def test_train_cleanup_uses_ignore_errors(
    local_backend: LocalProcessBackend,
    tmp_path: Path,
    mock_train_environment: dict[str, Any],
) -> None:
    """Cleanup failure must not mask the original setup exception."""
    venv_dir = tmp_path / "test-venv"
    venv_dir.mkdir()
    mocks = mock_train_environment
    mocks["mkdtemp"].return_value = str(venv_dir)
    mocks["get_script"].side_effect = ValueError("script build failed")

    with (
        patch("kubeflow.trainer.backends.localprocess.backend.shutil.rmtree") as mock_rmtree,
        pytest.raises(ValueError, match="script build failed"),
    ):
        local_backend.train(
            runtime=TORCH_RUNTIME,
            trainer=types.CustomTrainer(func=dummy_training_function),
        )

    mock_rmtree.assert_called_once_with(str(venv_dir), ignore_errors=True)


def test_train_start_failure_preserves_existing_job_with_same_name(
    local_backend: LocalProcessBackend,
    tmp_path: Path,
    mock_train_environment: dict[str, Any],
) -> None:
    """A failed start for a duplicate job name must not remove the existing job."""
    first_venv = tmp_path / "first-venv"
    second_venv = tmp_path / "second-venv"
    first_venv.mkdir()
    second_venv.mkdir()

    mocks = mock_train_environment
    mocks["mkdtemp"].side_effect = [str(first_venv), str(second_venv)]
    trainer = types.CustomTrainer(func=dummy_training_function)

    job_name = local_backend.train(
        runtime=TORCH_RUNTIME,
        trainer=trainer,
        options=[Name(name=BASIC_TRAIN_JOB_NAME)],
    )
    assert job_name == BASIC_TRAIN_JOB_NAME

    mocks["start"].side_effect = RuntimeError("can't start new thread")
    with pytest.raises(RuntimeError, match="can't start new thread"):
        local_backend.train(
            runtime=TORCH_RUNTIME,
            trainer=trainer,
            options=[Name(name=BASIC_TRAIN_JOB_NAME)],
        )

    assert first_venv.exists()
    assert not second_venv.exists()
    jobs = local_backend.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].name == BASIC_TRAIN_JOB_NAME


def test_train_exception_after_thread_launch_keeps_job_and_venv(
    local_backend: LocalProcessBackend,
    tmp_path: Path,
    mock_train_environment: dict[str, Any],
) -> None:
    """If start() raises after the thread launched, keep the handle and venv_dir."""
    from kubeflow.trainer.backends.localprocess.job import LocalJob

    venv_dir = tmp_path / "launched-venv"
    venv_dir.mkdir()

    def launch_then_raise(job: LocalJob) -> None:
        job._ident = 12345
        raise TimeoutError("interrupted after launch")

    mocks = mock_train_environment
    mocks["mkdtemp"].return_value = str(venv_dir)

    with (
        patch.object(LocalJob, "start", new=launch_then_raise),
        pytest.raises(TimeoutError, match="interrupted after launch"),
    ):
        local_backend.train(
            runtime=TORCH_RUNTIME,
            trainer=types.CustomTrainer(func=dummy_training_function),
            options=[Name(name=BASIC_TRAIN_JOB_NAME)],
        )

    assert venv_dir.exists()
    jobs = local_backend.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].name == BASIC_TRAIN_JOB_NAME

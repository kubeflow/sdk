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

"""Unit tests for SparkClient API."""

from unittest.mock import patch

import pytest

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.spark.api.spark_client import SparkClient
from kubeflow.spark.options import Labels
from kubeflow.spark.types.types import (
    ConcurrencyPolicy,
    FileJob,
    FuncJob,
    ScheduledSparkJob,
    SparkJob,
)
from kubeflow.test.common import FAILED, SUCCESS, TestCase


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default backend initialization",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="custom namespace initialization",
            expected_status=SUCCESS,
            config={"namespace": "spark"},
        ),
        TestCase(
            name="invalid backend config",
            expected_status=FAILED,
            config={"backend_config": "invalid"},
            expected_error=ValueError,
        ),
    ],
)
def test_create_and_connect(test_case: TestCase):
    """Test SparkClient initialization scenarios."""

    try:
        if "namespace" in test_case.config:
            with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock:
                SparkClient(
                    backend_config=KubernetesBackendConfig(namespace=test_case.config["namespace"])
                )
                mock.assert_called_once()
        elif "backend_config" in test_case.config:
            SparkClient(backend_config=test_case.config["backend_config"])
        else:
            with patch("kubeflow.spark.api.spark_client.KubernetesBackend"):
                client = SparkClient()
                assert client.backend is not None

        # If we reach here but expected an exception, fail
        assert test_case.expected_status == SUCCESS, (
            f"Expected exception but none was raised for {test_case.name}"
        )
    except Exception as e:
        # If we got an exception but expected success, fail
        assert test_case.expected_status == FAILED, f"Unexpected exception in {test_case.name}: {e}"
        # Validate the exception type if specified
        if test_case.expected_error:
            assert isinstance(e, test_case.expected_error), (
                f"Expected exception type '{test_case.expected_error.__name__}' but got '{type(e).__name__}: {str(e)}'"
            )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="connect without a token",
            expected_status=SUCCESS,
            config={"base_url": "sc://server:15002"},
            expected_output="sc://server:15002",
        ),
        TestCase(
            name="token is added to the url",
            expected_status=SUCCESS,
            config={"base_url": "sc://server:15002", "token": "team-token"},
            expected_output="sc://server:15002/;token=team-token",
        ),
        TestCase(
            name="token keeps the existing url parameters",
            expected_status=SUCCESS,
            config={"base_url": "sc://server:15002/;use_ssl=true", "token": "team-token"},
            expected_output="sc://server:15002/;use_ssl=true;token=team-token",
        ),
        TestCase(
            name="token is url encoded",
            expected_status=SUCCESS,
            config={"base_url": "sc://server:15002/", "token": "a=b;c/d"},
            expected_output="sc://server:15002/;token=a%3Db%3Bc%2Fd",
        ),
        TestCase(
            name="token and a url with a token raise ValueError",
            expected_status=FAILED,
            config={"base_url": "sc://server:15002/;token=other", "token": "team-token"},
            expected_error=ValueError,
        ),
    ],
)
def test_connect(test_case: TestCase):
    """Test SparkClient.connect with an existing Spark Connect server."""
    print("Executing test:", test_case.name)

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend"):
        client = SparkClient()

    with patch("kubeflow.spark.api.spark_client.SparkSession") as mock_spark_session:
        try:
            client.connect(**test_case.config)

            assert test_case.expected_status == SUCCESS
            mock_spark_session.builder.remote.assert_called_once_with(test_case.expected_output)
            mock_spark_session.builder.remote.return_value.config.assert_not_called()

        except Exception as e:
            assert test_case.expected_status == FAILED
            assert type(e) is test_case.expected_error
            mock_spark_session.builder.remote.assert_not_called()

    print("test execution complete")


@pytest.mark.parametrize(
    "job,spark_conf,options,backend_error,expected_error",
    [
        (
            "not-a-job",
            None,
            None,
            TypeError("job must be an instance of FileJob or FuncJob."),
            TypeError,
        ),
        (
            FileJob(file_source=""),
            None,
            None,
            ValueError("`job.file_source` must be a non-empty string."),
            ValueError,
        ),
        (
            FileJob(file_source="s3://bucket/job.py"),
            [],
            None,
            ValueError("spark_conf must be a dictionary."),
            ValueError,
        ),
    ],
)
def test_submit_job_validation(
    job,
    spark_conf,
    options,
    backend_error,
    expected_error,
):
    """Test SparkClient submit_job validation."""

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock_backend:
        backend = mock_backend.return_value

        if backend_error is not None:
            backend.submit_job.side_effect = backend_error

        client = SparkClient()

        with pytest.raises(expected_error):
            client.submit_job(
                job=job,
                spark_conf=spark_conf,
                options=options,
            )


@pytest.mark.parametrize(
    "job,options",
    [
        (
            FileJob(file_source="s3://bucket/job.py"),
            None,
        ),
        (
            FileJob(file_source="s3://bucket/job.py"),
            [Labels({"team": "ml"})],
        ),
        (
            FuncJob(func=lambda: None),
            None,
        ),
    ],
)
def test_submit_job_success(job, options):
    """Test successful submit_job."""

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock_backend:
        backend = mock_backend.return_value

        backend.submit_job.return_value = SparkJob(
            name="spark-job-123",
            namespace="default",
        )

        client = SparkClient()

        name = client.submit_job(job=job, options=options)

        assert name == "spark-job-123"

        backend.submit_job.assert_called_once_with(
            job=job,
            num_executors=None,
            resources_per_executor=None,
            spark_conf=None,
            options=options,
        )


@pytest.mark.parametrize(
    "job,kwargs",
    [
        (
            FileJob(file_source="s3://bucket/job.py"),
            {},
        ),
        (
            FileJob(file_source="s3://bucket/job.py"),
            {
                "time_zone": "UTC",
                "concurrency_policy": ConcurrencyPolicy.FORBID,
                "suspend": True,
                "num_executors": 2,
                "resources_per_executor": {"cpu": "1", "memory": "2Gi"},
                "spark_conf": {"spark.sql.shuffle.partitions": "10"},
                "options": [Labels({"team": "ml"})],
            },
        ),
        (
            FuncJob(func=lambda: None),
            {},
        ),
    ],
)
def test_schedule_job_success(job, kwargs):
    """Test successful schedule_job."""

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock_backend:
        backend = mock_backend.return_value
        backend.schedule_job.return_value = ScheduledSparkJob(
            name="spark-job-123",
            namespace="default",
            schedule="0 2 * * *",
        )

        client = SparkClient()

        name = client.schedule_job(job=job, schedule="0 2 * * *", **kwargs)

        assert name == "spark-job-123"

        backend.schedule_job.assert_called_once_with(
            job=job,
            schedule="0 2 * * *",
            time_zone=kwargs.get("time_zone"),
            concurrency_policy=kwargs.get("concurrency_policy"),
            suspend=kwargs.get("suspend"),
            num_executors=kwargs.get("num_executors"),
            resources_per_executor=kwargs.get("resources_per_executor"),
            options=kwargs.get("options"),
            spark_conf=kwargs.get("spark_conf"),
        )


@pytest.mark.parametrize(
    "job,backend_error",
    [
        ("not-a-job", TypeError("job must be an instance of FileJob or FuncJob.")),
        (FileJob(file_source=""), ValueError("`job.file_source` must be a non-empty string.")),
    ],
)
def test_schedule_job_validation(job, backend_error):
    """Test schedule_job propagates validation errors from the backend."""

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock_backend:
        mock_backend.return_value.schedule_job.side_effect = backend_error

        client = SparkClient()

        with pytest.raises(type(backend_error)):
            client.schedule_job(job=job, schedule="0 2 * * *")


def test_scheduled_job_lifecycle_delegates_to_backend():
    """Test get, list and delete of scheduled jobs delegate to the backend."""

    with patch("kubeflow.spark.api.spark_client.KubernetesBackend") as mock_backend:
        backend = mock_backend.return_value
        scheduled_job = ScheduledSparkJob(
            name="nightly-etl",
            namespace="default",
            schedule="0 2 * * *",
            schedule_state="Scheduled",
        )
        backend.get_scheduled_job.return_value = scheduled_job
        backend.list_scheduled_jobs.return_value = [scheduled_job]

        client = SparkClient()

        assert client.get_scheduled_job("nightly-etl") == scheduled_job
        backend.get_scheduled_job.assert_called_once_with("nightly-etl")

        assert client.list_scheduled_jobs() == [scheduled_job]
        backend.list_scheduled_jobs.assert_called_once_with()

        client.delete_scheduled_job("nightly-etl")
        backend.delete_scheduled_job.assert_called_once_with("nightly-etl")

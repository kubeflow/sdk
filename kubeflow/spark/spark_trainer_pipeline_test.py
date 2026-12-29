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

"""Check the Spark-to-Trainer example without a cluster."""

from types import SimpleNamespace
from unittest.mock import patch

from examples.spark import spark_trainer_pipeline as example
import pytest

from kubeflow.test.common import FAILED, TestCase


def test_spark_endpoint_is_fixed_at_compile_time() -> None:
    root = example.spark_trainer_pipeline.pipeline_spec.root
    assert "spark_url" not in root.input_definitions.parameters
    endpoint = root.dag.tasks["summarize-trips"].inputs.parameters["spark_url"]
    assert endpoint.runtime_value.constant.string_value == example.SPARK_URL


def test_pipeline_wires_spark_output_to_uncached_training() -> None:
    dag = example.spark_trainer_pipeline.pipeline_spec.root.dag
    train = dag.tasks["train-duration-model"]
    samples = train.inputs.parameters["samples"].task_output_parameter
    assert samples.producer_task == "summarize-trips"
    assert not train.caching_options.enable_cache
    assert (
        dag.outputs.parameters["Output"].value_from_parameter.producer_subtask
        == "train-duration-model"
    )


def test_spark_to_trainer(capsys: pytest.CaptureFixture[str]) -> None:
    endpoint = "sc://spark:15002"
    with patch("kubeflow.spark.SparkClient") as spark_client:
        spark = spark_client.return_value.connect.return_value
        # Use a different line from the example to verify the fit uses its input.
        spark.sql.return_value.collect.return_value = [
            SimpleNamespace(km=1, minutes=7.0),
            SimpleNamespace(km=2, minutes=10.0),
        ]
        samples = example.summarize_trips.python_func(endpoint)
        spark_client.return_value.connect.assert_called_once_with(base_url=endpoint)
        spark.stop.assert_called_once_with()

    with patch("kubeflow.trainer.TrainerClient") as trainer_client:
        client = trainer_client.return_value
        client.train.return_value = "trip-job"
        assert example.train_duration_model.python_func(samples) == "trip-job"
        client.wait_for_job_status.assert_called_once_with(name="trip-job", timeout=600)
        trainer = client.train.call_args.kwargs["trainer"]
        trainer.func(**trainer.func_args)
        assert "4.00 + 3.00 * km" in capsys.readouterr().out


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name=name, expected_status=FAILED, config={"samples": samples})
        for name, samples in [
            ("one row", [[1, 7]]),
            ("too many rows", [[i, 7] for i in range(1, 22)]),
            ("short row", [[1, 7], [2]]),
            ("extra column", [[1, 7], [2, 9, 10]]),
            ("text", [[1, 7], [2, "9"]]),
            ("boolean", [[True, 7], [2, 9]]),
            ("infinity", [[1, 7], [2, float("inf")]]),
            ("NaN", [[1, float("nan")], [2, 9]]),
        ]
    ],
    ids=lambda case: case.name,
)
def test_invalid_samples_never_reach_trainer(test_case: TestCase) -> None:
    with patch("kubeflow.trainer.TrainerClient") as trainer_client:
        with pytest.raises(ValueError, match="samples"):
            example.train_duration_model.python_func(**test_case.config)
        trainer_client.assert_not_called()


def test_spark_failure_closes_session() -> None:
    with patch("kubeflow.spark.SparkClient") as spark_client:
        spark = spark_client.return_value.connect.return_value
        spark.sql.side_effect = RuntimeError("query failed")
        with pytest.raises(RuntimeError, match="query failed"):
            example.summarize_trips.python_func("sc://spark:15002")
        spark.stop.assert_called_once_with()


def test_empty_endpoint_does_not_provision_a_server() -> None:
    with patch("kubeflow.spark.SparkClient") as spark_client:
        with pytest.raises(ValueError, match="existing Spark Connect"):
            example.summarize_trips.python_func(" ")
        spark_client.assert_not_called()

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

"""Use Spark Connect to prepare features for a Kubeflow TrainJob."""

from kubeflow.pipelines import compiler, dsl

# Choose a trusted service before compiling so a run cannot redirect the Spark pod.
SPARK_URL = "sc://spark-connect.team-a.svc:15002"


@dsl.component(base_image="python:3.11", packages_to_install=["kubeflow[spark]==0.6.0"])
def summarize_trips(spark_url: str) -> list:
    """Compute mean trip times for 20 distances on an existing Spark server.

    Args:
        spark_url: Spark Connect endpoint reachable from the pipeline pod.

    Returns:
        Pairs of distance in kilometres and mean duration in minutes.

    Raises:
        ValueError: If the endpoint is empty.
    """
    from kubeflow.spark import SparkClient

    # Omitting base_url would provision a new server.
    if not spark_url.strip():
        raise ValueError("Supply an existing Spark Connect endpoint")

    spark = SparkClient().connect(base_url=spark_url)
    try:
        # Each distance occurs 500 times with delays from -2 to +2 minutes.
        # Only the 20 aggregated rows cross the pipeline step boundary.
        rows = spark.sql("""
            WITH trips AS (
                SELECT id % 20 + 1 AS km, (id DIV 20) % 5 - 2 AS delay
                FROM range(10000)
            )
            SELECT km, AVG(5 + 2 * km + delay) AS minutes
            FROM trips GROUP BY km ORDER BY km
        """).collect()
        return [[row.km, row.minutes] for row in rows]
    finally:
        spark.stop()


@dsl.component(base_image="python:3.11", packages_to_install=["kubeflow==0.6.0"])
def train_duration_model(samples: list) -> str:
    """Submit a CPU TrainJob and wait for it to finish.

    Args:
        samples: Distance and duration pairs from Spark.

    Returns:
        The completed TrainJob name for log inspection and cleanup.

    Raises:
        ValueError: If the samples are not 2 to 20 pairs of finite numbers.
        RuntimeError: If training fails.
        TimeoutError: If the job does not finish within ten minutes.
    """
    from math import isfinite

    from kubeflow.trainer import CustomTrainer, TrainerClient

    # Trainer builds the training command from func_args before fit runs.
    if not isinstance(samples, list) or not 2 <= len(samples) <= 20:
        raise ValueError("Expected 2 to 20 samples from Spark")
    for pair in samples:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(type(value) in (int, float) and isfinite(value) for value in pair)
        ):
            raise ValueError("Expected samples to be pairs of finite numbers")

    def fit(samples: list) -> None:
        # Trainer runs this function in a separate pod.
        from statistics import linear_regression

        distances, durations = zip(*samples, strict=True)
        slope, intercept = linear_regression(distances, durations)
        print(f"Predicted minutes = {intercept:.2f} + {slope:.2f} * km")

    client = TrainerClient()
    job = client.train(
        runtime="torch-distributed",
        trainer=CustomTrainer(
            func=fit, func_args={"samples": samples}, num_nodes=1, resources_per_node={"cpu": 1}
        ),
    )
    print(f"TrainJob: {job}", flush=True)
    client.wait_for_job_status(name=job, timeout=600)
    return job


@dsl.pipeline(name="spark-trainer-pipeline")
def spark_trainer_pipeline() -> str:
    """Train a trip duration model using Spark aggregates.

    Returns:
        The name of the completed TrainJob.
    """
    trips = summarize_trips(spark_url=SPARK_URL)
    # Each run should launch a new job even when the sample data is unchanged.
    training = train_duration_model(samples=trips.output).set_caching_options(False)
    return training.output


if __name__ == "__main__":
    compiler.Compiler().compile(spark_trainer_pipeline, package_path="spark_trainer_pipeline.yaml")

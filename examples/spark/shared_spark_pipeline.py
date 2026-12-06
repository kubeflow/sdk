#!/usr/bin/env python3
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

"""Compile a pipeline whose two components use one existing Spark Connect server."""

from kfp import compiler, dsl


@dsl.component(base_image="python:3.11-slim", packages_to_install=["kubeflow[spark]==0.5.0"])
def count_rows(server_url: str) -> int:
    """Count rows on the Spark Connect server at server_url."""
    from kubeflow.spark import SparkClient

    spark = SparkClient().connect(base_url=server_url)
    try:
        return spark.range(10).count()
    finally:
        spark.stop()


@dsl.component(base_image="python:3.11-slim", packages_to_install=["kubeflow[spark]==0.5.0"])
def sum_ids(server_url: str, row_count: int) -> int:
    """Sum the IDs from zero up to (but excluding) the row count from the first step."""
    from kubeflow.spark import SparkClient

    spark = SparkClient().connect(base_url=server_url)
    try:
        return spark.range(row_count).groupBy().sum("id").collect()[0][0]
    finally:
        spark.stop()


@dsl.pipeline(name="shared-spark-connect")
def shared_spark_connect(server_url: str) -> int:
    """Run two independent sessions on the server reachable at server_url."""
    count = count_rows(server_url=server_url)
    total = sum_ids(server_url=server_url, row_count=count.output)
    return total.output


if __name__ == "__main__":
    compiler.Compiler().compile(shared_spark_connect, "shared_spark_connect.yaml")

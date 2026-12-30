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

"""Public API for the Kubeflow Spark client and types. Import from kubeflow.spark."""

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.spark.api.spark_client import SparkClient
from kubeflow.spark.options import (
    Annotations,
    Dependencies,
    DynamicAllocation,
    Labels,
    Name,
    NodeSelector,
    Toleration,
)
from kubeflow.spark.types.types import (
    ConcurrencyPolicy,
    Driver,
    Executor,
    FileJob,
    FuncJob,
    ScheduledSparkJob,
    SparkConnectInfo,
    SparkConnectState,
    SparkJob,
    SparkJobStatus,
)

__all__ = [
    # Core API
    "SparkClient",
    # Types
    "ConcurrencyPolicy",
    "Driver",
    "Executor",
    "FileJob",
    "FuncJob",
    "ScheduledSparkJob",
    "SparkConnectInfo",
    "SparkConnectState",
    "SparkJob",
    "SparkJobStatus",
    # Options (KEP-107 extensibility pattern - callable pattern like trainer SDK)
    "Annotations",
    "Dependencies",
    "DynamicAllocation",
    "Labels",
    "Name",
    "NodeSelector",
    "Toleration",
    # Configuration
    "KubernetesBackendConfig",
]

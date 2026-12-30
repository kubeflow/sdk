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

"""Unit tests for Kubernetes Spark backend utilities."""

from datetime import datetime
import multiprocessing
from unittest.mock import Mock, patch

from kubeflow_spark_api import models
import pytest

from kubeflow.common import constants as common_constants
from kubeflow.spark.backends.kubernetes import constants
from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend
from kubeflow.spark.backends.kubernetes.utils import (
    _memory_kubernetes_to_spark,
    _resolve_driver_resources,
    _resolve_executor_resources,
    _resolve_gpu_resource,
    _validate_cpu_value,
    _validate_spark_conf,
    apply_options,
    build_service_url,
    build_spark_connect_cr,
    generate_job_name,
    generate_session_name,
    get_command_using_spark_func,
    get_func_job_init_container,
    get_spark_application_cr_from_file_job,
    get_spark_application_cr_from_func_job,
    get_spark_application_info_from_cr,
    get_spark_connect_info_from_cr,
    get_spark_job_driver_spec,
    get_spark_job_executor_spec,
    read_pod_logs,
    validate_spark_connect_url,
)
from kubeflow.spark.options import Dependencies, DynamicAllocation, Labels
from kubeflow.spark.types.types import (
    Driver,
    Executor,
    SparkConnectInfo,
    SparkConnectState,
    SparkJobStatus,
)
from kubeflow.test.common import FAILED, SUCCESS, TestCase

# --------------------------
# Fixtures
# --------------------------


@pytest.fixture
def minimal_spec():
    """Creates minimal SparkConnect spec."""
    return models.SparkV1alpha1SparkConnectSpec(
        sparkVersion=constants.DEFAULT_SPARK_VERSION,
        server=models.SparkV1alpha1ServerSpec(),
        executor=models.SparkV1alpha1ExecutorSpec(),
    )


@pytest.fixture
def spark_application_spec():
    """Create minimal SparkApplication spec."""
    return models.SparkV1beta2SparkApplicationSpec(
        spark_version=constants.DEFAULT_SPARK_VERSION,
        type="Python",
        mode="cluster",
        image=constants.DEFAULT_SPARK_IMAGE,
        main_application_file="s3://bucket/job.py",
        driver=models.SparkV1beta2DriverSpec(
            cores=1,
            memory="1g",
        ),
        executor=models.SparkV1beta2ExecutorSpec(
            cores=2,
            memory="2g",
            instances=5,
        ),
    )


@pytest.fixture
def mock_k8s_backend():
    """Create a mock KubernetesBackend."""
    backend = Mock(spec=KubernetesBackend)
    backend.__class__ = KubernetesBackend
    return backend


@pytest.fixture
def spark_connect_resource(minimal_spec):
    """Creates a minimal SparkConnect resource."""
    return models.SparkV1alpha1SparkConnect(
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name="test-session",
            namespace="default",
        ),
        spec=minimal_spec,
    )


# --------------------------
# Test Helpers
# --------------------------


def sample_function():
    """Simple function for testing."""
    print("hello")


def sample_function_with_args(name: str, age: int):
    """Function with arguments for testing."""
    print(name, age)


# --------------------------
# Tests
# --------------------------


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="Convert Gi to Spark g",
            config={"k8s_memory": "4Gi"},
            expected_output="4g",
        ),
        TestCase(
            name="Convert Mi to Spark m",
            config={"k8s_memory": "512Mi"},
            expected_output="512m",
        ),
        TestCase(
            name="Convert larger Gi value",
            config={"k8s_memory": "8Gi"},
            expected_output="8g",
        ),
        TestCase(
            name="Convert Ti to Spark t",
            config={"k8s_memory": "1Ti"},
            expected_output="1t",
        ),
        TestCase(
            name="Preserve lowercase g",
            config={"k8s_memory": "4g"},
            expected_output="4g",
        ),
        TestCase(
            name="Preserve lowercase m",
            config={"k8s_memory": "512m"},
            expected_output="512m",
        ),
        TestCase(
            name="Convert decimal M to MiB",
            config={"k8s_memory": "512M"},
            expected_output="488m",
        ),
        TestCase(
            name="Convert decimal G to MiB",
            config={"k8s_memory": "2G"},
            expected_output="1907m",
        ),
        TestCase(
            name="Convert larger decimal G to MiB",
            config={"k8s_memory": "4G"},
            expected_output="3814m",
        ),
        TestCase(
            name="Convert decimal T to MiB",
            config={"k8s_memory": "1T"},
            expected_output="953674m",
        ),
        TestCase(
            name="Convert decimal P to MiB",
            config={"k8s_memory": "1P"},
            expected_output="953674316m",
        ),
        TestCase(
            name="Convert decimal E to MiB",
            config={"k8s_memory": "1E"},
            expected_output="953674316406m",
        ),
        TestCase(
            name="Convert binary Ei to MiB",
            config={"k8s_memory": "1Ei"},
            expected_output="1099511627776m",
        ),
        TestCase(
            name="Lowercase k is decimal kilo",
            config={"k8s_memory": "512k"},
            expected_output="1m",
        ),
        TestCase(
            name="Uppercase K is Spark binary k",
            config={"k8s_memory": "512K"},
            expected_output="512k",
        ),
        TestCase(
            name="Convert fractional decimal G to MiB",
            config={"k8s_memory": "1.5G"},
            expected_output="1430m",
        ),
        TestCase(
            name="Convert fractional Gi to MiB rounding down",
            config={"k8s_memory": "1.3Gi"},
            expected_output="1331m",
        ),
        TestCase(
            name="Sub-MiB value rounds up to 1m",
            config={"k8s_memory": "500k"},
            expected_output="1m",
        ),
        TestCase(
            name="Uppercase GB is Spark binary",
            config={"k8s_memory": "1.5GB"},
            expected_output="1536m",
        ),
        TestCase(
            name="Mixed-case Gb is Spark binary",
            config={"k8s_memory": "1.5Gb"},
            expected_output="1536m",
        ),
        TestCase(
            name="Fractional MB rounds down to whole MiB",
            config={"k8s_memory": "1.5MB"},
            expected_output="1m",
        ),
        TestCase(
            name="Convert fractional Gi to Mi",
            config={"k8s_memory": "1.5Gi"},
            expected_output="1536m",
        ),
    ],
)
def test_memory_kubernetes_to_spark(test_case: TestCase) -> None:
    """Tests _memory_kubernetes_to_spark."""
    assert _memory_kubernetes_to_spark(test_case.config["k8s_memory"]) == test_case.expected_output


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="generate session name with prefix",
            expected_status=SUCCESS,
            expected_output="spark-connect-",
        ),
        TestCase(
            name="generate unique session names",
            expected_status=SUCCESS,
            expected_output=10,
        ),
    ],
)
def test_generate_session_name(test_case: TestCase) -> None:
    """Tests generate_session_name."""

    print("Executing test:", test_case.name)

    assert test_case.expected_status == SUCCESS

    if test_case.name == "generate session name with prefix":
        name = generate_session_name()

        assert name.startswith(test_case.expected_output)
        assert len(name) > len(test_case.expected_output)

    elif test_case.name == "generate unique session names":
        names = {generate_session_name() for _ in range(10)}

        assert len(names) == test_case.expected_output

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply label option",
            expected_status=SUCCESS,
            config={
                "options": [
                    Labels({"team": "ml"}),
                ],
            },
        ),
        TestCase(
            name="none options",
            expected_status=SUCCESS,
            config={
                "options": None,
            },
        ),
        TestCase(
            name="missing backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="backend instance is required",
            config={
                "options": [
                    Labels({"team": "ml"}),
                ],
                "backend": None,
            },
        ),
        TestCase(
            name="non callable option",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="Options must be callable",
            config={
                "options": ["not-a-callable"],
                "backend": "k8s",
            },
        ),
        TestCase(
            name="empty options",
            expected_status=SUCCESS,
            config={
                "options": [],
            },
        ),
    ],
)
def test_apply_options(
    test_case: TestCase,
    spark_connect_resource,
    mock_k8s_backend,
) -> None:
    """Tests apply_options."""

    print("Executing test:", test_case.name)

    backend = mock_k8s_backend if test_case.config.get("backend", "k8s") == "k8s" else None

    if test_case.expected_status == FAILED:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            apply_options(
                spark_connect_resource,
                test_case.config["options"],
                backend,
            )

        print("test execution complete")
        return

    apply_options(
        spark_connect_resource,
        test_case.config["options"],
        backend,
    )

    assert test_case.expected_status == SUCCESS

    if test_case.name == "apply label option":
        assert spark_connect_resource.metadata.labels["team"] == "ml"

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid spark conf",
            expected_status=SUCCESS,
            config={
                "spark_conf": {
                    "spark.executor.memory": "4g",
                    "spark.sql.shuffle.partitions": "200",
                },
            },
        ),
        TestCase(
            name="invalid spark conf key",
            expected_status=FAILED,
            config={
                "spark_conf": {
                    1: "4g",
                },
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid spark conf value",
            expected_status=FAILED,
            config={
                "spark_conf": {
                    "spark.executor.memory": 4,
                },
            },
            expected_error=ValueError,
        ),
    ],
)
def test_validate_spark_conf(test_case: TestCase) -> None:
    """Tests _validate_spark_conf."""

    print("Executing test:", test_case.name)

    try:
        _validate_spark_conf(
            test_case.config["spark_conf"],
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert isinstance(e, test_case.expected_error)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid spark connect url",
            expected_status=SUCCESS,
            config={"url": "sc://localhost:15002"},
            expected_output=True,
        ),
        TestCase(
            name="valid spark connect server url",
            expected_status=SUCCESS,
            config={"url": "sc://spark-server:15002"},
            expected_output=True,
        ),
        TestCase(
            name="invalid url scheme",
            expected_status=FAILED,
            config={"url": "http://localhost:15002"},
            expected_error=ValueError,
            expected_output="Invalid scheme",
        ),
        TestCase(
            name="missing port",
            expected_status=FAILED,
            config={"url": "sc://localhost"},
            expected_error=ValueError,
            expected_output="Port is required",
        ),
        TestCase(
            name="missing hostname",
            expected_status=FAILED,
            config={"url": "sc://:15002"},
            expected_error=ValueError,
            expected_output="Host is required",
        ),
        TestCase(
            name="missing hostname with malformed port",
            expected_status=FAILED,
            config={"url": "sc://:abc"},
            expected_error=ValueError,
            expected_output="Host is required",
        ),
    ],
)
def test_validate_spark_connect_url(test_case: TestCase) -> None:
    """Tests validate_spark_connect_url."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        assert validate_spark_connect_url(test_case.config["url"]) == test_case.expected_output
    else:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            validate_spark_connect_url(test_case.config["url"])

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="build service url from operator default service name",
            expected_status=SUCCESS,
            config={
                "info": SparkConnectInfo(
                    name="my-session",
                    namespace="spark",
                    state=SparkConnectState.READY,
                    service_name="my-session-server",
                ),
            },
            expected_output="sc://my-session-server.spark.svc:15002",
        ),
        TestCase(
            name="build service url from custom service name",
            expected_status=SUCCESS,
            config={
                "info": SparkConnectInfo(
                    name="my-session",
                    namespace="spark",
                    state=SparkConnectState.READY,
                    service_name="custom-endpoint",
                ),
            },
            expected_output="sc://custom-endpoint.spark.svc:15002",
        ),
        TestCase(
            name="build service url without service name raises",
            expected_status=FAILED,
            config={
                "info": SparkConnectInfo(
                    name="my-session",
                    namespace="default",
                    state=SparkConnectState.READY,
                ),
            },
            expected_error=RuntimeError,
            expected_output="not populated",
        ),
    ],
)
def test_build_service_url(test_case: TestCase) -> None:
    """Tests build_service_url."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        assert build_service_url(test_case.config["info"]) == test_case.expected_output
    else:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            build_service_url(test_case.config["info"])

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="minimal spark connect cr",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="spark connect cr with num executors",
            expected_status=SUCCESS,
            config={
                "num_executors": 3,
            },
        ),
        TestCase(
            name="spark connect cr with executor resources",
            expected_status=SUCCESS,
            config={
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
            },
        ),
        TestCase(
            name="spark connect cr with spark conf",
            expected_status=SUCCESS,
            config={
                "spark_conf": {
                    "spark.sql.adaptive.enabled": "true",
                    "spark.jars": "local:///opt/spark/jars/my.jar",
                },
            },
        ),
        TestCase(
            name="spark conf overrides grpc binding address",
            expected_status=SUCCESS,
            config={
                "spark_conf": {
                    "spark.connect.grpc.binding.address": "127.0.0.1",
                },
            },
        ),
        TestCase(
            name="spark connect cr with driver image",
            expected_status=SUCCESS,
            config={
                "driver": Driver(image="custom-spark:v1"),
            },
        ),
        TestCase(
            name="spark connect cr with driver resources",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={
                        "cpu": "2",
                        "memory": "2Gi",
                    },
                ),
            },
        ),
        TestCase(
            name="spark connect cr with fractional driver cpu",
            expected_status=SUCCESS,
            config={
                "driver": Driver(resources={"cpu": "500m"}),
            },
        ),
        TestCase(
            name="spark connect cr with fractional executor cpu",
            expected_status=SUCCESS,
            config={
                "resources_per_executor": {"cpu": "0.5"},
            },
        ),
        TestCase(
            name="spark connect cr with service account",
            expected_status=SUCCESS,
            config={
                "driver": Driver(service_account="spark-sa"),
            },
        ),
        TestCase(
            name="spark connect cr with driver java options",
            expected_status=SUCCESS,
            config={
                "driver": Driver(java_options="-Xmx4g -XX:+UseG1GC"),
            },
        ),
        TestCase(
            name="spark connect cr with executor java options",
            expected_status=SUCCESS,
            config={
                "executor": Executor(java_options="-Xmx8g -XX:+UseG1GC"),
            },
        ),
        TestCase(
            name="spark connect cr with driver and executor java options",
            expected_status=SUCCESS,
            config={
                "driver": Driver(java_options="-Xmx4g"),
                "executor": Executor(java_options="-Xmx8g"),
            },
        ),
        TestCase(
            name="spark conf overrides driver and executor java options",
            expected_status=SUCCESS,
            config={
                "driver": Driver(java_options="-Xmx4g"),
                "executor": Executor(java_options="-Xmx8g"),
                "spark_conf": {
                    "spark.driver.extraJavaOptions": "-Xmx2g",
                    "spark.executor.extraJavaOptions": "-Xmx6g",
                },
            },
        ),
        TestCase(
            name="spark connect cr ignores empty java options",
            expected_status=SUCCESS,
            config={
                "driver": Driver(java_options=""),
                "executor": Executor(java_options=""),
            },
        ),
        TestCase(
            name="spark connect cr with driver and executor gpu resources",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={"cpu": "2", "memory": "4Gi", "nvidia.com/gpu": "1"},
                ),
                "executor": Executor(
                    num_instances=2,
                    resources_per_executor={"cpu": "4", "memory": "8Gi", "amd.com/gpu": 2},
                ),
            },
        ),
        TestCase(
            name="spark connect cr rejects unsupported driver resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'ephemeral-storage'",
            config={
                "driver": Driver(resources={"ephemeral-storage": "10Gi"}),
            },
        ),
        TestCase(
            name="spark connect cr rejects unsupported executor resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'example.com/fpga'",
            config={
                "executor": Executor(resources_per_executor={"example.com/fpga": "1"}),
            },
        ),
        TestCase(
            name="spark connect cr with executor config",
            expected_status=SUCCESS,
            config={
                "executor": Executor(
                    num_instances=5,
                    resources_per_executor={
                        "cpu": "4",
                        "memory": "8Gi",
                    },
                ),
            },
        ),
        TestCase(
            name="spark connect cr with app name",
            expected_status=SUCCESS,
            config={
                "spark_conf": {
                    "spark.app.name": "my-spark-app",
                },
            },
        ),
        TestCase(
            name="executor config overrides num executors",
            expected_status=SUCCESS,
            config={
                "num_executors": 5,
                "executor": Executor(
                    num_instances=10,
                ),
            },
        ),
        TestCase(
            name="executor config overrides executor resources",
            expected_status=SUCCESS,
            config={
                "resources_per_executor": {
                    "cpu": "4",
                    "memory": "8Gi",
                },
                "executor": Executor(
                    resources_per_executor={
                        "cpu": "8",
                        "memory": "16Gi",
                    },
                ),
            },
        ),
        TestCase(
            name="kep107 level2 simple mode",
            expected_status=SUCCESS,
            config={
                "num_executors": 5,
                "resources_per_executor": {
                    "cpu": "5",
                    "memory": "10Gi",
                },
            },
        ),
        TestCase(
            name="spark connect cr with options",
            expected_status=SUCCESS,
            config={
                "options": [
                    Labels({"team": "ml"}),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with dependencies option",
            expected_status=SUCCESS,
            config={
                "options": [
                    Dependencies(
                        jars=["local:///opt/spark/jars/my-plugin.jar"],
                        packages=["org.postgresql:postgresql:42.7.4"],
                    ),
                ],
            },
        ),
        TestCase(
            name="spark connect cr without dynamic allocation",
            expected_status=SUCCESS,
            config={
                "num_executors": 5,
            },
        ),
        TestCase(
            name="spark connect cr with dynamic allocation",
            expected_status=SUCCESS,
            config={
                "options": [
                    DynamicAllocation(max_executors=20),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with dynamic allocation min max and initial executors",
            expected_status=SUCCESS,
            config={
                "options": [
                    DynamicAllocation(
                        max_executors=50,
                        min_executors=1,
                        initial_executors=2,
                        shuffle_tracking_enabled=True,
                        shuffle_tracking_timeout=60000,
                    ),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with dynamic allocation keeps num executors",
            expected_status=SUCCESS,
            config={
                "num_executors": 5,
                "options": [
                    DynamicAllocation(max_executors=20, min_executors=1),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with dynamic allocation keeps executor num instances",
            expected_status=SUCCESS,
            config={
                "executor": Executor(num_instances=4),
                "options": [
                    DynamicAllocation(max_executors=20),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with num executors greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"Executor instances \(5\) cannot be greater than max_executors \(3\)",
            config={
                "num_executors": 5,
                "options": [
                    DynamicAllocation(max_executors=3),
                ],
            },
        ),
        TestCase(
            name="spark connect cr with executor num instances greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"Executor instances \(4\) cannot be greater than max_executors \(2\)",
            config={
                "executor": Executor(num_instances=4),
                "options": [
                    DynamicAllocation(max_executors=2),
                ],
            },
        ),
        TestCase(
            name="kep107 level3 advanced mode",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={
                        "cpu": "4",
                        "memory": "8Gi",
                    },
                    service_account="spark-driver-prod",
                ),
                "executor": Executor(
                    num_instances=20,
                    resources_per_executor={
                        "cpu": "8",
                        "memory": "32Gi",
                    },
                ),
            },
        ),
    ],
)
def test_build_spark_connect_cr(test_case: TestCase, mock_k8s_backend) -> None:
    """Tests build_spark_connect_cr."""
    print("Executing test:", test_case.name)

    config = dict(test_case.config)

    if "options" in config:
        config["backend"] = mock_k8s_backend

    if test_case.expected_status == FAILED:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            build_spark_connect_cr(
                name="test-session",
                namespace="default",
                **config,
            )

        print("test execution complete")
        return

    spark_connect = build_spark_connect_cr(
        name="test-session",
        namespace="default",
        **config,
    )

    assert test_case.expected_status == SUCCESS

    if test_case.name == "minimal spark connect cr":
        assert (
            spark_connect.api_version
            == f"{constants.SPARK_CONNECT_GROUP}/{constants.SPARK_CONNECT_VERSION}"
        )
        assert spark_connect.kind == constants.SPARK_CONNECT_KIND
        assert spark_connect.metadata.name == "test-session"
        assert spark_connect.metadata.namespace == "default"
        assert spark_connect.spec.spark_version == constants.DEFAULT_SPARK_VERSION
        assert spark_connect.spec.executor.instances == constants.DEFAULT_NUM_EXECUTORS
        assert spark_connect.spec.executor.cores == constants.DEFAULT_EXECUTOR_CPU
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "1"
        assert spark_connect.spec.executor.core_limit.actual_instance == "1"
        assert spark_connect.spec.executor.memory == "512m"
        assert spark_connect.spec.server.cores is None
        assert spark_connect.spec.server.core_request is not None
        assert spark_connect.spec.server.core_limit is not None
        assert spark_connect.spec.server.core_request.actual_instance == "1"
        assert spark_connect.spec.server.core_limit.actual_instance == "1"
        assert spark_connect.spec.server.memory == "512m"
        assert spark_connect.spec.spark_conf["spark.connect.grpc.binding.address"] == "0.0.0.0"
        assert "spark.jars" not in spark_connect.spec.spark_conf
        assert spark_connect.spec.deps is None

    elif test_case.name == "spark connect cr with num executors":
        assert spark_connect.spec.executor.instances == 3

    elif test_case.name == "spark connect cr with executor resources":
        assert spark_connect.spec.executor.cores == 2
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "2"
        assert spark_connect.spec.executor.core_limit.actual_instance == "2"
        assert spark_connect.spec.executor.memory == "4g"
        assert spark_connect.spec.server.core_request.actual_instance == "1"
        assert spark_connect.spec.server.core_limit.actual_instance == "1"

    elif test_case.name == "spark connect cr with spark conf":
        assert spark_connect.spec.spark_conf["spark.jars"] == "local:///opt/spark/jars/my.jar"
        assert spark_connect.spec.spark_conf["spark.sql.adaptive.enabled"] == "true"

    elif test_case.name == "spark conf overrides grpc binding address":
        assert spark_connect.spec.spark_conf["spark.connect.grpc.binding.address"] == "127.0.0.1"

    elif test_case.name == "spark connect cr with driver image":
        assert spark_connect.spec.image == "custom-spark:v1"

    elif test_case.name == "spark connect cr with driver resources":
        assert spark_connect.spec.server.cores is None
        assert spark_connect.spec.server.core_request is not None
        assert spark_connect.spec.server.core_limit is not None
        assert spark_connect.spec.server.core_request.actual_instance == "2"
        assert spark_connect.spec.server.core_limit.actual_instance == "2"
        assert spark_connect.spec.server.memory == "2g"
        assert spark_connect.spec.executor.core_request.actual_instance == "1"
        assert spark_connect.spec.executor.core_limit.actual_instance == "1"

    elif test_case.name == "spark connect cr with fractional driver cpu":
        assert spark_connect.spec.server.cores is None
        assert spark_connect.spec.server.core_request is not None
        assert spark_connect.spec.server.core_limit is not None
        assert spark_connect.spec.server.core_request.actual_instance == "500m"
        assert spark_connect.spec.server.core_limit.actual_instance == "500m"

    elif test_case.name == "spark connect cr with fractional executor cpu":
        assert spark_connect.spec.executor.cores == 1
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "0.5"
        assert spark_connect.spec.executor.core_limit.actual_instance == "0.5"

    elif test_case.name == "spark connect cr with service account":
        assert spark_connect.spec.server.template.spec.service_account_name == "spark-sa"

    elif test_case.name == "spark connect cr with driver java options":
        assert (
            spark_connect.spec.spark_conf["spark.driver.extraJavaOptions"] == "-Xmx4g -XX:+UseG1GC"
        )
        assert "spark.executor.extraJavaOptions" not in spark_connect.spec.spark_conf

    elif test_case.name == "spark connect cr with executor java options":
        assert (
            spark_connect.spec.spark_conf["spark.executor.extraJavaOptions"]
            == "-Xmx8g -XX:+UseG1GC"
        )
        assert "spark.driver.extraJavaOptions" not in spark_connect.spec.spark_conf

    elif test_case.name == "spark connect cr with driver and executor java options":
        assert spark_connect.spec.spark_conf["spark.driver.extraJavaOptions"] == "-Xmx4g"
        assert spark_connect.spec.spark_conf["spark.executor.extraJavaOptions"] == "-Xmx8g"

    elif test_case.name == "spark conf overrides driver and executor java options":
        assert spark_connect.spec.spark_conf["spark.driver.extraJavaOptions"] == "-Xmx2g"
        assert spark_connect.spec.spark_conf["spark.executor.extraJavaOptions"] == "-Xmx6g"

    elif test_case.name == "spark connect cr ignores empty java options":
        assert "spark.driver.extraJavaOptions" not in spark_connect.spec.spark_conf
        assert "spark.executor.extraJavaOptions" not in spark_connect.spec.spark_conf

    elif test_case.name == "spark connect cr with driver and executor gpu resources":
        assert spark_connect.spec.server.gpu is not None
        assert spark_connect.spec.server.gpu.name == "nvidia.com/gpu"
        assert spark_connect.spec.server.gpu.quantity == 1
        assert spark_connect.spec.executor.gpu is not None
        assert spark_connect.spec.executor.gpu.name == "amd.com/gpu"
        assert spark_connect.spec.executor.gpu.quantity == 2

    elif test_case.name == "spark connect cr with executor config":
        assert spark_connect.spec.executor.instances == 5
        assert spark_connect.spec.executor.cores == 4
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "4"
        assert spark_connect.spec.executor.core_limit.actual_instance == "4"
        assert spark_connect.spec.executor.memory == "8g"

    elif test_case.name == "spark connect cr with app name":
        assert spark_connect.spec.spark_conf["spark.app.name"] == "my-spark-app"

    elif test_case.name == "executor config overrides num executors":
        assert spark_connect.spec.executor.instances == 10

    elif test_case.name == "executor config overrides executor resources":
        assert spark_connect.spec.executor.cores == 8
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "8"
        assert spark_connect.spec.executor.core_limit.actual_instance == "8"
        assert spark_connect.spec.executor.memory == "16g"

    elif test_case.name == "kep107 level2 simple mode":
        assert spark_connect.spec.executor.instances == 5
        assert spark_connect.spec.executor.cores == 5
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "5"
        assert spark_connect.spec.executor.core_limit.actual_instance == "5"
        assert spark_connect.spec.executor.memory == "10g"

    elif test_case.name == "kep107 level3 advanced mode":
        assert spark_connect.spec.server.cores is None
        assert spark_connect.spec.server.core_request is not None
        assert spark_connect.spec.server.core_limit is not None
        assert spark_connect.spec.server.core_request.actual_instance == "4"
        assert spark_connect.spec.server.core_limit.actual_instance == "4"
        assert spark_connect.spec.server.memory == "8g"
        assert spark_connect.spec.server.template.spec.service_account_name == "spark-driver-prod"
        assert spark_connect.spec.executor.instances == 20
        assert spark_connect.spec.executor.cores == 8
        assert spark_connect.spec.executor.core_request is not None
        assert spark_connect.spec.executor.core_limit is not None
        assert spark_connect.spec.executor.core_request.actual_instance == "8"
        assert spark_connect.spec.executor.core_limit.actual_instance == "8"
        assert spark_connect.spec.executor.memory == "32g"

    elif test_case.name == "spark connect cr with options":
        assert spark_connect.metadata.labels["team"] == "ml"

    elif test_case.name == "spark connect cr with dependencies option":
        assert spark_connect.spec.deps.jars == ["local:///opt/spark/jars/my-plugin.jar"]
        assert spark_connect.spec.deps.packages == ["org.postgresql:postgresql:42.7.4"]
        assert "spark.jars" not in spark_connect.spec.spark_conf
        assert spark_connect.to_dict()["spec"]["deps"] == {
            "jars": ["local:///opt/spark/jars/my-plugin.jar"],
            "packages": ["org.postgresql:postgresql:42.7.4"],
        }

    elif test_case.name == "spark connect cr without dynamic allocation":
        assert spark_connect.spec.dynamic_allocation is None
        assert spark_connect.spec.executor.instances == 5

    elif test_case.name == "spark connect cr with dynamic allocation":
        assert spark_connect.spec.dynamic_allocation.enabled is True
        assert spark_connect.spec.dynamic_allocation.max_executors == 20
        assert spark_connect.spec.dynamic_allocation.min_executors is None
        assert spark_connect.spec.dynamic_allocation.initial_executors is None
        assert spark_connect.spec.executor.instances == constants.DEFAULT_NUM_EXECUTORS

    elif test_case.name == "spark connect cr with dynamic allocation min max and initial executors":
        assert spark_connect.spec.dynamic_allocation.enabled is True
        assert spark_connect.spec.dynamic_allocation.max_executors == 50
        assert spark_connect.spec.dynamic_allocation.min_executors == 1
        assert spark_connect.spec.dynamic_allocation.initial_executors == 2
        assert spark_connect.spec.dynamic_allocation.shuffle_tracking_enabled is True
        assert spark_connect.spec.dynamic_allocation.shuffle_tracking_timeout == 60000

    elif test_case.name == "spark connect cr with dynamic allocation keeps num executors":
        assert spark_connect.spec.dynamic_allocation.enabled is True
        assert spark_connect.spec.dynamic_allocation.min_executors == 1
        assert spark_connect.spec.dynamic_allocation.max_executors == 20
        assert spark_connect.spec.executor.instances == 5

    elif test_case.name == "spark connect cr with dynamic allocation keeps executor num instances":
        assert spark_connect.spec.dynamic_allocation.enabled is True
        assert spark_connect.spec.executor.instances == 4

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="ready status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "my-session",
                    "namespace": "default",
                    "creationTimestamp": "2025-01-12T10:30:00Z",
                },
                "status": models.SparkV1alpha1SparkConnectStatus(
                    state="Ready",
                    server=models.SparkV1alpha1SparkConnectServerStatus(
                        podName="my-session-server-0",
                        podIp="10.0.0.5",
                        serviceName="my-session-svc",
                    ),
                ),
            },
        ),
        TestCase(
            name="provisioning status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "new-session",
                    "namespace": "spark",
                },
                "status": models.SparkV1alpha1SparkConnectStatus(
                    state="Provisioning",
                ),
            },
        ),
        TestCase(
            name="failed status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "failed-session",
                    "namespace": "default",
                },
                "status": models.SparkV1alpha1SparkConnectStatus(
                    state="Failed",
                ),
            },
        ),
        TestCase(
            name="running status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "run-session",
                    "namespace": "default",
                },
                "status": models.SparkV1alpha1SparkConnectStatus(
                    state="Running",
                    server=models.SparkV1alpha1SparkConnectServerStatus(
                        podName="run-session-server",
                        serviceName="run-session-svc",
                    ),
                ),
            },
        ),
        TestCase(
            name="empty status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "new-session",
                    "namespace": "default",
                },
            },
        ),
        TestCase(
            name="unknown status",
            expected_status=SUCCESS,
            config={
                "metadata": {
                    "name": "unknown-session",
                    "namespace": "default",
                },
                "status": models.SparkV1alpha1SparkConnectStatus(
                    state="InvalidOrUnknownState",
                ),
            },
        ),
        TestCase(
            name="missing name",
            expected_status=FAILED,
            config={
                "metadata": {
                    "namespace": "default",
                },
            },
            expected_error=ValueError,
            expected_output="SparkConnect CR is invalid",
        ),
    ],
)
def test_get_spark_connect_info_from_cr(
    test_case: TestCase,
    minimal_spec,
) -> None:
    """Tests get_spark_connect_info_from_cr."""

    print("Executing test:", test_case.name)

    spark_connect_cr = models.SparkV1alpha1SparkConnect(
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            **test_case.config["metadata"],
        ),
        spec=minimal_spec,
        status=test_case.config.get("status"),
    )

    if test_case.expected_status == SUCCESS:
        info = get_spark_connect_info_from_cr(spark_connect_cr)

        if test_case.name == "ready status":
            assert info.name == "my-session"
            assert info.namespace == "default"
            assert info.state == SparkConnectState.READY
            assert info.driver_pod_name == "my-session-server-0"
            assert info.pod_ip == "10.0.0.5"
            assert info.service_name == "my-session-svc"
            assert info.creation_timestamp is not None

        elif test_case.name == "empty status":
            assert info.state == SparkConnectState.PROVISIONING
            assert info.driver_pod_name is None

        elif test_case.name == "failed status":
            assert info.state == SparkConnectState.FAILED

        elif test_case.name == "running status":
            assert info.state == common_constants.UNKNOWN
            assert info.service_name == "run-session-svc"
        elif test_case.name == "provisioning status":
            assert info.name == "new-session"
            assert info.namespace == "spark"
            assert info.state == SparkConnectState.PROVISIONING

        elif test_case.name == "unknown status":
            assert info.state == common_constants.UNKNOWN

    else:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            get_spark_connect_info_from_cr(spark_connect_cr)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="generate unique job name",
            expected_status=SUCCESS,
            expected_output="spark-job-",
        ),
        TestCase(
            name="generate different job names",
            expected_status=SUCCESS,
            expected_output=10,
        ),
    ],
)
def test_generate_job_name(test_case: TestCase) -> None:
    """Tests generate_job_name."""

    print("Executing test:", test_case.name)

    assert test_case.expected_status == SUCCESS

    if test_case.name == "generate unique job name":
        name = generate_job_name()

        assert name.startswith(test_case.expected_output)
        assert len(name) > len(test_case.expected_output)

    elif test_case.name == "generate different job names":
        names = {generate_job_name() for _ in range(10)}

        assert len(names) == test_case.expected_output

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid cpu values",
            expected_status=SUCCESS,
            config={
                "cases": [
                    ("1", 1),
                    ("4", 4),
                    ("1.5", 2),
                    ("500m", 1),
                    ("1500m", 2),
                    ("2500m", 3),
                    (" 1500m ", 2),
                    (2, 2),
                    (16, 16),
                ],
            },
        ),
        TestCase(
            name="invalid cpu values",
            expected_status=FAILED,
            config={
                "cases": [
                    None,
                    "",
                    " ",
                    "abc",
                    "50O0m",
                    "0",
                    "-1",
                    "-500m",
                    "1.5m",
                    "nan",
                    "inf",
                    0,
                    -1,
                    2048,
                ],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid cpu types",
            expected_status=FAILED,
            config={
                "cases": [
                    True,
                    False,
                    [1],
                    {"cpu": 1},
                ],
            },
            expected_error=ValueError,
        ),
    ],
)
def test_validate_cpu_value(test_case: TestCase) -> None:
    """Tests _validate_cpu_value."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        for cpu, expected in test_case.config["cases"]:
            assert _validate_cpu_value(cpu) == expected

    else:
        for cpu in test_case.config["cases"]:
            with pytest.raises(test_case.expected_error):
                _validate_cpu_value(cpu)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default driver resources",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="custom driver resources",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={
                        "cpu": "2",
                        "memory": "4Gi",
                    },
                ),
            },
        ),
        TestCase(
            name="fractional driver memory",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={
                        "cpu": "2",
                        "memory": "1.5Gi",
                    },
                ),
            },
        ),
    ],
)
def test_resolve_driver_resources(test_case: TestCase) -> None:
    """Tests _resolve_driver_resources."""

    print("Executing test:", test_case.name)

    cpu, memory = _resolve_driver_resources(
        test_case.config.get("driver"),
    )

    assert test_case.expected_status == SUCCESS

    if test_case.name == "default driver resources":
        assert cpu == str(constants.DEFAULT_DRIVER_CPU)
        assert memory == _memory_kubernetes_to_spark(
            constants.DEFAULT_DRIVER_MEMORY,
        )

    elif test_case.name == "custom driver resources":
        assert cpu == "2"
        assert memory == "4g"

    elif test_case.name == "fractional driver memory":
        assert cpu == "2"
        assert memory == "1536m"

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default executor resources",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="simple executor parameters",
            expected_status=SUCCESS,
            config={
                "num_executors": 3,
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
            },
        ),
        TestCase(
            name="executor configuration precedence",
            expected_status=SUCCESS,
            config={
                "executor": Executor(
                    num_instances=5,
                    resources_per_executor={
                        "cpu": "8",
                        "memory": "16Gi",
                    },
                ),
                "num_executors": 2,
                "resources_per_executor": {
                    "cpu": "4",
                    "memory": "8Gi",
                },
            },
        ),
        TestCase(
            name="fractional executor memory",
            expected_status=SUCCESS,
            config={
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "1.5Gi",
                },
            },
        ),
    ],
)
def test_resolve_executor_resources(test_case: TestCase) -> None:
    """Tests _resolve_executor_resources."""

    print("Executing test:", test_case.name)

    instances, cpu, memory = _resolve_executor_resources(
        executor=test_case.config.get("executor"),
        num_executors=test_case.config.get("num_executors"),
        resources_per_executor=test_case.config.get("resources_per_executor"),
    )

    assert test_case.expected_status == SUCCESS

    if test_case.name == "default executor resources":
        assert instances == constants.DEFAULT_NUM_EXECUTORS
        assert cpu == str(constants.DEFAULT_EXECUTOR_CPU)
        assert memory == _memory_kubernetes_to_spark(
            constants.DEFAULT_EXECUTOR_MEMORY,
        )

    elif test_case.name == "simple executor parameters":
        assert instances == 3
        assert cpu == "2"
        assert memory == "4g"

    elif test_case.name == "executor configuration precedence":
        assert instances == 5
        assert cpu == "8"
        assert memory == "16g"

    elif test_case.name == "fractional executor memory":
        assert instances == constants.DEFAULT_NUM_EXECUTORS
        assert cpu == "2"
        assert memory == "1536m"

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="read logs",
            expected_status=SUCCESS,
            config={
                "follow": False,
            },
            expected_output=[
                "log line 1",
                "log line 2",
            ],
        ),
        TestCase(
            name="follow logs",
            expected_status=SUCCESS,
            config={
                "follow": True,
            },
            expected_output=[
                "log line 1",
                "log line 2",
            ],
        ),
        TestCase(
            name="timeout",
            expected_status=FAILED,
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error",
            expected_status=FAILED,
            expected_error=RuntimeError,
        ),
    ],
)
def test_read_pod_logs(test_case: TestCase) -> None:
    """Tests read_pod_logs."""

    print("Executing test:", test_case.name)

    core_api = Mock()
    thread = Mock()

    if test_case.name == "read logs":
        thread.get.return_value = "log line 1\nlog line 2"

    elif test_case.name == "follow logs":
        stream = Mock()
        stream.stream.return_value = iter(
            [
                b"log line 1\n",
                b"log line 2\n",
            ]
        )
        thread.get.return_value = stream

    elif test_case.name == "timeout":
        thread.get.side_effect = multiprocessing.TimeoutError()

    elif test_case.name == "runtime error":
        thread.get.side_effect = RuntimeError()

    core_api.read_namespaced_pod_log.return_value = thread

    if test_case.expected_status == SUCCESS:
        logs = list(
            read_pod_logs(
                core_api=core_api,
                namespace="default",
                pod_name="driver-pod",
                follow=test_case.config["follow"],
            )
        )

        assert logs == test_case.expected_output

        if test_case.name == "read logs":
            core_api.read_namespaced_pod_log.assert_called_once_with(
                name="driver-pod",
                namespace="default",
                async_req=True,
            )

        elif test_case.name == "follow logs":
            core_api.read_namespaced_pod_log.assert_called_once_with(
                name="driver-pod",
                namespace="default",
                follow=True,
                _preload_content=False,
                async_req=True,
            )

    else:
        with pytest.raises(test_case.expected_error):
            list(
                read_pod_logs(
                    core_api=core_api,
                    namespace="default",
                    pod_name="driver-pod",
                )
            )

    print("test execution complete")


@pytest.mark.parametrize(
    "resources, expected",
    [
        (None, None),
        ({}, None),
        ({"cpu": "2", "memory": "4Gi"}, None),
        ({"nvidia.com/gpu": "1"}, ("nvidia.com/gpu", 1)),
        ({"cpu": "2", "memory": "4Gi", "amd.com/gpu": 2}, ("amd.com/gpu", 2)),
        ({"nvidia.com/gpu": " 3 "}, ("nvidia.com/gpu", 3)),
    ],
)
def test_resolve_gpu_resource_valid(resources, expected) -> None:
    """Tests _resolve_gpu_resource for valid resource dicts."""
    assert _resolve_gpu_resource(resources) == expected


@pytest.mark.parametrize(
    "resources, expected_match",
    [
        ({"ephemeral-storage": "10Gi"}, "Unsupported resource key 'ephemeral-storage'"),
        ({"/gpu": "1"}, "Unsupported resource key '/gpu'"),
        ({"gpu": "1"}, "Unsupported resource key 'gpu'"),
        ({"nvidia.com/mig-1g.5gb": "1"}, "Unsupported resource key 'nvidia.com/mig-1g.5gb'"),
        ({123: "1"}, "Unsupported resource key 123"),
        ({"nvidia.com/gpu": "1", "amd.com/gpu": "1"}, "Multiple GPU resources are not supported"),
        ({"nvidia.com/gpu": None}, "quantity cannot be None"),
        ({"nvidia.com/gpu": True}, "type 'bool'"),
        ({"nvidia.com/gpu": 0}, "positive integer"),
        ({"nvidia.com/gpu": -1}, "positive integer"),
        ({"nvidia.com/gpu": "0"}, "positive integer"),
        ({"nvidia.com/gpu": "-2"}, "positive integer"),
        ({"nvidia.com/gpu": "1.5"}, "positive integer"),
        ({"nvidia.com/gpu": "1_000"}, "positive integer"),
        ({"nvidia.com/gpu": "abc"}, "positive integer"),
        ({"nvidia.com/gpu": ""}, "positive integer"),
        ({"nvidia.com/gpu": 1.5}, "type 'float'"),
    ],
)
def test_resolve_gpu_resource_invalid(resources, expected_match) -> None:
    """Tests _resolve_gpu_resource rejects unsupported keys and invalid quantities."""
    with pytest.raises(ValueError, match=expected_match):
        _resolve_gpu_resource(resources)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default spark job driver spec leaves service account unset",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="driver spec with resources java options and service account",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={"cpu": "2", "memory": "4Gi"},
                    java_options="-Xmx3g -XX:+UseG1GC",
                    service_account="spark-driver-sa",
                ),
            },
        ),
        TestCase(
            name="driver spec treats empty java options and service account as unset",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    java_options="",
                    service_account="",
                ),
            },
        ),
        TestCase(
            name="driver spec with gpu resource",
            expected_status=SUCCESS,
            config={
                "driver": Driver(
                    resources={"cpu": "2", "memory": "4Gi", "nvidia.com/gpu": "1"},
                ),
            },
        ),
        TestCase(
            name="driver spec rejects unsupported resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'ephemeral-storage'",
            config={
                "driver": Driver(
                    resources={"cpu": "2", "ephemeral-storage": "10Gi"},
                ),
            },
        ),
    ],
)
def test_get_spark_job_driver_spec(test_case: TestCase) -> None:
    """Tests get_spark_job_driver_spec."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            get_spark_job_driver_spec(test_case.config.get("driver"))
        print("test execution complete")
        return

    spec = get_spark_job_driver_spec(test_case.config.get("driver"))

    assert test_case.expected_status == SUCCESS

    assert spec.cores is None
    if test_case.name == "driver spec with resources java options and service account":
        assert spec.core_request == "2"
        assert spec.core_limit == "2"
        assert spec.memory == "4g"
        assert spec.gpu is None
        assert spec.java_options == "-Xmx3g -XX:+UseG1GC"
        assert spec.service_account == "spark-driver-sa"
    elif test_case.name == "driver spec with gpu resource":
        assert spec.core_request == "2"
        assert spec.core_limit == "2"
        assert spec.memory == "4g"
        assert spec.gpu is not None
        assert spec.gpu.name == "nvidia.com/gpu"
        assert spec.gpu.quantity == 1
    else:
        assert spec.core_request == str(constants.DEFAULT_DRIVER_CPU)
        assert spec.core_limit == str(constants.DEFAULT_DRIVER_CPU)
        assert spec.memory == _memory_kubernetes_to_spark(
            constants.DEFAULT_DRIVER_MEMORY,
        )
        assert spec.gpu is None
        assert spec.java_options is None
        assert spec.service_account is None

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="build function job init container",
            expected_status=SUCCESS,
            config={
                "command": [
                    "bash",
                    "-c",
                    "printf 'print(\"hello\")' > /opt/spark/app/main.py",
                ],
            },
        ),
        TestCase(
            name="build function job init container with custom image",
            expected_status=SUCCESS,
            config={
                "command": [
                    "bash",
                    "-c",
                    "printf 'print(\"hello\")' > /opt/spark/app/main.py",
                ],
                "image": "registry.example.com/spark:custom",
            },
        ),
    ],
)
def test_get_func_job_init_container(test_case: TestCase) -> None:
    """Tests get_func_job_init_container."""

    print("Executing test:", test_case.name)

    if "image" in test_case.config:
        container = get_func_job_init_container(
            test_case.config["command"],
            image=test_case.config["image"],
        )
        expected_image = test_case.config["image"]
    else:
        container = get_func_job_init_container(
            test_case.config["command"],
        )
        expected_image = constants.DEFAULT_SPARK_IMAGE

    assert test_case.expected_status == SUCCESS

    assert container.name == constants.FUNC_JOB_INIT_CONTAINER_NAME
    assert container.image == expected_image

    assert container.command == test_case.config["command"]

    assert container.volume_mounts is not None
    assert len(container.volume_mounts) == 1
    assert container.volume_mounts[0].name == constants.FUNC_JOB_VOLUME_NAME
    assert container.volume_mounts[0].mount_path == constants.FUNC_JOB_SCRIPT_DIR

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="build script without args",
            expected_status=SUCCESS,
            config={
                "func": sample_function,
                "func_args": None,
            },
        ),
        TestCase(
            name="build script with args",
            expected_status=SUCCESS,
            config={
                "func": sample_function_with_args,
                "func_args": {
                    "name": "Alice",
                    "age": 20,
                },
            },
        ),
        TestCase(
            name="non callable",
            expected_status=FAILED,
            config={
                "func": "not_a_function",
                "func_args": None,
            },
            expected_error=ValueError,
            expected_output="Function must be a Python function.",
        ),
    ],
)
def test_get_command_using_spark_func(test_case: TestCase) -> None:
    """Tests get_command_using_spark_func."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == SUCCESS:
        command = get_command_using_spark_func(
            test_case.config["func"],
            test_case.config["func_args"],
        )

        assert command[0] == "bash"
        assert command[1] == "-c"

        shell_script = command[2]

        if test_case.name == "build script without args":
            assert "def sample_function" in shell_script
            assert 'print("hello")' in shell_script
            assert "sample_function()" in shell_script

        elif test_case.name == "build script with args":
            assert "def sample_function_with_args" in shell_script
            assert "sample_function_with_args(**" in shell_script
            assert "'name': 'Alice'" in shell_script
            assert "'age': 20" in shell_script
    else:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            get_command_using_spark_func(
                test_case.config["func"],
                test_case.config["func_args"],
            )

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="default spark job executor spec",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="spark job executor spec with executor config and java options",
            expected_status=SUCCESS,
            config={
                "executor": Executor(
                    num_instances=4,
                    resources_per_executor={"cpu": "2", "memory": "4Gi"},
                    java_options="-Xmx3g -XX:+UseG1GC",
                ),
            },
        ),
        TestCase(
            name="spark job executor spec prefers executor over simple params",
            expected_status=SUCCESS,
            config={
                "num_executors": 2,
                "resources_per_executor": {"cpu": "1", "memory": "2Gi"},
                "executor": Executor(
                    num_instances=6,
                    resources_per_executor={"cpu": "4", "memory": "8Gi"},
                    java_options="-Xmx6g",
                ),
            },
        ),
        TestCase(
            name="spark job executor spec treats empty java options as unset",
            expected_status=SUCCESS,
            config={
                "executor": Executor(java_options=""),
            },
        ),
        TestCase(
            name="spark job executor spec with gpu resource",
            expected_status=SUCCESS,
            config={
                "executor": Executor(
                    num_instances=2,
                    resources_per_executor={"cpu": "4", "memory": "8Gi", "nvidia.com/gpu": "2"},
                ),
            },
        ),
        TestCase(
            name="spark job executor spec overrides simple gpu resource",
            expected_status=SUCCESS,
            config={
                "resources_per_executor": {"cpu": "2", "nvidia.com/gpu": "1"},
                "executor": Executor(
                    resources_per_executor={"cpu": "4", "memory": "8Gi"},
                ),
            },
        ),
        TestCase(
            name="spark job executor spec rejects unsupported resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'ephemeral-storage'",
            config={
                "executor": Executor(resources_per_executor={"ephemeral-storage": "20Gi"}),
            },
        ),
    ],
)
def test_get_spark_job_executor_spec(test_case: TestCase) -> None:
    """Tests get_spark_job_executor_spec."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            get_spark_job_executor_spec(
                num_executors=test_case.config.get("num_executors"),
                resources_per_executor=test_case.config.get(
                    "resources_per_executor",
                ),
                executor=test_case.config.get("executor"),
            )
        print("test execution complete")
        return

    spec = get_spark_job_executor_spec(
        num_executors=test_case.config.get("num_executors"),
        resources_per_executor=test_case.config.get(
            "resources_per_executor",
        ),
        executor=test_case.config.get("executor"),
    )

    assert test_case.expected_status == SUCCESS

    if test_case.name == "spark job executor spec with executor config and java options":
        assert spec.instances == 4
        assert spec.cores == 2
        assert spec.core_request == "2"
        assert spec.core_limit == "2"
        assert spec.memory == "4g"
        assert spec.gpu is None
        assert spec.java_options == "-Xmx3g -XX:+UseG1GC"
    elif test_case.name == "spark job executor spec prefers executor over simple params":
        assert spec.instances == 6
        assert spec.cores == 4
        assert spec.core_request == "4"
        assert spec.core_limit == "4"
        assert spec.memory == "8g"
        assert spec.gpu is None
        assert spec.java_options == "-Xmx6g"
    elif test_case.name == "spark job executor spec with gpu resource":
        assert spec.instances == 2
        assert spec.cores == 4
        assert spec.memory == "8g"
        assert spec.gpu is not None
        assert spec.gpu.name == "nvidia.com/gpu"
        assert spec.gpu.quantity == 2
    elif test_case.name == "spark job executor spec overrides simple gpu resource":
        assert spec.cores == 4
        assert spec.memory == "8g"
        assert spec.gpu is None
    else:
        assert spec.instances == constants.DEFAULT_NUM_EXECUTORS
        assert spec.cores == constants.DEFAULT_EXECUTOR_CPU
        assert spec.core_request == str(constants.DEFAULT_EXECUTOR_CPU)
        assert spec.core_limit == str(constants.DEFAULT_EXECUTOR_CPU)
        assert spec.memory == _memory_kubernetes_to_spark(
            constants.DEFAULT_EXECUTOR_MEMORY,
        )
        assert spec.gpu is None
        assert spec.java_options is None

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="minimal file job",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
            },
        ),
        TestCase(
            name="file job with arguments",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "arguments": ["--date", "2026-06-30"],
            },
        ),
        TestCase(
            name="file job with executor configuration",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "num_executors": 3,
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
            },
        ),
        TestCase(
            name="file job with spark conf",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "spark_conf": {
                    "spark.sql.shuffle.partitions": "8",
                    "spark.executor.memoryOverhead": "512m",
                },
            },
        ),
        TestCase(
            name="file job with invalid spark conf",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="All spark_conf values must be strings.",
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "spark_conf": {
                    "spark.sql.shuffle.partitions": 8,
                },
            },
        ),
        TestCase(
            name="build spark application with options",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "arguments": ["--date", "2026-06-30"],
                "num_executors": 3,
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
                "options": [
                    Labels({"team": "ml"}),
                ],
            },
        ),
        TestCase(
            name="file job without dynamic allocation",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "num_executors": 3,
            },
        ),
        TestCase(
            name="file job with dynamic allocation",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "num_executors": 3,
                "options": [
                    DynamicAllocation(
                        max_executors=20,
                        min_executors=1,
                        initial_executors=2,
                        shuffle_tracking_enabled=True,
                        shuffle_tracking_timeout=60000,
                    ),
                ],
            },
        ),
        TestCase(
            name="file job with num executors greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"Executor instances \(5\) cannot be greater than max_executors \(3\)",
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "num_executors": 5,
                "options": [
                    DynamicAllocation(max_executors=3),
                ],
            },
        ),
        TestCase(
            name="file job with driver and executor configuration",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "driver": Driver(
                    image="custom-spark:v1",
                    resources={"cpu": "2", "memory": "4Gi"},
                    java_options="-Xmx3g",
                    service_account="spark-driver-sa",
                ),
                "executor": Executor(
                    num_instances=4,
                    resources_per_executor={"cpu": "3", "memory": "6Gi"},
                    java_options="-Xmx5g",
                ),
            },
        ),
        TestCase(
            name="file job executor overrides simple params",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "num_executors": 2,
                "resources_per_executor": {"cpu": "1", "memory": "2Gi"},
                "executor": Executor(
                    num_instances=5,
                    resources_per_executor={"cpu": "4", "memory": "8Gi"},
                ),
            },
        ),
        TestCase(
            name="file job with dynamic allocation keeps executor num instances",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "executor": Executor(num_instances=4),
                "options": [
                    DynamicAllocation(max_executors=20),
                ],
            },
        ),
        TestCase(
            name="file job with executor num instances greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"Executor instances \(4\) cannot be greater than max_executors \(2\)",
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "executor": Executor(num_instances=4),
                "options": [
                    DynamicAllocation(max_executors=2),
                ],
            },
        ),
        TestCase(
            name="file job with driver and executor gpu resources",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "driver": Driver(
                    resources={"cpu": "2", "memory": "4Gi", "nvidia.com/gpu": "1"},
                ),
                "executor": Executor(
                    num_instances=2,
                    resources_per_executor={"cpu": "4", "memory": "8Gi", "nvidia.com/gpu": "2"},
                ),
            },
        ),
        TestCase(
            name="file job rejects unsupported driver resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'ephemeral-storage'",
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "driver": Driver(resources={"ephemeral-storage": "10Gi"}),
            },
        ),
        TestCase(
            name="file job rejects unsupported executor resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'example.com/fpga'",
            config={
                "name": "test-job",
                "namespace": "default",
                "main_file": "s3://bucket/job.py",
                "executor": Executor(resources_per_executor={"example.com/fpga": "1"}),
            },
        ),
    ],
)
def test_get_spark_application_cr_from_file_job(test_case: TestCase, mock_k8s_backend) -> None:
    """Tests build_spark_application_cr."""

    print("Executing test:", test_case.name)

    kwargs = {
        "name": test_case.config["name"],
        "namespace": test_case.config["namespace"],
        "main_file": test_case.config["main_file"],
        "arguments": test_case.config.get("arguments"),
        "num_executors": test_case.config.get("num_executors"),
        "resources_per_executor": test_case.config.get("resources_per_executor"),
        "options": test_case.config.get("options"),
        "backend": mock_k8s_backend,
        "spark_conf": test_case.config.get("spark_conf"),
        "driver": test_case.config.get("driver"),
        "executor": test_case.config.get("executor"),
    }

    if test_case.expected_status == FAILED:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            get_spark_application_cr_from_file_job(**kwargs)

        print("test execution complete")
        return

    app = get_spark_application_cr_from_file_job(**kwargs)
    assert test_case.expected_status == SUCCESS

    assert app.metadata.name == test_case.config["name"]
    assert app.metadata.namespace == test_case.config["namespace"]

    if test_case.name == "minimal file job":
        assert app.spec.main_application_file == test_case.config["main_file"]

        assert app.spec.driver.cores is None
        assert app.spec.driver.core_request == str(constants.DEFAULT_DRIVER_CPU)
        assert app.spec.driver.core_limit == str(constants.DEFAULT_DRIVER_CPU)
        assert app.spec.driver.memory == _memory_kubernetes_to_spark(
            constants.DEFAULT_DRIVER_MEMORY,
        )

    elif test_case.name == "file job with arguments":
        assert app.spec.arguments == test_case.config["arguments"]

    elif test_case.name == "file job with executor configuration":
        assert app.spec.executor.instances == 3
        assert app.spec.executor.cores == 2
        assert app.spec.executor.core_request == "2"
        assert app.spec.executor.core_limit == "2"
        assert app.spec.executor.memory == "4g"

    elif test_case.name == "build spark application with options":
        assert app.metadata.labels["team"] == "ml"

    elif test_case.name == "file job with spark conf":
        assert app.spec.spark_conf == test_case.config["spark_conf"]

    elif test_case.name == "file job without dynamic allocation":
        assert app.spec.dynamic_allocation is None
        assert app.spec.executor.instances == 3

    elif test_case.name == "file job with dynamic allocation":
        assert app.spec.dynamic_allocation.enabled is True
        assert app.spec.dynamic_allocation.max_executors == 20
        assert app.spec.dynamic_allocation.min_executors == 1
        assert app.spec.dynamic_allocation.initial_executors == 2
        assert app.spec.dynamic_allocation.shuffle_tracking_enabled is True
        assert app.spec.dynamic_allocation.shuffle_tracking_timeout == 60000
        assert app.spec.executor.instances == 3

    elif test_case.name == "file job with driver and executor configuration":
        assert app.spec.image == "custom-spark:v1"
        assert app.spec.driver.core_request == "2"
        assert app.spec.driver.core_limit == "2"
        assert app.spec.driver.memory == "4g"
        assert app.spec.driver.java_options == "-Xmx3g"
        assert app.spec.driver.service_account == "spark-driver-sa"
        assert app.spec.executor.instances == 4
        assert app.spec.executor.cores == 3
        assert app.spec.executor.core_request == "3"
        assert app.spec.executor.core_limit == "3"
        assert app.spec.executor.memory == "6g"
        assert app.spec.executor.java_options == "-Xmx5g"

    elif test_case.name == "file job executor overrides simple params":
        assert app.spec.executor.instances == 5
        assert app.spec.executor.cores == 4
        assert app.spec.executor.core_request == "4"
        assert app.spec.executor.core_limit == "4"
        assert app.spec.executor.memory == "8g"

    elif test_case.name == "file job with dynamic allocation keeps executor num instances":
        assert app.spec.dynamic_allocation.enabled is True
        assert app.spec.executor.instances == 4

    elif test_case.name == "file job with driver and executor gpu resources":
        assert app.spec.driver.gpu is not None
        assert app.spec.driver.gpu.name == "nvidia.com/gpu"
        assert app.spec.driver.gpu.quantity == 1
        assert app.spec.executor.gpu is not None
        assert app.spec.executor.gpu.name == "nvidia.com/gpu"
        assert app.spec.executor.gpu.quantity == 2

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="minimal function job",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
            },
        ),
        TestCase(
            name="function job with args",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function_with_args,
                "func_args": {
                    "name": "Alice",
                    "age": 20,
                },
            },
        ),
        TestCase(
            name="function job with executor configuration",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "num_executors": 3,
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
            },
        ),
        TestCase(
            name="function job with spark conf",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "spark_conf": {
                    "spark.sql.shuffle.partitions": "8",
                },
            },
        ),
        TestCase(
            name="build spark application from function with options",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "func_args": {"a": 1, "b": 2},
                "num_executors": 3,
                "resources_per_executor": {
                    "cpu": "2",
                    "memory": "4Gi",
                },
                "options": [
                    Labels({"team": "ml"}),
                ],
            },
        ),
        TestCase(
            name="function job with driver and executor configuration",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "driver": Driver(
                    image="custom-spark:v1",
                    resources={"cpu": "2", "memory": "4Gi"},
                    java_options="-Xmx3g",
                    service_account="spark-driver-sa",
                ),
                "executor": Executor(
                    num_instances=4,
                    resources_per_executor={"cpu": "3", "memory": "6Gi"},
                    java_options="-Xmx5g",
                ),
            },
        ),
        TestCase(
            name="function job executor overrides simple params",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "num_executors": 2,
                "resources_per_executor": {"cpu": "1", "memory": "2Gi"},
                "executor": Executor(
                    num_instances=5,
                    resources_per_executor={"cpu": "4", "memory": "8Gi"},
                ),
            },
        ),
        TestCase(
            name="function job with driver and executor gpu resources",
            expected_status=SUCCESS,
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "driver": Driver(
                    resources={"cpu": "2", "memory": "4Gi", "nvidia.com/gpu": "1"},
                ),
                "executor": Executor(
                    num_instances=2,
                    resources_per_executor={"cpu": "4", "memory": "8Gi", "nvidia.com/gpu": "2"},
                ),
            },
        ),
        TestCase(
            name="function job rejects unsupported driver resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'ephemeral-storage'",
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "driver": Driver(resources={"ephemeral-storage": "10Gi"}),
            },
        ),
        TestCase(
            name="function job rejects unsupported executor resource key",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="Unsupported resource key 'example.com/fpga'",
            config={
                "name": "test-job",
                "namespace": "default",
                "func": sample_function,
                "executor": Executor(resources_per_executor={"example.com/fpga": "1"}),
            },
        ),
    ],
)
def test_get_spark_application_cr_from_func_job(
    test_case: TestCase,
    mock_k8s_backend,
) -> None:
    """Tests get_spark_application_cr_from_func_job."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == FAILED:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            get_spark_application_cr_from_func_job(
                name=test_case.config["name"],
                namespace=test_case.config["namespace"],
                func=test_case.config["func"],
                func_args=test_case.config.get("func_args"),
                num_executors=test_case.config.get("num_executors"),
                resources_per_executor=test_case.config.get("resources_per_executor"),
                options=test_case.config.get("options"),
                backend=mock_k8s_backend,
                spark_conf=test_case.config.get("spark_conf"),
                driver=test_case.config.get("driver"),
                executor=test_case.config.get("executor"),
            )
        print("test execution complete")
        return

    app = get_spark_application_cr_from_func_job(
        name=test_case.config["name"],
        namespace=test_case.config["namespace"],
        func=test_case.config["func"],
        func_args=test_case.config.get("func_args"),
        num_executors=test_case.config.get("num_executors"),
        resources_per_executor=test_case.config.get("resources_per_executor"),
        options=test_case.config.get("options"),
        backend=mock_k8s_backend,
        spark_conf=test_case.config.get("spark_conf"),
        driver=test_case.config.get("driver"),
        executor=test_case.config.get("executor"),
    )

    assert test_case.expected_status == SUCCESS

    assert app.metadata.name == test_case.config["name"]
    assert app.metadata.namespace == test_case.config["namespace"]

    if test_case.name == "minimal function job":
        assert app.spec.image == constants.DEFAULT_SPARK_IMAGE
        assert app.spec.main_application_file == constants.FUNC_JOB_MAIN_FILE

        assert app.spec.driver.init_containers is not None
        assert len(app.spec.driver.init_containers) == 1
        assert app.spec.driver.init_containers[0].name == constants.FUNC_JOB_INIT_CONTAINER_NAME
        assert app.spec.driver.init_containers[0].image == constants.DEFAULT_SPARK_IMAGE

        assert app.spec.driver.volume_mounts is not None
        assert len(app.spec.driver.volume_mounts) == 1
        assert app.spec.driver.volume_mounts[0].name == constants.FUNC_JOB_VOLUME_NAME

        assert app.spec.volumes is not None
        assert len(app.spec.volumes) == 1
        assert app.spec.volumes[0].name == constants.FUNC_JOB_VOLUME_NAME

    elif test_case.name == "function job with args":
        command = app.spec.driver.init_containers[0].command[2]

        assert "sample_function_with_args(**" in command
        assert "'name': 'Alice'" in command
        assert "'age': 20" in command

    elif test_case.name == "function job with executor configuration":
        assert app.spec.executor.instances == 3
        assert app.spec.executor.cores == 2
        assert app.spec.executor.core_request == "2"
        assert app.spec.executor.core_limit == "2"
        assert app.spec.executor.memory == "4g"

    elif test_case.name == "build spark application from function with options":
        assert app.metadata.labels["team"] == "ml"

    elif test_case.name == "function job with spark conf":
        assert app.spec.spark_conf == test_case.config["spark_conf"]

    elif test_case.name == "function job with driver and executor configuration":
        assert app.spec.image == "custom-spark:v1"
        assert app.spec.driver.init_containers[0].image == "custom-spark:v1"
        assert app.spec.driver.core_request == "2"
        assert app.spec.driver.core_limit == "2"
        assert app.spec.driver.memory == "4g"
        assert app.spec.driver.java_options == "-Xmx3g"
        assert app.spec.driver.service_account == "spark-driver-sa"
        assert app.spec.executor.instances == 4
        assert app.spec.executor.cores == 3
        assert app.spec.executor.core_request == "3"
        assert app.spec.executor.core_limit == "3"
        assert app.spec.executor.memory == "6g"
        assert app.spec.executor.java_options == "-Xmx5g"

    elif test_case.name == "function job executor overrides simple params":
        assert app.spec.executor.instances == 5
        assert app.spec.executor.cores == 4
        assert app.spec.executor.core_request == "4"
        assert app.spec.executor.core_limit == "4"
        assert app.spec.executor.memory == "8g"

    elif test_case.name == "function job with driver and executor gpu resources":
        assert app.spec.driver.gpu is not None
        assert app.spec.driver.gpu.name == "nvidia.com/gpu"
        assert app.spec.driver.gpu.quantity == 1
        assert app.spec.executor.gpu is not None
        assert app.spec.executor.gpu.name == "nvidia.com/gpu"
        assert app.spec.executor.gpu.quantity == 2

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="submitted status",
            expected_status=SUCCESS,
            config={
                "spark_state": "SUBMITTED",
                "job_status": SparkJobStatus.CREATED,
            },
        ),
        TestCase(
            name="running status",
            expected_status=SUCCESS,
            config={
                "spark_state": "RUNNING",
                "job_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="succeeding status",
            expected_status=SUCCESS,
            config={
                "spark_state": "SUCCEEDING",
                "job_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="suspending status",
            expected_status=SUCCESS,
            config={
                "spark_state": "SUSPENDING",
                "job_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="suspended status",
            expected_status=SUCCESS,
            config={
                "spark_state": "SUSPENDED",
                "job_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="resuming status",
            expected_status=SUCCESS,
            config={
                "spark_state": "RESUMING",
                "job_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="completed status",
            expected_status=SUCCESS,
            config={
                "spark_state": "COMPLETED",
                "job_status": SparkJobStatus.COMPLETED,
            },
        ),
        TestCase(
            name="failed status",
            expected_status=SUCCESS,
            config={
                "spark_state": "FAILED",
                "job_status": SparkJobStatus.FAILED,
            },
        ),
        TestCase(
            name="submission failed status",
            expected_status=SUCCESS,
            config={
                "spark_state": "SUBMISSION_FAILED",
                "job_status": SparkJobStatus.FAILED,
            },
        ),
        TestCase(
            name="failing status",
            expected_status=SUCCESS,
            config={
                "spark_state": "FAILING",
                "job_status": SparkJobStatus.FAILED,
            },
        ),
        TestCase(
            name="pending rerun status",
            expected_status=SUCCESS,
            config={
                "spark_state": "PENDING_RERUN",
                "job_status": SparkJobStatus.FAILED,
            },
        ),
        TestCase(
            name="invalidating status",
            expected_status=SUCCESS,
            config={
                "spark_state": "INVALIDATING",
                "job_status": SparkJobStatus.FAILED,
            },
        ),
        TestCase(
            name="without status",
            expected_status=SUCCESS,
            config={
                "without_status": True,
                "job_name": "new-job",
            },
        ),
        TestCase(
            name="uses from operator state",
            expected_status=SUCCESS,
            config={
                "spark_state": "RUNNING",
                "patch_status": SparkJobStatus.RUNNING,
            },
        ),
        TestCase(
            name="invalid metadata",
            expected_status=FAILED,
            config={
                "invalid_metadata": True,
            },
            expected_error=ValueError,
            expected_output="SparkApplication CR is invalid",
        ),
    ],
)
def test_get_spark_application_info_from_cr(
    test_case: TestCase,
    spark_application_spec,
) -> None:
    """Tests get_spark_application_info_from_cr."""

    print("Executing test:", test_case.name)

    creation_timestamp = datetime.now()

    if test_case.expected_status == FAILED:
        spark_app = models.SparkV1beta2SparkApplication.model_construct(
            metadata=None,
            spec=spark_application_spec,
        )

        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            get_spark_application_info_from_cr(spark_app)

    elif test_case.name == "without status":
        spark_app = models.SparkV1beta2SparkApplication(
            metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                name=test_case.config["job_name"],
                namespace="default",
                creation_timestamp=creation_timestamp,
            ),
            spec=spark_application_spec,
        )

        job = get_spark_application_info_from_cr(spark_app)

        assert job.name == test_case.config["job_name"]
        assert job.namespace == "default"
        assert job.status == SparkJobStatus.CREATED
        assert job.driver_pod_name is None
        assert job.creation_timestamp == creation_timestamp
        assert job.num_executors == 5

    elif test_case.name == "uses from operator state":
        spark_app = models.SparkV1beta2SparkApplication(
            metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                name="test-job",
                namespace="default",
                creation_timestamp=creation_timestamp,
            ),
            spec=spark_application_spec,
            status=models.SparkV1beta2SparkApplicationStatus(
                application_state=models.SparkV1beta2ApplicationState(
                    state=test_case.config["spark_state"],
                ),
                driver_info=models.SparkV1beta2DriverInfo(
                    pod_name="test-driver",
                ),
            ),
        )

        with patch.object(
            SparkJobStatus,
            "from_operator_state",
            return_value=test_case.config["patch_status"],
        ) as mock_from_operator_state:
            job = get_spark_application_info_from_cr(spark_app)

        mock_from_operator_state.assert_called_once_with(
            test_case.config["spark_state"],
        )

        assert job.name == "test-job"
        assert job.namespace == "default"
        assert job.status == test_case.config["patch_status"]
        assert job.driver_pod_name == "test-driver"
        assert job.creation_timestamp == creation_timestamp
        assert job.num_executors == 5

    else:
        spark_app = models.SparkV1beta2SparkApplication(
            metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                name="test-job",
                namespace="default",
                creation_timestamp=creation_timestamp,
            ),
            spec=spark_application_spec,
            status=models.SparkV1beta2SparkApplicationStatus(
                application_state=models.SparkV1beta2ApplicationState(
                    state=test_case.config["spark_state"],
                ),
                driver_info=models.SparkV1beta2DriverInfo(
                    pod_name="test-driver",
                ),
            ),
        )

        job = get_spark_application_info_from_cr(spark_app)

        assert job.name == "test-job"
        assert job.namespace == "default"
        assert job.status == test_case.config["job_status"]
        assert job.driver_pod_name == "test-driver"
        assert job.creation_timestamp == creation_timestamp
        assert job.num_executors == 5

    print("test execution complete")

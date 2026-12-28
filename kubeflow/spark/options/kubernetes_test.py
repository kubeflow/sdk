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

"""Unit tests for Kubeflow Spark options."""

from unittest.mock import MagicMock

from kubeflow_spark_api import models
import pytest

from kubeflow.spark.backends.kubernetes import constants
from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend
from kubeflow.spark.options import (
    Annotations,
    Dependencies,
    DynamicAllocation,
    Labels,
    Name,
    NodeSelector,
    Toleration,
)
from kubeflow.test.common import FAILED, SUCCESS, TestCase


@pytest.fixture
def mock_k8s_backend():
    """Create a mock KubernetesBackend for testing."""
    backend = MagicMock(spec=KubernetesBackend)
    # Make isinstance check work
    backend.__class__ = KubernetesBackend
    return backend


@pytest.fixture
def mock_non_k8s_backend():
    """Create a mock non-Kubernetes backend for testing."""
    backend = MagicMock()
    backend.__class__ = MagicMock
    return backend


@pytest.fixture
def spark_connect_model():
    """Create a minimal SparkConnect model for testing."""
    return models.SparkV1alpha1SparkConnect(
        api_version=f"{constants.SPARK_CONNECT_GROUP}/{constants.SPARK_CONNECT_VERSION}",
        kind=constants.SPARK_CONNECT_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name="test-session",
            namespace="default",
        ),
        spec=models.SparkV1alpha1SparkConnectSpec(
            spark_version=constants.DEFAULT_SPARK_VERSION,
            image=constants.DEFAULT_SPARK_IMAGE,
            server=models.SparkV1alpha1ServerSpec(
                cores=constants.DEFAULT_DRIVER_CPU,
                memory=constants.DEFAULT_DRIVER_MEMORY,
            ),
            executor=models.SparkV1alpha1ExecutorSpec(
                instances=2,
                cores=constants.DEFAULT_EXECUTOR_CPU,
                memory=constants.DEFAULT_EXECUTOR_MEMORY,
            ),
        ),
    )


@pytest.fixture
def spark_application_model():
    """Create a minimal SparkApplication model for testing."""
    return models.SparkV1beta2SparkApplication(
        api_version=f"{constants.SPARK_APPLICATION_GROUP}/{constants.SPARK_APPLICATION_VERSION}",
        kind=constants.SPARK_APPLICATION_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name="test-job",
            namespace="default",
        ),
        spec=models.SparkV1beta2SparkApplicationSpec(
            spark_version=constants.DEFAULT_SPARK_VERSION,
            type="Python",
            mode="cluster",
            image=constants.DEFAULT_SPARK_IMAGE,
            mainApplicationFile="local:///opt/spark/examples/pi.py",
            driver=models.SparkV1beta2DriverSpec(),
            executor=models.SparkV1beta2ExecutorSpec(),
        ),
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply labels",
            expected_status=SUCCESS,
            config={
                "labels": {
                    "app": "spark",
                    "team": "data-eng",
                },
            },
        ),
    ],
)
def test_labels_apply_to_crd(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Labels option."""

    print("Executing test:", test_case.name)

    option = Labels(test_case.config["labels"])

    for resource in [spark_connect_model, spark_application_model]:
        option(resource, mock_k8s_backend)

        for key, value in test_case.config["labels"].items():
            assert resource.metadata.labels[key] == value

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="merge labels",
            expected_status=SUCCESS,
            config={
                "existing_labels": {
                    "existing": "label",
                },
                "new_labels": {
                    "new-label": "value",
                },
            },
        ),
    ],
)
def test_labels_merge_with_existing(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Labels option merging."""

    print("Executing test:", test_case.name)

    for resource in [spark_connect_model, spark_application_model]:
        resource.metadata.labels = test_case.config["existing_labels"].copy()

        option = Labels(test_case.config["new_labels"])
        option(resource, mock_k8s_backend)

        assert resource.metadata.labels["existing"] == "label"
        assert resource.metadata.labels["new-label"] == "value"

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "labels": {
                    "app": "spark",
                },
            },
        ),
    ],
)
def test_labels_incompatible_backend(
    test_case: TestCase,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Labels option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = Labels(test_case.config["labels"])

    for resource in [spark_connect_model, spark_application_model]:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            option(resource, mock_non_k8s_backend)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply annotations",
            expected_status=SUCCESS,
            config={
                "annotations": {
                    "description": "ETL pipeline",
                    "owner": "data-team",
                },
            },
        ),
    ],
)
def test_annotations_apply_to_crd(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Annotations option."""

    print("Executing test:", test_case.name)

    option = Annotations(test_case.config["annotations"])

    for resource in [spark_connect_model, spark_application_model]:
        option(resource, mock_k8s_backend)

        for key, value in test_case.config["annotations"].items():
            assert resource.metadata.annotations[key] == value

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "annotations": {
                    "description": "test",
                },
            },
        ),
    ],
)
def test_annotations_incompatible_backend(
    test_case: TestCase,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Annotations option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = Annotations(test_case.config["annotations"])

    for resource in [spark_connect_model, spark_application_model]:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            option(resource, mock_non_k8s_backend)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply node selector",
            expected_status=SUCCESS,
            config={
                "node_selector": {
                    "node-type": "spark",
                    "gpu": "true",
                },
            },
        ),
    ],
)
def test_node_selector_applies_to_both_roles(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test NodeSelector option."""

    print("Executing test:", test_case.name)

    option = NodeSelector(test_case.config["node_selector"])

    option(spark_connect_model, mock_k8s_backend)
    option(spark_application_model, mock_k8s_backend)

    connect_server = spark_connect_model.spec.server.template.spec.node_selector
    connect_executor = spark_connect_model.spec.executor.template.spec.node_selector

    app_driver = spark_application_model.spec.driver.node_selector
    app_executor = spark_application_model.spec.executor.node_selector

    for node_selector in [
        connect_server,
        connect_executor,
        app_driver,
        app_executor,
    ]:
        for key, value in test_case.config["node_selector"].items():
            assert node_selector[key] == value

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "node_selector": {
                    "node-type": "spark",
                },
                "resource": "connect",
                "backend": "non-k8s",
            },
        ),
        TestCase(
            name="unsupported resource type",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="Unsupported Spark resource type",
            config={
                "node_selector": {
                    "node-type": "spark",
                },
                "resource": "unsupported",
                "backend": "k8s",
            },
        ),
    ],
)
def test_node_selector_incompatible_backend(
    test_case: TestCase,
    mock_k8s_backend,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test NodeSelector option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = NodeSelector(test_case.config["node_selector"])

    backend = mock_k8s_backend if test_case.config["backend"] == "k8s" else mock_non_k8s_backend

    if test_case.config["resource"] == "connect":
        resource = spark_connect_model
    elif test_case.config["resource"] == "application":
        resource = spark_application_model
    else:
        resource = object()

    with pytest.raises(
        test_case.expected_error,
        match=test_case.expected_output,
    ):
        option(resource, backend)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="toleration with value",
            expected_status=SUCCESS,
            config={
                "key": "spark-workload",
                "operator": "Equal",
                "value": "true",
                "effect": "NoSchedule",
            },
        ),
    ],
)
def test_toleration_with_value(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Toleration option with value."""

    print("Executing test:", test_case.name)

    option = Toleration(
        key=test_case.config["key"],
        operator=test_case.config["operator"],
        value=test_case.config["value"],
        effect=test_case.config["effect"],
    )

    option(spark_connect_model, mock_k8s_backend)
    option(spark_application_model, mock_k8s_backend)

    connect_server_tolerations = spark_connect_model.spec.server.template.spec.tolerations
    connect_executor_tolerations = spark_connect_model.spec.executor.template.spec.tolerations

    app_driver_tolerations = spark_application_model.spec.driver.tolerations
    app_executor_tolerations = spark_application_model.spec.executor.tolerations

    for tolerations in [
        connect_server_tolerations,
        connect_executor_tolerations,
        app_driver_tolerations,
        app_executor_tolerations,
    ]:
        assert len(tolerations) == 1
        assert tolerations[0].key == test_case.config["key"]
        assert tolerations[0].operator == test_case.config["operator"]
        assert tolerations[0].value == test_case.config["value"]
        assert tolerations[0].effect == test_case.config["effect"]

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="toleration without value",
            expected_status=SUCCESS,
            config={
                "key": "dedicated",
                "operator": "Exists",
                "effect": "NoSchedule",
            },
        ),
    ],
)
def test_toleration_without_value(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Toleration option without value."""

    print("Executing test:", test_case.name)

    option = Toleration(
        key=test_case.config["key"],
        operator=test_case.config["operator"],
        effect=test_case.config["effect"],
    )

    option(spark_connect_model, mock_k8s_backend)
    option(spark_application_model, mock_k8s_backend)

    connect_tolerations = spark_connect_model.spec.server.template.spec.tolerations
    app_tolerations = spark_application_model.spec.driver.tolerations

    for tolerations in [connect_tolerations, app_tolerations]:
        assert len(tolerations) == 1
        assert tolerations[0].key == test_case.config["key"]
        assert tolerations[0].operator == test_case.config["operator"]
        assert tolerations[0].value is None
        assert tolerations[0].effect == test_case.config["effect"]

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "key": "test",
                "operator": "Exists",
                "resource": "connect",
                "backend": "non-k8s",
            },
        ),
        TestCase(
            name="unsupported resource type",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="Unsupported Spark resource type",
            config={
                "key": "test",
                "operator": "Exists",
                "resource": "unsupported",
                "backend": "k8s",
            },
        ),
    ],
)
def test_toleration_incompatible_backend(
    test_case: TestCase,
    mock_k8s_backend,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Toleration option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = Toleration(
        key=test_case.config["key"],
        operator=test_case.config["operator"],
    )

    backend = mock_k8s_backend if test_case.config["backend"] == "k8s" else mock_non_k8s_backend

    if test_case.config["resource"] == "connect":
        resource = spark_connect_model
    elif test_case.config["resource"] == "application":
        resource = spark_application_model
    else:
        resource = object()

    with pytest.raises(
        test_case.expected_error,
        match=test_case.expected_output,
    ):
        option(resource, backend)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="max executors only",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 10,
                },
            },
            expected_output={
                "enabled": True,
                "maxExecutors": 10,
            },
        ),
        TestCase(
            name="all fields",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 20,
                    "min_executors": 1,
                    "initial_executors": 2,
                    "shuffle_tracking_enabled": True,
                    "shuffle_tracking_timeout": 60000,
                },
            },
            expected_output={
                "enabled": True,
                "initialExecutors": 2,
                "minExecutors": 1,
                "maxExecutors": 20,
                "shuffleTrackingEnabled": True,
                "shuffleTrackingTimeout": 60000,
            },
        ),
        TestCase(
            name="min executors zero",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": 0,
                },
            },
            expected_output={
                "enabled": True,
                "minExecutors": 0,
                "maxExecutors": 5,
            },
        ),
        TestCase(
            name="min executors equal to max executors",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": 5,
                },
            },
            expected_output={
                "enabled": True,
                "minExecutors": 5,
                "maxExecutors": 5,
            },
        ),
        TestCase(
            name="initial executors at bounds",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": 2,
                    "initial_executors": 5,
                },
            },
            expected_output={
                "enabled": True,
                "initialExecutors": 5,
                "minExecutors": 2,
                "maxExecutors": 5,
            },
        ),
        TestCase(
            name="zero shuffle tracking timeout",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 5,
                    "shuffle_tracking_timeout": 0,
                },
            },
            expected_output={
                "enabled": True,
                "maxExecutors": 5,
                "shuffleTrackingTimeout": 0,
            },
        ),
        TestCase(
            name="executor instances equal to max executors",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 3,
                },
                "instances": 3,
            },
            expected_output={
                "enabled": True,
                "maxExecutors": 3,
            },
        ),
        TestCase(
            name="executor instances unset",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "max_executors": 3,
                    "min_executors": 1,
                },
                "instances": None,
            },
            expected_output={
                "enabled": True,
                "minExecutors": 1,
                "maxExecutors": 3,
            },
        ),
    ],
)
def test_dynamic_allocation_apply_to_crd(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test DynamicAllocation option."""

    print("Executing test:", test_case.name)

    option = DynamicAllocation(**test_case.config["kwargs"])

    for resource in [spark_connect_model, spark_application_model]:
        if "instances" in test_case.config:
            resource.spec.executor.instances = test_case.config["instances"]
        instances = resource.spec.executor.instances

        option(resource, mock_k8s_backend)

        assert resource.to_dict()["spec"]["dynamicAllocation"] == test_case.expected_output
        assert resource.spec.executor.instances == instances

    assert isinstance(
        spark_connect_model.spec.dynamic_allocation,
        models.SparkV1alpha1DynamicAllocation,
    )
    assert isinstance(
        spark_application_model.spec.dynamic_allocation,
        models.SparkV1beta2DynamicAllocation,
    )

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "kwargs": {
                    "max_executors": 10,
                },
                "backend": "non-k8s",
            },
        ),
        TestCase(
            name="unsupported resource type",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="Unsupported Spark resource type",
            config={
                "kwargs": {
                    "max_executors": 10,
                },
                "resource": "unsupported",
            },
        ),
        TestCase(
            name="zero max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="max_executors must be at least 1",
            config={
                "kwargs": {
                    "max_executors": 0,
                },
            },
        ),
        TestCase(
            name="negative max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="max_executors must be at least 1",
            config={
                "kwargs": {
                    "max_executors": -1,
                },
            },
        ),
        TestCase(
            name="negative min executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="min_executors must be non-negative",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": -1,
                },
            },
        ),
        TestCase(
            name="min executors greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"min_executors \(6\) cannot be greater than max_executors \(5\)",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": 6,
                },
            },
        ),
        TestCase(
            name="initial executors less than min executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"initial_executors \(1\) cannot be less than min_executors \(2\)",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": 2,
                    "initial_executors": 1,
                },
            },
        ),
        TestCase(
            name="negative initial executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"initial_executors \(-1\) cannot be less than min_executors \(0\)",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "initial_executors": -1,
                },
            },
        ),
        TestCase(
            name="initial executors greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"initial_executors \(6\) cannot be greater than max_executors \(5\)",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "initial_executors": 6,
                },
            },
        ),
        TestCase(
            name="negative shuffle tracking timeout",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="shuffle_tracking_timeout must be non-negative",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "shuffle_tracking_timeout": -1,
                },
            },
        ),
        TestCase(
            name="string max executors",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="max_executors must be an integer",
            config={
                "kwargs": {
                    "max_executors": "5",
                },
            },
        ),
        TestCase(
            name="bool min executors",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="min_executors must be an integer",
            config={
                "kwargs": {
                    "max_executors": 5,
                    "min_executors": True,
                },
            },
        ),
        TestCase(
            name="executor instances greater than max executors",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output=r"Executor instances \(5\) cannot be greater than max_executors \(3\)",
            config={
                "kwargs": {
                    "max_executors": 3,
                },
                "instances": 5,
            },
        ),
    ],
)
def test_dynamic_allocation_incompatible_backend(
    test_case: TestCase,
    mock_k8s_backend,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test DynamicAllocation option with invalid arguments or an incompatible backend."""

    print("Executing test:", test_case.name)

    backend = (
        mock_non_k8s_backend if test_case.config.get("backend") == "non-k8s" else mock_k8s_backend
    )

    if test_case.config.get("resource") == "unsupported":
        resources = [object()]
    else:
        resources = [spark_connect_model, spark_application_model]

    for resource in resources:
        if "instances" in test_case.config:
            resource.spec.executor.instances = test_case.config["instances"]

        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            DynamicAllocation(**test_case.config["kwargs"])(resource, backend)

        if hasattr(resource, "spec"):
            assert resource.spec.dynamic_allocation is None

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="basic name option",
            expected_status=SUCCESS,
            config={
                "name": "my-custom-session",
            },
        ),
        TestCase(
            name="single alphanumeric character",
            expected_status=SUCCESS,
            config={
                "name": "a",
            },
        ),
        TestCase(
            name="subdomain with dots and hyphens",
            expected_status=SUCCESS,
            config={
                "name": "daily.etl-2026-06-18",
            },
        ),
        TestCase(
            name="max length 253 characters",
            expected_status=SUCCESS,
            config={
                "name": "a" * 253,
            },
        ),
        TestCase(
            name="non-string name raises TypeError",
            expected_status=FAILED,
            expected_error=TypeError,
            expected_output="name must be a string",
            config={
                "name": 123,
            },
        ),
        TestCase(
            name="empty name raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="name cannot be empty",
            config={
                "name": "",
            },
        ),
        TestCase(
            name="exceeds 253 characters raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="exceeds maximum length of 253 characters",
            config={
                "name": "a" * 254,
            },
        ),
        TestCase(
            name="uppercase characters raise ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "My-Session",
            },
        ),
        TestCase(
            name="underscore raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "my_session",
            },
        ),
        TestCase(
            name="leading hyphen raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "-my-session",
            },
        ),
        TestCase(
            name="trailing dot raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "my-session.",
            },
        ),
        TestCase(
            name="consecutive dots raise ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "my..session",
            },
        ),
        TestCase(
            name="trailing newline raises ValueError",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="DNS-1123 subdomain rules",
            config={
                "name": "my-session\n",
            },
        ),
    ],
)
def test_name_option_basic(test_case: TestCase):
    """Test Name option creation and DNS-1123 subdomain validation."""

    print("Executing test:", test_case.name)

    if test_case.expected_status == FAILED:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            Name(test_case.config["name"])

        print("test execution complete")
        return

    option = Name(test_case.config["name"])

    assert option.name == test_case.config["name"]
    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply name",
            expected_status=SUCCESS,
            config={
                "name": "new-session-name",
            },
        ),
    ],
)
def test_name_option_apply_to_crd(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Name option."""

    print("Executing test:", test_case.name)

    option = Name(test_case.config["name"])

    for resource in [spark_connect_model, spark_application_model]:
        option(resource, mock_k8s_backend)
        assert resource.metadata.name == test_case.config["name"]

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={
                "name": "test-session",
            },
        ),
    ],
)
def test_name_option_incompatible_backend(
    test_case: TestCase,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Name option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = Name(test_case.config["name"])

    for resource in [spark_connect_model, spark_application_model]:
        with pytest.raises(
            test_case.expected_error,
            match=test_case.expected_output,
        ):
            option(resource, mock_non_k8s_backend)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="apply jars only",
            expected_status=SUCCESS,
            config={
                "kwargs": {"jars": ["local:///opt/spark/jars/my-plugin.jar"]},
            },
            expected_output={
                "jars": ["local:///opt/spark/jars/my-plugin.jar"],
                "packages": None,
                "exclude_packages": None,
                "repositories": None,
            },
        ),
        TestCase(
            name="apply all dependency types",
            expected_status=SUCCESS,
            config={
                "kwargs": {
                    "jars": ["https://repo.example.com/a.jar"],
                    "packages": ["io.delta:delta-spark_2.13:4.0.0"],
                    "exclude_packages": ["org.slf4j:slf4j-api"],
                    "repositories": ["https://maven.internal.example.com/releases"],
                },
            },
            expected_output={
                "jars": ["https://repo.example.com/a.jar"],
                "packages": ["io.delta:delta-spark_2.13:4.0.0"],
                "exclude_packages": ["org.slf4j:slf4j-api"],
                "repositories": ["https://maven.internal.example.com/releases"],
            },
        ),
    ],
)
def test_dependencies_apply_to_crd(
    test_case: TestCase,
    mock_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Dependencies option sets .spec.deps on both resource types."""

    print("Executing test:", test_case.name)

    option = Dependencies(**test_case.config["kwargs"])

    for resource, deps_model in [
        (spark_connect_model, models.SparkV1alpha1Dependencies),
        (spark_application_model, models.SparkV1beta2Dependencies),
    ]:
        assert resource.spec.deps is None

        option(resource, mock_k8s_backend)

        assert isinstance(resource.spec.deps, deps_model)
        for field_name, expected in test_case.expected_output.items():
            assert getattr(resource.spec.deps, field_name) == expected

    assert test_case.expected_status == SUCCESS

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="incompatible backend",
            expected_status=FAILED,
            expected_error=ValueError,
            expected_output="not compatible",
            config={"kwargs": {"jars": ["local:///a.jar"]}},
        ),
    ],
)
def test_dependencies_incompatible_backend(
    test_case: TestCase,
    mock_non_k8s_backend,
    spark_connect_model,
    spark_application_model,
):
    """Test Dependencies option with incompatible backend."""

    print("Executing test:", test_case.name)

    option = Dependencies(**test_case.config["kwargs"])

    for resource in [spark_connect_model, spark_application_model]:
        with pytest.raises(test_case.expected_error, match=test_case.expected_output):
            option(resource, mock_non_k8s_backend)
        assert resource.spec.deps is None

    print("test execution complete")

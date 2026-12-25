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

"""Unit tests for KubernetesBackend."""

from datetime import datetime
import logging
import multiprocessing
from unittest.mock import MagicMock, Mock, patch

from kubeflow_spark_api import models
from kubernetes import client
from kubernetes.client import ApiException
import pytest

from kubeflow.common import constants as common_constants
from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.spark.backends.kubernetes import constants
from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend
from kubeflow.spark.backends.kubernetes.utils import (
    validate_spark_connect_url,
)
from kubeflow.spark.options import Labels, Name
from kubeflow.spark.types.types import (
    ConcurrencyPolicy,
    FileJob,
    FuncJob,
    SparkConnectInfo,
    SparkConnectState,
    SparkJobStatus,
)
from kubeflow.test.common import (
    DEFAULT_NAMESPACE,
    FAILED,
    RUNTIME,
    SUCCESS,
    TIMEOUT,
    TestCase,
)

# SparkConnect states for mocking
SPARK_CONNECT_READY = "spark-connect-ready"
SPARK_CONNECT_PROVISIONING = "spark-connect-provisioning"
SPARK_CONNECT_FAILED = "spark-connect-failed"

# --------------------------
# Fixtures
# --------------------------


@pytest.fixture
def kubernetes_backend():
    """Provide KubernetesBackend with mocked K8s APIs."""
    with (
        patch("kubernetes.config.load_kube_config", return_value=None),
        patch(
            "kubernetes.client.CustomObjectsApi",
            return_value=Mock(
                create_namespaced_custom_object=Mock(side_effect=_mock_create),
                get_namespaced_custom_object=Mock(side_effect=_mock_get),
                list_namespaced_custom_object=Mock(side_effect=_mock_list),
                delete_namespaced_custom_object=Mock(side_effect=_mock_delete),
            ),
        ),
        patch(
            "kubernetes.client.CoreV1Api",
            return_value=Mock(
                read_namespaced_pod_log=Mock(side_effect=_mock_read_logs),
            ),
        ),
    ):
        yield KubernetesBackend(KubernetesBackendConfig())


# --------------------------
# Mock Helpers
# --------------------------


def _build_core_api_mock(
    config_map_data: dict | None = None,
    error: Exception | None = None,
):
    """Helper to construct a CoreV1Api mock for version checks."""

    core_api = Mock()

    if error is not None:
        core_api.read_namespaced_config_map.side_effect = error
    else:
        core_api.read_namespaced_config_map.return_value = Mock(data=config_map_data)

    return core_api


def get_spark_application(
    name: str,
    namespace: str = DEFAULT_NAMESPACE,
    state: str | None = "SUBMITTED",
) -> models.SparkV1beta2SparkApplication:
    """Create a mock SparkApplication model for testing."""
    return models.SparkV1beta2SparkApplication(
        api_version=f"{constants.SPARK_APPLICATION_GROUP}/{constants.SPARK_APPLICATION_VERSION}",
        kind=constants.SPARK_APPLICATION_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=name,
            namespace=namespace,
        ),
        spec=models.SparkV1beta2SparkApplicationSpec(
            type="Python",
            mode="cluster",
            spark_version="4.0.1",
            image="spark:latest",
            main_application_file="s3://job.py",
            driver=models.SparkV1beta2DriverSpec(
                cores=1,
                memory="1g",
            ),
            executor=models.SparkV1beta2ExecutorSpec(
                cores=1,
                memory="1g",
                instances=1,
            ),
        ),
        status=(
            models.SparkV1beta2SparkApplicationStatus(
                application_state=models.SparkV1beta2ApplicationState(
                    state=state,
                ),
                driver_info=models.SparkV1beta2DriverInfo(
                    pod_name=f"{name}-driver",
                ),
            )
            if state is not None
            else None
        ),
    )


def get_spark_application_list(
    items: list[models.SparkV1beta2SparkApplication],
) -> models.SparkV1beta2SparkApplicationList:
    """Create a SparkApplicationList for testing."""

    return models.SparkV1beta2SparkApplicationList(
        items=items,
    )


def get_spark_connect(
    name: str,
    namespace: str = DEFAULT_NAMESPACE,
    state: str | None = None,
    server_status: models.SparkV1alpha1SparkConnectServerStatus | None = None,
) -> models.SparkV1alpha1SparkConnect:
    """Create a mock SparkConnect model for testing."""
    return models.SparkV1alpha1SparkConnect(
        api_version=f"{constants.SPARK_CONNECT_GROUP}/{constants.SPARK_CONNECT_VERSION}",
        kind=constants.SPARK_CONNECT_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=name,
            namespace=namespace,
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
        status=models.SparkV1alpha1SparkConnectStatus(
            state=state,
            server=server_status,
        )
        if state
        else None,
    )


def get_scheduled_spark_application(
    name: str,
    namespace: str = DEFAULT_NAMESPACE,
    schedule_state: str | None = "Scheduled",
) -> models.SparkV1beta2ScheduledSparkApplication:
    """Create a mock ScheduledSparkApplication."""
    status = None
    if schedule_state:
        status = models.SparkV1beta2ScheduledSparkApplicationStatus(
            schedule_state=schedule_state,
            last_run_name=f"{name}-1798000000",
            last_run=datetime(2026, 12, 20, 2, 0, 0),
            next_run=datetime(2026, 12, 21, 2, 0, 0),
        )
    return models.SparkV1beta2ScheduledSparkApplication(
        api_version=f"{constants.SPARK_APPLICATION_GROUP}/{constants.SPARK_APPLICATION_VERSION}",
        kind=constants.SCHEDULED_SPARK_APPLICATION_KIND,
        metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
            name=name,
            namespace=namespace,
        ),
        spec=models.SparkV1beta2ScheduledSparkApplicationSpec(
            schedule="0 2 * * *",
            template=get_spark_application(name, namespace).spec,
        ),
        status=status,
    )


def create_mock_thread(response=None):
    """Create mock thread that returns response on .get()."""
    mock_thread = Mock()
    mock_thread.get.return_value = response
    return mock_thread


def create_error_thread(exc: Exception):
    """Create mock thread whose .get() raises the given exception."""
    mock_thread = Mock()
    mock_thread.get.side_effect = exc
    return mock_thread


# --------------------------
# Mock Handlers
# --------------------------


def mock_get_response(name: str) -> dict:
    """Return mock CR response based on session name."""
    if name == SPARK_CONNECT_READY:
        return get_spark_connect(
            name=name,
            state="Ready",
            server_status=models.SparkV1alpha1SparkConnectServerStatus(
                pod_name=f"{name}-0",
                pod_ip="10.0.0.5",
            ),
        ).to_dict()
    elif name == SPARK_CONNECT_PROVISIONING:
        return get_spark_connect(name=name, state="Provisioning").to_dict()
    elif name == SPARK_CONNECT_FAILED:
        return get_spark_connect(name=name, state="Failed").to_dict()
    elif name.startswith("spark-job-"):
        return get_spark_application(name=name).to_dict()
    raise ApiException(status=404, reason="Not Found")


def mock_list_response(*args, **kwargs) -> dict:
    """Return mock list response."""
    plural = kwargs.get("plural")

    if plural == constants.SCHEDULED_SPARK_APPLICATION_PLURAL:
        return models.SparkV1beta2ScheduledSparkApplicationList(
            api_version=f"{constants.SPARK_APPLICATION_GROUP}/{constants.SPARK_APPLICATION_VERSION}",
            kind="ScheduledSparkApplicationList",
            items=[
                get_scheduled_spark_application("scheduled-1"),
                get_scheduled_spark_application("scheduled-2", schedule_state=None),
            ],
        ).to_dict()

    if plural == constants.SPARK_APPLICATION_PLURAL:
        return get_spark_application_list(
            [
                get_spark_application("job-submitted", state="SUBMITTED"),
                get_spark_application("job-running", state="RUNNING"),
                get_spark_application("job-completed", state="COMPLETED"),
                get_spark_application("job-failed", state="FAILED"),
            ]
        ).to_dict()

    spark_connect_list = models.SparkV1alpha1SparkConnectList(
        api_version=f"{constants.SPARK_CONNECT_GROUP}/{constants.SPARK_CONNECT_VERSION}",
        kind="SparkConnectList",
        items=[
            get_spark_connect(name="session-1", state="Ready"),
            get_spark_connect(name="session-2", state="Provisioning"),
        ],
    )
    return spark_connect_list.to_dict()


def mock_create_response(*args, **kwargs) -> dict:
    """Return mock create response."""
    body = kwargs.get("body", {})
    # Parse the request body and add status
    spark_connect = models.SparkV1alpha1SparkConnect.from_dict(body)
    spark_connect.status = models.SparkV1alpha1SparkConnectStatus(state="Provisioning")
    return spark_connect.to_dict()


def mock_create_spark_application_response(*args, **kwargs) -> dict:
    """Return mock SparkApplication create response."""
    body = kwargs.get("body", {})

    spark_application = models.SparkV1beta2SparkApplication.from_dict(body)

    spark_application.status = models.SparkV1beta2SparkApplicationStatus(
        application_state=models.SparkV1beta2ApplicationState(
            state="SUBMITTED",
        ),
        driver_info=models.SparkV1beta2DriverInfo(
            pod_name=f"{spark_application.metadata.name}-driver"
        ),
    )

    return spark_application.to_dict()


def mock_delete_response(name: str) -> None:
    """Mock delete - raise 404 for unknown sessions."""
    if name.startswith("unknown"):
        raise ApiException(status=404, reason="Not Found")
    return None


def _mock_create(*args, **kw):
    """Mock create_namespaced_custom_object: returns thread whose .get() raises on sentinel."""
    namespace = kw.get("namespace", args[2] if len(args) > 2 else None)
    if namespace == TIMEOUT:
        return create_error_thread(multiprocessing.TimeoutError())
    elif namespace == RUNTIME:
        return create_error_thread(RuntimeError())
    body = kw.get("body", {})
    if body.get("kind") == constants.SCHEDULED_SPARK_APPLICATION_KIND:
        # The API server echoes the created object; the operator sets status later.
        return create_mock_thread(response=body)
    if body.get("kind") == constants.SPARK_APPLICATION_KIND:
        return create_mock_thread(response=mock_create_spark_application_response(*args, **kw))
    return create_mock_thread(response=mock_create_response(*args, **kw))


def _mock_get(*args, **kw):
    """Mock get_namespaced_custom_object: returns thread whose .get() raises on sentinel."""
    namespace = kw.get("namespace", args[2] if len(args) > 2 else None)
    name = kw.get("name", args[4] if len(args) > 4 else None)
    if namespace == TIMEOUT:
        return create_error_thread(multiprocessing.TimeoutError())
    elif namespace == RUNTIME:
        return create_error_thread(RuntimeError())
    mock_thread = Mock()

    def get_with_exception(timeout=None):
        if kw.get("plural") == constants.SCHEDULED_SPARK_APPLICATION_PLURAL:
            if name.startswith("scheduled-"):
                return get_scheduled_spark_application(name).to_dict()
            raise ApiException(status=404, reason="Not Found")
        return mock_get_response(name)

    mock_thread.get = Mock(side_effect=get_with_exception)
    return mock_thread


def _mock_delete(*args, **kw):
    """Mock delete_namespaced_custom_object: returns thread whose .get() raises on sentinel."""
    namespace = kw.get("namespace", args[2] if len(args) > 2 else None)
    name = kw.get("name", args[4] if len(args) > 4 else None)
    if namespace == TIMEOUT:
        return create_error_thread(multiprocessing.TimeoutError())
    elif namespace == RUNTIME:
        return create_error_thread(RuntimeError())
    mock_thread = Mock()

    def get_with_exception(timeout=None):
        mock_delete_response(name)
        return None

    mock_thread.get = Mock(side_effect=get_with_exception)
    return mock_thread


def _mock_list(*args, **kw):
    """Mock list_namespaced_custom_object: returns thread whose .get() raises on sentinel."""
    namespace = kw.get("namespace", args[2] if len(args) > 2 else None)
    if namespace == TIMEOUT:
        return create_error_thread(multiprocessing.TimeoutError())
    elif namespace == RUNTIME:
        return create_error_thread(RuntimeError())
    return create_mock_thread(response=mock_list_response(*args, **kw))


def _mock_read_logs(*args, **kw):
    """Mock read_namespaced_pod_log: returns thread whose .get() raises on sentinel."""
    name = kw.get("name", args[1] if len(args) > 1 else None)
    if name == TIMEOUT:
        return create_error_thread(multiprocessing.TimeoutError())
    elif name == RUNTIME:
        return create_error_thread(RuntimeError())
    return create_mock_thread(response="log line 1\nlog line 2")


# --------------------------
# Test Helpers
# --------------------------


def sample_func() -> None:
    """Sample function used for FuncJob tests."""
    pass


async def async_func() -> None:
    """Sample async function used for FuncJob tests."""
    pass


def func_with_reserved_delimiter() -> None:
    print(
        """
__KUBEFLOW_FUNC_JOB_SCRIPT__
"""
    )


def sample_func_with_args(
    name: str,
    count: int,
) -> None:
    """Sample function with parameters."""
    pass


def _decorator(func: callable) -> callable:
    """Pass-through decorator for testing."""
    return func


@_decorator
def decorated_func() -> None:
    """Sample decorated function for testing."""
    pass


def _run_verify_backend_with_core_api(core_api: Mock) -> tuple[list[str], int]:
    """Helper to run verify_backend and capture warning logs."""

    logger_name = "kubeflow.spark.backends.kubernetes.backend"
    logger_obj = logging.getLogger(logger_name)

    class _ListHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:  # type: ignore[override]
            self.records.append(record)

    handler = _ListHandler()
    logger_obj.addHandler(handler)
    previous_level = logger_obj.level
    logger_obj.setLevel(logging.WARNING)

    try:
        with (
            patch("kubernetes.config.load_kube_config", return_value=None),
            patch("kubernetes.config.load_incluster_config", return_value=None),
            patch("kubernetes.client.CustomObjectsApi", return_value=Mock()),
            patch("kubernetes.client.CoreV1Api", return_value=core_api),
        ):
            KubernetesBackend(KubernetesBackendConfig())
    finally:
        logger_obj.removeHandler(handler)
        logger_obj.setLevel(previous_level)

    messages = [record.getMessage() for record in handler.records]
    call_count = core_api.read_namespaced_config_map.call_count
    return messages, call_count


# --------------------------
# Tests
# --------------------------


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with name option and executors",
            expected_status=SUCCESS,
            config={
                "num_executors": 3,
                "session_name": "test-session",
                "expected_name_prefix": "test-session",
            },
        ),
        TestCase(
            name="valid flow with auto generated name",
            expected_status=SUCCESS,
            config={
                "num_executors": None,
                "session_name": None,
                "expected_name_prefix": "spark-connect-",
            },
        ),
        TestCase(
            name="timeout error when creating session",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "session_name": "test-session"},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when creating session",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "session_name": "test-session"},
            expected_error=RuntimeError,
        ),
    ],
)
def test_create_session(kubernetes_backend, test_case):
    """Test KubernetesBackend._create_session with success and error scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        session_name = test_case.config.get("session_name")
        options = [Name(session_name)] if session_name else None

        info = kubernetes_backend._create_session(
            num_executors=test_case.config.get("num_executors"),
            options=options,
        )

        assert test_case.expected_status == SUCCESS
        assert info.name.startswith(test_case.config["expected_name_prefix"])
        assert info.state == SparkConnectState.PROVISIONING

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with existing session",
            expected_status=SUCCESS,
            config={"name": SPARK_CONNECT_READY},
            expected_output=SparkConnectState.READY,
        ),
        TestCase(
            name="session not found error",
            expected_status=FAILED,
            config={"name": "unknown-session"},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout error when getting session",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": SPARK_CONNECT_READY},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when getting session",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "name": SPARK_CONNECT_READY},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_session(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_session with success and error scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        info = kubernetes_backend.get_session(test_case.config["name"])

        assert test_case.expected_status == SUCCESS
        assert info.name == test_case.config["name"]
        assert info.state == test_case.expected_output

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="version metadata present with default namespace",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock({"kubeflow_spark_version": "1.2.3"}),
                "expect_warning": False,
                "expected_namespace": "kubeflow-system",
            },
        ),
        TestCase(
            name="version metadata present with custom component namespace",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock({"kubeflow_spark_version": "1.2.3"}),
                "expect_warning": False,
                "env": {common_constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR: "custom-spark-ns"},
                "expected_namespace": "custom-spark-ns",
            },
        ),
        TestCase(
            name="ConfigMap read error logs warning",
            expected_status=SUCCESS,
            config={
                "core_api": _build_core_api_mock(None, Exception("ConfigMap not found")),
                "expect_warning": True,
                "must_contain": [
                    "Spark Operator control-plane version info is not available",
                    "kubeflow-spark-public",
                    "ConfigMap not found",
                    "KUBEFLOW_SPARK_SYSTEM_NAMESPACE",
                ],
            },
        ),
    ],
)
def test_verify_backend(monkeypatch, test_case):
    """Test KubernetesBackend.verify_backend across version metadata scenarios."""

    core_api: Mock = test_case.config["core_api"]
    expect_warning: bool = test_case.config.get("expect_warning", False)
    must_contain: list[str] = test_case.config.get("must_contain", [])
    expected_namespace: str = test_case.config.get("expected_namespace", "kubeflow-system")

    # Clean environment variables before test execution
    monkeypatch.delenv(common_constants.KUBEFLOW_SPARK_NAMESPACE_ENV_VAR, raising=False)
    monkeypatch.delenv(common_constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR, raising=False)
    for k, v in test_case.config.get("env", {}).items():
        monkeypatch.setenv(k, v)

    warnings, call_count = _run_verify_backend_with_core_api(core_api)
    combined = "\n".join(warnings)

    assert call_count >= 1
    core_api.read_namespaced_config_map.assert_called_with(
        name="kubeflow-spark-public",
        namespace=expected_namespace,
    )

    if expect_warning:
        assert warnings, "Expected warning logs but found none"
        for text in must_contain:
            assert text in combined
        assert "kubeflow_spark_version" in combined
    else:
        assert "Spark Operator control-plane version info is not available" not in combined


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={},
        ),
        TestCase(
            name="timeout error when listing sessions",
            expected_status=FAILED,
            config={"namespace": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when listing sessions",
            expected_status=FAILED,
            config={"namespace": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_list_sessions(kubernetes_backend, test_case):
    """Test KubernetesBackend.list_sessions with success and error scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        sessions = kubernetes_backend.list_sessions()

        assert test_case.expected_status == SUCCESS
        assert len(sessions) == 2
        assert sessions[0].name == "session-1"
        assert sessions[1].name == "session-2"

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with existing session",
            expected_status=SUCCESS,
            config={"name": SPARK_CONNECT_READY},
        ),
        TestCase(
            name="session not found error",
            expected_status=FAILED,
            config={"name": "unknown-session"},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout error when deleting session",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": SPARK_CONNECT_READY},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when deleting session",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "name": SPARK_CONNECT_READY},
            expected_error=RuntimeError,
        ),
    ],
)
def test_delete_session(kubernetes_backend, test_case):
    """Test KubernetesBackend.delete_session with success and error scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)
        kubernetes_backend.delete_session(test_case.config["name"])

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with already ready session",
            expected_status=SUCCESS,
            config={"name": SPARK_CONNECT_READY},
            expected_output=SparkConnectState.READY,
        ),
        TestCase(
            name="runtime error when session has failed",
            expected_status=FAILED,
            config={"name": SPARK_CONNECT_FAILED},
            expected_error=RuntimeError,
        ),
    ],
)
def test_wait_for_session_ready(kubernetes_backend, test_case):
    """Test KubernetesBackend._wait_for_session_ready with different session states."""
    print("Executing test:", test_case.name)
    try:
        info = kubernetes_backend._wait_for_session_ready(test_case.config["name"], timeout=5)

        assert test_case.expected_status == SUCCESS
        assert info.state == test_case.expected_output

    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with all defaults",
            expected_status=SUCCESS,
            config={"name": SPARK_CONNECT_READY},
        ),
        TestCase(
            name="timeout error when reading pod logs",
            expected_status=FAILED,
            config={"pod_name": TIMEOUT, "name": SPARK_CONNECT_READY},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error when reading pod logs",
            expected_status=FAILED,
            config={"pod_name": RUNTIME, "name": SPARK_CONNECT_READY},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_session_logs(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_session_logs with success and error scenarios."""
    print("Executing test:", test_case.name)
    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)

        # Mock get_session so execution always reaches the log-reading code path.
        pod_name = test_case.config.get("pod_name", f"{test_case.config['name']}-0")
        kubernetes_backend.get_session = Mock(return_value=Mock(driver_pod_name=pod_name))

        with patch(
            "kubeflow.spark.backends.kubernetes.backend.read_pod_logs",
        ) as mock_read_pod_logs:
            if test_case.expected_status == SUCCESS:
                mock_read_pod_logs.return_value = iter(
                    [
                        "log line 1",
                        "log line 2",
                    ]
                )

                logs = list(
                    kubernetes_backend.get_session_logs(
                        test_case.config["name"],
                        follow=False,
                    )
                )

                assert len(logs) == 2
                assert logs[0] == "log line 1"

                mock_read_pod_logs.assert_called_once_with(
                    core_api=kubernetes_backend.core_api,
                    namespace=DEFAULT_NAMESPACE,
                    pod_name=pod_name,
                    follow=False,
                )

            else:
                mock_read_pod_logs.side_effect = test_case.expected_error()

                with pytest.raises(test_case.expected_error):
                    list(
                        kubernetes_backend.get_session_logs(
                            test_case.config["name"],
                            follow=False,
                        )
                    )

    except Exception as e:
        if test_case.expected_status == FAILED:
            assert type(e) is test_case.expected_error
        else:
            raise
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="in-cluster returns svc URL and no process",
            expected_status=SUCCESS,
            config={"in_cluster": True},
            expected_output={"url_contains": ".svc:", "proc_is_none": True},
        ),
        TestCase(
            name="out-of-cluster starts port-forward and returns localhost URL",
            expected_status=SUCCESS,
            config={"in_cluster": False},
            expected_output={"url": "sc://127.0.0.1:15002", "proc_is_none": False},
        ),
        TestCase(
            name="out-of-cluster without pod or service name raises",
            expected_status=FAILED,
            config={"in_cluster": False, "service_name": None},
            expected_error=RuntimeError,
            expected_output="No port-forward target",
        ),
    ],
)
def test_get_connect_url(kubernetes_backend, test_case):
    """Test get_connect_url for in-cluster, port-forward, and not-ready scenarios."""
    print("Executing test:", test_case.name)
    info = SparkConnectInfo(
        name="test-session",
        namespace="default",
        state=SparkConnectState.READY,
        service_name=test_case.config.get("service_name", "test-session-server"),
    )

    if test_case.config["in_cluster"]:
        with patch.dict("os.environ", {"KUBERNETES_SERVICE_HOST": "10.96.0.1"}, clear=False):
            url, proc = kubernetes_backend.get_connect_url(info)
    else:
        mock_popen = Mock()
        mock_popen.poll.return_value = None
        with (
            patch.dict(
                "os.environ",
                {"KUBERNETES_SERVICE_HOST": "", "SPARK_CONNECT_LOCAL_PORT": "15002"},
                clear=False,
            ),
            patch(
                "kubeflow.spark.backends.kubernetes.backend.subprocess.Popen",
                return_value=mock_popen,
            ),
            patch("kubeflow.spark.backends.kubernetes.backend.time.sleep"),
            patch.object(kubernetes_backend, "_wait_for_connect_port", return_value=True),
        ):
            if test_case.expected_status == FAILED:
                with pytest.raises(
                    test_case.expected_error,
                    match=test_case.expected_output,
                ):
                    kubernetes_backend.get_connect_url(info)
                print("test execution complete")
                return
            url, proc = kubernetes_backend.get_connect_url(info)

    if "url_contains" in test_case.expected_output:
        assert test_case.expected_output["url_contains"] in url
    else:
        assert url == test_case.expected_output["url"]

    if test_case.expected_output["proc_is_none"]:
        assert proc is None
    else:
        assert proc is mock_popen

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="TCP connect succeeds returns True",
            expected_status=SUCCESS,
            config={"side_effect": None},
            expected_output=True,
        ),
        TestCase(
            name="TCP connect never succeeds returns False",
            expected_status=SUCCESS,
            config={"side_effect": OSError("Connection refused")},
            expected_output=False,
        ),
    ],
)
def test_wait_for_connect_port(kubernetes_backend, test_case):
    """Test _wait_for_connect_port returns True on success and False on timeout."""
    print("Executing test:", test_case.name)
    if test_case.config["side_effect"] is None:
        with patch(
            "kubeflow.spark.backends.kubernetes.backend.socket.create_connection"
        ) as mock_conn:
            mock_conn.return_value.__enter__ = Mock(return_value=None)
            mock_conn.return_value.__exit__ = Mock(return_value=False)
            result = kubernetes_backend._wait_for_connect_port("127.0.0.1", 15002, timeout_sec=2)
    else:
        with patch(
            "kubeflow.spark.backends.kubernetes.backend.socket.create_connection",
            side_effect=test_case.config["side_effect"],
        ):
            result = kubernetes_backend._wait_for_connect_port("127.0.0.1", 15002, timeout_sec=1)

    assert result is test_case.expected_output
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid spark connect url",
            expected_status=SUCCESS,
            config={"url": "sc://localhost:15002"},
        ),
        TestCase(
            name="invalid http url error",
            expected_status=FAILED,
            config={"url": "http://localhost:15002"},
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid empty url error",
            expected_status=FAILED,
            config={"url": ""},
            expected_error=ValueError,
        ),
        TestCase(
            name="missing hostname error",
            expected_status=FAILED,
            config={"url": "sc://:15002"},
            expected_error=ValueError,
        ),
        TestCase(
            name="missing hostname and malformed port error",
            expected_status=FAILED,
            config={"url": "sc://:abc"},
            expected_error=ValueError,
        ),
    ],
)
def test_validate_spark_connect_url(test_case):
    """Test URL validation for Spark Connect URLs."""
    print("Executing test:", test_case.name)
    try:
        result = validate_spark_connect_url(test_case.config["url"])
        assert test_case.expected_status == SUCCESS
        assert result is True
    except Exception as e:
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid flow with name option",
            expected_status=SUCCESS,
            config={"session_name": "custom-session"},
        ),
        TestCase(
            name="valid flow without options",
            expected_status=SUCCESS,
            config={"session_name": None},
        ),
        TestCase(
            name="create succeeds, wait fails",
            expected_status=FAILED,
            config={"session_name": "test-session", "wait_error": RuntimeError("Wait failed")},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="create succeeds, connect fails",
            expected_status=FAILED,
            config={
                "session_name": "test-session",
                "connect_error": RuntimeError("Connect failed"),
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="create itself fails",
            expected_status=FAILED,
            config={"session_name": "test-session", "create_error": RuntimeError("Create failed")},
            expected_error=RuntimeError,
        ),
    ],
)
def test_create_and_connect(kubernetes_backend, test_case):
    """Test create_and_connect with and without Name option."""
    print("Executing test:", test_case.name)
    options = [Name(test_case.config["session_name"])] if test_case.config["session_name"] else None
    session_name = test_case.config["session_name"] or "spark-connect-abc"
    ready_info = SparkConnectInfo(
        name=session_name,
        namespace=DEFAULT_NAMESPACE,
        state=SparkConnectState.READY,
        service_name="svc",
    )

    create_error = test_case.config.get("create_error")
    wait_error = test_case.config.get("wait_error")
    connect_error = test_case.config.get("connect_error")
    with (
        patch.object(
            kubernetes_backend,
            "_create_session",
            side_effect=create_error,
            return_value=ready_info,
        ) as mock_create,
        patch.object(
            kubernetes_backend,
            "_wait_for_session_ready",
            side_effect=wait_error,
            return_value=ready_info,
        ),
        patch.object(
            kubernetes_backend,
            "connect",
            side_effect=connect_error,
            return_value=MagicMock(),
        ),
        patch.object(kubernetes_backend, "delete_session") as mock_delete,
    ):
        try:
            kubernetes_backend.create_and_connect(options=options)
            assert test_case.expected_status == SUCCESS
            mock_delete.assert_not_called()
        except Exception as e:
            assert type(e) is test_case.expected_error
            if create_error:
                mock_delete.assert_not_called()
            else:
                mock_delete.assert_called_once_with(session_name)

        if not create_error:
            mock_create.assert_called_once()
            assert mock_create.call_args.kwargs.get("options") == options
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid remote file job",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args=["--date", "2026-06-30"],
                ),
            },
        ),
        TestCase(
            name="valid local file job",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="local:///opt/spark/job.py",
                ),
            },
        ),
        TestCase(
            name="empty file source",
            expected_status=FAILED,
            config={
                "job": FileJob(file_source=""),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="arguments not list",
            expected_status=FAILED,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args="invalid",
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="arguments contain non string",
            expected_status=FAILED,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args=["ok", 1],
                ),
            },
            expected_error=ValueError,
        ),
    ],
)
def test_validate_file_job(kubernetes_backend, test_case):
    """Test KubernetesBackend._validate_file_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend._validate_file_job(
            test_case.config["job"],
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("hello", True),
        (123, True),
        (3.14, True),
        (True, True),
        (None, True),
        ([1, "a", False, None], True),
        ((1, 2, "a"), True),
        ({"a": 1, "b": [1, 2, None]}, True),
        (float("inf"), False),
        (float("-inf"), False),
        (float("nan"), False),
        ({1: "value"}, False),
        (object(), False),
    ],
)
def test_is_supported_func_arg(
    kubernetes_backend,
    value,
    expected,
):
    """Test KubernetesBackend._is_supported_func_arg()."""

    assert kubernetes_backend._is_supported_func_arg(value) is expected


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid function job",
            expected_status=SUCCESS,
            config={
                "job": FuncJob(
                    func=sample_func,
                ),
            },
        ),
        TestCase(
            name="non callable function",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func="not-callable",
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="lambda function",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=lambda: None,
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="async function",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=async_func,
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="decorated function",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=decorated_func,
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="func_args unsupported value",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=sample_func,
                    func_args={
                        "date": datetime.now(),
                    },
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="func_args not dict",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=sample_func,
                    func_args="invalid",
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="func_args keys not strings",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=sample_func,
                    func_args={1: "value"},
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="func source contains reserved heredoc delimiter",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=func_with_reserved_delimiter,
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="valid func_args",
            expected_status=SUCCESS,
            config={
                "job": FuncJob(
                    func=sample_func_with_args,
                    func_args={
                        "name": "spark",
                        "count": 1,
                    },
                ),
            },
        ),
        TestCase(
            name="func_args missing required argument",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=sample_func_with_args,
                    func_args={
                        "name": "spark",
                    },
                ),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="func_args unexpected keyword",
            expected_status=FAILED,
            config={
                "job": FuncJob(
                    func=sample_func_with_args,
                    func_args={
                        "name": "spark",
                        "count": 1,
                        "extra": True,
                    },
                ),
            },
            expected_error=ValueError,
        ),
    ],
)
def test_validate_func_job(kubernetes_backend, test_case):
    """Test KubernetesBackend._validate_func_job()."""

    print("Executing test:", test_case.name)

    try:
        kubernetes_backend._validate_func_job(
            test_case.config["job"],
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("Test execution complete.")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid file job",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                ),
            },
        ),
        TestCase(
            name="valid function job",
            expected_status=SUCCESS,
            config={
                "job": FuncJob(
                    func=sample_func,
                ),
            },
        ),
        TestCase(
            name="invalid job type",
            expected_status=FAILED,
            config={
                "job": "invalid-job",
            },
            expected_error=TypeError,
        ),
    ],
)
def test_validate_job(kubernetes_backend, test_case):
    """Test KubernetesBackend._validate_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend._validate_job(
            test_case.config["job"],
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid remote file submission",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args=["--date", "2026-06-30"],
                ),
            },
        ),
        TestCase(
            name="timeout creating SparkApplication",
            expected_status=FAILED,
            config={
                "namespace": TIMEOUT,
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                ),
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error creating SparkApplication",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                ),
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="invalid file job submission",
            expected_status=FAILED,
            config={
                "job": FileJob(file_source=""),
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="valid function job submission",
            expected_status=SUCCESS,
            config={
                "job": FuncJob(
                    func=sample_func,
                ),
                "use_mock_command": True,
            },
        ),
        TestCase(
            name="valid remote file submission with spark conf",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args=["--date", "2026-06-30"],
                ),
                "spark_conf": {
                    "spark.executor.memory": "4g",
                    "spark.sql.shuffle.partitions": "10",
                },
            },
        ),
        TestCase(
            name="valid remote file submission with options",
            expected_status=SUCCESS,
            config={
                "job": FileJob(
                    file_source="s3://bucket/job.py",
                    args=["--date", "2026-06-30"],
                ),
                "options": [
                    Name("custom-job"),
                    Labels({"team": "ml"}),
                ],
            },
        ),
    ],
)
def test_submit_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.submit_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get(
            "namespace",
            DEFAULT_NAMESPACE,
        )

        if test_case.config.get("use_mock_command"):
            with patch(
                "kubeflow.spark.backends.kubernetes.backend.get_spark_application_cr_from_func_job",
            ) as mock_build:
                mock_build.return_value = get_spark_application(
                    "spark-job-test",
                )

                job = kubernetes_backend.submit_job(
                    job=test_case.config["job"],
                    options=test_case.config.get("options"),
                    spark_conf=test_case.config.get("spark_conf"),
                )

                mock_build.assert_called_once()

                assert mock_build.call_args.kwargs["func"] == test_case.config["job"].func
                assert mock_build.call_args.kwargs["func_args"] == test_case.config["job"].func_args
                if test_case.config.get("options"):
                    assert mock_build.call_args.kwargs["options"] == test_case.config["options"]
                    assert mock_build.call_args.kwargs["backend"] is kubernetes_backend
                assert mock_build.call_args.kwargs["spark_conf"] == test_case.config.get(
                    "spark_conf"
                )

        else:
            job = kubernetes_backend.submit_job(
                job=test_case.config["job"],
                options=test_case.config.get("options"),
                spark_conf=test_case.config.get("spark_conf"),
            )

        assert test_case.expected_status == SUCCESS

        if test_case.config.get("options"):
            assert job.name == "custom-job"
        else:
            assert job.name.startswith("spark-job-")

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="submitted job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-submitted",
                "state": "SUBMITTED",
            },
            expected_output=SparkJobStatus.CREATED,
        ),
        TestCase(
            name="running job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-running",
                "state": "RUNNING",
            },
            expected_output=SparkJobStatus.RUNNING,
        ),
        TestCase(
            name="succeeding job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-succeeding",
                "state": "SUCCEEDING",
            },
            expected_output=SparkJobStatus.RUNNING,
        ),
        TestCase(
            name="suspending job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-suspending",
                "state": "SUSPENDING",
            },
            expected_output=SparkJobStatus.RUNNING,
        ),
        TestCase(
            name="suspended job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-suspended",
                "state": "SUSPENDED",
            },
            expected_output=SparkJobStatus.RUNNING,
        ),
        TestCase(
            name="resuming job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-resuming",
                "state": "RESUMING",
            },
            expected_output=SparkJobStatus.RUNNING,
        ),
        TestCase(
            name="completed job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-completed",
                "state": "COMPLETED",
            },
            expected_output=SparkJobStatus.COMPLETED,
        ),
        TestCase(
            name="failed job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-failed",
                "state": "FAILED",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="submission failed job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-submission-failed",
                "state": "SUBMISSION_FAILED",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="failing job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-failing",
                "state": "FAILING",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="pending rerun job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-pending-rerun",
                "state": "PENDING_RERUN",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="invalidating job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-invalidating",
                "state": "INVALIDATING",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="unknown state job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-unknown",
                "state": "UNKNOWN",
            },
            expected_output=SparkJobStatus.FAILED,
        ),
        TestCase(
            name="job not found",
            expected_status=FAILED,
            config={
                "job_name": "unknown-job",
                "api_status": 404,
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="api error getting job",
            expected_status=FAILED,
            config={
                "job_name": "spark-job-api-error",
                "api_status": 500,
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="runtime error getting job",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
                "job_name": "spark-job-runtime",
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="new job without status",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-new",
                "no_status": True,
            },
            expected_output=SparkJobStatus.CREATED,
        ),
    ],
)
def test_get_job(kubernetes_backend, test_case):
    """Test get_job."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get(
            "namespace",
            DEFAULT_NAMESPACE,
        )

        if test_case.expected_status == SUCCESS:
            with patch(
                "kubeflow.spark.backends.kubernetes.backend.models.SparkV1beta2SparkApplication.from_dict"
            ) as mock_from_dict:
                if test_case.config.get("no_status"):
                    mock_from_dict.return_value = get_spark_application(
                        name=test_case.config["job_name"],
                        state=None,
                    )
                else:
                    mock_from_dict.return_value = get_spark_application(
                        name=test_case.config["job_name"],
                        state=test_case.config["state"],
                    )

                job = kubernetes_backend.get_job(
                    test_case.config["job_name"],
                )

                assert job.name == test_case.config["job_name"]
                assert job.status == test_case.expected_output

        else:
            api_status = test_case.config.get("api_status")

            if api_status is not None:
                with patch.object(
                    kubernetes_backend.custom_api,
                    "get_namespaced_custom_object",
                    side_effect=client.ApiException(status=api_status),
                ):
                    with pytest.raises(RuntimeError) as exc_info:
                        kubernetes_backend.get_job(
                            test_case.config["job_name"],
                        )

                    if api_status == 404:
                        assert "Spark job not found" in str(exc_info.value)
                    else:
                        assert "Failed to get Spark job" in str(exc_info.value)

            else:
                kubernetes_backend.get_job(
                    test_case.config["job_name"],
                )

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="list all jobs",
            expected_status=SUCCESS,
            config={},
            expected_output=4,
        ),
        TestCase(
            name="filter created jobs",
            expected_status=SUCCESS,
            config={
                "status": {SparkJobStatus.CREATED},
            },
            expected_output=1,
        ),
        TestCase(
            name="filter running jobs",
            expected_status=SUCCESS,
            config={
                "status": {SparkJobStatus.RUNNING},
            },
            expected_output=1,
        ),
        TestCase(
            name="filter completed jobs",
            expected_status=SUCCESS,
            config={
                "status": {SparkJobStatus.COMPLETED},
            },
            expected_output=1,
        ),
        TestCase(
            name="filter failed jobs",
            expected_status=SUCCESS,
            config={
                "status": {SparkJobStatus.FAILED},
            },
            expected_output=1,
        ),
        TestCase(
            name="timeout listing jobs",
            expected_status=FAILED,
            config={
                "namespace": TIMEOUT,
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error listing jobs",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_list_jobs(kubernetes_backend, test_case):
    """Test list_jobs."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get(
            "namespace",
            DEFAULT_NAMESPACE,
        )

        jobs = kubernetes_backend.list_jobs(
            status=test_case.config.get("status"),
        )

        if test_case.expected_status == SUCCESS:
            assert len(jobs) == test_case.expected_output

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid delete job",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-delete",
            },
        ),
        TestCase(
            name="job not found",
            expected_status=FAILED,
            config={
                "job_name": "unknown-job",
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout deleting job",
            expected_status=FAILED,
            config={
                "namespace": TIMEOUT,
                "job_name": "spark-job-timeout",
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error deleting job",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
                "job_name": "spark-job-runtime",
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_delete_job(kubernetes_backend, test_case):
    """Test delete_job."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get(
            "namespace",
            DEFAULT_NAMESPACE,
        )

        kubernetes_backend.delete_job(
            test_case.config["job_name"],
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="job reaches target state",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-completed",
                "job_status": SparkJobStatus.COMPLETED,
                "target_status": {SparkJobStatus.COMPLETED},
            },
        ),
        TestCase(
            name="job reaches default completed state",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-completed",
                "job_status": SparkJobStatus.COMPLETED,
                "target_status": None,
            },
        ),
        TestCase(
            name="job fails before reaching target state",
            expected_status=FAILED,
            config={
                "job_name": "spark-job-failed",
                "job_status": SparkJobStatus.FAILED,
                "target_status": {SparkJobStatus.COMPLETED},
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="job wait timeout",
            expected_status=FAILED,
            config={
                "job_name": "spark-job-running",
                "job_status": SparkJobStatus.RUNNING,
                "target_status": {SparkJobStatus.COMPLETED},
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="job reaches failed target state",
            expected_status=SUCCESS,
            config={
                "job_name": "spark-job-failed",
                "job_status": SparkJobStatus.FAILED,
                "target_status": {SparkJobStatus.FAILED},
            },
        ),
        TestCase(
            name="runtime error while polling",
            expected_status=FAILED,
            config={
                "raise_error": RuntimeError(),
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout error while polling",
            expected_status=FAILED,
            config={
                "raise_error": TimeoutError(),
            },
            expected_error=TimeoutError,
        ),
    ],
)
def test_wait_for_job_status(kubernetes_backend, test_case):
    """Test wait_for_job_status."""
    print("Executing test:", test_case.name)

    if "raise_error" in test_case.config:
        with patch.object(
            kubernetes_backend,
            "get_job",
            side_effect=test_case.config["raise_error"],
        ):
            if test_case.expected_status == SUCCESS:
                kubernetes_backend.wait_for_job_status(
                    name="test-job",
                    timeout=1,
                )
            else:
                with pytest.raises(test_case.expected_error):
                    kubernetes_backend.wait_for_job_status(
                        name="test-job",
                        timeout=1,
                    )

    else:
        mock_job = Mock()
        mock_job.name = test_case.config["job_name"]
        mock_job.status = test_case.config["job_status"]

        with patch.object(
            kubernetes_backend,
            "get_job",
            return_value=mock_job,
        ):
            kwargs = {
                "name": test_case.config["job_name"],
                "timeout": 1,
                "polling_interval": 1,
            }

            if test_case.config["target_status"] is not None:
                kwargs["status"] = test_case.config["target_status"]

            if test_case.expected_status == SUCCESS:
                job = kubernetes_backend.wait_for_job_status(**kwargs)
                assert job.status == test_case.config["job_status"]
            else:
                with pytest.raises(test_case.expected_error):
                    kubernetes_backend.wait_for_job_status(**kwargs)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="get logs",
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
            name="driver pod missing",
            expected_status=FAILED,
            config={
                "driver_pod_name": None,
            },
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout reading logs",
            expected_status=FAILED,
            config={
                "read_logs_error": TimeoutError(),
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error reading logs",
            expected_status=FAILED,
            config={
                "read_logs_error": RuntimeError(),
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_job_logs(kubernetes_backend, test_case):
    """Test get_job_logs."""
    print("Executing test:", test_case.name)

    try:
        mock_job = Mock()

        if "driver_pod_name" in test_case.config:
            mock_job.driver_pod_name = test_case.config["driver_pod_name"]
        else:
            mock_job.driver_pod_name = "spark-job-driver"

        with (
            patch.object(
                kubernetes_backend,
                "get_job",
                return_value=mock_job,
            ),
            patch(
                "kubeflow.spark.backends.kubernetes.backend.read_pod_logs",
            ) as mock_read_pod_logs,
        ):
            if test_case.expected_status == SUCCESS:
                mock_read_pod_logs.return_value = iter(
                    [
                        "log line 1",
                        "log line 2",
                    ]
                )

                logs = list(
                    kubernetes_backend.get_job_logs(
                        "spark-job",
                        follow=test_case.config.get("follow", False),
                    )
                )

                assert logs == test_case.expected_output

                mock_read_pod_logs.assert_called_once_with(
                    core_api=kubernetes_backend.core_api,
                    namespace=kubernetes_backend.namespace,
                    pod_name="spark-job-driver",
                    follow=test_case.config.get("follow", False),
                )

            elif "driver_pod_name" in test_case.config:
                with pytest.raises(test_case.expected_error):
                    list(
                        kubernetes_backend.get_job_logs(
                            "spark-job",
                            follow=test_case.config.get("follow", False),
                        )
                    )

                mock_read_pod_logs.assert_not_called()

            else:
                mock_read_pod_logs.side_effect = test_case.config["read_logs_error"]

                with pytest.raises(test_case.expected_error):
                    list(
                        kubernetes_backend.get_job_logs(
                            "spark-job",
                            follow=test_case.config.get("follow", False),
                        )
                    )

                mock_read_pod_logs.assert_called_once()

    except Exception as e:
        if test_case.expected_status == FAILED:
            assert type(e) is test_case.expected_error
        else:
            raise

    print("test execution complete")


# --------------------------
# Scheduled Spark jobs
# --------------------------


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid file job schedule",
            expected_status=SUCCESS,
            config={
                "job": FileJob(file_source="s3://bucket/job.py"),
                "schedule": "0 2 * * *",
            },
        ),
        TestCase(
            name="all schedule fields and options",
            expected_status=SUCCESS,
            config={
                "job": FileJob(file_source="s3://bucket/job.py", args=["--date", "today"]),
                "schedule": "@every 5m",
                "time_zone": "UTC",
                "concurrency_policy": ConcurrencyPolicy.FORBID,
                "suspend": True,
                "num_executors": 3,
                "spark_conf": {"spark.sql.shuffle.partitions": "10"},
                "options": [Name("nightly-etl"), Labels({"team": "ml"})],
            },
        ),
        TestCase(
            name="valid function job schedule",
            expected_status=SUCCESS,
            config={
                "job": FuncJob(func=sample_func),
                "schedule": "0 * * * *",
            },
        ),
        TestCase(
            name="invalid file job",
            expected_status=FAILED,
            config={"job": FileJob(file_source=""), "schedule": "0 2 * * *"},
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid job type",
            expected_status=FAILED,
            config={"job": "not-a-job", "schedule": "0 2 * * *"},
            expected_error=TypeError,
        ),
        TestCase(
            name="unknown concurrency policy",
            expected_status=FAILED,
            config={
                "job": FileJob(file_source="s3://bucket/job.py"),
                "schedule": "0 2 * * *",
                "concurrency_policy": "forbid",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="name too long for run names",
            expected_status=FAILED,
            config={
                "job": FileJob(file_source="s3://bucket/job.py"),
                "schedule": "0 2 * * *",
                "options": [Name("a" * 44)],
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="timeout creating ScheduledSparkApplication",
            expected_status=FAILED,
            config={
                "namespace": TIMEOUT,
                "job": FileJob(file_source="s3://bucket/job.py"),
                "schedule": "0 2 * * *",
            },
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error creating ScheduledSparkApplication",
            expected_status=FAILED,
            config={
                "namespace": RUNTIME,
                "job": FileJob(file_source="s3://bucket/job.py"),
                "schedule": "0 2 * * *",
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_schedule_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.schedule_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)

        scheduled_job = kubernetes_backend.schedule_job(
            job=test_case.config["job"],
            schedule=test_case.config["schedule"],
            time_zone=test_case.config.get("time_zone"),
            concurrency_policy=test_case.config.get("concurrency_policy"),
            suspend=test_case.config.get("suspend"),
            num_executors=test_case.config.get("num_executors"),
            options=test_case.config.get("options"),
            spark_conf=test_case.config.get("spark_conf"),
        )

        assert test_case.expected_status == SUCCESS

        create = kubernetes_backend.custom_api.create_namespaced_custom_object
        kwargs = create.call_args.kwargs
        assert kwargs["plural"] == constants.SCHEDULED_SPARK_APPLICATION_PLURAL
        assert kwargs["namespace"] == DEFAULT_NAMESPACE
        body = kwargs["body"]
        assert body["kind"] == constants.SCHEDULED_SPARK_APPLICATION_KIND
        assert body["spec"]["schedule"] == test_case.config["schedule"]
        assert body["spec"]["template"]["mode"] == "cluster"

        assert scheduled_job.schedule == test_case.config["schedule"]
        assert scheduled_job.namespace == DEFAULT_NAMESPACE

        if test_case.config.get("options"):
            assert scheduled_job.name == "nightly-etl"
            assert body["metadata"]["labels"]["team"] == "ml"
            assert body["spec"]["timeZone"] == "UTC"
            assert body["spec"]["concurrencyPolicy"] == "Forbid"
            assert body["spec"]["suspend"] is True
            assert scheduled_job.suspend is True
            assert scheduled_job.concurrency_policy == "Forbid"
            assert body["spec"]["template"]["executor"]["instances"] == 3
            assert body["spec"]["template"]["sparkConf"]["spark.sql.shuffle.partitions"] == "10"
        else:
            assert scheduled_job.name.startswith("spark-job-")
            assert "timeZone" not in body["spec"]
            assert body["spec"]["concurrencyPolicy"] == "Allow"
            assert scheduled_job.concurrency_policy == "Allow"
            assert "suspend" not in body["spec"]

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="scheduled job found",
            expected_status=SUCCESS,
            config={"name": "scheduled-nightly"},
        ),
        TestCase(
            name="scheduled job not found",
            expected_status=FAILED,
            config={"name": "unknown-schedule"},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout getting scheduled job",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": "scheduled-nightly"},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error getting scheduled job",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "name": "scheduled-nightly"},
            expected_error=RuntimeError,
        ),
    ],
)
def test_get_scheduled_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.get_scheduled_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)

        scheduled_job = kubernetes_backend.get_scheduled_job(test_case.config["name"])

        assert test_case.expected_status == SUCCESS
        get = kubernetes_backend.custom_api.get_namespaced_custom_object
        assert get.call_args.kwargs["plural"] == constants.SCHEDULED_SPARK_APPLICATION_PLURAL
        assert scheduled_job.name == "scheduled-nightly"
        assert scheduled_job.schedule == "0 2 * * *"
        assert scheduled_job.schedule_state == "Scheduled"
        assert scheduled_job.last_run_name == "scheduled-nightly-1798000000"
        assert scheduled_job.next_run == datetime(2026, 12, 21, 2, 0, 0)

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="list scheduled jobs",
            expected_status=SUCCESS,
            config={},
            expected_output=["scheduled-1", "scheduled-2"],
        ),
        TestCase(
            name="timeout listing scheduled jobs",
            expected_status=FAILED,
            config={"namespace": TIMEOUT},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error listing scheduled jobs",
            expected_status=FAILED,
            config={"namespace": RUNTIME},
            expected_error=RuntimeError,
        ),
    ],
)
def test_list_scheduled_jobs(kubernetes_backend, test_case):
    """Test KubernetesBackend.list_scheduled_jobs()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)

        scheduled_jobs = kubernetes_backend.list_scheduled_jobs()

        assert test_case.expected_status == SUCCESS
        listing = kubernetes_backend.custom_api.list_namespaced_custom_object
        assert listing.call_args.kwargs["plural"] == constants.SCHEDULED_SPARK_APPLICATION_PLURAL
        assert [j.name for j in scheduled_jobs] == test_case.expected_output
        assert scheduled_jobs[0].schedule_state == "Scheduled"
        assert scheduled_jobs[1].schedule_state == common_constants.UNKNOWN

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid delete scheduled job",
            expected_status=SUCCESS,
            config={"name": "scheduled-nightly"},
        ),
        TestCase(
            name="scheduled job not found",
            expected_status=FAILED,
            config={"name": "unknown-schedule"},
            expected_error=RuntimeError,
        ),
        TestCase(
            name="timeout deleting scheduled job",
            expected_status=FAILED,
            config={"namespace": TIMEOUT, "name": "scheduled-nightly"},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="runtime error deleting scheduled job",
            expected_status=FAILED,
            config={"namespace": RUNTIME, "name": "scheduled-nightly"},
            expected_error=RuntimeError,
        ),
    ],
)
def test_delete_scheduled_job(kubernetes_backend, test_case):
    """Test KubernetesBackend.delete_scheduled_job()."""
    print("Executing test:", test_case.name)

    try:
        kubernetes_backend.namespace = test_case.config.get("namespace", DEFAULT_NAMESPACE)

        kubernetes_backend.delete_scheduled_job(test_case.config["name"])

        assert test_case.expected_status == SUCCESS
        delete = kubernetes_backend.custom_api.delete_namespaced_custom_object
        assert delete.call_args.kwargs["plural"] == constants.SCHEDULED_SPARK_APPLICATION_PLURAL
        assert delete.call_args.kwargs["name"] == test_case.config["name"]

    except Exception as e:
        assert type(e) is test_case.expected_error

    print("test execution complete")

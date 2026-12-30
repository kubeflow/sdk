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

"""Unit tests for the ConfigMap workspace store, against a mocked CoreV1Api."""

import base64
import hashlib
import logging
from unittest.mock import Mock, patch

from kubernetes import client
import pytest

from kubeflow.test.common import DEFAULT_NAMESPACE, FAILED, SUCCESS, TestCase
from kubeflow.trainer.workspace import constants
from kubeflow.trainer.workspace.stores import ConfigMapStore
from kubeflow.trainer.workspace.types import (
    WorkspaceError,
    WorkspaceRef,
    WorkspaceSnapshot,
    WorkspaceTooLargeError,
)

JOB_NAME = "a1b2c3d4e5f"
SUFFIX = "x7k2q"
CONFIG_MAP_NAME = f"{JOB_NAME}-workspace-{SUFFIX}"
ARCHIVE = b"\x1f\x8b fake archive bytes"
SHA256 = hashlib.sha256(ARCHIVE).hexdigest()
SNAPSHOT = WorkspaceSnapshot(
    sha256=SHA256, size_bytes=len(ARCHIVE), files=["a.py"], archive=ARCHIVE
)
REF = WorkspaceRef(
    store="configmap", sha256=SHA256, location=CONFIG_MAP_NAME, extra={"submission": SUFFIX}
)


def api_exception(status: int, body: str = "") -> client.ApiException:
    error = client.ApiException(status=status, reason="Reason")
    error.body = body
    return error


def stored_config_map(
    archive: bytes = ARCHIVE, sha256: str = SHA256, owners: list | None = None
) -> client.V1ConfigMap:
    return client.V1ConfigMap(
        metadata=client.V1ObjectMeta(
            name=CONFIG_MAP_NAME,
            annotations={constants.WORKSPACE_SHA256_ANNOTATION: sha256},
            owner_references=owners,
        ),
        binary_data={constants.ARCHIVE_FILENAME: base64.b64encode(archive).decode("ascii")},
    )


@pytest.fixture
def core_api() -> Mock:
    return Mock(spec=client.CoreV1Api)


@pytest.fixture(autouse=True)
def fixed_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the random per-upload suffix of the ConfigMap name predictable."""
    monkeypatch.setattr(ConfigMapStore, "_random_suffix", staticmethod(lambda: SUFFIX))


def test_upload_creates_immutable_config_map(core_api: Mock) -> None:
    ref = ConfigMapStore(core_api).upload(SNAPSHOT, job_name=JOB_NAME, namespace=DEFAULT_NAMESPACE)

    assert ref == REF
    core_api.create_namespaced_config_map.assert_called_once()
    kwargs = core_api.create_namespaced_config_map.call_args.kwargs
    assert kwargs["namespace"] == DEFAULT_NAMESPACE
    body: client.V1ConfigMap = kwargs["body"]
    assert body.metadata.name == CONFIG_MAP_NAME
    assert body.metadata.namespace == DEFAULT_NAMESPACE
    assert body.metadata.labels == {
        "trainer.kubeflow.org/trainjob-name": JOB_NAME,
        "app.kubernetes.io/managed-by": "kubeflow-sdk",
    }
    assert body.metadata.annotations == {"trainer.kubeflow.org/workspace-sha256": SHA256}
    assert body.metadata.owner_references is None
    assert body.immutable is True
    assert body.data is None
    assert base64.b64decode(body.binary_data["workspace.tar.gz"]) == ARCHIVE


def test_upload_rejects_oversized_snapshot_before_any_api_call(core_api: Mock) -> None:
    archive = b"x" * (constants.CONFIGMAP_MAX_SIZE_BYTES + 1)
    snapshot = WorkspaceSnapshot(
        sha256=hashlib.sha256(archive).hexdigest(),
        size_bytes=len(archive),
        files=[],
        archive=archive,
    )

    with pytest.raises(WorkspaceTooLargeError, match="900 KiB limit"):
        ConfigMapStore(core_api).upload(snapshot, job_name=JOB_NAME, namespace=DEFAULT_NAMESPACE)
    core_api.create_namespaced_config_map.assert_not_called()


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="403 explains the missing RBAC",
            expected_status=FAILED,
            config={"create_error": api_exception(403)},
            expected_error=WorkspaceError,
            expected_output="create, get, patch and delete verbs on configmaps in namespace default",
        ),
        TestCase(
            name="413 means too large",
            expected_status=FAILED,
            config={"create_error": api_exception(413)},
            expected_error=WorkspaceTooLargeError,
            expected_output="OCI, S3",
        ),
        TestCase(
            name="422 too long means too large",
            expected_status=FAILED,
            config={
                "create_error": api_exception(
                    422,
                    '{"message": "ConfigMap is invalid: []: Too long: must have at most 1048576 bytes"}',
                )
            },
            expected_error=WorkspaceTooLargeError,
            expected_output="too large",
        ),
        TestCase(
            name="other 422 is a generic error",
            expected_status=FAILED,
            config={"create_error": api_exception(422, "metadata.name: Invalid value")},
            expected_error=WorkspaceError,
            expected_output=f"Failed to create ConfigMap default/{CONFIG_MAP_NAME}: 422",
        ),
        TestCase(
            name="409 is an error, an existing ConfigMap is never reused",
            expected_status=FAILED,
            config={"create_error": api_exception(409)},
            expected_error=WorkspaceError,
            expected_output="already exists",
        ),
    ],
)
def test_upload_errors(test_case: TestCase, core_api: Mock) -> None:
    print("Executing test:", test_case.name)

    core_api.create_namespaced_config_map.side_effect = test_case.config["create_error"]
    store = ConfigMapStore(core_api)

    assert test_case.expected_error is not None
    with pytest.raises(test_case.expected_error) as error:
        store.upload(SNAPSHOT, job_name=JOB_NAME, namespace=DEFAULT_NAMESPACE)
    assert str(test_case.expected_output) in str(error.value)
    assert isinstance(error.value.__cause__, client.ApiException)
    # The existing object is not inspected: there is no reuse path.
    core_api.read_namespaced_config_map.assert_not_called()

    print("test execution complete")


def test_upload_uses_a_new_config_map_per_submission(
    core_api: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two uploads for the same TrainJob name never share a ConfigMap."""
    monkeypatch.undo()
    store = ConfigMapStore(core_api)

    refs = [
        store.upload(SNAPSHOT, job_name=JOB_NAME, namespace=DEFAULT_NAMESPACE) for _ in range(20)
    ]

    assert len({ref.location for ref in refs}) == 20
    for ref in refs:
        prefix, suffix = ref.location.rsplit("-", 1)
        assert prefix == f"{JOB_NAME}-workspace"
        # The suffix is the submission id the bootstrap scopes restored trees to.
        assert ref.extra == {"submission": suffix}
        assert len(suffix) == constants.CONFIGMAP_RANDOM_SUFFIX_LENGTH
        assert set(suffix) <= set(constants.CONFIGMAP_RANDOM_SUFFIX_ALPHABET)


def test_pod_spec() -> None:
    volumes, volume_mounts, env = ConfigMapStore(Mock()).pod_spec(REF)

    assert volumes == [
        {
            "name": "kubeflow-workspace",
            "configMap": {
                "name": CONFIG_MAP_NAME,
                "items": [{"key": "workspace.tar.gz", "path": "workspace.tar.gz"}],
                "defaultMode": 0o444,
            },
        }
    ]
    assert volume_mounts == [
        {"name": "kubeflow-workspace", "mountPath": "/workspace/.snapshot", "readOnly": True}
    ]
    assert env == [{"name": "KUBEFLOW_WORKSPACE_SHA256", "value": SHA256}]

    _, custom_mounts, _ = ConfigMapStore(Mock()).pod_spec(REF, mount_path="/mnt/snapshot")
    assert custom_mounts[0]["mountPath"] == "/mnt/snapshot"


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("pod_spec", {}),
        ("download", {"namespace": DEFAULT_NAMESPACE}),
        ("delete", {"namespace": DEFAULT_NAMESPACE}),
        ("attach_owner", {"owner_uid": "u", "owner_name": "n", "namespace": DEFAULT_NAMESPACE}),
    ],
)
def test_rejects_reference_of_another_store(method: str, kwargs: dict, core_api: Mock) -> None:
    ref = WorkspaceRef(store="oci", sha256=SHA256, location="registry/repo@sha256:abc")

    with pytest.raises(WorkspaceError, match="belongs to the 'oci' store"):
        getattr(ConfigMapStore(core_api), method)(ref, **kwargs)
    assert not core_api.method_calls


def test_attach_owner_patches_owner_reference(core_api: Mock) -> None:
    ConfigMapStore(core_api).attach_owner(
        REF, owner_uid="6b1e-uid", owner_name=JOB_NAME, namespace=DEFAULT_NAMESPACE
    )

    core_api.patch_namespaced_config_map.assert_called_once()
    kwargs = core_api.patch_namespaced_config_map.call_args.kwargs
    assert kwargs["name"] == CONFIG_MAP_NAME
    assert kwargs["namespace"] == DEFAULT_NAMESPACE
    assert kwargs["body"] == {
        "metadata": {
            "ownerReferences": [
                {
                    "apiVersion": "trainer.kubeflow.org/v1alpha1",
                    "kind": "TrainJob",
                    "name": JOB_NAME,
                    "uid": "6b1e-uid",
                    "controller": False,
                }
            ]
        }
    }
    assert "blockOwnerDeletion" not in kwargs["body"]["metadata"]["ownerReferences"][0]


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="forbidden", config={"error": api_exception(403)}, expected_output="patch"),
        TestCase(
            name="not found", config={"error": api_exception(404)}, expected_output="not found"
        ),
        TestCase(
            name="connection error",
            config={"error": OSError("connection reset")},
            expected_output="connection reset",
        ),
    ],
)
def test_attach_owner_failure_only_warns(
    test_case: TestCase, core_api: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    """The TrainJob already exists when attach_owner runs, so a failure must not raise."""
    print("Executing test:", test_case.name)

    core_api.patch_namespaced_config_map.side_effect = test_case.config["error"]

    with caplog.at_level(logging.WARNING):
        ConfigMapStore(core_api).attach_owner(
            REF, owner_uid="uid", owner_name=JOB_NAME, namespace=DEFAULT_NAMESPACE
        )

    assert str(test_case.expected_output) in caplog.text
    assert f"kubectl delete configmap -n {DEFAULT_NAMESPACE} {CONFIG_MAP_NAME}" in caplog.text

    print("test execution complete")


def test_download_round_trip(core_api: Mock) -> None:
    """What upload stores, download returns byte for byte."""
    store = ConfigMapStore(core_api)
    store.upload(SNAPSHOT, job_name=JOB_NAME, namespace=DEFAULT_NAMESPACE)
    core_api.read_namespaced_config_map.return_value = (
        core_api.create_namespaced_config_map.call_args.kwargs["body"]
    )

    assert store.download(REF, namespace=DEFAULT_NAMESPACE) == ARCHIVE
    core_api.read_namespaced_config_map.assert_called_once()
    assert core_api.read_namespaced_config_map.call_args.kwargs["name"] == CONFIG_MAP_NAME


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="tampered archive",
            config={"stored": stored_config_map(archive=b"other")},
            expected_output="expected " + SHA256,
        ),
        TestCase(
            name="missing archive key",
            config={
                "stored": client.V1ConfigMap(metadata=client.V1ObjectMeta(name=CONFIG_MAP_NAME))
            },
            expected_output="has no workspace.tar.gz entry",
        ),
        TestCase(
            name="deleted with its TrainJob",
            config={"stored": api_exception(404)},
            expected_output="deleted together with their TrainJob",
        ),
        TestCase(
            name="forbidden",
            config={"stored": api_exception(403)},
            expected_output="Forbidden to read",
        ),
    ],
)
def test_download_errors(test_case: TestCase, core_api: Mock) -> None:
    print("Executing test:", test_case.name)

    stored = test_case.config["stored"]
    if isinstance(stored, Exception):
        core_api.read_namespaced_config_map.side_effect = stored
    else:
        core_api.read_namespaced_config_map.return_value = stored

    with pytest.raises(WorkspaceError, match=test_case.expected_output):
        ConfigMapStore(core_api).download(REF, namespace=DEFAULT_NAMESPACE)

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="deleted", expected_status=SUCCESS, config={"error": None}),
        TestCase(
            name="already gone", expected_status=SUCCESS, config={"error": api_exception(404)}
        ),
        TestCase(
            name="forbidden",
            expected_status=FAILED,
            config={"error": api_exception(403)},
            expected_error=WorkspaceError,
        ),
    ],
)
def test_delete(test_case: TestCase, core_api: Mock) -> None:
    print("Executing test:", test_case.name)

    core_api.delete_namespaced_config_map.side_effect = test_case.config["error"]
    store = ConfigMapStore(core_api)

    if test_case.expected_status == SUCCESS:
        store.delete(REF, namespace=DEFAULT_NAMESPACE)
    else:
        assert test_case.expected_error is not None
        with pytest.raises(test_case.expected_error, match="Forbidden to delete"):
            store.delete(REF, namespace=DEFAULT_NAMESPACE)
    core_api.delete_namespaced_config_map.assert_called_once()
    assert core_api.delete_namespaced_config_map.call_args.kwargs == {
        "name": CONFIG_MAP_NAME,
        "namespace": DEFAULT_NAMESPACE,
        "_request_timeout": 120,
    }

    print("test execution complete")


def test_default_client_is_created_lazily() -> None:
    with patch("kubeflow.trainer.workspace.stores.configmap.client.CoreV1Api") as core_api_cls:
        store = ConfigMapStore()
        core_api_cls.assert_not_called()
        store.delete(REF, namespace=DEFAULT_NAMESPACE)
        store.delete(REF, namespace=DEFAULT_NAMESPACE)
    core_api_cls.assert_called_once_with()

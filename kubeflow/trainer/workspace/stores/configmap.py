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

"""Workspace store backed by a namespaced Kubernetes ConfigMap."""

import base64
import hashlib
import logging
import secrets
from typing import Any, ClassVar

from kubernetes import client

import kubeflow.common.constants as common_constants
from kubeflow.trainer.constants import constants as trainer_constants
from kubeflow.trainer.workspace import constants
from kubeflow.trainer.workspace.stores.base import WorkspaceStore
from kubeflow.trainer.workspace.types import (
    WorkspaceError,
    WorkspaceRef,
    WorkspaceSnapshot,
    WorkspaceTooLargeError,
)

logger = logging.getLogger(__name__)

_RBAC_HINT = (
    "Workspace snapshots stored in ConfigMaps need the create, get, patch and delete verbs on "
    "configmaps in namespace {namespace}. Ask your cluster administrator for them, or pass "
    "another store to the Workspace option."
)
_LARGER_STORES_HINT = (
    "Leave out large files with exclude or .kfignore. Object-store backed snapshots "
    "(OCI, S3) are planned for larger workspaces."
)


class ConfigMapStore(WorkspaceStore):
    """Stores each snapshot in an immutable ConfigMap next to its TrainJob.

    It needs no infrastructure and no credentials in the Pods: the archive lives in the
    ``binaryData`` of a ConfigMap named ``<job-name>-workspace-<suffix>`` in the TrainJob
    namespace, and the Pods mount it as a read-only volume. ``<suffix>`` is random for each
    upload, so a ConfigMap belongs to exactly one submission and is never reused. Tenancy and access control are those of the
    namespace. The ConfigMap is created before the TrainJob, so Pods never wait for a missing
    volume, and is then owned by the TrainJob, so Kubernetes deletes it with the TrainJob.
    The ConfigMap is immutable, so what ran is exactly what ``download`` returns.

    Kubernetes limits a ConfigMap to 1 MiB, so archives above
    ``CONFIGMAP_MAX_SIZE_BYTES`` (900 KiB) are rejected.

    Args:
        core_api: Kubernetes ``CoreV1Api`` client. Defaults to a client built from the
            current Kubernetes configuration when first used.
    """

    name: ClassVar[str] = "configmap"
    max_size_bytes: int | None = constants.CONFIGMAP_MAX_SIZE_BYTES

    def __init__(self, core_api: client.CoreV1Api | None = None):
        self._core_api = core_api

    @property
    def core_api(self) -> client.CoreV1Api:
        if self._core_api is None:
            self._core_api = client.CoreV1Api()
        return self._core_api

    @staticmethod
    def config_map_name(job_name: str, suffix: str) -> str:
        """Return the name of the ConfigMap that holds a snapshot of ``job_name``."""
        return f"{job_name}{constants.CONFIGMAP_NAME_SUFFIX}-{suffix}"

    @staticmethod
    def _random_suffix() -> str:
        return "".join(
            secrets.choice(constants.CONFIGMAP_RANDOM_SUFFIX_ALPHABET)
            for _ in range(constants.CONFIGMAP_RANDOM_SUFFIX_LENGTH)
        )

    def upload(self, snapshot: WorkspaceSnapshot, *, job_name: str, namespace: str) -> WorkspaceRef:
        size = len(snapshot.archive)
        if self.max_size_bytes is not None and size > self.max_size_bytes:
            raise WorkspaceTooLargeError(
                f"Workspace snapshot is {size / 1024:.0f} KiB compressed, above the "
                f"{self.max_size_bytes / 1024:.0f} KiB limit of ConfigMap snapshots. "
                f"{_LARGER_STORES_HINT}"
            )

        submission = self._random_suffix()
        name = self.config_map_name(job_name, submission)
        config_map = client.V1ConfigMap(
            api_version="v1",
            kind="ConfigMap",
            metadata=client.V1ObjectMeta(
                name=name,
                namespace=namespace,
                labels={
                    constants.TRAINJOB_NAME_LABEL: job_name,
                    constants.MANAGED_BY_LABEL: constants.MANAGED_BY_VALUE,
                },
                annotations={constants.WORKSPACE_SHA256_ANNOTATION: snapshot.sha256},
            ),
            binary_data={
                constants.ARCHIVE_FILENAME: base64.b64encode(snapshot.archive).decode("ascii")
            },
            # A snapshot never changes; immutability also spares the kubelet from watching it.
            immutable=True,
        )

        try:
            self.core_api.create_namespaced_config_map(
                namespace=namespace,
                body=config_map,
                _request_timeout=common_constants.DEFAULT_TIMEOUT,
            )
        except client.ApiException as e:
            # Including 409: an existing ConfigMap is never reused, it is not ours.
            raise _api_error("create", namespace, name, e) from e
        logger.debug(f"ConfigMap {namespace}/{name} with snapshot {snapshot.sha256} created")

        return WorkspaceRef(
            store=self.name,
            sha256=snapshot.sha256,
            location=name,
            extra={constants.SUBMISSION_EXTRA_KEY: submission},
        )

    def pod_spec(
        self,
        ref: WorkspaceRef,
        *,
        mount_path: str = constants.SNAPSHOT_MOUNT_PATH,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        self._check_ref(ref)
        volumes = [
            {
                "name": constants.VOLUME_NAME,
                "configMap": {
                    "name": ref.location,
                    "items": [
                        {"key": constants.ARCHIVE_FILENAME, "path": constants.ARCHIVE_FILENAME}
                    ],
                    "defaultMode": 0o444,
                },
            }
        ]
        volume_mounts = [
            {"name": constants.VOLUME_NAME, "mountPath": mount_path, "readOnly": True},
        ]
        env = [{"name": constants.WORKSPACE_SHA256_ENV, "value": ref.sha256}]
        return volumes, volume_mounts, env

    def attach_owner(
        self, ref: WorkspaceRef, *, owner_uid: str, owner_name: str, namespace: str
    ) -> None:
        self._check_ref(ref)
        # No blockOwnerDeletion: it needs extra RBAC on trainjobs/finalizers and foreground
        # deletion is not needed.
        patch = {
            "metadata": {
                "ownerReferences": [
                    {
                        "apiVersion": trainer_constants.API_VERSION,
                        "kind": trainer_constants.TRAINJOB_KIND,
                        "name": owner_name,
                        "uid": owner_uid,
                        "controller": False,
                    }
                ]
            }
        }
        try:
            self.core_api.patch_namespaced_config_map(
                name=ref.location,
                namespace=namespace,
                body=patch,
                _request_timeout=common_constants.DEFAULT_TIMEOUT,
            )
        except Exception as e:  # noqa: BLE001
            # The TrainJob already runs: failing it now would be worse than a leftover
            # ConfigMap, which stays labelled with the TrainJob name for cleanup.
            error = (
                _api_error("patch", namespace, ref.location, e)
                if isinstance(e, client.ApiException)
                else f"Failed to patch ConfigMap {namespace}/{ref.location}: {e}."
            )
            logger.warning(
                f"{error} The workspace snapshot will not be garbage collected with "
                f"{trainer_constants.TRAINJOB_KIND} {owner_name}; delete it with: "
                f"kubectl delete configmap -n {namespace} {ref.location}"
            )
            return
        logger.debug(
            f"ConfigMap {namespace}/{ref.location} is now owned by "
            f"{trainer_constants.TRAINJOB_KIND} {owner_name}"
        )

    def download(self, ref: WorkspaceRef, *, namespace: str) -> bytes:
        self._check_ref(ref)
        try:
            config_map = self.core_api.read_namespaced_config_map(
                name=ref.location,
                namespace=namespace,
                _request_timeout=common_constants.DEFAULT_TIMEOUT,
            )
        except client.ApiException as e:
            raise _api_error("read", namespace, ref.location, e) from e

        encoded = (config_map.binary_data or {}).get(constants.ARCHIVE_FILENAME)
        if encoded is None:
            raise WorkspaceError(
                f"ConfigMap {namespace}/{ref.location} has no {constants.ARCHIVE_FILENAME} entry"
            )
        archive = base64.b64decode(encoded)
        actual = hashlib.sha256(archive).hexdigest()
        if actual != ref.sha256:
            raise WorkspaceError(
                f"Workspace snapshot in ConfigMap {namespace}/{ref.location} has sha256 "
                f"{actual}, expected {ref.sha256}"
            )
        return archive

    def delete(self, ref: WorkspaceRef, *, namespace: str) -> None:
        self._check_ref(ref)
        try:
            self.core_api.delete_namespaced_config_map(
                name=ref.location,
                namespace=namespace,
                _request_timeout=common_constants.DEFAULT_TIMEOUT,
            )
        except client.ApiException as e:
            if e.status != 404:
                raise _api_error("delete", namespace, ref.location, e) from e
        logger.debug(f"ConfigMap {namespace}/{ref.location} has been deleted")


def _api_error(verb: str, namespace: str, name: str, e: client.ApiException) -> WorkspaceError:
    """Translate a Kubernetes API error into an actionable WorkspaceError."""
    target = f"ConfigMap {namespace}/{name}"
    body = str(e.body or "").lower()
    if e.status == 403:
        return WorkspaceError(
            f"Forbidden to {verb} {target}. {_RBAC_HINT.format(namespace=namespace)}"
        )
    if e.status == 413 or (e.status == 422 and "too long" in body):
        return WorkspaceTooLargeError(
            f"The API server rejected {target} as too large. {_LARGER_STORES_HINT}"
        )
    if e.status == 404:
        return WorkspaceError(
            f"{target} not found. Workspace snapshots are deleted together with their TrainJob."
        )
    if e.status == 409:
        return WorkspaceError(
            f"{target} already exists. Workspace snapshots are never shared between "
            "submissions; submit the TrainJob again."
        )
    return WorkspaceError(f"Failed to {verb} {target}: {e.status} {e.reason}")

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

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass
class StorageConfig:
    """Storage credentials for a model artifact.

    Groups the storage-related fields that KServe's StorageInitializer uses
    to pull a model at inference time. Pass an instance to
    ``ModelRegistryClient.register_model`` via the ``storage_config`` keyword
    argument.

    All fields default to ``None``; populate only the fields relevant to your
    storage backend:

    - Secret-based (S3 / MinIO data connections): set ``storage_key`` and
      optionally ``storage_path``.
    - IRSA / Workload Identity: set ``service_account_name``.

    Args:
        storage_key: Name of the Kubernetes Secret containing storage
            credentials (e.g., an S3 access-key/secret pair for MinIO or AWS).
        storage_path: Subpath within the storage bucket where the model
            resides.
        service_account_name: Kubernetes ServiceAccount name annotated for
            IRSA or Workload Identity (cloud-native auth without a Secret).

    Example:
        from kubeflow.hub import ModelRegistryClient, StorageConfig

        client = ModelRegistryClient("https://registry.example.com")
        client.register_model(
            "my-model",
            uri="s3://my-bucket/models/v1",
            version="1.0",
            storage_config=StorageConfig(
                storage_key="my-s3-secret",
                storage_path="models/v1",
            ),
        )
    """

    storage_key: str | None = None
    storage_path: str | None = None
    service_account_name: str | None = None


class S3UploadParams(BaseModel):
    """Parameters for uploading a model artifact to S3-compatible storage."""

    # ValidationError would otherwise print the input dict, credentials included.
    model_config = ConfigDict(hide_input_in_errors=True)

    bucket_name: str
    s3_prefix: str
    endpoint_url: str | None = None
    access_key_id: str | None = Field(default=None, repr=False)
    secret_access_key: str | None = Field(default=None, repr=False)
    region: str | None = None
    multipart_threshold: int = 1024 * 1024
    multipart_chunksize: int = 1024 * 1024
    max_pool_connections: int = 10


class OCIUploadParams(BaseModel):
    """Parameters for uploading a model artifact to an OCI registry.

    The credential fields are optional and default to the current behaviour:
    when none of them is set, no credentials are passed and the push behaves as
    it does today. ``model-registry`` resolves them in this order:
    ``oci_auth_env_var``, then the ``.dockerconfigjson`` environment variable,
    then ``oci_username`` with ``oci_password``.

    Args:
        base_image: The image the model files are added to as a layer.
        oci_ref: Destination reference for the pushed image.
        oci_username: Username for the target registry. Must not be empty and
            must be set together with ``oci_password``. Omit both fields when
            you do not intend to supply explicit credentials.
        oci_password: Password for the target registry. Must not be empty and
            must be set together with ``oci_username``. Omit both fields when
            you do not intend to supply explicit credentials. Kept out of
            ``repr()``, out of rendered validation errors and out of model
            serialization.
        oci_auth_env_var: Environment variable holding the registry auth or
            config JSON.
        backend: CLI tool used for the pull and push, ``"skopeo"`` or
            ``"oras"``. Defaults to ``"skopeo"``, the same default
            ``model-registry`` uses.
    """

    # ValidationError would otherwise print the input dict, credentials included.
    model_config = ConfigDict(hide_input_in_errors=True)

    base_image: str  # e.g. "python:3.11"
    oci_ref: str  # e.g. "ghcr.io/my-org/models/fraud-detector:v1"
    oci_username: str | None = Field(default=None, min_length=1)
    oci_password: str | None = Field(default=None, repr=False, exclude=True, min_length=1)
    oci_auth_env_var: str | None = None
    backend: str = "skopeo"

    @model_validator(mode="after")
    def _check_oci_credentials(self) -> OCIUploadParams:
        """Reject a half-set username and password pair.

        ``model-registry`` uses the pair only when both are given, so a lone
        username or a lone password would be accepted here and then silently
        skipped at upload time. Each field also rejects an empty string, so the
        only shapes left are both unset or both set. The message is fixed and
        carries no values.
        """
        if (self.oci_username is None) != (self.oci_password is None):
            raise ValueError(
                "oci_username and oci_password must be set together; "
                "omit both when not supplying explicit credentials"
            )
        return self

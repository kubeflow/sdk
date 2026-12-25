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

"""Tests for standalone storage utilities."""

from __future__ import annotations

from unittest.mock import Mock

from pydantic import ValidationError
import pytest

from kubeflow.hub.storage import upload_artifact
from kubeflow.hub.types import OCIUploadParams, S3UploadParams


def test_upload_artifact_delegates_to_s3(monkeypatch):
    """Test upload_artifact delegates S3 uploads to the S3 implementation."""
    mock_upload = Mock(return_value="s3://bucket/prefix")
    monkeypatch.setattr("kubeflow.hub.storage._upload_to_s3", mock_upload)

    params = S3UploadParams(bucket_name="bucket", s3_prefix="prefix")
    result = upload_artifact("/tmp/model", upload_params=params)

    assert result == "s3://bucket/prefix"
    mock_upload.assert_called_once_with("/tmp/model", params)


def test_upload_artifact_delegates_to_oci(monkeypatch):
    """Test upload_artifact delegates OCI uploads to the OCI implementation."""
    mock_upload = Mock(return_value="oci://registry.example.com/model:v1")
    monkeypatch.setattr("kubeflow.hub.storage._upload_to_oci", mock_upload)

    params = OCIUploadParams(base_image="python:3.11", oci_ref="registry.example.com/model:v1")
    result = upload_artifact("/tmp/model", upload_params=params)

    assert result == "oci://registry.example.com/model:v1"
    mock_upload.assert_called_once_with("/tmp/model", params)


def test_upload_artifact_raises_type_error_for_unknown_upload_params():
    """Test upload_artifact rejects unsupported upload parameter types."""
    with pytest.raises(TypeError, match="upload_params must be"):
        upload_artifact("/tmp/model", upload_params=object())  # ty: ignore[invalid-argument-type]


def test_s3_upload_params_requires_bucket_name():
    """Test S3UploadParams validates required fields."""
    with pytest.raises(ValidationError):
        S3UploadParams(s3_prefix="prefix")  # ty: ignore[missing-argument]


def test_s3_upload_params_hides_credentials_from_repr() -> None:
    """Test S3UploadParams keeps credentials out of repr() and str()."""
    params = S3UploadParams(
        bucket_name="bucket",
        s3_prefix="prefix",
        access_key_id="id_secret",
        secret_access_key="key_secret",
    )

    for text in (repr(params), str(params)):
        assert "id_secret" not in text
        assert "key_secret" not in text
    assert params.secret_access_key == "key_secret"


def test_s3_upload_params_hides_credentials_from_validation_errors() -> None:
    """Test a ValidationError on S3UploadParams doesn't echo the credentials."""
    with pytest.raises(ValidationError) as exc_info:
        S3UploadParams(  # ty: ignore[missing-argument]
            s3_prefix="prefix", access_key_id="id_secret", secret_access_key="key_secret"
        )

    assert "id_secret" not in str(exc_info.value)
    assert "key_secret" not in str(exc_info.value)


def test_oci_upload_params_requires_base_image_and_oci_ref():
    """Test OCIUploadParams validates required fields."""
    with pytest.raises(ValidationError):
        OCIUploadParams()  # ty: ignore[missing-argument]


def test_upload_to_s3_passes_region_to_s3_client(monkeypatch):
    """Test the region from S3UploadParams is used to create the S3 client."""
    pytest.importorskip("model_registry")
    mock_connect = Mock(return_value=(Mock(), Mock()))
    mock_upload = Mock(return_value="s3://bucket/prefix")
    monkeypatch.setattr("model_registry.utils._connect_to_s3", mock_connect)
    monkeypatch.setattr("model_registry.utils._upload_to_s3", mock_upload)

    params = S3UploadParams(
        bucket_name="bucket",
        s3_prefix="prefix",
        endpoint_url="https://s3.eu-west-1.amazonaws.com",
        access_key_id="access-key",
        secret_access_key="secret-key",
        region="eu-west-1",
    )
    result = upload_artifact("/tmp/model", upload_params=params)

    assert result == "s3://bucket/prefix"
    assert mock_connect.call_args.kwargs["region"] == "eu-west-1"
    assert mock_upload.call_args.kwargs["region"] == "eu-west-1"

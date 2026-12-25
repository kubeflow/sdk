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


def test_oci_upload_passes_credentials_and_backend_to_model_registry(monkeypatch):
    """Test OCI credentials and backend are forwarded to save_to_oci_registry."""
    pytest.importorskip("model_registry")
    mock_save = Mock(return_value="oci://registry.example.com/model:v1")
    monkeypatch.setattr("model_registry.utils.save_to_oci_registry", mock_save)

    params = OCIUploadParams(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        oci_username="user",
        oci_password="pass_secret",
        oci_auth_env_var="OCI_AUTH",
        backend="oras",
    )
    result = upload_artifact("/tmp/model", upload_params=params)

    assert result == "oci://registry.example.com/model:v1"
    mock_save.assert_called_once_with(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        model_files_path="/tmp/model",
        oci_username="user",
        oci_password="pass_secret",
        oci_auth_env_var="OCI_AUTH",
        backend="oras",
    )


def test_oci_upload_defaults_match_previous_behaviour(monkeypatch):
    """Test OCI upload without credentials keeps the skopeo default and sends no auth."""
    pytest.importorskip("model_registry")
    mock_save = Mock(return_value="oci://registry.example.com/model:v1")
    monkeypatch.setattr("model_registry.utils.save_to_oci_registry", mock_save)

    params = OCIUploadParams(base_image="python:3.11", oci_ref="registry.example.com/model:v1")
    upload_artifact("/tmp/model", upload_params=params)

    mock_save.assert_called_once_with(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        model_files_path="/tmp/model",
        oci_username=None,
        oci_password=None,
        oci_auth_env_var=None,
        backend="skopeo",
    )


def test_oci_upload_params_hides_password_from_repr() -> None:
    """Test OCIUploadParams keeps the registry password out of repr() and str()."""
    params = OCIUploadParams(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        oci_username="user",
        oci_password="pass_secret",
    )

    for text in (repr(params), str(params)):
        assert "pass_secret" not in text
    assert params.oci_password == "pass_secret"


def test_oci_upload_params_keeps_password_out_of_model_dumps() -> None:
    """Test the password leaves model serialization but stays readable for the upload."""
    params = OCIUploadParams(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        oci_username="user",
        oci_password="pass_secret",
    )

    assert "pass_secret" not in str(params.model_dump())
    assert "pass_secret" not in params.model_dump_json()
    assert params.oci_password == "pass_secret"


def test_oci_upload_params_hides_password_from_rendered_validation_errors() -> None:
    """Test a rendered ValidationError on OCIUploadParams doesn't echo the password."""
    with pytest.raises(ValidationError) as exc_info:
        OCIUploadParams(  # ty: ignore[missing-argument]
            oci_ref="registry.example.com/model:v1",
            oci_username="user",
            oci_password="pass_secret",
        )

    assert "pass_secret" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("oci_username", "oci_password", "valid"),
    [
        (None, None, True),
        ("user", "pass_secret", True),
        ("", "", False),
        ("", "pass_secret", False),
        ("user", "", False),
        (None, "", False),
        ("", None, False),
        ("user", None, False),
        (None, "pass_secret", False),
    ],
)
def test_oci_upload_params_credential_pair(oci_username, oci_password, valid):
    """Test every shape of the OCI credential pair, empty strings included."""
    kwargs = {
        "base_image": "python:3.11",
        "oci_ref": "registry.example.com/model:v1",
        "oci_username": oci_username,
        "oci_password": oci_password,
    }

    if valid:
        params = OCIUploadParams(**kwargs)
        assert params.oci_username == oci_username
    else:
        with pytest.raises(ValidationError):
            OCIUploadParams(**kwargs)


def test_oci_upload_params_pair_error_tells_callers_to_omit_both() -> None:
    """Test the half-pair error message is fixed, value-free and says to omit both."""
    with pytest.raises(ValidationError) as exc_info:
        OCIUploadParams(
            base_image="python:3.11",
            oci_ref="registry.example.com/model:v1",
            oci_username="user",
        )

    message = str(exc_info.value)
    assert "omit both when not supplying explicit credentials" in message
    assert "pass_secret" not in message


def test_oci_upload_params_rejects_half_pair_even_with_an_auth_env_var() -> None:
    """Test a higher-priority auth source doesn't make a half-set pair valid."""
    OCIUploadParams(
        base_image="python:3.11",
        oci_ref="registry.example.com/model:v1",
        oci_auth_env_var="OCI_AUTH",
    )

    with pytest.raises(ValidationError):
        OCIUploadParams(
            base_image="python:3.11",
            oci_ref="registry.example.com/model:v1",
            oci_auth_env_var="OCI_AUTH",
            oci_password="pass_secret",
        )

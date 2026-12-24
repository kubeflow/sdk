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

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.types import types


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid datacacheinitializer creation",
            expected_status=SUCCESS,
            config={
                "storage_uri": "cache://test_schema/test_table",
                "num_data_nodes": 3,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_output=None,
        ),
        TestCase(
            name="invalid num_data_nodes raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "cache://test_schema/test_table",
                "num_data_nodes": 1,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="zero num_data_nodes raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "cache://test_schema/test_table",
                "num_data_nodes": 0,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="negative num_data_nodes raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "cache://test_schema/test_table",
                "num_data_nodes": -1,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid storage_uri without cache:// prefix raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "invalid://test_schema/test_table",
                "num_data_nodes": 3,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid storage_uri format raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "cache://test_schema",
                "num_data_nodes": 3,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="invalid storage_uri with too many parts raises ValueError",
            expected_status=FAILED,
            config={
                "storage_uri": "cache://test_schema/test_table/extra",
                "num_data_nodes": 3,
                "metadata_loc": "gs://my-bucket/metadata",
            },
            expected_error=ValueError,
        ),
    ],
)
def test_data_cache_initializer(test_case: TestCase):
    """Test DataCacheInitializer creation and validation."""
    print("Executing test:", test_case.name)

    try:
        initializer = types.DataCacheInitializer(
            storage_uri=test_case.config["storage_uri"],
            num_data_nodes=test_case.config["num_data_nodes"],
            metadata_loc=test_case.config["metadata_loc"],
        )

        assert test_case.expected_status == SUCCESS
        # Only check the fields that were passed in config, not auto-generated ones
        for key in test_case.config:
            assert getattr(initializer, key) == test_case.config[key]

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid storage_uri with user and model",
            expected_status=SUCCESS,
            config={"storage_uri": "hf://user/model"},
        ),
        TestCase(
            name="valid storage_uri with unscoped model",
            expected_status=SUCCESS,
            config={"storage_uri": "hf://model"},
        ),
    ],
)
def test_hugging_face_model_initializer(test_case: TestCase):
    """Test HuggingFaceModelInitializer creation."""
    print("Executing test:", test_case.name)

    try:
        initializer = types.HuggingFaceModelInitializer(
            storage_uri=test_case.config["storage_uri"],
        )

        assert test_case.expected_status == SUCCESS
        assert initializer.storage_uri == test_case.config["storage_uri"]

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid storage_uri with user and dataset",
            expected_status=SUCCESS,
            config={"storage_uri": "hf://user/dataset"},
        ),
        TestCase(
            name="valid storage_uri with unscoped dataset",
            expected_status=SUCCESS,
            config={"storage_uri": "hf://dataset"},
        ),
    ],
)
def test_hugging_face_dataset_initializer(test_case: TestCase):
    """Test HuggingFaceDatasetInitializer creation."""
    print("Executing test:", test_case.name)

    try:
        initializer = types.HuggingFaceDatasetInitializer(
            storage_uri=test_case.config["storage_uri"],
        )

        assert test_case.expected_status == SUCCESS
        assert initializer.storage_uri == test_case.config["storage_uri"]

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="HuggingFaceDatasetInitializer with secret_ref only",
            expected_status=SUCCESS,
            config={
                "cls": types.HuggingFaceDatasetInitializer,
                "kwargs": {"storage_uri": "hf://user/dataset", "secret_ref": "hf-secret"},
            },
        ),
        TestCase(
            name="HuggingFaceModelInitializer with secret_ref only",
            expected_status=SUCCESS,
            config={
                "cls": types.HuggingFaceModelInitializer,
                "kwargs": {"storage_uri": "hf://user/model", "secret_ref": "hf-secret"},
            },
        ),
        TestCase(
            name="S3DatasetInitializer with secret_ref only",
            expected_status=SUCCESS,
            config={
                "cls": types.S3DatasetInitializer,
                "kwargs": {"storage_uri": "s3://bucket/data", "secret_ref": "s3-secret"},
            },
        ),
        TestCase(
            name="S3ModelInitializer with secret_ref only",
            expected_status=SUCCESS,
            config={
                "cls": types.S3ModelInitializer,
                "kwargs": {"storage_uri": "s3://bucket/model", "secret_ref": "s3-secret"},
            },
        ),
        TestCase(
            name="S3ModelInitializer with secret_ref and role_arn",
            expected_status=SUCCESS,
            config={
                "cls": types.S3ModelInitializer,
                "kwargs": {
                    "storage_uri": "s3://bucket/model",
                    "secret_ref": "s3-secret",
                    "role_arn": "arn:aws:iam::123456789012:role/test-role",
                },
            },
        ),
        TestCase(
            name="HuggingFaceModelInitializer with empty secret_ref",
            expected_status=FAILED,
            config={
                "cls": types.HuggingFaceModelInitializer,
                "kwargs": {"storage_uri": "hf://user/model", "secret_ref": ""},
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="HuggingFaceDatasetInitializer with secret_ref and access_token",
            expected_status=FAILED,
            config={
                "cls": types.HuggingFaceDatasetInitializer,
                "kwargs": {
                    "storage_uri": "hf://user/dataset",
                    "secret_ref": "hf-secret",
                    "access_token": "hf_token",
                },
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="HuggingFaceModelInitializer with secret_ref and access_token",
            expected_status=FAILED,
            config={
                "cls": types.HuggingFaceModelInitializer,
                "kwargs": {
                    "storage_uri": "hf://user/model",
                    "secret_ref": "hf-secret",
                    "access_token": "hf_token",
                },
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="S3DatasetInitializer with secret_ref and secret_access_key",
            expected_status=FAILED,
            config={
                "cls": types.S3DatasetInitializer,
                "kwargs": {
                    "storage_uri": "s3://bucket/data",
                    "secret_ref": "s3-secret",
                    "secret_access_key": "key",
                },
            },
            expected_error=ValueError,
        ),
        TestCase(
            name="S3ModelInitializer with secret_ref and access_key_id",
            expected_status=FAILED,
            config={
                "cls": types.S3ModelInitializer,
                "kwargs": {
                    "storage_uri": "s3://bucket/model",
                    "secret_ref": "s3-secret",
                    "access_key_id": "id",
                },
            },
            expected_error=ValueError,
        ),
    ],
)
def test_initializer_secret_ref_validation(test_case: TestCase) -> None:
    """Test secret_ref validation: non-empty and not combined with inline credentials."""
    print("Executing test:", test_case.name)

    try:
        initializer = test_case.config["cls"](**test_case.config["kwargs"])

        assert test_case.expected_status == SUCCESS
        assert initializer.secret_ref == test_case.config["kwargs"]["secret_ref"]

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
        assert "secret_ref" in str(e)
    print("test execution complete")


def test_initializer_credentials_hidden_from_repr() -> None:
    """Test that inline credentials don't show up in repr()."""
    hf = types.HuggingFaceModelInitializer(storage_uri="hf://user/model", access_token="hf_secret")
    s3 = types.S3DatasetInitializer(
        storage_uri="s3://bucket/data", access_key_id="id_secret", secret_access_key="key_secret"
    )

    assert "hf_secret" not in repr(hf)
    assert "id_secret" not in repr(s3)
    assert "key_secret" not in repr(s3)

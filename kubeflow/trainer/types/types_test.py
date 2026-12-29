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
            name="valid dataset storage_uri",
            expected_status=SUCCESS,
            config={"storage_uri": "kaggle://datasets/uciml/iris"},
        ),
        TestCase(
            name="valid competition storage_uri",
            expected_status=SUCCESS,
            config={"storage_uri": "kaggle://competitions/titanic"},
        ),
        TestCase(
            name="dataset storage_uri with trailing slash is stripped",
            expected_status=SUCCESS,
            config={"storage_uri": "kaggle://datasets/uciml/iris/"},
            expected_output="kaggle://datasets/uciml/iris",
        ),
        TestCase(
            name="dataset storage_uri without dataset name raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://datasets/uciml/"},
            expected_error=ValueError,
        ),
        TestCase(
            name="dataset storage_uri with empty segment raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://datasets/uciml//iris"},
            expected_error=ValueError,
        ),
        TestCase(
            name="competition storage_uri with extra segment raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://competitions/titanic/extra"},
            expected_error=ValueError,
        ),
        TestCase(
            name="dataset storage_uri without username raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://datasets/iris"},
            expected_error=ValueError,
        ),
        TestCase(
            name="competition storage_uri without name raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://competitions/"},
            expected_error=ValueError,
        ),
        TestCase(
            name="unknown resource type raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://models/google/bert/tensorFlow2/bem"},
            expected_error=ValueError,
        ),
        TestCase(
            name="storage_uri without kaggle:// prefix raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "hf://datasets/uciml/iris"},
            expected_error=ValueError,
        ),
    ],
)
def test_kaggle_dataset_initializer(test_case: TestCase) -> None:
    """Test KaggleDatasetInitializer creation and validation."""
    print("Executing test:", test_case.name)

    try:
        initializer = types.KaggleDatasetInitializer(
            storage_uri=test_case.config["storage_uri"],
        )

        assert test_case.expected_status == SUCCESS
        assert initializer.storage_uri == (
            test_case.expected_output or test_case.config["storage_uri"]
        )

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid model storage_uri",
            expected_status=SUCCESS,
            config={
                "storage_uri": "kaggle://models/google/bert/tensorFlow2/answer-equivalence-bem"
            },
        ),
        TestCase(
            name="model storage_uri with version and trailing slash is stripped",
            expected_status=SUCCESS,
            config={
                "storage_uri": "kaggle://models/google/bert/tensorFlow2/answer-equivalence-bem/1/"
            },
            expected_output="kaggle://models/google/bert/tensorFlow2/answer-equivalence-bem/1",
        ),
        TestCase(
            name="model storage_uri with empty variation raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://models/google/bert/tensorFlow2/"},
            expected_error=ValueError,
        ),
        TestCase(
            name="model storage_uri with empty middle segment raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://models/google//tensorFlow2/answer-equivalence-bem"},
            expected_error=ValueError,
        ),
        TestCase(
            name="model storage_uri without variation raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://models/google/bert/tensorFlow2"},
            expected_error=ValueError,
        ),
        TestCase(
            name="dataset storage_uri raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "kaggle://datasets/uciml/iris"},
            expected_error=ValueError,
        ),
        TestCase(
            name="storage_uri without kaggle:// prefix raises ValueError",
            expected_status=FAILED,
            config={"storage_uri": "s3://models/google/bert/tensorFlow2/bem"},
            expected_error=ValueError,
        ),
    ],
)
def test_kaggle_model_initializer(test_case: TestCase) -> None:
    """Test KaggleModelInitializer creation and validation."""
    print("Executing test:", test_case.name)

    try:
        initializer = types.KaggleModelInitializer(
            storage_uri=test_case.config["storage_uri"],
        )

        assert test_case.expected_status == SUCCESS
        assert initializer.storage_uri == (
            test_case.expected_output or test_case.config["storage_uri"]
        )

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error
    print("test execution complete")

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

import dataclasses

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
            name="command is empty when set_command was never called",
            expected_status=SUCCESS,
            config={},
            expected_output=(),
        ),
        TestCase(
            name="command returns the value from set_command",
            expected_status=SUCCESS,
            config={"command": ("torchrun",)},
            expected_output=("torchrun",),
        ),
    ],
)
def test_runtime_trainer_command(test_case: TestCase) -> None:
    """Test RuntimeTrainer is usable whether or not a backend set its command."""
    print("Executing test:", test_case.name)

    def new_trainer() -> types.RuntimeTrainer:
        trainer = types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image="example.com/image:tag",
        )
        if "command" in test_case.config:
            trainer.set_command(test_case.config["command"])
        return trainer

    trainer = new_trainer()

    assert trainer.command == test_case.expected_output
    # The generated __eq__ and asdict() read every field, including the command.
    assert trainer == new_trainer()
    assert dataclasses.asdict(trainer)["image"] == "example.com/image:tag"
    print("test execution complete")

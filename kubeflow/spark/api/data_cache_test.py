# Copyright 2026 The Kubeflow Authors.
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

"""Unit tests for writing to the Trainer data cache, against an in-process Flight server."""

import pyarrow as pa
import pyarrow.flight as flight
import pytest

from kubeflow.spark.api.data_cache import cache_endpoint, write_to_data_cache
from kubeflow.test.common import FAILED, SUCCESS, TestCase


class FakeCacheHead(flight.FlightServerBase):
    """Mimics the cache head: stores pushed rows and seals once data is present."""

    def __init__(self):
        super().__init__("grpc://127.0.0.1:0")
        self.rows = 0
        self.sealed = False

    def do_put(self, context, descriptor, reader, writer):
        if self.sealed:
            raise flight.FlightServerError("cache is sealed")
        self.rows = reader.read_all().num_rows

    def do_action(self, context, action):
        if action.type != "seal":
            raise flight.FlightServerError(f"unknown action: {action.type}")
        if self.rows == 0:
            raise flight.FlightServerError("cannot seal: no data has been pushed")
        self.sealed = True
        return [flight.Result(str(self.rows).encode())]


@pytest.fixture
def head():
    server = FakeCacheHead()
    yield server
    server.shutdown()


def reviews(num_rows: int) -> pa.Table:
    return pa.table(
        {
            "content": [f"review {i}" for i in range(num_rows)],
            "label": list(range(num_rows)),
        }
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="writes and seals an Arrow table",
            expected_status=SUCCESS,
            config={"data": reviews(25), "seal": True, "chunk_rows": 10},
            expected_output={"rows": 25, "sealed": True},
        ),
        TestCase(
            name="writes a pandas DataFrame",
            expected_status=SUCCESS,
            config={"data": reviews(5).to_pandas(), "seal": True},
            expected_output={"rows": 5, "sealed": True},
        ),
        TestCase(
            name="writes without sealing",
            expected_status=SUCCESS,
            config={"data": reviews(3), "seal": False},
            expected_output={"rows": 3, "sealed": False},
        ),
        TestCase(
            name="rejects empty data",
            expected_status=FAILED,
            config={"data": reviews(0), "seal": True},
            expected_error=ValueError,
        ),
    ],
)
def test_write_to_data_cache(head, test_case: TestCase):
    """Data is pushed to the head and, when requested, sealed."""
    endpoint = f"grpc://127.0.0.1:{head.port}"
    try:
        rows = write_to_data_cache(endpoint=endpoint, **test_case.config)
        assert test_case.expected_status == SUCCESS
        assert rows == test_case.expected_output["rows"]
        assert head.rows == test_case.expected_output["rows"]
        assert head.sealed == test_case.expected_output["sealed"]
    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error


def test_write_to_data_cache_after_seal_fails(head):
    """A sealed dataset can no longer be changed."""
    endpoint = f"grpc://127.0.0.1:{head.port}"
    write_to_data_cache(reviews(4), endpoint)
    with pytest.raises(flight.FlightError):
        write_to_data_cache(reviews(4), endpoint)


def test_cache_endpoint():
    """The endpoint points at the TrainJob's cache Service."""
    assert cache_endpoint("my-job", "team-a") == "grpc://my-job-cache-service.team-a.svc:50051"

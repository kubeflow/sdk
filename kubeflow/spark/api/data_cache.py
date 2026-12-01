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

"""Write a dataset into the Kubeflow Trainer data cache.

The cache head accepts Arrow record batches through Arrow Flight ``do_put`` and splits
them into one contiguous row range per cache worker. The ``seal`` action then marks
the dataset complete, which lets the TrainJob's trainers start.
"""

from typing import Any

import pyarrow as pa
import pyarrow.flight as flight

PUSH_PATH = "push"
SEAL_ACTION = "seal"
CACHE_PORT = 50051


def cache_endpoint(train_job_name: str, namespace: str) -> str:
    """Return the in-cluster Flight address of a TrainJob's cache head."""
    return f"grpc://{train_job_name}-cache-service.{namespace}.svc:{CACHE_PORT}"


def to_arrow_table(data: Any) -> pa.Table:
    """Convert a Spark DataFrame, pandas DataFrame or Arrow table to an Arrow table."""
    if isinstance(data, pa.Table):
        return data
    if hasattr(data, "toArrow"):  # Spark 4 DataFrame, including Spark Connect
        return data.toArrow()
    if hasattr(data, "toPandas"):  # older Spark DataFrame
        return pa.Table.from_pandas(data.toPandas(), preserve_index=False)
    return pa.Table.from_pandas(data, preserve_index=False)


def write_to_data_cache(
    data: Any,
    endpoint: str,
    *,
    seal: bool = True,
    chunk_rows: int = 10_000,
    timeout: float = 600,
) -> int:
    """Push ``data`` to the cache head at ``endpoint`` and optionally seal it.

    Args:
        data: A Spark DataFrame, pandas DataFrame or ``pyarrow.Table``.
        endpoint: Flight address of the cache head.
        seal: Mark the dataset complete after the push. The TrainJob's trainers
            start only once the dataset is sealed.
        chunk_rows: Maximum rows per record batch sent.
        timeout: Seconds before a call to the cache fails instead of hanging.

    Returns:
        The number of rows written.

    Raises:
        ValueError: If there is no data to write.
        RuntimeError: If the cache sealed a different number of rows than were sent.
        pyarrow.flight.FlightError: If the cache rejects the push or the seal, for
            example because the dataset is already sealed.
    """
    table = to_arrow_table(data)
    if table.num_rows == 0:
        raise ValueError("Nothing to write: the data has no rows.")

    options = flight.FlightCallOptions(timeout=timeout)
    client = flight.connect(endpoint)
    try:
        writer, _ = client.do_put(
            flight.FlightDescriptor.for_path(PUSH_PATH), table.schema, options
        )
        writer.write_table(table, max_chunksize=chunk_rows)
        writer.close()  # waits for the head to finish ingesting; raises on failure

        if seal:
            results = list(client.do_action(flight.Action(SEAL_ACTION, b""), options))
            sealed_rows = int(results[0].body.to_pybytes()) if results else -1
            if sealed_rows != table.num_rows:
                raise RuntimeError(
                    f"Cache sealed {sealed_rows} rows, but {table.num_rows} were written."
                )
    finally:
        client.close()

    return table.num_rows

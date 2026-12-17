"""Apache Arrow tables for the LeRobot writers.

The data table mirrors what ``datasets`` would write for the same feature
schema: float scalar features become ``float`` columns, vector features
``fixed_size_list<float>[n]`` (the loader maps that to a fixed-length
``Sequence``), integer columns ``int64``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_ARROW_TYPES = {"float32": pa.float32(), "float64": pa.float64(), "int64": pa.int64()}


def _arrow_type(dtype: str) -> pa.DataType:
    if dtype not in _ARROW_TYPES:
        raise ValueError(f"unsupported feature dtype {dtype!r}")
    return _ARROW_TYPES[dtype]


def data_table(columns: Mapping[str, np.ndarray], features: Mapping[str, Mapping[str, Any]]) -> pa.Table:
    """One episode's data table: numeric features plus the standard columns, in schema order."""
    arrays: list[pa.Array] = []
    names: list[str] = []
    for name, spec in features.items():
        if spec["dtype"] in ("video", "image"):
            continue
        values = np.asarray(columns[name])
        shape = tuple(int(dim) for dim in spec["shape"])
        arrow = _arrow_type(spec["dtype"])
        if shape == (1,):
            arrays.append(pa.array(values.reshape(-1).tolist(), type=arrow))
        else:
            arrays.append(pa.array(values.reshape(len(values), -1).tolist(), type=pa.list_(arrow, shape[0])))
        names.append(name)
    return pa.Table.from_arrays(arrays, names=names)


def write_parquet(path: Path, table: pa.Table) -> None:
    """Write ``table`` as snappy Parquet atomically (temp file then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp), compression="snappy", use_dictionary=True)
    os.replace(tmp, path)


def _tasks_pandas_metadata() -> dict[str, Any]:
    return {
        "index_columns": ["task"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "str",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {"name": "task", "field_name": "task", "pandas_type": "object", "numpy_type": "str", "metadata": None},
        ],
        "attributes": {},
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "3.1.2",
    }


def tasks_table(tasks: Mapping[int, str]) -> pa.Table:
    """The v3 tasks table, with pandas metadata so ``read_parquet`` restores the task index."""
    pairs = sorted(tasks.items())
    table = pa.table(
        {
            "task_index": pa.array([index for index, _ in pairs], type=pa.int64()),
            "task": pa.array([task for _, task in pairs], type=pa.large_string()),
        }
    )
    metadata = json.dumps(_tasks_pandas_metadata()).encode("utf-8")
    return table.replace_schema_metadata({b"pandas": metadata})


def _metadata_type(name: str, features: Mapping[str, Mapping[str, Any]]) -> pa.DataType:
    if name == "tasks":
        return pa.list_(pa.string())
    if name in (
        "episode_index",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ):
        return pa.int64()
    if name.endswith(("/chunk_index", "/file_index")):
        return pa.int64()
    if name.endswith(("/from_timestamp", "/to_timestamp")):
        return pa.float64()
    if name.startswith("stats/"):
        _, feature, stat = name.split("/", 2)
        element: pa.DataType = pa.int64() if stat == "count" else pa.float64()
        levels = 3 if features[feature]["dtype"] in ("video", "image") and stat != "count" else 1
        arrow = element
        for _ in range(levels):
            arrow = pa.list_(arrow)
        return arrow
    raise ValueError(f"unknown v3 episode metadata column {name!r}")


def episode_metadata_table(row: Mapping[str, Any], features: Mapping[str, Mapping[str, Any]]) -> pa.Table:
    """One v3 episode metadata row with an explicit, shard-stable schema."""
    arrays: list[pa.Array] = []
    names: list[str] = []
    for name, value in row.items():
        arrays.append(pa.array([value], type=_metadata_type(name, features)))
        names.append(name)
    return pa.Table.from_arrays(arrays, names=names)

"""Pytest fixtures for local unit tests and optional Databricks integration tests."""

import csv
import json
import os
import pathlib

import pytest


@pytest.fixture()
def spark():
    """Provide a Databricks Connect SparkSession for integration tests.

    Minimal example:
        def test_uses_spark(spark):
            df = spark.createDataFrame([(1,)], ["x"])
            assert df.count() == 1
    """
    pytest.importorskip("databricks.connect")
    from databricks.connect import DatabricksSession

    if not (
        os.environ.get("DATABRICKS_CLUSTER_ID")
        or os.environ.get("DATABRICKS_SERVERLESS_COMPUTE_ID")
        or os.environ.get("SPARK_REMOTE")
    ):
        pytest.skip("Databricks compute is not configured")

    return DatabricksSession.builder.getOrCreate()


@pytest.fixture()
def load_fixture():
    """Load JSON or CSV files from the fixtures directory.

    Example usage:

        def test_using_fixture(load_fixture):
            rows = load_fixture("my_data.json")
            assert len(rows) >= 1
    """

    def _loader(filename: str):
        path = pathlib.Path(__file__).parent.parent / "fixtures" / filename
        suffix = path.suffix.lower()
        if suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if suffix == ".csv":
            with path.open(newline="") as f:
                return list(csv.DictReader(f))
        raise ValueError(f"Unsupported fixture type for: {filename}")

    return _loader

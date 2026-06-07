import argparse
import logging

from angloprojectbundle.config import get_settings
from angloprojectbundle.pipelines.databricks_setup import databricks_setup_sql, run_databricks_setup


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    if args.print_sql:
        for statement in databricks_setup_sql(settings):
            print(statement)
            print()
        return

    spark = get_spark_session()
    run_databricks_setup(spark_session=spark, settings=settings)
    logging.info("Databricks setup completed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Databricks schema and Delta tables for the RAG prototype.")
    parser.add_argument("--print-sql", action="store_true", help="Print setup SQL without executing it.")
    return parser.parse_args()


def get_spark_session():
    try:
        from databricks.sdk.runtime import spark

        return spark
    except ImportError:
        from databricks.connect import DatabricksSession

        return DatabricksSession.builder.getOrCreate()


if __name__ == "__main__":
    main()

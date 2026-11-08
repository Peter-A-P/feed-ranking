"""pipeline.sql in Spark SQL, local mode on the rented machine only (it needs Java). Each
statement becomes a temporary view, then a Parquet directory."""

from __future__ import annotations

from pathlib import Path

from lede.features.sql import Params, statements


def run(
    inputs: dict[str, Path],
    params: Params,
    out: Path,
    threads: int | None = None,
    driver_memory: str = "48g",
) -> None:
    from pyspark.sql import SparkSession

    out.mkdir(parents=True, exist_ok=True)
    spark = (
        SparkSession.builder.master(f"local[{threads or '*'}]")
        .appName("lede-features")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        for name, path in inputs.items():
            spark.read.parquet(str(path)).createOrReplaceTempView(name)
        for name, sql in statements("spark", params):
            df = spark.sql(sql)
            df.write.mode("overwrite").parquet(str(out / f"{name}.parquet"))
            spark.read.parquet(str(out / f"{name}.parquet")).createOrReplaceTempView(name)
    finally:
        spark.stop()

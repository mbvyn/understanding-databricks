"""Silver micro-batch logic for orders.

foreachBatch runs these functions in a separate Python worker, not in the job's own process.
The worker imports this module to unpickle them, so it may only import pyspark: databricks.sdk.runtime
needs the job's context to authenticate, and the worker doesn't have it.

Everything here is a plain DataFrame transformation or a MERGE through the batch's own session,
which also makes it easy to unit test.
"""

from collections.abc import Callable

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

MONEY = "DECIMAL(12,2)"
ORDER_LINES_SCHEMA = f"ARRAY<STRUCT<product_id: BIGINT, quantity: INT, unit_price: {MONEY}>>"
ADDRESS_SCHEMA = "STRUCT<country: STRING, city: STRING>"


def first_seen_per_key(records: DataFrame, key: str) -> DataFrame:
    """One row per `key`: the copy that reached Bronze first (file name breaks ties)."""
    first_seen = Window.partitionBy(key).orderBy("_ingested_at", "_source_file")
    return records.withColumn("_rank", F.row_number().over(first_seen)).where("_rank = 1").drop("_rank")


def insert_new(rows: DataFrame, table: str, key: str) -> None:
    """Insert-only MERGE: rows whose key already exists are skipped, so a replayed batch adds nothing."""
    view = f"incoming_{table.split('.')[-1]}"
    rows.createOrReplaceTempView(view)
    rows.sparkSession.sql(f"""
        MERGE INTO {table} AS existing
        USING {view} AS incoming
        ON existing.{key} = incoming.{key}
        WHEN NOT MATCHED THEN INSERT *
    """)


def order_rejection_reason() -> Column:
    # from_json returns NULL instead of failing on malformed JSON, so a missing items array
    # is also how a broken order looks.
    return (F.when(F.col("customer_id").isNull(), "missing_customer")
            .when(F.col("items").isNull() | (F.size("items") == 0), "missing_items"))


def typed_orders(bronze_orders: DataFrame) -> DataFrame:
    """Bronze orders with JSON parsed, types cast, the raw values kept, and a rejection reason (or NULL)."""
    # coupon_code only exists in Bronze once the source starts sending it (batch 3).
    coupon_code = F.col("coupon_code") if "coupon_code" in bronze_orders.columns else F.lit(None)
    return (bronze_orders
            .withColumn("raw_customer_id", F.col("customer_id"))
            .withColumn("raw_items", F.col("items"))
            .withColumn("customer_id", F.col("customer_id").cast("bigint"))
            .withColumn("items", F.from_json("items", ORDER_LINES_SCHEMA))
            .withColumn("shipping", F.from_json("shipping", ADDRESS_SCHEMA))
            .withColumn("order_ts", F.to_timestamp("order_ts"))
            .withColumn("total_amount", F.col("total_amount").cast(MONEY))
            .withColumn("coupon_code", coupon_code.cast("string"))
            .withColumn("rejection_reason", order_rejection_reason()))


def orders_batch_writer(orders_table: str, lines_table: str, rejected_table: str) -> Callable[[DataFrame, int], None]:
    """The foreachBatch function for orders: valid orders, their lines, and rejected orders."""

    def write_batch(bronze_orders: DataFrame, batch_id: int) -> None:
        unique_orders = first_seen_per_key(typed_orders(bronze_orders), "order_id")
        processed_at = F.current_timestamp().alias("_processed_at")
        valid = unique_orders.where(F.col("rejection_reason").isNull())

        insert_new(valid.select(
            "order_id", "customer_id", "currency", "order_ts", "status", "total_amount",
            F.col("shipping.country").alias("shipping_country"), F.col("shipping.city").alias("shipping_city"),
            "coupon_code", processed_at), orders_table, "order_id")

        # All lines of an order go in with one MERGE, so they're either all there or none are;
        # the order id alone is enough as the key.
        lines = valid.select("order_id", "currency", F.posexplode("items").alias("position", "line"))
        insert_new(lines.select(
            "order_id", (F.col("position") + 1).alias("line_number"), "line.product_id", "line.quantity",
            "line.unit_price", "currency", processed_at), lines_table, "order_id")

        rejected = unique_orders.where(F.col("rejection_reason").isNotNull())
        insert_new(rejected.select(
            "order_id", F.col("rejection_reason").alias("reason"), "raw_customer_id", "raw_items",
            "_source_file", processed_at), rejected_table, "order_id")

    return write_batch


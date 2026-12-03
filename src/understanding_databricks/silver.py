"""Silver layer, imperative style: typed, validated, deduplicated tables built from Bronze.

How each entity is written depends on one question: can the same record arrive twice?

    orders          yes, the shop re-sends some orders  -> deduplicate, insert-only MERGE
                    (valid orders, their order lines, and rejected orders with a reason)
    customers       it's a change feed                  -> apply the changes with a MERGE
    payments        no, payment ids are unique           -> typed append; the checkpoint gives exactly-once
    clicks          no, event ids are unique             -> typed append; the checkpoint gives exactly-once
    products        a full snapshot every day            -> overwrite with the latest snapshot
    exchange_rates  one small document per day           -> overwrite, one row per date and currency

Every Silver table is created up front with an explicit schema: Silver is a contract.
The micro-batch logic for orders and customers lives in silver_batches.py (see why there).
"""

from collections.abc import Callable

from databricks.sdk.runtime import spark
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from understanding_databricks.common import (
    build_argument_parser,
    ensure_volumes,
    get_logger,
    latest_table_version,
    merge_changes_since,
    rows_written_since,
    volume_path,
)
from understanding_databricks.silver_batches import MONEY, customers_batch_writer, orders_batch_writer

SILVER_TABLES = {
    "silver_orders": f"""
        order_id STRING, customer_id BIGINT, currency STRING, order_ts TIMESTAMP, status STRING,
        total_amount {MONEY}, shipping_country STRING, shipping_city STRING, coupon_code STRING,
        _processed_at TIMESTAMP""",
    "silver_order_lines": f"""
        order_id STRING, line_number INT, product_id BIGINT, quantity INT, unit_price {MONEY},
        currency STRING, _processed_at TIMESTAMP""",
    "silver_orders_rejected": """
        order_id STRING, reason STRING, raw_customer_id STRING, raw_items STRING,
        _source_file STRING, _processed_at TIMESTAMP""",
    "silver_customers": """
        customer_id BIGINT, first_name STRING, last_name STRING, email STRING, country STRING,
        city STRING, signup_date DATE, profile_updated_at TIMESTAMP, is_deleted BOOLEAN,
        updated_at TIMESTAMP, _processed_at TIMESTAMP""",
    "silver_payments": f"""
        payment_id STRING, order_id STRING, amount {MONEY}, currency STRING, method STRING,
        status STRING, paid_at TIMESTAMP, _processed_at TIMESTAMP""",
    "silver_clicks": """
        event_id STRING, session_id STRING, customer_id BIGINT, event_type STRING, product_id BIGINT,
        device STRING, event_ts TIMESTAMP, _processed_at TIMESTAMP""",
    "silver_products": f"""
        product_id BIGINT, name STRING, category STRING, brand STRING, price_eur {MONEY},
        is_active BOOLEAN, snapshot_date DATE, _processed_at TIMESTAMP""",
    "silver_exchange_rates": """
        rate_date DATE, currency STRING, units_per_eur DOUBLE, _processed_at TIMESTAMP""",
}

logger = get_logger("silver")


def create_tables(catalog: str, schema: str, tables: list[str]) -> None:
    for table in tables:
        spark.sql(f"CREATE TABLE IF NOT EXISTS {catalog}.{schema}.{table} ({SILVER_TABLES[table]})")


def checkpoint_for(catalog: str, schema: str, silver_table: str) -> str:
    return f"{volume_path(catalog, schema, 'checkpoints')}/{silver_table}"


def process_new_rows(catalog: str, schema: str, bronze_table: str, silver_table: str,
                     process_batch: Callable[[DataFrame, int], None]) -> None:
    """Read Bronze rows not processed yet and hand every micro-batch to `process_batch`."""
    query = (spark.readStream.table(f"{catalog}.{schema}.{bronze_table}")
             .writeStream
             .option("checkpointLocation", checkpoint_for(catalog, schema, silver_table))
             .foreachBatch(process_batch)
             .trigger(availableNow=True)
             .start())
    query.awaitTermination()


def append_new_rows(catalog: str, schema: str, bronze_table: str, silver_table: str, columns: list) -> int:
    """Typed append of Bronze rows not processed yet. Returns how many rows were added."""
    target_table = f"{catalog}.{schema}.{silver_table}"
    version_before = latest_table_version(target_table)
    query = (spark.readStream.table(f"{catalog}.{schema}.{bronze_table}")
             .select(*columns, F.current_timestamp().alias("_processed_at"))
             .writeStream
             .option("checkpointLocation", checkpoint_for(catalog, schema, silver_table))
             .trigger(availableNow=True)
             .toTable(target_table))
    query.awaitTermination()
    return rows_written_since(target_table, version_before)


def build_orders(catalog: str, schema: str) -> None:
    tables = {name: f"{catalog}.{schema}.{name}"
              for name in ("silver_orders", "silver_order_lines", "silver_orders_rejected")}
    versions_before = {name: latest_table_version(table) for name, table in tables.items()}
    write_batch = orders_batch_writer(tables["silver_orders"], tables["silver_order_lines"],
                                      tables["silver_orders_rejected"])

    process_new_rows(catalog, schema, "bronze_orders", "silver_orders", write_batch)
    for name, table in tables.items():
        logger.info("orders -> %s: %d new rows", name, merge_changes_since(table, versions_before[name])["inserted"])


def build_customers(catalog: str, schema: str) -> None:
    customers_table = f"{catalog}.{schema}.silver_customers"
    version_before = latest_table_version(customers_table)

    process_new_rows(catalog, schema, "bronze_customers_cdc", "silver_customers",
                     customers_batch_writer(customers_table))
    changes = merge_changes_since(customers_table, version_before)
    logger.info("customers -> silver_customers: %d inserted, %d updated (including soft deletes)",
                changes["inserted"], changes["updated"])


def build_payments(catalog: str, schema: str) -> None:
    columns = ["payment_id", "order_id", F.col("amount").cast(MONEY).alias("amount"), "currency", "method",
               "status", F.to_timestamp("paid_at").alias("paid_at")]
    rows = append_new_rows(catalog, schema, "bronze_payments", "silver_payments", columns)
    logger.info("payments -> silver_payments: %d new rows", rows)


def build_clicks(catalog: str, schema: str) -> None:
    # Avro carries its own types, so clicks need no casting.
    columns = ["event_id", "session_id", "customer_id", "event_type", "product_id", "device", "event_ts"]
    rows = append_new_rows(catalog, schema, "bronze_clicks", "silver_clicks", columns)
    logger.info("clicks -> silver_clicks: %d new rows", rows)


def build_products(catalog: str, schema: str) -> None:
    """The current catalogue is simply the latest snapshot, so overwriting the table is idempotent."""
    snapshots = spark.read.table(f"{catalog}.{schema}.bronze_products")
    latest_date = snapshots.select(F.max("snapshot_date")).first()[0]
    current = (snapshots.where(F.col("snapshot_date") == latest_date)
               .select("product_id", "name", "category", "brand", F.col("price_eur").cast(MONEY).alias("price_eur"),
                       "is_active", "snapshot_date", F.current_timestamp().alias("_processed_at")))
    current.write.mode("overwrite").saveAsTable(f"{catalog}.{schema}.silver_products")
    logger.info("products -> silver_products: %d products from snapshot %s", current.count(), latest_date)


def build_exchange_rates(catalog: str, schema: str) -> None:
    """One row per date and currency, plus EUR itself, so joins in Gold are a plain equality."""
    bronze_rates = spark.read.table(f"{catalog}.{schema}.bronze_exchange_rates")
    rates = bronze_rates.select("rate_date", F.explode("rates").alias("currency", "units_per_eur"))
    euro = bronze_rates.select("rate_date", F.lit("EUR").alias("currency"), F.lit(1.0).alias("units_per_eur"))
    all_rates = rates.unionByName(euro).withColumn("_processed_at", F.current_timestamp())
    all_rates.write.mode("overwrite").saveAsTable(f"{catalog}.{schema}.silver_exchange_rates")
    logger.info("exchange rates -> silver_exchange_rates: %d rows", all_rates.count())


# entity -> (build function, the Silver tables it owns). Each task creates only its own tables,
# so parallel tasks never race to create the same one.
ENTITIES = {
    "orders": (build_orders, ["silver_orders", "silver_order_lines", "silver_orders_rejected"]),
    "customers": (build_customers, ["silver_customers"]),
    "payments": (build_payments, ["silver_payments"]),
    "clicks": (build_clicks, ["silver_clicks"]),
    "products": (build_products, ["silver_products"]),
    "exchange_rates": (build_exchange_rates, ["silver_exchange_rates"]),
}


def main():
    parser = build_argument_parser("Build one Silver entity from Bronze")
    parser.add_argument("--entity", required=True, choices=list(ENTITIES))
    args = parser.parse_args()

    build, tables = ENTITIES[args.entity]
    ensure_volumes(args.catalog, args.schema)
    create_tables(args.catalog, args.schema, tables)
    build(args.catalog, args.schema)


if __name__ == "__main__":
    main()

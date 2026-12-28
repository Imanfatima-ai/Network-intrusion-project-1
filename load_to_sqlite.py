
import pyarrow.parquet as pq
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
import gc

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

DATASET_PATH = Path("data/processed/quality_cleaned_dataset.parquet")
DATABASE_PATH = Path("data/processed/network_intrusion.db")

TABLE_NAME = "network_traffic"
BATCH_SIZE = 10000


# --------------------------------------------------
# 2. CHECK INPUT DATASET
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("NETWORK INTRUSION DETECTION - SQLITE DATABASE LOADING")
print("=" * 70)


# --------------------------------------------------
# 3. CREATE SQLITE CONNECTION
# --------------------------------------------------

engine = create_engine(
    f"sqlite:///{DATABASE_PATH.as_posix()}",
    connect_args={"timeout": 60}
)

# Improve bulk-insertion performance and reliability.

print(f"\nDatabase: {DATABASE_PATH}")


# --------------------------------------------------
# 4. READ PARQUET DATA IN BATCHES
# --------------------------------------------------

parquet_file = pq.ParquetFile(DATASET_PATH)

total_records = parquet_file.metadata.num_rows
total_batches = (
    total_records + BATCH_SIZE - 1
) // BATCH_SIZE

print(f"Total records: {total_records:,}")
print(f"Batch size: {BATCH_SIZE:,}")
print(f"Expected batches: {total_batches:,}")


# --------------------------------------------------
# 5. INSERT DATA INTO SQLITE
# --------------------------------------------------

records_loaded = 0
first_batch = True

try:
    for batch_number, batch in enumerate(
        parquet_file.iter_batches(batch_size=BATCH_SIZE),
        start=1
    ):

        df = batch.to_pandas()

        # Replace infinite values with missing values.
        # SQLite does not reliably preserve infinity values.
        numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns

        df[numeric_columns] = df[numeric_columns].replace(
            [float("inf"), float("-inf")],
            None
        )

        # Create the table on the first batch.
        # Append all subsequent batches.
        df.to_sql(
            name=TABLE_NAME,
            con=engine,
            if_exists="replace" if first_batch else "append",
            index=False,
            chunksize=1000,
            method=None
        )

        first_batch = False
        records_loaded += len(df)

        print(
            f"Batch {batch_number}/{total_batches} | "
            f"Loaded: {records_loaded:,}/{total_records:,}"
        )

        del df
        del batch
        gc.collect()

    print("\nAll batches inserted successfully.")

except Exception:
    print("\nDatabase loading failed.")
    raise

finally:
    engine.dispose()


# --------------------------------------------------
# 6. FINAL DATABASE VERIFICATION
# --------------------------------------------------

verification_engine = create_engine(
    f"sqlite:///{DATABASE_PATH.as_posix()}"
)

with verification_engine.connect() as connection:

    result = connection.execute(
        text(f'SELECT COUNT(*) FROM "{TABLE_NAME}"')
    )

    database_records = result.scalar_one()

    result = connection.execute(
        text(f'PRAGMA table_info("{TABLE_NAME}")')
    )

    columns = result.fetchall()

verification_engine.dispose()

print("\n" + "=" * 70)
print("DATABASE VERIFICATION")
print("=" * 70)

print(f"Records inserted: {records_loaded:,}")
print(f"Records in database: {database_records:,}")
print(f"Columns in database: {len(columns)}")

if records_loaded == database_records == total_records:
    print("\nSUCCESS: Database record count verified.")
else:
    print("\nWARNING: Record count mismatch.")

print("\nDATABASE LOADING COMPLETED")

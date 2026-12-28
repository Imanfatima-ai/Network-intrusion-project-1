
from pathlib import Path
import sqlite3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

BATCH_SIZE = 50_000

OUTPUT_PATH = PROCESSED_DIR / "cleaned_dataset.parquet"
TEMP_DB_PATH = PROCESSED_DIR / "conflict_index.sqlite"
SUMMARY_PATH = REPORT_DIR / "duplicate_handling_summary.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MEMORY-EFFICIENT DUPLICATE HANDLING")
print("=" * 70)

# Remove incomplete outputs from any previous attempt.
for path in [OUTPUT_PATH, TEMP_DB_PATH]:
    if path.exists():
        path.unlink()

files = sorted(RAW_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found in data/raw")

# --------------------------------------------------
# 2. Read dataset structure
# --------------------------------------------------

first_file = pq.ParquetFile(files[0])
columns = first_file.schema_arrow.names

if "Label" not in columns:
    raise ValueError("The dataset does not contain a Label column.")

feature_columns = [
    column for column in columns
    if column != "Label"
]

if len(feature_columns) != 77:
    raise ValueError(
        f"Expected 77 features, found {len(feature_columns)}."
    )

print("Files found:", len(files))
print("Traffic features:", len(feature_columns))
print("Batch size:", BATCH_SIZE)

# --------------------------------------------------
# 3. Create temporary SQLite conflict index
# --------------------------------------------------

connection = sqlite3.connect(TEMP_DB_PATH)

connection.execute("""
    CREATE TABLE fingerprint_labels (
        fingerprint TEXT NOT NULL,
        label TEXT NOT NULL,
        PRIMARY KEY (fingerprint, label)
    ) WITHOUT ROWID
""")

# --------------------------------------------------
# 4. First pass: identify conflicting fingerprints
# --------------------------------------------------

print("\nPASS 1: IDENTIFYING CONFLICTS")

original_records = 0

for file_path in files:
    print(f"\nScanning: {file_path.name}")

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=feature_columns + ["Label"]
    ):
        df = batch.to_pandas()
        original_records += len(df)

        fingerprints = pd.util.hash_pandas_object(
            df[feature_columns],
            index=False
        )

        fingerprint_values = [
            f"{int(value):016x}"
            for value in fingerprints
        ]

        records = zip(
            fingerprint_values,
            df["Label"].astype(str)
        )

        connection.executemany(
            """
            INSERT OR IGNORE INTO fingerprint_labels
            (fingerprint, label)
            VALUES (?, ?)
            """,
            records
        )

    connection.commit()

print("\nOriginal records scanned:", original_records)

# --------------------------------------------------
# 5. Find fingerprints with multiple labels
# --------------------------------------------------

conflicting_fingerprints = {
    row[0]
    for row in connection.execute("""
        SELECT fingerprint
        FROM fingerprint_labels
        GROUP BY fingerprint
        HAVING COUNT(*) > 1
    """)
}

conflict_count = len(conflicting_fingerprints)

print("Conflicting feature combinations:", conflict_count)

connection.close()

# --------------------------------------------------
# 6. Second pass: create cleaned Parquet file
# --------------------------------------------------

print("\nPASS 2: WRITING CLEANED DATASET")

writer = None
retained_records = 0
excluded_records = 0

class_counts = {}
excluded_class_counts = {}

try:
    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ):
            df = batch.to_pandas()

            fingerprints = pd.util.hash_pandas_object(
                df[feature_columns],
                index=False
            )

            fingerprint_values = [
                f"{int(value):016x}"
                for value in fingerprints
            ]

            conflict_mask = pd.Series(
                fingerprint_values,
                index=df.index
            ).isin(conflicting_fingerprints)

            excluded = df.loc[conflict_mask]
            cleaned = df.loc[~conflict_mask].copy()

            excluded_records += len(excluded)

            # Count excluded records by class.
            for label, count in excluded["Label"].value_counts().items():
                excluded_class_counts[label] = (
                    excluded_class_counts.get(label, 0) + count
                )

            # Preserve source-file information.
            cleaned["_source_file"] = file_path.name

            # Count retained records by class.
            for label, count in cleaned["Label"].value_counts().items():
                class_counts[label] = (
                    class_counts.get(label, 0) + count
                )

            retained_records += len(cleaned)

            if cleaned.empty:
                continue
            
            
            # Standardize all integer columns to int64.
            # This prevents int8, int32, and int64 conflicts
            # when combining different Parquet files.
            integer_columns = cleaned.select_dtypes(
                include=["integer"]
            ).columns

            for column in integer_columns:
                cleaned[column] = cleaned[column].astype("int64")

            # Create Arrow table.
            table = pa.Table.from_pandas(
                cleaned,
                preserve_index=False
            )

            # Create the writer using the standardized schema.
            if writer is None:
                writer = pq.ParquetWriter(
                    OUTPUT_PATH,
                    table.schema,
                    compression="snappy"
                )
            else:
                table = table.cast(writer.schema)

            writer.write_table(table)


    if writer is not None:
        writer.close()
        writer = None

except Exception:
    if writer is not None:
        writer.close()

    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    raise

finally:
    if TEMP_DB_PATH.exists():
        TEMP_DB_PATH.unlink()

# --------------------------------------------------
# 7. Verify output
# --------------------------------------------------

if not OUTPUT_PATH.exists():
    raise RuntimeError("No cleaned Parquet file was created.")

output_file = pq.ParquetFile(OUTPUT_PATH)

if output_file.metadata.num_rows != retained_records:
    raise RuntimeError("Output row count does not match retained count.")

# --------------------------------------------------
# 8. Save summary report
# --------------------------------------------------

summary = pd.DataFrame({
    "metric": [
        "original_records",
        "conflicting_feature_combinations",
        "excluded_records",
        "retained_records"
    ],
    "value": [
        original_records,
        conflict_count,
        excluded_records,
        retained_records
    ]
})

summary.to_csv(SUMMARY_PATH, index=False)

# --------------------------------------------------
# 9. Final results
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLEANING RESULTS")
print("=" * 70)

print("Original records:", original_records)
print("Conflicting combinations:", conflict_count)
print("Excluded records:", excluded_records)
print("Retained records:", retained_records)

print("\nCLASS DISTRIBUTION AFTER CLEANING")

for label, count in sorted(class_counts.items()):
    print(f"{label}: {count:,}")

print("\nEXCLUDED RECORDS BY CLASS")

for label, count in sorted(excluded_class_counts.items()):
    print(f"{label}: {count:,}")

print("\n" + "=" * 70)
print("OUTPUT VERIFICATION")
print("=" * 70)

print("Parquet file is readable: Yes")
print("Rows:", output_file.metadata.num_rows)
print("Columns:", output_file.metadata.num_columns)
print("Output size:", OUTPUT_PATH.stat().st_size / (1024 ** 2), "MB")

print("\nCleaned dataset:", OUTPUT_PATH)
print("Summary report:", SUMMARY_PATH)
print("\nCleaning completed successfully!")

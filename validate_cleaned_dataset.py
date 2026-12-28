
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed/cleaned_dataset.parquet")
BATCH_SIZE = 50_000

print("=" * 70)
print("CLEANED DATASET VALIDATION")
print("=" * 70)

if not DATASET_PATH.exists():
    raise FileNotFoundError("Cleaned dataset not found.")

# --------------------------------------------------
# 2. Read Parquet metadata
# --------------------------------------------------

parquet_file = pq.ParquetFile(DATASET_PATH)

print("\nDATASET INFORMATION")
print("Rows:", parquet_file.metadata.num_rows)
print("Columns:", parquet_file.metadata.num_columns)
print("Size (MB):", round(DATASET_PATH.stat().st_size / (1024 ** 2), 2))

# --------------------------------------------------
# 3. Validate column structure
# --------------------------------------------------

columns = parquet_file.schema_arrow.names

required_columns = {"Label", "_source_file"}

if not required_columns.issubset(columns):
    raise ValueError("Required columns are missing.")

feature_columns = [
    column for column in columns
    if column not in ["Label", "_source_file"]
]

print("\nSTRUCTURE VALIDATION")
print("Traffic features:", len(feature_columns))
print("Label column present:", "Label" in columns)
print("Source column present:", "_source_file" in columns)

if len(feature_columns) != 77:
    raise ValueError("Expected exactly 77 traffic features.")

# --------------------------------------------------
# 4. Batch validation
# --------------------------------------------------

total_rows = 0
missing_values = 0
infinite_values = 0
invalid_labels = 0

class_counts = {}
source_counts = {}

for batch in parquet_file.iter_batches(batch_size=BATCH_SIZE):

    df = batch.to_pandas()
    total_rows += len(df)

    missing_values += int(df.isna().sum().sum())

    numeric_df = df.select_dtypes(include=[np.number])

    infinite_values += int(
        np.isinf(numeric_df.to_numpy()).sum()
    )

    invalid_labels += int(df["Label"].isna().sum())

    for label, count in df["Label"].value_counts().items():
        class_counts[label] = class_counts.get(label, 0) + count

    for source, count in df["_source_file"].value_counts().items():
        source_counts[source] = source_counts.get(source, 0) + count

# --------------------------------------------------
# 5. Display validation results
# --------------------------------------------------

print("\nDATA QUALITY RESULTS")
print("Total rows scanned:", total_rows)
print("Missing values:", missing_values)
print("Infinite numeric values:", infinite_values)
print("Missing labels:", invalid_labels)

print("\nCLASS DISTRIBUTION")

for label, count in sorted(class_counts.items()):
    print(f"{label}: {count:,}")

print("\nSOURCE FILE DISTRIBUTION")

for source, count in sorted(source_counts.items()):
    print(f"{source}: {count:,}")

# --------------------------------------------------
# 6. Final checks
# --------------------------------------------------

print("\nFINAL VALIDATION")

checks = {
    "Row count matches metadata":
        total_rows == parquet_file.metadata.num_rows,

    "Exactly 77 traffic features":
        len(feature_columns) == 77,

    "No missing values":
        missing_values == 0,

    "No infinite numeric values":
        infinite_values == 0,

    "No missing labels":
        invalid_labels == 0,

    "All 8 source files represented":
        len(source_counts) == 8,

    "All 15 classes represented":
        len(class_counts) == 15
}

for description, passed in checks.items():
    print(f"{description}: {'PASS' if passed else 'FAIL'}")

if not all(checks.values()):
    raise RuntimeError("Cleaned dataset validation failed.")

print("\nCLEANED DATASET VALIDATED SUCCESSFULLY!")

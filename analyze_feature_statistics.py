
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed/cleaned_dataset.parquet")
REPORT_DIR = Path("reports")

BATCH_SIZE = 50_000

print("=" * 70)
print("NETWORK INTRUSION DETECTION - FEATURE STATISTICS")
print("=" * 70)

# --------------------------------------------------
# 2. Open dataset
# --------------------------------------------------

parquet_file = pq.ParquetFile(DATASET_PATH)

feature_columns = [
    column
    for column in parquet_file.schema_arrow.names
    if column not in ["Label", "_source_file"]
]

print("\nTotal traffic features:", len(feature_columns))
print("Processing batch size:", BATCH_SIZE)

# --------------------------------------------------
# 3. Initialize statistical tracking
# --------------------------------------------------

statistics = {}

numeric_columns = None

# --------------------------------------------------
# 4. Process dataset in batches
# --------------------------------------------------

print("\nCalculating feature statistics...")

for batch_number, batch in enumerate(
    parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=feature_columns
    ),
    start=1
):

    df = batch.to_pandas()

    # Identify numerical features from the first batch.
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        for column in numeric_columns:
            statistics[column] = {
                "count": 0,
                "mean": 0.0,
                "M2": 0.0,
                "min": float("inf"),
                "max": float("-inf")
            }

    for column in numeric_columns:

        values = df[column].to_numpy(dtype=np.float64)

        batch_count = len(values)

        if batch_count == 0:
            continue

        batch_mean = np.mean(values)

        batch_M2 = np.sum(
            (values - batch_mean) ** 2
        )

        current = statistics[column]

        old_count = current["count"]
        new_count = old_count + batch_count

        delta = batch_mean - current["mean"]

        # Combine batch statistics without loading
        # the complete dataset into memory.
        current["mean"] += (
            delta * batch_count / new_count
        )

        current["M2"] += (
            batch_M2
            + delta ** 2 * old_count * batch_count / new_count
        )

        current["count"] = new_count

        current["min"] = min(
            current["min"],
            float(np.min(values))
        )

        current["max"] = max(
            current["max"],
            float(np.max(values))
        )

    if batch_number % 10 == 0:
        print(f"Processed batches: {batch_number}")

# --------------------------------------------------
# 5. Calculate final statistics
# --------------------------------------------------

results = []

for column, values in statistics.items():

    count = values["count"]

    variance = (
        values["M2"] / (count - 1)
        if count > 1 else 0.0
    )

    results.append({
        "Feature": column,
        "Count": count,
        "Mean": values["mean"],
        "Std_Dev": np.sqrt(max(variance, 0.0)),
        "Minimum": values["min"],
        "Maximum": values["max"]
    })

feature_summary = pd.DataFrame(results)

# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\nFEATURE STATISTICAL SUMMARY")

print(
    feature_summary.to_string(
        index=False,
        max_rows=20
    )
)

print("\nTotal numerical features:", len(feature_summary))

# --------------------------------------------------
# 7. Save report
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORT_DIR / "feature_statistics.csv"

feature_summary.to_csv(output_path, index=False)

print("\nReport saved:", output_path)

print("\n" + "=" * 70)
print("FEATURE STATISTICS ANALYSIS COMPLETED")
print("=" * 70)

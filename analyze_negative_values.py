
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed/cleaned_dataset.parquet")
REPORT_DIR = Path("reports")

BATCH_SIZE = 50_000

print("=" * 70)
print("NEGATIVE VALUE ANALYSIS")
print("=" * 70)

parquet_file = pq.ParquetFile(DATASET_PATH)

feature_columns = [
    column
    for column in parquet_file.schema_arrow.names
    if column not in ["Label", "_source_file"]
]

# --------------------------------------------------
# 2. Initialize counters
# --------------------------------------------------

negative_counts = {
    column: 0 for column in feature_columns
}

minimum_values = {
    column: float("inf") for column in feature_columns
}

# --------------------------------------------------
# 3. Scan dataset in batches
# --------------------------------------------------

print("\nScanning numerical features...")

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=feature_columns
):

    df = batch.to_pandas()

    for column in feature_columns:

        values = df[column]

        negative_counts[column] += int(
            (values < 0).sum()
        )

        minimum_values[column] = min(
            minimum_values[column],
            float(values.min())
        )

# --------------------------------------------------
# 4. Create negative-value report
# --------------------------------------------------

results = []

for column in feature_columns:

    results.append({
        "Feature": column,
        "Negative_Count": negative_counts[column],
        "Minimum_Value": minimum_values[column]
    })

report = pd.DataFrame(results)

report = report.sort_values(
    by="Negative_Count",
    ascending=False
)

print("\nNEGATIVE VALUE SUMMARY")
print(report.to_string(index=False))

affected = report[
    report["Negative_Count"] > 0
]

print("\nFEATURES CONTAINING NEGATIVE VALUES:",
      len(affected))

print("TOTAL NEGATIVE VALUES:",
      report["Negative_Count"].sum())

# --------------------------------------------------
# 5. Save report
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORT_DIR / "negative_value_analysis.csv"

report.to_csv(output_path, index=False)

print("\nReport saved:", output_path)

print("\n" + "=" * 70)
print("NEGATIVE VALUE ANALYSIS COMPLETED")
print("=" * 70)

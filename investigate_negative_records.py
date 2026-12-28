
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed/cleaned_dataset.parquet")
REPORT_DIR = Path("reports")

BATCH_SIZE = 50_000

suspicious_features = [
    "Flow IAT Min",
    "Flow IAT Mean",
    "Flow Duration",
    "Flow Packets/s",
    "Flow IAT Max",
    "Flow Bytes/s",
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Fwd IAT Min"
]

print("=" * 70)
print("INVESTIGATION OF SUSPICIOUS NEGATIVE RECORDS")
print("=" * 70)

parquet_file = pq.ParquetFile(DATASET_PATH)

# --------------------------------------------------
# 2. Initialize counters
# --------------------------------------------------

negative_counts = {
    feature: 0 for feature in suspicious_features
}

source_counts = {}
label_counts = {}

sample_records = []
total_affected_records = 0
sample_limit = 5

# --------------------------------------------------
# 3. Scan the dataset in batches
# --------------------------------------------------

columns = suspicious_features + ["Label", "_source_file"]

print("\nScanning dataset...")

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=columns
):

    df = batch.to_pandas()

    any_negative = pd.Series(False, index=df.index)

    for feature in suspicious_features:

        mask = df[feature] < 0

        negative_counts[feature] += int(mask.sum())
        any_negative |= mask

        # Count negative records by original source.
        for source, count in df.loc[mask, "_source_file"].value_counts().items():
            key = (feature, source)
            source_counts[key] = source_counts.get(key, 0) + count

        # Count negative records by class.
        for label, count in df.loc[mask, "Label"].value_counts().items():
            key = (feature, label)
            label_counts[key] = label_counts.get(key, 0) + count

        # Save up to five examples per feature.
        if len(sample_records) < len(suspicious_features) * sample_limit:
            remaining = sample_limit - sum(
                1 for record in sample_records
                if record["Feature"] == feature
            )

            if remaining > 0:
                examples = df.loc[
                    mask,
                    [feature, "Label", "_source_file"]
                ].head(remaining)

                for _, row in examples.iterrows():
                    sample_records.append({
                        "Feature": feature,
                        "Negative_Value": row[feature],
                        "Label": row["Label"],
                        "Source_File": row["_source_file"]
                    })

    total_affected_records += int(any_negative.sum())

# --------------------------------------------------
# 4. Display negative counts
# --------------------------------------------------

print("\nNEGATIVE COUNTS BY FEATURE")

for feature, count in negative_counts.items():
    print(f"{feature}: {count:,}")

print("\nRECORDS WITH AT LEAST ONE SUSPICIOUS NEGATIVE VALUE:")
print(f"{total_affected_records:,}")

# --------------------------------------------------
# 5. Display source-file distribution
# --------------------------------------------------

print("\nNEGATIVE VALUES BY SOURCE FILE")

for (feature, source), count in sorted(source_counts.items()):
    print(f"{feature} | {source}: {count:,}")

# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

samples_path = REPORT_DIR / "negative_value_samples.csv"

pd.DataFrame(sample_records).to_csv(
    samples_path,
    index=False
)

source_path = REPORT_DIR / "negative_values_by_source.csv"

source_report = pd.DataFrame([
    {
        "Feature": feature,
        "Source_File": source,
        "Negative_Count": count
    }
    for (feature, source), count in source_counts.items()
])

source_report.to_csv(source_path, index=False)

print("\nReports saved:")
print(samples_path)
print(source_path)

print("\n" + "=" * 70)
print("NEGATIVE RECORD INVESTIGATION COMPLETED")
print("=" * 70)

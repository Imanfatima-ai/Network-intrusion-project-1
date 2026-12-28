
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/raw")

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

all_data = []

print("=" * 70)
print("DUPLICATE FEATURE AND LABEL INVESTIGATION")
print("=" * 70)

for file_path in parquet_files:

    print(f"\nLoading: {file_path.name}")

    df = pd.read_parquet(file_path)

    # Preserve the source file for investigation
    df["_source_file"] = file_path.name

    all_data.append(df)

# Combine all records
combined = pd.concat(all_data, ignore_index=True)

print("\nTotal records:", f"{len(combined):,}")

# Separate network features from the target label
feature_columns = [
    column for column in combined.columns
    if column not in ["Label", "_source_file"]
]

# Check duplicate feature combinations
feature_duplicates = combined.duplicated(
    subset=feature_columns,
    keep=False
)

duplicate_features = combined[feature_duplicates].copy()

print(
    "\nRecords with repeated feature combinations:",
    f"{len(duplicate_features):,}"
)

# Count distinct labels for each feature combination
label_counts = (
    duplicate_features
    .groupby(feature_columns, dropna=False)["Label"]
    .nunique()
)

# Feature combinations associated with multiple labels
conflicting_features = label_counts[label_counts > 1]

print(
    "\nFeature combinations with conflicting labels:",
    f"{len(conflicting_features):,}"
)

print(
    "\nRecords belonging to conflicting feature groups:",
    f"{duplicate_features.set_index(feature_columns).index.isin(conflicting_features.index).sum():,}"
)

print("\nLabel combinations in conflicting groups:")

if len(conflicting_features) > 0:

    conflict_rows = (
        duplicate_features
        .set_index(feature_columns)
        .loc[conflicting_features.index]
        .reset_index()
    )

    print(
        conflict_rows.groupby(feature_columns)["Label"]
        .agg(lambda labels: sorted(set(labels)))
        .head(20)
    )

else:
    print("No conflicting labels found.")

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("=" * 70)

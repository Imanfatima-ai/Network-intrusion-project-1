
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/raw")

all_data = []

print("=" * 70)
print("LABEL CONFLICT SUMMARY")
print("=" * 70)

for file_path in sorted(DATA_DIR.glob("*.parquet")):

    print(f"Loading: {file_path.name}")

    df = pd.read_parquet(file_path)

    df["_source_file"] = file_path.name

    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

# The 77 input features, excluding label and source
feature_columns = [
    column for column in combined.columns
    if column not in ["Label", "_source_file"]
]

# Identify repeated feature combinations
duplicate_mask = combined.duplicated(
    subset=feature_columns,
    keep=False
)

duplicates = combined[duplicate_mask].copy()

# Group records by their complete feature combinations
groups = duplicates.groupby(
    feature_columns,
    dropna=False,
    sort=False
)

conflict_reports = []

for _, group in groups:

    labels = sorted(group["Label"].unique())

    # Keep only groups having more than one label
    if len(labels) > 1:

        conflict_reports.append({
            "labels": labels,
            "number_of_records": len(group),
            "source_files": sorted(
                group["_source_file"].unique().tolist()
            )
        })

report = pd.DataFrame(conflict_reports)

print("\nTotal conflicting feature combinations:", len(report))

if not report.empty:

    print("\nRecords in conflicting groups:",
          report["number_of_records"].sum())

    print("\nConflict details:\n")

    for index, row in report.head(20).iterrows():

        print(f"Conflict {index + 1}")
        print("Labels:", row["labels"])
        print("Records:", row["number_of_records"])
        print("Source files:", row["source_files"])
        print("-" * 50)

    # Save a small investigation report
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "label_conflicts.csv"

    report.to_csv(output_path, index=False)

    print(f"\nReport saved to: {output_path}")

else:
    print("No conflicting labels found.")

print("\nInvestigation completed.")

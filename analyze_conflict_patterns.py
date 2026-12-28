
from pathlib import Path
import pandas as pd

report_path = Path("reports/label_conflicts.csv")

report = pd.read_csv(report_path)

print("=" * 70)
print("CONFLICT PATTERN ANALYSIS")
print("=" * 70)

# Convert the labels column from text into a list.
report["labels"] = report["labels"].apply(
    lambda value: eval(value)
)

# Count how many conflict groups contain each label combination.
report["label_combination"] = report["labels"].apply(
    lambda labels: " + ".join(sorted(labels))
)

combination_summary = (
    report.groupby("label_combination")
    .agg(
        conflict_groups=("number_of_records", "count"),
        total_records=("number_of_records", "sum")
    )
    .sort_values("conflict_groups", ascending=False)
)

print("\nConflict combinations:\n")
print(combination_summary.to_string())

print("\n" + "=" * 70)
print("NUMBER OF LABELS PER CONFLICT")
print("=" * 70)

report["number_of_labels"] = report["labels"].apply(len)

print(
    report["number_of_labels"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nAnalysis completed.")


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed/cleaned_dataset.parquet")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("NETWORK INTRUSION DETECTION - CLASS DISTRIBUTION")
print("=" * 70)

# --------------------------------------------------
# 2. Load only the Label column
# --------------------------------------------------

print("\nLoading class labels...")

labels = pd.read_parquet(
    DATASET_PATH,
    columns=["Label"]
)["Label"]

print("Total records:", len(labels))

# --------------------------------------------------
# 3. Calculate class frequencies
# --------------------------------------------------

class_counts = labels.value_counts()

class_percentages = (
    class_counts / len(labels) * 100
).round(4)

distribution = pd.DataFrame({
    "Class": class_counts.index,
    "Record_Count": class_counts.values,
    "Percentage": class_percentages.values
})

print("\nCLASS DISTRIBUTION")
print(distribution.to_string(index=False))

# --------------------------------------------------
# 4. Identify most and least common classes
# --------------------------------------------------

print("\nMOST COMMON CLASS")
print(distribution.iloc[0].to_string())

print("\nLEAST COMMON CLASS")
print(distribution.iloc[-1].to_string())

# --------------------------------------------------
# 5. Save distribution report
# --------------------------------------------------

csv_path = REPORT_DIR / "class_distribution.csv"

distribution.to_csv(csv_path, index=False)

print("\nReport saved:", csv_path)


# --------------------------------------------------
# 6. Visualize full class distribution
# --------------------------------------------------

plt.figure(figsize=(13, 8))

ax = sns.barplot(
    data=distribution,
    x="Record_Count",
    y="Class",
    hue="Class",
    palette="viridis",
    legend=False
)

# Logarithmic scale makes small classes easier to see.
ax.set_xscale("log")

plt.title("Network Traffic Class Distribution (Logarithmic Scale)")
plt.xlabel("Number of Records (Log Scale)")
plt.ylabel("Traffic Class")
plt.tight_layout()

full_chart_path = REPORT_DIR / "class_distribution_log.png"

plt.savefig(full_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nFull distribution chart saved:", full_chart_path)

# --------------------------------------------------
# 7. Visualize attack-only distribution
# --------------------------------------------------

attack_distribution = distribution[
    distribution["Class"] != "Benign"
].copy()

plt.figure(figsize=(13, 8))

sns.barplot(
    data=attack_distribution,
    x="Record_Count",
    y="Class",
    hue="Class",
    palette="magma",
    legend=False
)

plt.title("Distribution of Network Attacks (Benign Excluded)")
plt.xlabel("Number of Records")
plt.ylabel("Attack Class")
plt.tight_layout()

attack_chart_path = REPORT_DIR / "attack_class_distribution.png"

plt.savefig(attack_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nAttack-only chart saved:", attack_chart_path)

# --------------------------------------------------
# 7. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION ANALYSIS COMPLETED")
print("=" * 70)


import pyarrow.parquet as pq
import pandas as pd
import numpy as np
from pathlib import Path

DATASET_PATH = "data/processed/quality_cleaned_dataset.parquet"
REPORT_DIR = Path("reports")

BATCH_SIZE = 50000
SAMPLE_FRACTION = 0.05
RANDOM_SEED = 42

FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
]


def collect_sample():
    print("Reading attack and benign traffic in batches...")

    parquet_file = pq.ParquetFile(DATASET_PATH)
    samples = []

    columns = FEATURES + ["Label"]

    for batch_number, batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns
        )
    ):
        df = batch.to_pandas()

        sample = df.sample(
            frac=SAMPLE_FRACTION,
            random_state=RANDOM_SEED + batch_number
        )

        samples.append(sample)

        if (batch_number + 1) % 10 == 0:
            print(f"Processed {batch_number + 1} batches...")

    result = pd.concat(samples, ignore_index=True)

    print(f"\nSample records collected: {len(result):,}")
    return result


def add_traffic_category(df):
    df = df.copy()

    df["Traffic Category"] = np.where(
        df["Label"] == "Benign",
        "Benign",
        "Attack"
    )

    return df


def analyze_category_statistics(df):
    print("\nCalculating benign versus attack statistics...")

    results = []

    for category, group in df.groupby("Traffic Category"):
        for feature in FEATURES:
            values = group[feature].dropna()

            results.append({
                "Traffic_Category": category,
                "Feature": feature,
                "Count": len(values),
                "Mean": values.mean(),
                "Median": values.median(),
                "Standard_Deviation": values.std(),
                "Minimum": values.min(),
                "Maximum": values.max(),
            })

    summary = pd.DataFrame(results)

    output_path = REPORT_DIR / "benign_vs_attack_statistics.csv"
    summary.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")


def analyze_individual_attacks(df):
    print("\nCalculating statistics for individual attack classes...")

    results = []

    for label, group in df.groupby("Label"):
        for feature in FEATURES:
            values = group[feature].dropna()

            results.append({
                "Label": label,
                "Feature": feature,
                "Count": len(values),
                "Mean": values.mean(),
                "Median": values.median(),
                "Standard_Deviation": values.std(),
            })

    summary = pd.DataFrame(results)

    output_path = REPORT_DIR / "attack_class_feature_statistics.csv"
    summary.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")


def main():
    print("=" * 70)
    print("ATTACK CLASS FEATURE PATTERN ANALYSIS")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = collect_sample()
    df = add_traffic_category(df)

    analyze_category_statistics(df)
    analyze_individual_attacks(df)

    print("\n" + "=" * 70)
    print("ATTACK FEATURE ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

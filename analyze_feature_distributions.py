
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
]


def collect_sample():
    print("Reading dataset in batches...")

    parquet_file = pq.ParquetFile(DATASET_PATH)
    samples = []
    batch_number = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES
    ):
        df = batch.to_pandas()

        sample = df.sample(
            frac=SAMPLE_FRACTION,
            random_state=RANDOM_SEED + batch_number
        )

        samples.append(sample)
        batch_number += 1

        if batch_number % 10 == 0:
            print(f"Processed {batch_number} batches...")

    result = pd.concat(samples, ignore_index=True)

    print(f"\nSample records collected: {len(result):,}")
    return result


def analyze_statistics(df):
    print("\nCalculating distribution statistics...")

    results = []

    for feature in FEATURES:
        values = df[feature].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (values < lower_bound) |
            (values > upper_bound)
        ).sum()

        results.append({
            "Feature": feature,
            "Sample_Count": len(values),
            "Missing_Count": int(df[feature].isna().sum()),
            "Zero_Count": int((values == 0).sum()),
            "Mean": values.mean(),
            "Median": values.median(),
            "Standard_Deviation": values.std(),
            "Minimum": values.min(),
            "Q1": q1,
            "Q3": q3,
            "Maximum": values.max(),
            "Skewness": values.skew(),
            "IQR_Outlier_Count": int(outliers),
        })

    summary = pd.DataFrame(results)

    output_path = REPORT_DIR / "feature_distribution_sample.csv"
    summary.to_csv(output_path, index=False)

    print(f"Statistics saved: {output_path}")


def create_histograms(df):
    print("\nCreating feature distribution charts...")

    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()

    for index, feature in enumerate(FEATURES):
        values = df[feature].dropna()

        # log1p makes highly skewed distributions easier to inspect.
        transformed = np.log1p(values)

        sns.histplot(
            transformed,
            bins=50,
            ax=axes[index]
        )

        axes[index].set_title(feature)
        axes[index].set_xlabel("log1p(value)")
        axes[index].set_ylabel("Frequency")

    plt.tight_layout()

    output_path = REPORT_DIR / "feature_distributions.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Histogram chart saved: {output_path}")


def create_boxplots(df):
    print("\nCreating feature boxplots...")

    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()

    for index, feature in enumerate(FEATURES):
        values = np.log1p(df[feature].dropna())

        sns.boxplot(
            x=values,
            ax=axes[index]
        )

        axes[index].set_title(feature)
        axes[index].set_xlabel("log1p(value)")

    plt.tight_layout()

    output_path = REPORT_DIR / "feature_boxplots.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Boxplot chart saved: {output_path}")


def main():
    print("=" * 70)
    print("NETWORK TRAFFIC FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    sample = collect_sample()

    analyze_statistics(sample)
    create_histograms(sample)
    create_boxplots(sample)

    print("\n" + "=" * 70)
    print("FEATURE DISTRIBUTION ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

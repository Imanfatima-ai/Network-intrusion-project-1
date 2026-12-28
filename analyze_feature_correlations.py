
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


def collect_sample():
    print("Reading numerical features in batches...")

    parquet_file = pq.ParquetFile(DATASET_PATH)

    feature_columns = [
        name for name in parquet_file.schema_arrow.names
        if name not in ["Label", "_source_file"]
    ]

    samples = []

    for batch_number, batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=feature_columns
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
    print(f"Numerical features: {len(feature_columns)}")

    return result


def calculate_correlations(df):
    print("\nCalculating Pearson correlations...")
    pearson = df.corr(method="pearson")

    print("Calculating Spearman correlations...")
    spearman = df.corr(method="spearman")

    pearson.to_csv(REPORT_DIR / "pearson_correlation.csv")
    spearman.to_csv(REPORT_DIR / "spearman_correlation.csv")

    print("Saved Pearson correlation matrix.")
    print("Saved Spearman correlation matrix.")

    return pearson, spearman


def find_high_correlations(correlation_matrix):
    print("\nFinding highly correlated feature pairs...")

    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    pairs = upper_triangle.stack().reset_index()
    pairs.columns = ["Feature_1", "Feature_2", "Correlation"]

    pairs["Absolute_Correlation"] = pairs["Correlation"].abs()

    high_pairs = pairs[
        pairs["Absolute_Correlation"] >= 0.90
    ].sort_values(
        "Absolute_Correlation",
        ascending=False
    )

    high_pairs.to_csv(
        REPORT_DIR / "high_correlation_pairs.csv",
        index=False
    )

    print(f"Highly correlated pairs (|r| >= 0.90): {len(high_pairs)}")

    if high_pairs.empty:
        print("No pairs exceeded the threshold.")
    else:
        print(high_pairs.to_string(index=False))

    print("Saved high correlation pairs.")


def create_heatmap(correlation_matrix, filename, title):
    print(f"\nCreating {filename}...")

    plt.figure(figsize=(24, 20))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=True,
        yticklabels=True
    )

    plt.title(title)
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(fontsize=6)
    plt.tight_layout()

    plt.savefig(REPORT_DIR / filename, dpi=150)
    plt.close()

    print(f"Saved: reports/{filename}")


def main():
    print("=" * 70)
    print("NETWORK TRAFFIC FEATURE CORRELATION ANALYSIS")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    sample = collect_sample()

    pearson, spearman = calculate_correlations(sample)

    find_high_correlations(pearson)

    create_heatmap(
        pearson,
        "pearson_correlation_heatmap.png",
        "Pearson Feature Correlation"
    )

    create_heatmap(
        spearman,
        "spearman_correlation_heatmap.png",
        "Spearman Feature Correlation"
    )

    print("\n" + "=" * 70)
    print("CORRELATION ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

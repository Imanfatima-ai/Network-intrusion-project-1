
import pyarrow.parquet as pq
from collections import Counter

DATASET_PATH = "data/processed/quality_cleaned_dataset.parquet"
BATCH_SIZE = 50000

FEATURES = [
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes",
]


def main():
    print("=" * 70)
    print("TCP WINDOW FEATURES: NEGATIVE VALUE INVESTIGATION")
    print("=" * 70)

    parquet_file = pq.ParquetFile(DATASET_PATH)

    for feature in FEATURES:
        print(f"\n\nFEATURE: {feature}")
        print("-" * 70)

        negative_values = Counter()
        negative_by_source = Counter()
        negative_by_label = Counter()
        total_negative = 0
        minimum = float("inf")
        maximum = float("-inf")

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[feature, "Label", "_source_file"]
        ):
            df = batch.to_pandas()

            values = df[feature].dropna()

            if not values.empty:
                minimum = min(minimum, values.min())
                maximum = max(maximum, values.max())

            negative_rows = df[df[feature] < 0]

            if not negative_rows.empty:
                total_negative += len(negative_rows)

                negative_values.update(
                    negative_rows[feature].value_counts().to_dict()
                )

                negative_by_source.update(
                    negative_rows["_source_file"].value_counts().to_dict()
                )

                negative_by_label.update(
                    negative_rows["Label"].value_counts().to_dict()
                )

        print(f"Minimum value: {minimum}")
        print(f"Maximum value: {maximum}")
        print(f"Total negative records: {total_negative:,}")

        print("\nEXACT NEGATIVE VALUES")
        print("-" * 50)

        for value, count in negative_values.most_common():
            print(f"{value}: {count:,}")

        print("\nNEGATIVE RECORDS BY SOURCE FILE")
        print("-" * 50)

        for source, count in negative_by_source.most_common():
            print(f"{source}: {count:,}")

        print("\nNEGATIVE RECORDS BY LABEL")
        print("-" * 50)

        for label, count in negative_by_label.most_common():
            print(f"{label}: {count:,}")

    print("\n" + "=" * 70)
    print("INVESTIGATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

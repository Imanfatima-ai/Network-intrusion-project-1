
import pyarrow.parquet as pq

DATA_PATH = "data/processed/cleaned_dataset.parquet"
BATCH_SIZE = 50000

FEATURES = [
    "Flow IAT Min",
    "Flow IAT Mean",
    "Flow Duration",
    "Flow Packets/s",
    "Flow IAT Max",
    "Flow Bytes/s",
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Fwd IAT Min",
]

print("=" * 70)
print("DETAILED NEGATIVE VALUE PATTERN ANALYSIS")
print("=" * 70)

value_counts = {feature: {} for feature in FEATURES}

parquet_file = pq.ParquetFile(DATA_PATH)

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES
):
    df = batch.to_pandas()

    for feature in FEATURES:
        negatives = df.loc[df[feature] < 0, feature]
        counts = negatives.value_counts()

        for value, count in counts.items():
            value_counts[feature][value] = (
                value_counts[feature].get(value, 0) + int(count)
            )

for feature in FEATURES:
    print(f"\n{feature}")
    print("-" * 50)

    if not value_counts[feature]:
        print("No negative values found.")
        continue

    for value, count in sorted(
        value_counts[feature].items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"Value: {value} | Count: {count}")

print("\n" + "=" * 70)
print("PATTERN ANALYSIS COMPLETED")
print("=" * 70)

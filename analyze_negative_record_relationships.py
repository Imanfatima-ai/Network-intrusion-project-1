
import pyarrow.parquet as pq
import pandas as pd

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

negative_combinations = {}
total_records_with_negative = 0

parquet_file = pq.ParquetFile(DATA_PATH)

print("=" * 70)
print("NEGATIVE RECORD RELATIONSHIP ANALYSIS")
print("=" * 70)

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES + ["Label"]
):
    df = batch.to_pandas()

    negative_mask = df[FEATURES].lt(0)

    affected = negative_mask.any(axis=1)

    total_records_with_negative += int(affected.sum())

    combinations = negative_mask.loc[affected].apply(
        lambda row: tuple(
            feature for feature in FEATURES if row[feature]
        ),
        axis=1
    )

    for combination, count in combinations.value_counts().items():
        negative_combinations[combination] = (
            negative_combinations.get(combination, 0) + int(count)
        )

print("\nTOTAL RECORDS WITH NEGATIVE VALUES:")
print(total_records_with_negative)

print("\nMOST COMMON NEGATIVE FEATURE COMBINATIONS:")
print("-" * 70)

for combination, count in sorted(
    negative_combinations.items(),
    key=lambda item: item[1],
    reverse=True
)[:20]:

    print(f"\nRecords: {count}")
    print("Affected features:")

    for feature in combination:
        print(f"  - {feature}")

print("\n" + "=" * 70)
print("RELATIONSHIP ANALYSIS COMPLETED")
print("=" * 70)

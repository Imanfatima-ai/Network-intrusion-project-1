
from pathlib import Path
from collections import Counter

import pandas as pd

DATA_DIR = Path("data/raw")

label_counts = Counter()

print("=" * 70)
print("COMBINED ATTACK LABEL ANALYSIS")
print("=" * 70)

for file_path in sorted(DATA_DIR.glob("*.parquet")):

    # Read only the Label column to save memory
    labels = pd.read_parquet(
        file_path,
        columns=["Label"]
    )["Label"]

    label_counts.update(labels.value_counts().to_dict())

    print(f"Processed: {file_path.name}")

print("\n" + "=" * 70)
print("COMBINED LABEL DISTRIBUTION")
print("=" * 70)

for label, count in label_counts.most_common():
    print(f"{repr(label):40} {count:,}")

print("\nTotal records:", f"{sum(label_counts.values()):,}")
print("Total classes:", len(label_counts))

print("\n" + "=" * 70)
print("WEB ATTACK LABEL CHARACTER INSPECTION")
print("=" * 70)

for label in label_counts:

    if "Web Attack" in str(label):

        print(f"\nLabel: {repr(label)}")
        print("Characters:")

        for character in str(label):
            print(
                f"{repr(character):8} "
                f"Unicode: U+{ord(character):04X}"
            )

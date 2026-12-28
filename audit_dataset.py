
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/raw")

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

reference_columns = None

print("=" * 70)
print("NETWORK INTRUSION DATASET QUALITY AUDIT")
print("=" * 70)

for file_path in parquet_files:

    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    df = pd.read_parquet(file_path)

    # 1. Check whether columns match across files
    if reference_columns is None:
        reference_columns = set(df.columns)
        print("\nThis file establishes the reference columns.")
    else:
        if set(df.columns) == reference_columns:
            print("\nColumn consistency: PASS")
        else:
            print("\nColumn consistency: DIFFERENT")
            print("Missing columns:", reference_columns - set(df.columns))
            print("Extra columns:", set(df.columns) - reference_columns)

    # 2. Check missing values
    missing = df.isnull().sum()
    print("\nMissing values:", missing.sum())

    if missing.sum() > 0:
        print(missing[missing > 0])

    # 3. Check infinite values in numeric columns
    numeric_df = df.select_dtypes(include=np.number)
    infinite_count = np.isinf(numeric_df).sum().sum()

    print("Infinite values:", infinite_count)

    # 4. Check duplicate records within this file
    duplicate_count = df.duplicated().sum()
    print("Duplicate rows within file:", duplicate_count)

    # 5. Check exact labels
    print("\nLabel distribution:")

    for label, count in df["Label"].value_counts(dropna=False).items():
        print(f"{repr(label)}: {count}")

    # 6. Display unusual label whitespace
    unusual_labels = [
        label for label in df["Label"].dropna().unique()
        if str(label) != str(label).strip()
    ]

    print("\nLabels with leading/trailing whitespace:")
    print(unusual_labels if unusual_labels else "None")

    del df

print("\n" + "=" * 70)
print("DATA QUALITY AUDIT COMPLETED")
print("=" * 70)

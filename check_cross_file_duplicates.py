
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/raw")

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

all_hashes = []
all_file_ids = []

print("=" * 70)
print("CROSS-FILE DUPLICATE CHECK")
print("=" * 70)

for file_id, file_path in enumerate(parquet_files):

    print(f"\nProcessing: {file_path.name}")

    df = pd.read_parquet(file_path)

    # Generate a fingerprint for every complete row
    row_hashes = pd.util.hash_pandas_object(
        df,
        index=False
    ).to_numpy()

    all_hashes.append(row_hashes)

    # Store a small numeric identifier for the source file
    all_file_ids.append(
        np.full(len(row_hashes), file_id, dtype=np.int8)
    )

    del df

# Combine fingerprints and source identifiers
hashes = np.concatenate(all_hashes)
file_ids = np.concatenate(all_file_ids)

results = pd.DataFrame({
    "row_hash": hashes,
    "file_id": file_ids
})

# Find fingerprints appearing in multiple source files
grouped = results.groupby("row_hash").agg(
    occurrences=("file_id", "size"),
    different_files=("file_id", "nunique")
)

cross_file_groups = grouped[
    grouped["different_files"] > 1
]

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

print("Total records checked:", f"{len(results):,}")

print(
    "Duplicate row patterns across files:",
    f"{len(cross_file_groups):,}"
)

print(
    "Repeated records beyond first occurrence:",
    f"{(cross_file_groups['occurrences'] - 1).sum():,}"
)

print(
    "Records belonging to cross-file duplicate groups:",
    f"{cross_file_groups['occurrences'].sum():,}"
)

print("\nCross-file duplicate check completed.")

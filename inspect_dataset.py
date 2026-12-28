
from pathlib import Path
import pandas as pd

# Project's raw dataset directory
DATA_DIR = Path("data/raw")

# Find all Parquet files
parquet_files = list(DATA_DIR.glob("*.parquet"))

print(f"Total Parquet files found: {len(parquet_files)}")

# Inspect each file
for file_path in parquet_files:

    print("\n" + "=" * 70)
    print(f"FILE NAME: {file_path.name}")
    print("=" * 70)

    # Read the Parquet file
    df = pd.read_parquet(file_path)

    # Display dataset information
    print(f"\nNumber of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 records:")
    print(df.head())

    # Display possible attack labels
    print("\nPossible label columns:")
    for column in df.columns:
        if "label" in column.lower():
            print(f"\n{column}:")
            print(df[column].value_counts(dropna=False))

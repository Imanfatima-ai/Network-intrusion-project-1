
import pyarrow.parquet as pq
from collections import Counter

ORIGINAL_PATH = "data/processed/cleaned_dataset.parquet"
CLEANED_PATH = "data/processed/quality_cleaned_dataset.parquet"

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

BATCH_SIZE = 50000


def inspect_dataset(path):

    parquet_file = pq.ParquetFile(path)

    results = {
        "rows": parquet_file.metadata.num_rows,
        "columns": parquet_file.metadata.num_columns,
        "column_names": parquet_file.schema_arrow.names,
        "missing": Counter(),
        "negative": Counter(),
        "labels": Counter(),
        "sources": Counter(),
    }

    selected_columns = FEATURES + ["Label", "_source_file"]

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=selected_columns
    ):

        df = batch.to_pandas()

        for feature in FEATURES:

            results["missing"][feature] += int(
                df[feature].isna().sum()
            )

            results["negative"][feature] += int(
                (df[feature] < 0).sum()
            )

        results["labels"].update(
            df["Label"].value_counts().to_dict()
        )

        results["sources"].update(
            df["_source_file"].value_counts().to_dict()
        )

    return results


def main():

    print("=" * 70)
    print("QUALITY-CLEANED DATASET VALIDATION")
    print("=" * 70)

    print("\nInspecting original dataset...")
    original = inspect_dataset(ORIGINAL_PATH)

    print("Inspecting quality-cleaned dataset...")
    cleaned = inspect_dataset(CLEANED_PATH)

    checks = {
        "Row counts unchanged":
            original["rows"] == cleaned["rows"],

        "Column counts unchanged":
            original["columns"] == cleaned["columns"],

        "Column names unchanged":
            original["column_names"] == cleaned["column_names"],

        "Class distributions unchanged":
            original["labels"] == cleaned["labels"],

        "Source-file distributions unchanged":
            original["sources"] == cleaned["sources"],

        "No negative values in selected features":
            all(cleaned["negative"][f] == 0 for f in FEATURES),

        "Missing values introduced only in selected features":
            all(
                cleaned["missing"][f] == original["missing"][f]
                + original["negative"][f]
                for f in FEATURES
            ),
    }

    print("\nDATASET INFORMATION")
    print("-" * 50)
    print(f"Original rows: {original['rows']:,}")
    print(f"Cleaned rows:  {cleaned['rows']:,}")
    print(f"Original columns: {original['columns']}")
    print(f"Cleaned columns:  {cleaned['columns']}")

    print("\nNEGATIVE VALUES REMAINING")
    print("-" * 50)

    for feature in FEATURES:
        print(f"{feature}: {cleaned['negative'][feature]:,}")

    print("\nMISSING VALUES IN CLEANED DATA")
    print("-" * 50)

    for feature in FEATURES:
        print(f"{feature}: {cleaned['missing'][feature]:,}")

    print("\nVALIDATION CHECKS")
    print("-" * 50)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    print("\n" + "=" * 70)

    if all(checks.values()):
        print("ALL VALIDATION CHECKS PASSED")
    else:
        print("SOME VALIDATION CHECKS FAILED")

    print("=" * 70)


if __name__ == "__main__":
    main()

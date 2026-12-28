
import os
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

INPUT_PATH = "data/processed/cleaned_dataset.parquet"

OUTPUT_PATH = (
    "data/processed/quality_cleaned_dataset.parquet"
)

BATCH_SIZE = 50000

SUSPICIOUS_FEATURES = [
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


def main():

    print("=" * 70)
    print("NEGATIVE VALUE DATA CLEANING")
    print("=" * 70)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    if os.path.exists(OUTPUT_PATH):
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Rename or remove it only after checking its contents."
        )

    parquet_file = pq.ParquetFile(INPUT_PATH)

    total_rows = 0
    total_replaced = 0

    replacement_counts = {
        feature: 0
        for feature in SUSPICIOUS_FEATURES
    }

    writer = None

    try:

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ):

            df = batch.to_pandas()

            total_rows += len(df)

            
            for feature in SUSPICIOUS_FEATURES:

                # Use the same data type in every batch.
                df[feature] = df[feature].astype("float64")

                negative_mask = df[feature] < 0

                count = int(negative_mask.sum())

                if count > 0:

                    df.loc[
                        negative_mask, feature
                    ] = float("nan")

                    replacement_counts[feature] += count
                    total_replaced += count

            # Remove batch-specific Pandas metadata so that
            # Parquet schema comparisons remain consistent.
            table = pa.Table.from_pandas(
                df,
                preserve_index=False
            ).replace_schema_metadata(None)

            if writer is None:
                writer = pq.ParquetWriter(
                    OUTPUT_PATH,
                    table.schema,
                    compression="snappy"
                )

            writer.write_table(table)

            print(
                f"Processed {total_rows:,} records | "
                f"Replaced {total_replaced:,} values"
            )

    finally:

        if writer is not None:
            writer.close()

    print("\nNEGATIVE VALUES REPLACED BY FEATURE")
    print("-" * 50)

    for feature, count in replacement_counts.items():
        print(f"{feature}: {count:,}")

    print("\nFINAL SUMMARY")
    print("-" * 50)
    print(f"Total records processed: {total_rows:,}")
    print(f"Total negative values replaced: {total_replaced:,}")
    print(f"Output dataset: {OUTPUT_PATH}")

    print("\nCLEANING COMPLETED")


if __name__ == "__main__":
    main()

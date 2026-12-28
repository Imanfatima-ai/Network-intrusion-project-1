
from pathlib import Path
from collections import Counter
import sqlite3
import pyarrow.parquet as pq


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PARQUET_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "quality_cleaned_dataset.parquet"
)

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "network_intrusion.db"
)

TABLE_NAME = "network_traffic"


def main():

    print("=" * 65)
    print("SQLITE DATABASE VALIDATION")
    print("=" * 65)

    # Check that both files exist
    if not PARQUET_FILE.exists():
        raise FileNotFoundError(f"Parquet file not found: {PARQUET_FILE}")

    if not DATABASE_FILE.exists():
        raise FileNotFoundError(f"Database not found: {DATABASE_FILE}")

    # --------------------------------------------------
    # 1. READ EXPECTED LABEL COUNTS FROM PARQUET
    # --------------------------------------------------

    print("\n1. Reading expected class counts from Parquet...")

    parquet_file = pq.ParquetFile(PARQUET_FILE)

    expected_rows = parquet_file.metadata.num_rows
    expected_columns = len(parquet_file.schema.names)

    label_table = pq.read_table(
        PARQUET_FILE,
        columns=["Label"]
    )

    expected_labels = Counter(
        label_table.column("Label").to_pylist()
    )

    del label_table

    # --------------------------------------------------
    # 2. CONNECT TO SQLITE DATABASE
    # --------------------------------------------------

    print("2. Connecting to SQLite database...")

    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    try:

        # --------------------------------------------------
        # 3. CHECK DATABASE ROW COUNT
        # --------------------------------------------------

        cursor.execute(
            f'SELECT COUNT(*) FROM "{TABLE_NAME}"'
        )

        actual_rows = cursor.fetchone()[0]

        # --------------------------------------------------
        # 4. CHECK DATABASE COLUMN COUNT
        # --------------------------------------------------

        cursor.execute(
            f'PRAGMA table_info("{TABLE_NAME}")'
        )

        database_columns = cursor.fetchall()
        actual_columns = len(database_columns)

        # --------------------------------------------------
        # 5. CHECK LABEL COUNTS
        # --------------------------------------------------

        cursor.execute(
            f'''
            SELECT "Label", COUNT(*)
            FROM "{TABLE_NAME}"
            GROUP BY "Label"
            '''
        )

        actual_labels = Counter({
            label: count
            for label, count in cursor.fetchall()
        })

        # --------------------------------------------------
        # 6. CHECK MISSING LABELS
        # --------------------------------------------------

        cursor.execute(
            f'''
            SELECT COUNT(*)
            FROM "{TABLE_NAME}"
            WHERE "Label" IS NULL
            '''
        )

        missing_labels = cursor.fetchone()[0]

        # --------------------------------------------------
        # 7. CHECK DATABASE INTEGRITY
        # --------------------------------------------------

        cursor.execute("PRAGMA integrity_check")
        integrity_result = cursor.fetchone()[0]

    finally:
        connection.close()

    # --------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DATABASE VALIDATION RESULTS")
    print("=" * 65)

    print(f"\nExpected rows:       {expected_rows:,}")
    print(f"Actual database rows: {actual_rows:,}")

    print(f"\nExpected columns:    {expected_columns}")
    print(f"Actual DB columns:   {actual_columns}")

    print(f"\nExpected classes:    {len(expected_labels)}")
    print(f"Actual DB classes:   {len(actual_labels)}")

    print(f"\nMissing labels:      {missing_labels}")
    print(f"Integrity check:     {integrity_result}")

    # --------------------------------------------------
    # 9. COMPARE EACH CLASS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CLASS DISTRIBUTION COMPARISON")
    print("=" * 65)

    print(
        f"\n{'CLASS':<35}"
        f"{'PARQUET':>13}"
        f"{'DATABASE':>13}"
        f"{'STATUS':>10}"
    )

    print("-" * 71)

    all_classes = sorted(
        set(expected_labels) | set(actual_labels)
    )

    class_counts_match = True

    for label in all_classes:

        expected_count = expected_labels.get(label, 0)
        actual_count = actual_labels.get(label, 0)

        status = (
            "PASS"
            if expected_count == actual_count
            else "FAIL"
        )

        if status == "FAIL":
            class_counts_match = False

        print(
            f"{label[:34]:<35}"
            f"{expected_count:>13,}"
            f"{actual_count:>13,}"
            f"{status:>10}"
        )

    # --------------------------------------------------
    # 10. FINAL VALIDATION
    # --------------------------------------------------

    checks = {
        "Row count": expected_rows == actual_rows,
        "Column count": expected_columns == actual_columns,
        "Class distribution": class_counts_match,
        "Missing labels": missing_labels == 0,
        "Database integrity": integrity_result == "ok",
    }

    print("\n" + "=" * 65)
    print("FINAL VALIDATION CHECKS")
    print("=" * 65)

    for check, passed in checks.items():
        print(f"{check:<25}: {'PASS' if passed else 'FAIL'}")

    if all(checks.values()):
        print("\nSUCCESS: DATABASE VALIDATION PASSED.")
    else:
        print("\nWARNING: SOME DATABASE VALIDATION CHECKS FAILED.")

    print("=" * 65)


if __name__ == "__main__":
    main()

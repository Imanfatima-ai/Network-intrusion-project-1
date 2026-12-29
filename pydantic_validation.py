from pathlib import Path
import pyarrow.parquet as pq
from math import isfinite
from numbers import Real
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# ============================================================
# 1. DATASET METADATA VALIDATION
# ============================================================

class DatasetMetadata(BaseModel):
    """Validate the basic structure of the network dataset."""

    model_config = ConfigDict(extra="forbid")

    row_count: int = Field(gt=0)
    column_count: int
    feature_count: int
    label_column: str
    source_column: str

    @model_validator(mode="after")
    def validate_dataset_structure(self):

        if self.column_count != 79:
            raise ValueError("Dataset must contain exactly 79 columns.")

        if self.feature_count != 77:
            raise ValueError("Dataset must contain exactly 77 features.")

        if self.label_column != "Label":
            raise ValueError("Expected label column: Label")

        if self.source_column != "_source_file":
            raise ValueError("Expected source column: _source_file")

        return self


# ============================================================
# 2. NETWORK TRAFFIC RECORD VALIDATION
# ============================================================

class TrafficRecord(BaseModel):
    """Validate an individual network traffic record."""

    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True
    )

    label: str = Field(alias="Label", min_length=1)
    source_file: str = Field(alias="_source_file", min_length=1)

    @field_validator("label", "source_file")
    @classmethod
    def validate_non_empty_strings(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty.")

        return value

    @model_validator(mode="before")
    @classmethod
    def validate_numeric_features(cls, data):

        if not isinstance(data, dict):
            raise ValueError("Traffic record must be a dictionary.")

        for column, value in data.items():

            if column in ("Label", "_source_file"):
                continue

            if value is None:
                raise ValueError(
                    f"Missing value in feature: {column}"
                )

            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"Feature {column} must contain a numeric value."
                )

            if not isfinite(float(value)):
                raise ValueError(
                    f"Feature {column} contains an infinite or invalid value."
                )

        return data


# ============================================================
# 3. VALIDATION FUNCTIONS
# ============================================================

def validate_dataset_metadata(
    row_count,
    column_count,
    feature_count
):
    """Validate dataset-level information."""

    metadata = DatasetMetadata(
        row_count=row_count,
        column_count=column_count,
        feature_count=feature_count,
        label_column="Label",
        source_column="_source_file"
    )

    return metadata


def validate_traffic_record(record: dict[str, Any]):
    """Validate one network traffic record."""

    return TrafficRecord.model_validate(record)


# ============================================================
# 4. SIMPLE TEST
# ============================================================


if __name__ == "__main__":

    print("=" * 60)
    print("PYDANTIC VALIDATION - REAL DATASET")
    print("=" * 60)

    # Actual cleaned dataset
    dataset_path = Path("data/processed/cleaned_dataset.parquet")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # Read Parquet metadata without loading the full dataset
    parquet_file = pq.ParquetFile(dataset_path)

    row_count = parquet_file.metadata.num_rows
    column_count = parquet_file.metadata.num_columns

    columns = parquet_file.schema_arrow.names

    feature_count = len([
        col for col in columns
        if col not in ["Label", "_source_file"]
    ])

    # Validate actual dataset metadata
    metadata = validate_dataset_metadata(
        row_count=row_count,
        column_count=column_count,
        feature_count=feature_count
    )

    print("\nDATASET METADATA VALIDATION: PASS")
    print("Rows:", metadata.row_count)
    print("Columns:", metadata.column_count)
    print("Features:", metadata.feature_count)

    # Validate actual records from the dataset
    validated_records = 0
    sample_size = 100

    for batch in parquet_file.iter_batches(
        batch_size=sample_size
    ):

        records = batch.to_pylist()

        for record_data in records:
            validate_traffic_record(record_data)
            validated_records += 1

        break

    print("\nTRAFFIC RECORD VALIDATION: PASS")
    print("Actual records validated:", validated_records)

    print("\nALL PYDANTIC TESTS PASSED!")

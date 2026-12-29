
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ENV_FILE = PROJECT_ROOT / ".env"

EXPECTED_FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
]


# ============================================================
# 2. CHECK EXISTING DATASET FILES
# ============================================================

def check_existing_files():
    return [
        filename
        for filename in EXPECTED_FILES
        if (RAW_DIR / filename).is_file()
    ]


def show_file_status():
    existing = check_existing_files()
    missing = [
        filename
        for filename in EXPECTED_FILES
        if filename not in existing
    ]

    print("\nDATASET FILE STATUS")
    print("-" * 50)
    print(f"Expected files: {len(EXPECTED_FILES)}")
    print(f"Existing files: {len(existing)}")
    print(f"Missing files:  {len(missing)}")

    return existing, missing


# ============================================================
# 3. DOWNLOAD THROUGH KAGGLE API
# ============================================================

def download_from_kaggle(destination):
    dataset_id = os.getenv(
        "KAGGLE_DATASET",
        "dhoogla/cicids2017"
    )

    if not shutil.which("kaggle"):
        raise RuntimeError(
            "Kaggle CLI was not found in the active environment."
        )

    print(f"\nDownloading dataset: {dataset_id}")

    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            dataset_id,
            "--path",
            str(destination),
            "--unzip",
        ],
        check=True,
        env=os.environ.copy(),
    )


# ============================================================
# 4. DIRECT ZIP URL FALLBACK
# ============================================================

def download_from_url(destination):
    dataset_url = os.getenv("DATASET_URL", "").strip()

    if not dataset_url:
        raise RuntimeError(
            "No Kaggle token or direct dataset URL is configured."
        )

    parsed_url = urlparse(dataset_url)

    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("DATASET_URL must be an HTTP or HTTPS URL.")

    if not parsed_url.path.lower().endswith(".zip"):
        raise ValueError(
            "The direct URL fallback currently supports ZIP files only."
        )

    zip_path = destination / "dataset_download.zip"

    print("\nDownloading dataset from direct URL...")

    with requests.get(
        dataset_url,
        stream=True,
        timeout=(30, 300),
    ) as response:
        response.raise_for_status()

        with open(zip_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    print("Extracting ZIP archive...")

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)

            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(
                    "Unsafe path found inside downloaded ZIP archive."
                )

        archive.extractall(destination)


# ============================================================
# 5. COPY MISSING FILES WITHOUT OVERWRITING EXISTING FILES
# ============================================================

def copy_missing_files(source_dir, missing_files):
    for filename in missing_files:
        source = source_dir / filename
        destination = RAW_DIR / filename

        if not source.is_file():
            raise FileNotFoundError(
                f"Expected dataset file was not found: {filename}"
            )

        if destination.exists():
            print(f"Preserving existing file: {filename}")
            continue

        shutil.copy2(source, destination)
        print(f"Added: {filename}")


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():
    print("=" * 60)
    print("NETWORK INTRUSION DATASET DOWNLOADER")
    print("=" * 60)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    load_dotenv(ENV_FILE)

    existing, missing = show_file_status()

    # Avoid unnecessary downloads.
    if not missing:
        print("\nAll 8 dataset files already exist.")
        print("Download skipped. Existing files were preserved.")
        return

    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    dataset_url = os.getenv("DATASET_URL", "").strip()

    with tempfile.TemporaryDirectory() as temp:
        staging_dir = Path(temp)

        if token:
            print("\nKaggle API token found.")
            download_from_kaggle(staging_dir)

        elif dataset_url:
            print("\nKaggle token unavailable. Using direct URL.")
            download_from_url(staging_dir)

        else:
            raise RuntimeError(
                "Configure KAGGLE_API_TOKEN or DATASET_URL in .env."
            )

        copy_missing_files(staging_dir, missing)

    _, remaining = show_file_status()

    if remaining:
        raise RuntimeError(
            f"Download incomplete. Missing files: {remaining}"
        )

    print("\nSUCCESS: All 8 dataset files are available.")
    print("Existing files were not overwritten.")


if __name__ == "__main__":
    main()

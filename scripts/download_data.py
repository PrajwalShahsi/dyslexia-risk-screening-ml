"""Programmatically download the public Dytective Dyslexia Screening dataset if missing.

Dataset reference:
  Rello, L., et al. (2020). "Screening Dyslexia for English Using HCI Measures and Machine Learning."
  Kaggle mirror: luzrello/dyslexia (Dyt-desktop.csv & Dyt-tablet.csv)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REQUIRED_FILES = ["Dyt-desktop.csv", "Dyt-tablet.csv"]

GITHUB_FALLBACK_URLS = {
    "Dyt-desktop.csv": "https://raw.githubusercontent.com/luzrello/dytective-data/master/Dyt-desktop.csv",
    "Dyt-tablet.csv": "https://raw.githubusercontent.com/luzrello/dytective-data/master/Dyt-tablet.csv",
}


def dataset_exists() -> bool:
    return all((RAW_DIR / f).exists() for f in REQUIRED_FILES)


def download_via_kaggle() -> bool:
    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        return False
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle_exe, "datasets", "download", "-d", "luzrello/dyslexia", "-p", str(RAW_DIR)]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        return False
    for zf in RAW_DIR.glob("*.zip"):
        with zipfile.ZipFile(zf, "r") as archive:
            archive.extractall(RAW_DIR)
        zf.unlink(missing_ok=True)
    return dataset_exists()


def download_via_http() -> bool:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in GITHUB_FALLBACK_URLS.items():
        target = RAW_DIR / fname
        if target.exists():
            continue
        try:
            print(f"Downloading {fname} from {url} ...")
            urllib.request.urlretrieve(url, target)
        except Exception as exc:
            print(f"Could not download {fname}: {exc}")
            return False
    return dataset_exists()


def main() -> None:
    if dataset_exists():
        print(f"Dataset already present in {RAW_DIR}. Skipping download.")
        return

    print("Local dataset not found. Attempting Kaggle CLI download...")
    if download_via_kaggle():
        print("Downloaded and extracted Dytective dataset via Kaggle CLI.")
        return

    print("Kaggle CLI unavailable or unauthenticated. Trying direct HTTP mirror...")
    if download_via_http():
        print("Downloaded Dytective dataset via HTTP.")
        return

    print(
        "\nAutomatic download failed. Please download `luzrello/dyslexia` from Kaggle "
        f"and place {', '.join(REQUIRED_FILES)} into {RAW_DIR}.",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()

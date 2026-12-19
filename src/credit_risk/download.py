"""Download the Lending Club granting-model dataset from Zenodo.

Source: Ariza-Garzon, Sanz-Guerrero and Arroyo Gallardo (2024),
"Lending Club loan dataset for granting models", Zenodo,
DOI 10.5281/zenodo.11295916, licence CC BY 4.0.
"""
import hashlib
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

URL = ("https://zenodo.org/records/11295916/files/"
       "LC_loans_granting_model_dataset.csv?download=1")
MD5 = "b019384d6bc65bf2a3e839362e4ff502"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TARGET = RAW_DIR / "LC_loans_granting_model_dataset.csv"


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and md5_of(TARGET) == MD5:
        print(f"Already downloaded and verified: {TARGET}")
        return
    print("Downloading about 168 MB from Zenodo...")
    tmp = TARGET.with_suffix(".part")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, context=context) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    if md5_of(tmp) != MD5:
        tmp.unlink()
        sys.exit("Checksum mismatch: file deleted, please run again.")
    tmp.replace(TARGET)
    print(f"Saved and verified: {TARGET}")


if __name__ == "__main__":
    main()

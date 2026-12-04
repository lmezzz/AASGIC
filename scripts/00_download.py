"""
STEP 0: Download the Kaggle ICD-10 dataset and BERT (bert-base-uncased).

Usage:  .venv/bin/python -I scripts/00_download.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "icd10_raw"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/arashnic/icd10-codes-and-descriptions"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "ICD10codes.csv").exists():
        print("Downloading ICD-10 dataset from Kaggle...")
        with urllib.request.urlopen(KAGGLE_URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)
    print("Dataset:", sorted(p.name for p in RAW.iterdir()))

    print("Downloading bert-base-uncased...")
    path = snapshot_download(
        "google-bert/bert-base-uncased", local_dir=ROOT / "models" / "bert-base-uncased",
        allow_patterns=["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
                        "model.safetensors"])
    print("BERT:", path)


if __name__ == "__main__":
    main()

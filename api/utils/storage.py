import os
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "inputs"
OUTPUT_DIR = DATA_DIR / "outputs"

for d in (DATA_DIR, INPUT_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def get_input_path(job_id: str) -> Path:
    return INPUT_DIR / f"{job_id}.mp4"


def get_output_path(job_id: str) -> Path:
    return OUTPUT_DIR / f"{job_id}.mp4"


def save_upload_file(job_id: str, file) -> Path:
    """
    Save an uploaded video to disk in chunks.
    `file` is a fastapi UploadFile.
    """
    dest = get_input_path(job_id)
    with dest.open("wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)  # 1MB
            if not chunk:
                break
            f.write(chunk)
    return dest

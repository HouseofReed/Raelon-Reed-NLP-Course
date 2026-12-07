"""
Google Colab helpers: persistent data storage and dataset download.

Each Colab notebook runs in its own fresh environment, so the datasets are
cached in Google Drive (``MyDrive/NewsBot2``) the first time and reused by
every later notebook. Datasets are downloaded with the Kaggle API when a
``kaggle.json`` key is available; otherwise you are asked to upload the files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/NewsBot2")
BBC_FILE = "BBC News Train.csv"
HUFFPOST_FILE = "News_Category_Dataset_v3.json"


def in_colab() -> bool:
    """True when running inside Google Colab."""
    return "google.colab" in sys.modules


def mount_drive() -> Path | None:
    """Mount Google Drive and return the NewsBot2 folder (None outside Colab)."""
    if not in_colab():
        return None
    from google.colab import drive

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    (DRIVE_DIR / "data").mkdir(parents=True, exist_ok=True)
    (DRIVE_DIR / "results").mkdir(parents=True, exist_ok=True)
    return DRIVE_DIR


def _kaggle_ready(storage: Path | None) -> bool:
    """Install a kaggle.json key from the working folder or Drive, if one exists."""
    target = Path.home() / ".kaggle" / "kaggle.json"
    if target.exists():
        return True
    candidates = [Path("kaggle.json")] + ([storage / "kaggle.json"] if storage else [])
    for cand in candidates:
        if cand.exists():
            target.parent.mkdir(exist_ok=True)
            shutil.copy(cand, target)
            os.chmod(target, 0o600)
            return True
    return False


def _kaggle(args: list, cwd: Path) -> bool:
    """Run a Kaggle CLI command; return True on success."""
    try:
        subprocess.run([sys.executable, "-m", "kaggle"] + args, cwd=cwd, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except Exception as exc:
        print(f"Kaggle download failed ({exc}).")
        return False


def _unzip_all(folder: Path) -> None:
    """Extract and delete every zip file in ``folder``."""
    for z in folder.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                name = Path(member).name
                if name in (BBC_FILE, HUFFPOST_FILE) and not (folder / name).exists():
                    (folder / name).write_bytes(zf.read(member))  # flatten any subfolders
        z.unlink()


def ensure_datasets(raw_dir: str | Path = "data/raw", need_huffpost: bool = True) -> dict:
    """Make sure the datasets are in ``raw_dir``; return their paths.

    Order of attempts: already in raw_dir -> cached in Google Drive -> Kaggle
    API (kaggle.json) -> manual upload prompt. Files are cached in Drive.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    storage = mount_drive()
    cache = storage / "data" if storage else None
    wanted = [BBC_FILE] + ([HUFFPOST_FILE] if need_huffpost else [])

    for name in wanted:
        if not (raw_dir / name).exists() and cache and (cache / name).exists():
            shutil.copy(cache / name, raw_dir / name)

    _unzip_all(raw_dir)  # a zip uploaded in an earlier run
    missing = [n for n in wanted if not (raw_dir / n).exists()]
    if missing and in_colab():
        if not _kaggle_ready(storage):
            print("Upload your kaggle.json (Kaggle > Settings > API > Create New Token), "
                  "or cancel to upload the dataset files directly.")
            from google.colab import files

            uploaded = files.upload()
            for fname, data in uploaded.items():
                dest = raw_dir / fname
                dest.write_bytes(data)
                if fname == "kaggle.json" and storage:
                    shutil.copy(dest, storage / "kaggle.json")
            _kaggle_ready(storage) if "kaggle.json" in uploaded else None
        if BBC_FILE in missing and not (raw_dir / BBC_FILE).exists() and _kaggle_ready(storage):
            _kaggle(["competitions", "download", "-c", "learn-ai-bbc", "-p", str(raw_dir)], raw_dir)
        if HUFFPOST_FILE in missing and not (raw_dir / HUFFPOST_FILE).exists() and _kaggle_ready(storage):
            _kaggle(["datasets", "download", "-d", "rmisra/news-category-dataset", "-p", str(raw_dir)], raw_dir)
        _unzip_all(raw_dir)
        still = [n for n in wanted if not (raw_dir / n).exists()]
        if still:
            print(f"Please upload: {still}")
            from google.colab import files

            for fname, data in files.upload().items():
                (raw_dir / fname).write_bytes(data)
            _unzip_all(raw_dir)  # accept the Kaggle zip as-is
    if cache:
        for name in wanted:
            if (raw_dir / name).exists() and not (cache / name).exists():
                shutil.copy(raw_dir / name, cache / name)

    paths = {name: str(raw_dir / name) for name in wanted if (raw_dir / name).exists()}
    print("Datasets ready:", {k: f"{Path(v).stat().st_size / 1e6:.1f} MB" for k, v in paths.items()})
    return paths


def results_dir(local: str | Path = "data/results") -> Path:
    """Folder for figures and JSON results (Drive when available, so they survive the session)."""
    storage = mount_drive() if in_colab() else None  # mount Drive so results survive the session
    path = (storage / "results") if storage else Path(local)
    path.mkdir(parents=True, exist_ok=True)
    return path

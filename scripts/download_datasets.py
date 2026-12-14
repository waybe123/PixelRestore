"""Download standard, small, openly accessible image restoration datasets.

Datasets downloaded into ./data/ (gitignored):
- BSDS300 (UC Berkeley Computer Vision Group: 200 train + 100 test images, ~22 MB)
- Kodak24 (24 lossless 768x512 natural images from r0k.us, ~16 MB)
- Set5 (5 classic super-resolution test images via jbhuang0604/SelfExSR)
- Set14 (14 classic super-resolution test images via jbhuang0604/SelfExSR)

Note: Please respect each dataset's research/non-commercial redistribution terms.
Datasets are intentionally excluded from the Git repository and Python wheel.
"""

from __future__ import annotations

import argparse
import io
import tarfile
import urllib.request
from pathlib import Path

BSDS300_URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-images.tgz"
KODAK_BASE = "https://r0k.us/graphics/kodak/kodak/kodim{idx:02d}.png"
SELFEXSR_BASE = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data"

SET5_NAMES = ["baby", "bird", "butterfly", "head", "woman"]
SET14_NAMES = [
    "baboon",
    "barbara",
    "bridge",
    "coastguard",
    "comic",
    "face",
    "flowers",
    "foreman",
    "lenna",
    "man",
    "monarch",
    "pepper",
    "ppt3",
    "zebra",
]


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PixelRestore-DatasetDownloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def download_bsds300(root: Path) -> None:
    train_dir = root / "bsds300" / "train"
    test_dir = root / "bsds300" / "test"
    if train_dir.exists() and len(list(train_dir.glob("*.jpg"))) >= 200:
        print(f"BSDS300 already present at {root / 'bsds300'}")
        return
    print(f"Downloading BSDS300 from {BSDS300_URL} ...")
    raw = _download_bytes(BSDS300_URL)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.lower().endswith(".jpg"):
                continue
            parts = Path(member.name).parts
            split = "train" if "train" in parts else ("test" if "test" in parts else None)
            if split is None:
                continue
            target = (train_dir if split == "train" else test_dir) / Path(member.name).name
            extracted = tf.extractfile(member)
            if extracted is not None:
                target.write_bytes(extracted.read())
    print(f"BSDS300 ready: {len(list(train_dir.glob('*.jpg')))} train, {len(list(test_dir.glob('*.jpg')))} test")


def download_kodak24(root: Path) -> None:
    out_dir = root / "kodak24"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.png")))
    if existing >= 24:
        print(f"Kodak24 already present at {out_dir}")
        return
    print("Downloading Kodak24 (24 PNGs)...")
    for idx in range(1, 25):
        dest = out_dir / f"kodim{idx:02d}.png"
        if dest.exists():
            continue
        dest.write_bytes(_download_bytes(KODAK_BASE.format(idx=idx)))
    print(f"Kodak24 ready: {len(list(out_dir.glob('*.png')))} images")


def download_selfexsr_set(root: Path, name: str, count: int) -> None:
    out_dir = root / name.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(list(out_dir.glob("*.png"))) >= count:
        print(f"{name} already present at {out_dir}")
        return
    print(f"Downloading {name} ({count} HR PNGs)...")
    for idx in range(1, count + 1):
        fname = f"img_{idx:03d}_SRF_2_HR.png"
        url = f"{SELFEXSR_BASE}/{name}/image_SRF_2/{fname}"
        dest = out_dir / fname
        if not dest.exists():
            dest.write_bytes(_download_bytes(url))
    print(f"{name} ready: {len(list(out_dir.glob('*.png')))} images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PixelRestore benchmark & training datasets.")
    parser.add_argument("--data-dir", default="data", help="Destination directory (default: data).")
    args = parser.parse_args()
    root = Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    download_bsds300(root)
    download_kodak24(root)
    download_selfexsr_set(root, "Set5", len(SET5_NAMES))
    download_selfexsr_set(root, "Set14", len(SET14_NAMES))
    print("All datasets downloaded cleanly.")


if __name__ == "__main__":
    main()

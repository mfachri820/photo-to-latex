"""
Download and unpack the MathWriting 2024 dataset.

    python training/download_data.py --which excerpt      # 1.6 MB, 500 inks: for testing the pipeline
    python training/download_data.py --which full         # 3.1 GB, 630k inks: for real training

Result: training/data/mathwriting-2024[-excerpt]/{train,synthetic,symbols,valid,test}/*.inkml

Note: the paper prints the URLs as "mathwriting2024.tgz"; the real file names have a hyphen
("mathwriting-2024.tgz"), as in the dataset's GitHub README.

License of the data: CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike).
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mathwriting_data/"
FILES = {"excerpt": "mathwriting-2024-excerpt.tgz", "full": "mathwriting-2024.tgz"}


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB ({100 * done / total:4.1f}%)", end="", flush=True)
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=list(FILES), default="excerpt")
    ap.add_argument("--dest", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--yes", action="store_true", help="don't ask before the 3 GB download")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = FILES[args.which]
    archive = dest / name
    folder = dest / name.removesuffix(".tgz")

    if folder.is_dir():
        print(f"Already extracted: {folder}")
        return
    if args.which == "full" and not args.yes:
        if input("The full dataset is about 3.1 GB (about 6 GB once unpacked). Continue? [y/N] ").lower() != "y":
            sys.exit("Cancelled.")

    if not archive.exists():
        print(f"Downloading {BASE + name}")
        download(BASE + name, archive)

    print("Extracting...")
    with tarfile.open(archive) as tar:
        # downloaded archives are untrusted: refuse absolute paths / links that escape the folder
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            for m in tar.getmembers():
                target = (dest / m.name).resolve()
                if not str(target).startswith(str(dest.resolve())) or m.issym() or m.islnk():
                    sys.exit(f"Unsafe path in archive: {m.name}")
            tar.extractall(dest)
    print(f"Done: {folder}")
    print("Data license: CC BY-NC-SA 4.0 (Google LLC). Cite: Gervais, Fadeeva, Maksai, arXiv:2404.10690")


if __name__ == "__main__":
    main()

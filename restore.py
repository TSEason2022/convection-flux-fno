"""Restore the archived measurements in a fresh checkout with Python 3.12+."""

import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "measurements.tar.xz"
DIGEST = "e0540decfbd5939d5a61ef910f00666c9c96e29e83fa00faf4635fefb4adf623"
FOLDERS = ("generated", "reference")


def main():
    if sys.version_info < (3, 12):
        sys.exit("Use Python 3.12 or newer to restore the measurements.")
    with ARCHIVE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            sys.exit("The archive checksum differs. Obtain a fresh copy of measurements.tar.xz.")
    marker = Path("reference/.archive-sha256")
    if all((ROOT / name).is_dir() for name in FOLDERS):
        if (ROOT / marker).is_file() and (ROOT / marker).read_text().strip() == DIGEST:
            print("Measurements were already restored. Existing results are unchanged.")
            return
    if any((ROOT / name).exists() or (ROOT / name).is_symlink() for name in FOLDERS):
        sys.exit("Refusing to overwrite generated/ or reference/. Start in a fresh clone.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        with tarfile.open(ARCHIVE, "r:xz") as data:
            count = 0
            for member in data:
                path = Path(member.name)
                if (not path.parts or path.parts[0] not in FOLDERS or ".." in path.parts
                        or not (member.isdir() or member.isfile())):
                    sys.exit(f"Unexpected archive member {member.name!r}")
                data.extract(member, path=work, filter="data")
                count += member.isfile()
        (work / marker).write_text(DIGEST + "\n")
        for name in FOLDERS:
            (work / name).rename(ROOT / name)
    print(f"Verified the archive and restored {count} files. Run python reproduce.py.")


if __name__ == "__main__":
    main()

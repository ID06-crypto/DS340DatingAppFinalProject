"""Package the synthetic dataset for git, or unpack it on another computer.

    python scripts/share_synthetic_data.py pack     # on the computer that has data/
    python scripts/share_synthetic_data.py unpack   # after cloning or pulling

The databases themselves stay out of git: personas.db is over GitHub's 100 MB limit, the
"*.db" rule in .gitignore also protects the live study's real data, and SQLite keeps recent
changes in side files (-wal) that copying the .db alone would miss.

pack makes a consistent copy of data/main.db and data/personas.db with SQLite's backup API
(which includes anything still in the -wal file), checks that nothing in them is a real
person, compacts and gzips them into shared-data/, and writes their SHA-256 checksums.
unpack checks those checksums and restores the two files into data/. It won't overwrite
existing databases unless you pass --force.
"""

import argparse
import gzip
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SHARED = ROOT / "shared-data"
FILES = ("main.db", "personas.db")
MANIFEST = SHARED / "MANIFEST.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(source: Path, target: Path) -> None:
    """A consistent, compacted copy, including changes still in the -wal file."""
    with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.execute("VACUUM")
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            sys.exit(f"{source} failed SQLite's integrity check, so it wasn't packed.")


def check_synthetic(main_db: Path) -> dict[str, int]:
    """Refuse anything that holds a real person: every profile must be an agent, with no accounts."""
    with closing(sqlite3.connect(main_db)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        real = conn.execute("SELECT COUNT(*) FROM profiles WHERE agent = 0").fetchone()[0]
        accounts = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] if "accounts" in tables else 0
        if real or accounts:
            sys.exit(f"Refusing to pack: {main_db.name} has {real} real profiles and {accounts} accounts. Only synthetic data may be shared.")
        return {
            "profiles": conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0],
            "ratings": conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
        }


def pack() -> None:
    SHARED.mkdir(exist_ok=True)
    manifest: dict = {"files": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name in FILES:
            source = DATA / name
            if not source.exists():
                sys.exit(f"{source} doesn't exist. Run pack on the computer that has the dataset.")
            copy = Path(tmp) / name
            snapshot(source, copy)
            if name == "main.db":
                manifest["counts"] = check_synthetic(copy)
            packed = SHARED / f"{name}.gz"
            with copy.open("rb") as f, gzip.GzipFile(packed, "wb", mtime=0) as out:
                shutil.copyfileobj(f, out)
            manifest["files"][name] = {"sha256": sha256(copy), "bytes": copy.stat().st_size, "packed_bytes": packed.stat().st_size}
            if packed.stat().st_size > 95 * 1024 * 1024:
                sys.exit(f"{packed.name} is over 95 MB, too close to GitHub's 100 MB limit to push.")
            print(f"{packed.relative_to(ROOT)}: {packed.stat().st_size / 1e6:.1f} MB")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MANIFEST.relative_to(ROOT)}. Commit the shared-data/ folder to share it.")


def unpack(force: bool) -> None:
    manifest = json.loads(MANIFEST.read_text())
    DATA.mkdir(exist_ok=True)
    for name, info in manifest["files"].items():
        target = DATA / name
        if target.exists() and not force:
            sys.exit(f"{target} already exists. Pass --force to replace it (its -wal and -shm files are removed too).")
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            restored = Path(tmp) / name
            with gzip.open(SHARED / f"{name}.gz", "rb") as f, restored.open("wb") as out:
                shutil.copyfileobj(f, out)
            if sha256(restored) != info["sha256"]:
                sys.exit(f"{name} doesn't match its checksum. Pull again: the download may be incomplete.")
            for side in (f"{name}-wal", f"{name}-shm"):
                (DATA / side).unlink(missing_ok=True)
            restored.replace(target)
        print(f"Restored {target.relative_to(ROOT)}")
    counts = manifest.get("counts", {})
    print(f"Done: {counts.get('profiles', '?')} synthetic profiles and {counts.get('ratings', '?')} ratings.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("pack", "unpack"))
    parser.add_argument("--force", action="store_true", help="unpack: replace databases that already exist")
    args = parser.parse_args()
    pack() if args.action == "pack" else unpack(args.force)


if __name__ == "__main__":
    main()

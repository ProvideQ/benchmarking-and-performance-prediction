"""Download the bundles `models.lock` pins, verify them, and unpack them for the service.

    python -m bench.serving.fetch_models --lock serving/models.lock --into serving/models

Each entry names a bundle, its version, where its `.tar.gz` lives (a GitHub Release asset)
and the archive's SHA-256. An archive whose hash differs is refused: the lock file is the
record of exactly which models an image serves, and a silently different download would
make that record false. Inside, the bundle's own `checksums.sha256` is checked again when
the service loads it.

A `url` may also be a local path, for building an image from bundles exported on this host.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path


def fetch(url: str, destination: Path) -> None:
    if "://" not in url:
        shutil.copyfile(url, destination)
        return
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def install_bundle(entry: dict, model_dir: Path) -> Path:
    name = f"{entry['id']}-{entry['version']}"
    target = model_dir / name
    if target.exists():
        raise SystemExit(f"ERROR: {target} already exists")
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / f"{name}.tar.gz"
        fetch(entry["url"], archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise SystemExit(f"ERROR: {name}: archive sha256 {digest} does not match the lock's {entry['sha256']}")
        with tarfile.open(archive) as bundle:
            # "data" refuses absolute paths, links out of the tree and device files.
            bundle.extractall(scratch, filter="data")
        if not (Path(scratch) / name / "model.json").is_file():
            raise SystemExit(f"ERROR: {name}: the archive does not contain {name}/model.json")
        shutil.move(str(Path(scratch) / name), target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", type=Path, default=Path("serving/models.lock"))
    parser.add_argument("--into", type=Path, default=Path("serving/models"))
    arguments = parser.parse_args()

    entries = tomllib.loads(arguments.lock.read_text()).get("bundle", [])
    arguments.into.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        print(f"installed  : {install_bundle(entry, arguments.into)}")
    if not entries:
        print("no bundles pinned; the service will start but report not-ready")


if __name__ == "__main__":
    sys.exit(main())

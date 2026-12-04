"""The model bundle format.

Written by `export-bundle` and read by the prediction service.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

BUNDLE_FORMAT_VERSION = 1
CHECKSUMS_FILE = "checksums.sha256"
ASSETS_DIR = "assets"


def write_checksums(bundle_dir: Path) -> None:
    lines = [
        f"{_sha256(path)}  {path.relative_to(bundle_dir).as_posix()}"
        for path in sorted(bundle_dir.rglob("*"))
        if path.is_file() and path.name != CHECKSUMS_FILE
    ]
    (bundle_dir / CHECKSUMS_FILE).write_text("\n".join(lines) + "\n")


def verify_checksums(bundle_dir: Path) -> None:
    """Raises unless the checksums list exactly the bundle's files and all match."""
    listing = bundle_dir / CHECKSUMS_FILE
    if not listing.is_file():
        raise ValueError(f"no {CHECKSUMS_FILE}")
    listed = set()
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        path = bundle_dir / name
        if not path.is_file():
            raise ValueError(f"{name} is listed but missing")
        if _sha256(path) != digest:
            raise ValueError(f"{name} does not match its checksum")
        listed.add(name)
    present = {
        path.relative_to(bundle_dir).as_posix()
        for path in bundle_dir.rglob("*")
        if path.is_file() and path.name != CHECKSUMS_FILE
    }
    if present - listed:
        raise ValueError(f"files not covered by the checksums: {sorted(present - listed)}")


def copy_extractor_assets(extractor, bundle_dir: Path) -> dict[str, str]:
    """Copies the extractor's asset files into the bundle and returns parameter -> bundle path."""
    assets = getattr(extractor, "assets", dict)()
    copied = {}
    for parameter, source in assets.items():
        target = bundle_dir / ASSETS_DIR / Path(source).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[parameter] = target.relative_to(bundle_dir).as_posix()
    return copied


def asset_overrides(bundle_assets: dict[str, str], bundle_dir: Path) -> dict[str, str]:
    """Returns extractor parameters pointing at the bundle's asset copies."""
    overrides = {}
    for parameter, relative in bundle_assets.items():
        path = bundle_dir / relative
        if not path.is_file():
            raise ValueError(f"the extractor needs {relative}")
        overrides[parameter] = str(path)
    return overrides


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

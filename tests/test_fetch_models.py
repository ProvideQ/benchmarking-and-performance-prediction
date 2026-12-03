"""Installing pinned bundles: the lock's hash is the gate, and archives cannot escape."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from bench.serving.fetch_models import install_bundle


def entry_for(archive: Path, **overrides) -> dict:
    return {
        "id": "toy-curve",
        "version": "1.0.0",
        "url": str(archive),
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        **overrides,
    }


def test_a_pinned_archive_is_installed(toy_curve_bundle: Path, tmp_path: Path):
    archive = Path(f"{toy_curve_bundle}.tar.gz")

    installed = install_bundle(entry_for(archive), tmp_path / "models")

    assert (installed / "model.json").is_file()
    assert (installed / "checksums.sha256").is_file()


def test_an_archive_that_does_not_match_the_lock_is_refused(toy_curve_bundle: Path, tmp_path: Path):
    archive = Path(f"{toy_curve_bundle}.tar.gz")

    with pytest.raises(SystemExit, match="does not match"):
        install_bundle(entry_for(archive, sha256="0" * 64), tmp_path / "models")
    assert not (tmp_path / "models" / "toy-curve-1.0.0").exists()


def test_an_archive_cannot_write_outside_its_directory(tmp_path: Path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        payload = b"pwned"
        member = tarfile.TarInfo("../../escaped.txt")
        member.size = len(payload)
        handle.addfile(member, io.BytesIO(payload))

    with pytest.raises((SystemExit, tarfile.TarError)):
        install_bundle(entry_for(archive), tmp_path / "models")
    assert not (tmp_path / "escaped.txt").exists()

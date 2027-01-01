"""Content-addressed files beside a results checkout. Only descriptors belong in records."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def describe(path: Path) -> dict:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size, "locator": f"sha256/{digest}"}


def verified(root: Path, descriptor: dict) -> Path:
    digest = descriptor["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid artifact digest")
    path = root / "sha256" / digest
    if path.is_symlink() or describe(path) != descriptor:
        raise ValueError(f"artifact mismatch for {digest}")
    return path


def publish(root: Path, path: Path, descriptor: dict) -> None:
    """Publish complete bytes once. Concurrent identical attempts can share a blob."""
    bucket = root / "sha256"
    bucket.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bucket) as tmp:
        copy = Path(tmp) / "content"
        shutil.copyfile(path, copy)
        if describe(copy) != descriptor:
            raise ValueError("artifact differs from its descriptor")
        try:
            os.link(copy, bucket / descriptor["sha256"])
        except FileExistsError:
            verified(root, descriptor)

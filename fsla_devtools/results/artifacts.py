"""Public, digest-addressed release assets for the results store. Only the host publisher uses GitHub CLI."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

REPOSITORY = "fsla-org/fsla-results"
TAG = "checkpoints-v1"
API = f"repos/{REPOSITORY}/releases"


def describe(path: Path) -> dict:
    with path.open("rb") as f:
        hasher = hashlib.sha256()
        for block in iter(lambda: f.read(2 ** 20), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def url(digest: str) -> str:
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid artifact digest")
    return f"https://github.com/{REPOSITORY}/releases/download/{TAG}/{digest}.pt"


def checkpoint(path: Path) -> dict:
    info = describe(path)
    return {**info, "url": url(info["sha256"])}


def verify(path: Path, descriptor: dict) -> Path:
    if checkpoint(path) != descriptor or not 0 < descriptor["bytes"] < 2**31:
        raise ValueError("checkpoint digest, size or release URL mismatch")
    return path


def _api(endpoint: str, *args: str, missing: bool = False) -> dict | None:
    response = subprocess.run(["gh", "api", endpoint, *args], capture_output=True, text=True)
    if response.returncode:
        if missing and "HTTP 404" in response.stderr:
            return None
        raise RuntimeError(f"GitHub release request failed: {response.stderr.strip()}")
    return json.loads(response.stdout)


def _release() -> dict:
    endpoint = f"{API}/tags/{TAG}"
    release = _api(endpoint, missing=True)
    if release is None:
        try:
            release = _api(API, "-f", "tag_name=" + TAG, "-f", "name=FSLA checkpoints v1",
                           "-f", "make_latest=false")
        except RuntimeError:
            # Concurrent first publishers can both see a missing tag.
            release = _api(endpoint, missing=True)
            if release is None:
                raise
    if release["tag_name"] != TAG or release["draft"]:
        raise ValueError("expected the published checkpoint release")
    return release


def _find(release: dict, name: str) -> dict | None:
    return next((a for a in release["assets"] if a["name"] == name), None)


def _download(asset: dict, path: Path) -> None:
    with path.open("wb") as stream:
        subprocess.run(["gh", "api", f"{API}/assets/{int(asset['id'])}", "-H", "Accept: application/octet-stream"],
                       stdout=stream, check=True)


def publish(path: Path, descriptor: dict) -> dict:
    """Upload once, verify the served bytes even on a retry, and never replace a conflicting asset."""
    verify(path, descriptor)
    name = descriptor["sha256"] + ".pt"
    release = _release()
    asset = _find(release, name)
    with tempfile.TemporaryDirectory(prefix="fsla-publish-") as tmp:
        if asset is None:
            if release.get("immutable") or len(release["assets"]) >= 1000:
                raise RuntimeError(f"checkpoint release {TAG} is immutable or full")
            try:
                _api(f"https://uploads.github.com/{API}/{int(release['id'])}/assets?name={name}",
                     "--method", "POST", "-H", "Content-Type: application/octet-stream", "--input", str(path))
            except RuntimeError:
                asset = _find(_release(), name)
                if asset is None:
                    raise
            else:
                asset = _find(_release(), name)
        if (not asset or asset["state"] != "uploaded" or asset["size"] != descriptor["bytes"]
                or asset["browser_download_url"] != descriptor["url"]):
            raise ValueError("release asset missing or mismatched")
        copy = Path(tmp) / name
        _download(asset, copy)
        verify(copy, descriptor)
    return {**descriptor, "asset_id": asset["id"]}

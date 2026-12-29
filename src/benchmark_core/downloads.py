"""Cached downloads of raw dataset files, verified by their SHA-256 checksums."""

import hashlib
import shutil
import urllib.request
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO


def sha256(source: Path | BinaryIO) -> str:
    digest = hashlib.sha256()
    with open(source, "rb") if isinstance(source, Path) else nullcontext(source) as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, cache: Path, sha256_hex: str | None, name: str | None = None) -> Path:
    """Returns the path to the cached file, which is downloaded first if it is missing."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (name or url.rsplit("/", 1)[-1])
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
        partial.replace(path)
    if sha256_hex is None:
        return path
    actual = sha256(path)
    if actual != sha256_hex:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {sha256_hex}; delete the file to download it again")
    return path

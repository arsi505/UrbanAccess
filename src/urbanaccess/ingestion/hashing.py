"""Cryptographic hashing utilities for UrbanAccess data integrity."""

import hashlib
from pathlib import Path
from typing import BinaryIO

CHUNK_SIZE = 1 << 20  # 1 MiB


def sha256_bytes(data: bytes) -> str:
    """Compute uppercase hexadecimal SHA-256 digest of a bytes object."""
    return hashlib.sha256(data).hexdigest().upper()


def sha256_stream(stream: BinaryIO, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute uppercase hexadecimal SHA-256 digest of a binary stream."""
    hasher = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        hasher.update(chunk)
    return hasher.hexdigest().upper()


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute uppercase hexadecimal SHA-256 digest of a file on disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    with path.open("rb") as handle:
        return sha256_stream(handle, chunk_size=chunk_size)

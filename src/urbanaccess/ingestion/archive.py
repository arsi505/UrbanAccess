"""Safe ZIP archive inspection and streaming utilities."""

import gzip
import pathlib
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Iterator

from urbanaccess.ingestion.hashing import sha256_stream


@dataclass(frozen=True)
class ArchiveMemberInfo:
    """Metadata for a single city dataset member inside the source ZIP archive."""

    member_name: str
    city_id: str
    zip_compress_size: int
    zip_file_size: int
    compression_format: str
    sha256_compressed: str


def is_safe_archive_path(member_name: str) -> bool:
    """Return True if an archive member path has no traversal or absolute components."""
    if not member_name or member_name.startswith(("/", "\\")):
        return False
    if ":" in member_name:
        return False
    posix_parts = pathlib.PurePosixPath(member_name).parts
    win_parts = pathlib.PureWindowsPath(member_name).parts
    return ".." not in posix_parts and ".." not in win_parts


def extract_city_id(member_name: str) -> str:
    """Derive deterministic urban area identifier from an archive member path."""
    filename = pathlib.PurePosixPath(member_name).name
    if filename.endswith(".csv.gz"):
        return filename[:-7]
    if filename.endswith(".csv"):
        return filename[:-4]
    return filename


def validate_zip_archive(archive_path: pathlib.Path) -> dict[str, object]:
    """Validate ZIP integrity, unsafe paths, and duplicate member names."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos]
        unsafe_paths = [name for name in names if not is_safe_archive_path(name)]
        seen: set[str] = set()
        duplicate_names: list[str] = []
        for name in names:
            if name in seen:
                duplicate_names.append(name)
            seen.add(name)

        corrupted_member = zf.testzip()

        city_members = [
            info
            for info in infos
            if not info.is_dir()
            and not info.filename.startswith("__MACOSX/")
            and info.filename.endswith(".csv.gz")
        ]

    return {
        "total_entries": len(infos),
        "city_member_count": len(city_members),
        "unsafe_paths": unsafe_paths,
        "duplicate_names": duplicate_names,
        "corrupted_member": corrupted_member,
        "is_valid": (
            len(unsafe_paths) == 0
            and len(duplicate_names) == 0
            and corrupted_member is None
        ),
    }


def list_city_members(archive_path: pathlib.Path) -> list[ArchiveMemberInfo]:
    """Return deterministically sorted metadata for all city .csv.gz archive members."""
    members: list[ArchiveMemberInfo] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir() or info.filename.startswith("__MACOSX/"):
                continue
            if not info.filename.endswith(".csv.gz"):
                continue
            if not is_safe_archive_path(info.filename):
                raise ValueError(f"Unsafe archive member path: {info.filename}")
            with zf.open(info, "r") as stream:
                digest = sha256_stream(stream)
            members.append(
                ArchiveMemberInfo(
                    member_name=info.filename,
                    city_id=extract_city_id(info.filename),
                    zip_compress_size=info.compress_size,
                    zip_file_size=info.file_size,
                    compression_format="zip+gzip",
                    sha256_compressed=digest,
                )
            )
    return members


@contextmanager
def open_city_csv_stream(
    archive_path: pathlib.Path,
    member_name: str,
) -> Iterator[BinaryIO]:
    """Stream-open a gzipped CSV member inside a ZIP archive without disk extraction."""
    if not is_safe_archive_path(member_name):
        raise ValueError(f"Unsafe archive member path: {member_name}")
    with zipfile.ZipFile(archive_path, "r") as zf:
        with zf.open(member_name, "r") as raw_stream:
            with gzip.GzipFile(fileobj=raw_stream, mode="rb") as gz_stream:
                yield gz_stream  # type: ignore[misc]

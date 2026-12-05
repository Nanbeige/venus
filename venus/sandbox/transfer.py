"""Safe host/sandbox directory transfer and tar extraction helpers."""

from __future__ import annotations

import errno
import os
import shutil
import sys
import tarfile
from pathlib import Path


def validate_upload_tree(root: Path, *, max_bytes: int | None = None) -> int:
    """Validate a local directory before upload; reject symlinks and special files."""
    if root.is_symlink():
        raise ValueError(f"refusing to upload symbolic link: {root}")
    if not root.is_dir():
        raise NotADirectoryError(root)
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"refusing to upload symbolic link: {path}")
        if not path.is_file() and not path.is_dir():
            raise ValueError(f"refusing to upload special file: {path}")
        if path.is_file():
            total += path.stat().st_size
            if max_bytes is not None and total > max_bytes:
                raise ValueError(f"upload tree exceeds limit ({max_bytes} bytes)")
    return total


def safe_extract_tar(
    archive: Path,
    destination: Path,
    *,
    max_extracted_bytes: int | None = None,
) -> None:
    """Extract a ``.tar.gz`` archive while rejecting path traversal, links, and device nodes."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        extracted_bytes = 0
        for member in bundle.getmembers():
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe archive path: {member.name!r}")
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"unsafe archive member: {member.name!r}")
            if member.isfile():
                extracted_bytes += member.size
                if max_extracted_bytes is not None and extracted_bytes > max_extracted_bytes:
                    raise ValueError(f"archive expands beyond limit ({max_extracted_bytes} bytes)")
        if sys.version_info >= (3, 12):
            bundle.extractall(destination, filter="data")
        else:
            for member in bundle.getmembers():
                member.mode &= 0o777
            bundle.extractall(destination)


def merge_extracted_dir(temporary: Path, destination: Path) -> Path:
    if destination.is_symlink():
        raise ValueError(f"download destination must not be a symbolic link: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_dir():
            raise NotADirectoryError(destination)
        merge_upload_tree(temporary, destination)
        shutil.rmtree(temporary)
    else:
        try:
            os.replace(temporary, destination)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            merge_upload_tree(temporary, destination)
            shutil.rmtree(temporary)
    return destination


def merge_upload_tree(source: Path, destination: Path) -> None:
    """Merge validated upload contents without chmod/chown of existing directories."""
    if destination.is_symlink():
        raise ValueError(f"upload destination must not be a symbolic link: {destination}")
    existed = destination.exists()
    if existed and not destination.is_dir():
        raise NotADirectoryError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        target = destination / child.name
        if child.is_symlink() or target.is_symlink():
            raise ValueError(f"upload merge refuses symbolic links: {child.name}")
        if child.is_dir():
            merge_upload_tree(child, target)
        elif child.is_file():
            shutil.copy2(child, target)
        else:
            raise ValueError(f"upload merge refuses special files: {child.name}")
    if not existed:
        shutil.copystat(source, destination)


__all__ = [
    "merge_extracted_dir",
    "merge_upload_tree",
    "safe_extract_tar",
    "validate_upload_tree",
]

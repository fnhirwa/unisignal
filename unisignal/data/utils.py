"""Download, integrity-check, extraction and splitting utilities."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

USER_AGENT = "unisignal-downloader"


def file_hash(path: Union[str, Path], algorithm: str = "sha256", chunk: int = 1 << 20) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_integrity(
    path: Union[str, Path], checksum: Optional[str] = None, algorithm: str = "sha256"
) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    if checksum is None:
        return True
    return file_hash(path, algorithm) == checksum


def download_url(
    url: str,
    root: Union[str, Path],
    filename: Optional[str] = None,
    checksum: Optional[str] = None,
    algorithm: str = "sha256",
    retries: int = 3,
    timeout: float = 60.0,
) -> Path:
    """Download ``url`` into ``root`` atomically, skipping if already valid.

    The file is streamed to a temporary path and renamed only after the
    checksum (if given) matches, so interrupted downloads never leave a
    corrupt file in place.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (filename or os.path.basename(url.split("?")[0]))
    if check_integrity(dest, checksum, algorithm):
        logger.info("Using cached %s", dest)
        return dest

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        tmp_fd, tmp_name = tempfile.mkstemp(dir=root, suffix=".part")
        os.close(tmp_fd)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_name, "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
            if checksum is not None and file_hash(tmp_name, algorithm) != checksum:
                raise OSError(f"Checksum mismatch for {url}")
            os.replace(tmp_name, dest)
            return dest
        except Exception as err:  # noqa: BLE001 - retry any transport error
            last_err = err
            logger.warning("Download attempt %d/%d failed: %s", attempt, retries, err)
            if attempt < retries:
                time.sleep(min(2**attempt, 10))
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
    raise OSError(f"Failed to download {url}") from last_err


def _safe_members_tar(tar: tarfile.TarFile, dest: Path):
    dest = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not str(target).startswith(str(dest)):
            raise OSError(f"Unsafe path in archive: {m.name}")
        if m.issym() or m.islnk():
            continue
        yield m


def extract_archive(archive: Union[str, Path], dest: Optional[Union[str, Path]] = None) -> Path:
    """Extract zip / tar(.gz|.bz2|.xz) archives, refusing path traversal."""
    archive = Path(archive)
    dest = Path(dest) if dest is not None else archive.parent
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            root = dest.resolve()
            for name in zf.namelist():
                if not str((dest / name).resolve()).startswith(str(root)):
                    raise OSError(f"Unsafe path in archive: {name}")
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            members = list(_safe_members_tar(tf, dest))
            # Python >= 3.12 (and security backports) support extraction filters.
            kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(dest, members=members, **kwargs)
    else:
        raise ValueError(f"Unsupported archive format: {archive}")
    return dest


def download_and_extract(
    url: str,
    root: Union[str, Path],
    filename: Optional[str] = None,
    checksum: Optional[str] = None,
    remove_archive: bool = False,
) -> Path:
    archive = download_url(url, root, filename, checksum)
    out = extract_archive(archive, root)
    if remove_archive:
        archive.unlink()
    return out


def stratified_split(
    labels: Sequence[int],
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> list[np.ndarray]:
    """Index arrays for a stratified split with the given fractions."""
    fractions = np.asarray(fractions, dtype=np.float64)
    if (fractions < 0).any() or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("fractions must be non-negative and sum to 1")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    parts: list[list[int]] = [[] for _ in fractions]
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        bounds = np.round(np.cumsum(fractions) * len(idx)).astype(int)
        start = 0
        for i, end in enumerate(bounds):
            parts[i].extend(idx[start:end].tolist())
            start = end
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]

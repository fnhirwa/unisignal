"""Tests for download/extract helpers and file readers."""

import tarfile
import zipfile

import numpy as np
import pytest
import torch

from unisignal.data.io import load_audio, read_wfdb, read_wfdb_header, save_audio, write_wfdb
from unisignal.data.utils import (
    check_integrity,
    download_and_extract,
    download_url,
    extract_archive,
    file_hash,
    stratified_split,
)


def test_download_url_file_scheme_and_checksum(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"unisignal" * 100)
    digest = file_hash(src)
    out = download_url(src.as_uri(), tmp_path / "dl", checksum=digest)
    assert out.read_bytes() == src.read_bytes()
    assert check_integrity(out, digest)
    # Cached: second call does not re-download (mtime unchanged)
    mtime = out.stat().st_mtime_ns
    assert download_url(src.as_uri(), tmp_path / "dl", checksum=digest).stat().st_mtime_ns == mtime


def test_download_url_bad_checksum_leaves_no_file(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x")
    with pytest.raises(OSError):
        download_url(src.as_uri(), tmp_path / "dl", checksum="0" * 64, retries=1)
    assert list((tmp_path / "dl").iterdir()) == []


def test_extract_zip_and_tar(tmp_path):
    payload = tmp_path / "data.txt"
    payload.write_text("hello")
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(payload, "inner/data.txt")
    extract_archive(zpath, tmp_path / "z")
    assert (tmp_path / "z/inner/data.txt").read_text() == "hello"

    tpath = tmp_path / "a.tar.gz"
    with tarfile.open(tpath, "w:gz") as tf:
        tf.add(payload, "inner/data.txt")
    out = download_and_extract(tpath.as_uri(), tmp_path / "t", remove_archive=True)
    assert (out / "inner/data.txt").read_text() == "hello"
    assert not (tmp_path / "t/a.tar.gz").exists()


def test_extract_rejects_traversal_and_unknown(tmp_path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(OSError):
        extract_archive(zpath, tmp_path / "out")
    bogus = tmp_path / "x.bin"
    bogus.write_bytes(b"nope")
    with pytest.raises(ValueError):
        extract_archive(bogus)


def test_stratified_split():
    labels = [0] * 50 + [1] * 30 + [2] * 20
    train, val, test = stratified_split(labels, (0.6, 0.2, 0.2), seed=1)
    assert len(train) + len(val) + len(test) == 100
    assert len(set(train) & set(test)) == 0
    lab = np.asarray(labels)
    assert (lab[val] == 1).sum() == 6
    with pytest.raises(ValueError):
        stratified_split(labels, (0.5, 0.2))


def test_audio_round_trip(tmp_path):
    x = torch.sin(torch.linspace(0, 100, 8000)).repeat(2, 1) * 0.5
    save_audio(tmp_path / "a.wav", x, 8000)
    y, sr = load_audio(tmp_path / "a.wav")
    assert sr == 8000 and y.shape == (2, 8000)
    assert torch.allclose(x, y, atol=1e-3)
    mono, _ = load_audio(tmp_path / "a.wav", mono=True)
    assert mono.shape == (1, 8000)


def test_wfdb_round_trip(tmp_path):
    sig = np.random.randn(3, 1000) * 0.8
    write_wfdb(tmp_path / "rec01", sig, fs=500, sig_names=["I", "II", "V1"])
    hdr = read_wfdb_header(tmp_path / "rec01")
    assert hdr.n_sig == 3 and hdr.fs == 500 and hdr.sig_len == 1000
    assert hdr.sig_names == ["I", "II", "V1"]
    x, _ = read_wfdb(tmp_path / "rec01.hea")
    assert x.shape == (3, 1000)
    assert np.allclose(x.numpy(), sig, atol=1e-3)
    digital, _ = read_wfdb(tmp_path / "rec01", physical=False)
    assert digital.dtype == torch.int32


def test_wfdb_format_212(tmp_path):
    vals = np.array([[0, 100, -200, 2047], [-2048, 5, 6, -7]], dtype=np.int32)  # (2 sig, 4)
    flat = vals.T.reshape(-1) & 0xFFF
    raw = []
    for a, b in zip(flat[0::2], flat[1::2]):
        raw += [a & 0xFF, ((a >> 8) & 0x0F) | ((b >> 8) & 0x0F) << 4, b & 0xFF]
    (tmp_path / "r.dat").write_bytes(bytes(raw))
    (tmp_path / "r.hea").write_text(
        "r 2 360 4\nr.dat 212 200 11 0 0 0 0 MLII\nr.dat 212 200 11 0 0 0 0 V5\n"
    )
    x, hdr = read_wfdb(tmp_path / "r", physical=False)
    assert x.tolist() == vals.tolist()
    assert hdr.sig_names == ["MLII", "V5"]

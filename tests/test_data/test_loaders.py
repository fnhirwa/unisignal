"""Offline tests for dataset loaders using tiny fixture files."""

import csv
import pickle

import numpy as np
import pytest
import torch

from unisignal.data.audio import ESC50Dataset, SpeechCommandsDataset
from unisignal.data.biomed import PTBXLDataset
from unisignal.data.io import save_audio, write_wfdb
from unisignal.data.rf import RadioML2016Dataset, SyntheticModulationDataset, rrc_taps
from unisignal.data.timeseries import UCRDataset, load_ts_file

# --------------------------------------------------------------- UCR / UEA


def _write_ts(path, rows, labels, multivariate=False):
    dims = 2 if multivariate else 1
    lines = [
        "# comment",
        "@problemName Toy",
        "@timeStamps false",
        f"@univariate {'false' if multivariate else 'true'}",
        "@classLabel true a b c",
        "@data",
    ]
    for r, lab in zip(rows, labels):
        dim_str = ":".join(",".join(str(v) for v in r) for _ in range(dims))
        lines.append(f"{dim_str}:{lab}")
    path.write_text("\n".join(lines) + "\n")


def test_ts_parser_handles_missing_and_unequal(tmp_path):
    p = tmp_path / "x.ts"
    _write_ts(p, [[1, 2, 3], [4, "?", 6, 7]], ["a", "b"], multivariate=True)
    series, labels, header = load_ts_file(p)
    assert labels == ["a", "b"]
    assert header["class_values"] == ["a", "b", "c"]
    assert series[0].shape == (2, 3) and series[1].shape == (2, 4)
    assert np.isnan(series[1][0, 1])
    bad = tmp_path / "bad.ts"
    bad.write_text("@problemName x\n")
    with pytest.raises(ValueError):
        load_ts_file(bad)


def test_ucr_ts_dataset(tmp_path):
    d = tmp_path / "Toy"
    d.mkdir()
    _write_ts(d / "Toy_TRAIN.ts", [[1, 2, 3, 4]] * 4, ["b", "a", "b", "a"], multivariate=True)
    _write_ts(d / "Toy_TEST.ts", [[1, 2, 3, 4]] * 2, ["c", "a"], multivariate=True)
    train = UCRDataset(tmp_path, "Toy", "train")
    test = UCRDataset(tmp_path, "Toy", "test")
    assert train.classes == test.classes == ["a", "b", "c"]
    assert train[0]["signal"].shape == (2, 4)
    assert train.get_labels() == [1, 0, 1, 0]
    assert test.get_labels() == [2, 0]
    assert train.num_classes == 3 and train.num_channels == 2
    assert train.get_tag("signal_length") == 4


def test_ucr_tsv_dataset_trims_nan_padding(tmp_path):
    d = tmp_path / "Uni"
    d.mkdir()
    np.savetxt(d / "Uni_TRAIN.tsv", [[2, 0.1, 0.2, np.nan], [1, 0.3, 0.4, 0.5]], delimiter="\t")
    np.savetxt(d / "Uni_TEST.tsv", [[-1, 0.0, 0.0, 0.0]], delimiter="\t")
    ds = UCRDataset(tmp_path, "Uni", "train")
    assert ds.classes == ["-1", "1", "2"]
    assert ds[0]["signal"].shape == (1, 2)
    assert ds[1]["signal"].shape == (1, 3)
    assert ds.get_tag("signal_length") is None
    with pytest.raises(FileNotFoundError):
        UCRDataset(tmp_path, "Missing", "train")
    with pytest.raises(ValueError):
        UCRDataset(tmp_path, "Uni", "val")


# ------------------------------------------------------------------ ESC-50


def test_esc50(tmp_path):
    base = tmp_path / "ESC-50-master"
    (base / "meta").mkdir(parents=True)
    (base / "audio").mkdir()
    rows = []
    for i in range(10):
        fold, target = i % 5 + 1, i % 3
        name = f"{fold}-{i}-A-{target}.wav"
        save_audio(base / "audio" / name, torch.zeros(1, 441), 44100)
        rows.append(
            {
                "filename": name,
                "fold": fold,
                "target": target,
                "category": ["dog", "rain", "cat"][target],
                "esc10": str(target != 1),
                "src_file": i,
                "take": "A",
            }
        )
    with open(base / "meta" / "esc50.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    train = ESC50Dataset(tmp_path, "train")
    test = ESC50Dataset(tmp_path, "test")
    assert len(train) == 8 and len(test) == 2
    assert train[0]["signal"].shape == (1, 441)
    assert train.classes == ["dog", "rain", "cat"]
    esc10 = ESC50Dataset(tmp_path, folds=[1, 2, 3, 4, 5], esc10=True)
    assert esc10.classes == ["dog", "cat"]
    assert set(esc10.get_labels()) == {0, 1}


# --------------------------------------------------------- Speech Commands


def test_speech_commands_splits(tmp_path):
    for word in ["yes", "no", "_background_noise_"]:
        (tmp_path / word).mkdir()
        for k in range(3):
            save_audio(tmp_path / word / f"s{k}.wav", torch.zeros(1, 8000), 16000)
    (tmp_path / "validation_list.txt").write_text("yes/s0.wav\n")
    (tmp_path / "testing_list.txt").write_text("no/s1.wav\nyes/s2.wav\n")
    train = SpeechCommandsDataset(tmp_path, "train")
    val = SpeechCommandsDataset(tmp_path, "val")
    test = SpeechCommandsDataset(tmp_path, "test")
    assert train.classes == ["no", "yes"]
    assert (len(train), len(val), len(test)) == (3, 1, 2)
    assert train[0]["signal"].shape == (1, 16000)
    raw = SpeechCommandsDataset(tmp_path, "val", pad_to_one_second=False)
    assert raw[0]["signal"].shape == (1, 8000)


# ------------------------------------------------------------------ PTB-XL


def _make_ptbxl(root, n=6):
    (root / "records100" / "00000").mkdir(parents=True)
    with open(root / "scp_statements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "diagnostic", "form", "rhythm", "diagnostic_class"])
        w.writerow(["NORM", "1.0", "", "", "NORM"])
        w.writerow(["IMI", "1.0", "", "", "MI"])
        w.writerow(["SR", "", "", "1.0", ""])
    with open(root / "ptbxl_database.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ecg_id", "scp_codes", "strat_fold", "filename_lr", "filename_hr"])
        codes = ["{'NORM': 100.0, 'SR': 0.0}", "{'IMI': 50.0}", "{'SR': 100.0}"]
        for i in range(n):
            rel = f"records100/00000/{i:05d}_lr"
            write_wfdb(root / rel, np.random.randn(12, 1000) * 0.5, fs=100)
            w.writerow([i, codes[i % 3], [1, 9, 10, 2, 3, 4][i], rel, rel.replace("lr", "hr")])


def test_ptbxl_superdiagnostic(tmp_path):
    _make_ptbxl(tmp_path / "ptb-xl-1.0.3")
    train = PTBXLDataset(tmp_path, "train")
    assert train.classes == ["MI", "NORM"]
    # folds 1,2,3,4 -> ids 0,3,4,5; id 5 has only SR -> dropped
    assert len(train) == 3
    item = train[0]
    assert item["signal"].shape == (12, 1000)
    assert item["labels"].tolist() == [0.0, 1.0]
    assert train.pos_weight().shape == (2,)
    kept = PTBXLDataset(tmp_path, "train", drop_unlabeled=False)
    assert len(kept) == 4
    rhythm = PTBXLDataset(tmp_path, "test", task="rhythm", drop_unlabeled=False)
    assert rhythm.classes == ["SR"]
    for bad in [{"split": "dev"}, {"sampling_rate": 250}, {"task": "x"}]:
        with pytest.raises(ValueError):
            PTBXLDataset(tmp_path, **bad)


# ---------------------------------------------------------------- RadioML


def test_radioml2016_and_restricted_pickle(tmp_path):
    data = {
        (mod, snr): np.random.randn(10, 2, 128).astype(np.float32)
        for mod in [b"BPSK", b"QPSK"]
        for snr in [-10, 0, 10]
    }
    with open(tmp_path / "RML2016.10a_dict.pkl", "wb") as f:
        pickle.dump(data, f)
    sizes = [len(RadioML2016Dataset(tmp_path, s)) for s in ["train", "val", "test"]]
    assert sum(sizes) == 60
    ds = RadioML2016Dataset(tmp_path, "train", min_snr=0)
    item = ds[0]
    assert item["signal"].shape == (1, 128, 2)
    assert item["snr"] >= 0
    assert ds.classes == ["BPSK", "QPSK"]

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    with open(tmp_path / "evil.pkl", "wb") as f:
        pickle.dump({("x", 0): Evil()}, f)
    with pytest.raises(pickle.UnpicklingError):
        RadioML2016Dataset(tmp_path, filename="evil.pkl")


def test_synthetic_modulation_dataset():
    ds = SyntheticModulationDataset(num_samples=14, length=256, snr_range=(30, 30))
    item = ds[3]
    assert item["signal"].shape == (1, 256, 2)
    assert item["labels"] == 3
    assert torch.equal(ds[5]["signal"], ds[5]["signal"])
    power = item["signal"].pow(2).sum(-1).mean()
    assert 0.8 < power < 1.2
    assert ds.get_tag("input_type") == "complex"
    taps = rrc_taps(0.35, 8, 8)
    assert torch.isclose(taps.norm(), torch.tensor(1.0))

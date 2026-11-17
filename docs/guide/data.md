# Data

## Datasets

Every dataset subclasses
[`BaseSignalDataset`][signalkit.data.signal_dataset.BaseSignalDataset].
Items are dicts with `signal` and a target key (`labels` for classification).
Pass `return_signal_data=True` to get `SignalData` with metadata instead of a
bare tensor.

| Dataset | Domain | Notes |
|---|---|---|
| `UCRDataset` / `UEADataset` | general | `.ts` and `.tsv` archives; unequal lengths are trimmed |
| `PTBXLDataset` | biomedical | 100/500 Hz; `task` = superdiagnostic, diagnostic, form, rhythm, all (multi-label) |
| `ESC50Dataset` | audio | fold-based splits; `esc10=True` for the 10-class subset |
| `SpeechCommandsDataset` | audio | v2, 35 words, official train/val/test lists |
| `RadioML2016Dataset` / `RadioML2018Dataset` | rf | complex IQ; per-(modulation, SNR) splits |
| `SyntheticSignalDataset` | general | sinusoid classes, for tests and demos |
| `SyntheticModulationDataset` | rf | RRC-shaped PSK/QAM/PAM/OOK with AWGN and frequency offset |
| `WindowedForecastingDataset` | general | sliding `(past, future)` windows over a long series |
| `TensorSignalDataset` | any | wrap in-memory tensors |

```py
from signalkit.data import PTBXLDataset
from signalkit.transforms import TransformPipeline

pipeline = TransformPipeline.default_for("biomedical")      # bandpass 0.5–40 Hz + z-score
train = PTBXLDataset("./data", split="train", download=True, transform=pipeline)
print(len(train), train.num_classes, train.classes)
```

Downloads go to a temporary file that is renamed only after the checksum
passes. Archive extraction rejects paths that would escape the target
directory. The RadioML 2016 pickle is loaded with an unpickler that only
allows numpy arrays.

## In-memory data

```python
import torch
from signalkit.data import TensorSignalDataset

x, y = torch.randn(100, 3, 256), torch.randint(0, 4, (100,))
ds = TensorSignalDataset(x, y)
print(ds[0]["signal"].shape, ds[0]["labels"])
```

## Forecasting windows

```python
import torch
from signalkit.data import WindowedForecastingDataset

series = torch.randn(2, 1000)    # (variables, time)
ds = WindowedForecastingDataset(series, context_length=96, prediction_length=24, stride=24)
item = ds[0]
print(item["past"].shape, item["future"].shape)   # (2, 96) (2, 24)
```

## Collation and variable lengths

[`SignalCollator`][signalkit.data.collators.SignalCollator] pads each batch
to its longest signal, or to a fixed `max_length`, optionally rounded up
with `pad_to_multiple_of`. It returns an `attention_mask` in which `True`
marks real samples:

```python
import torch
from signalkit.data import SignalCollator

collate = SignalCollator()
batch = collate([
    {"signal": torch.randn(1, 120), "labels": 0},
    {"signal": torch.randn(1, 80), "labels": 1},
])
print(batch["signal"].shape, batch["attention_mask"].sum(1))   # (2, 1, 120) tensor([120, 80])
```

For interleaved IQ `(C, T, 2)`, use `SignalCollator(complex_input=True)`. It
pads along the time axis, not the IQ axis. `default_collator(task)` picks
sensible settings for each task. The trainer uses it unless you pass
`data_collator=`.

## File I/O

```py
from signalkit.data.io import load_audio, read_wfdb, save_audio, write_wfdb

wave, sr = load_audio("clip.flac")             # (channels, time) float32, needs soundfile for non-WAV
signal, header = read_wfdb("records/00001_lr") # WFDB formats 16, 80 and 212
```

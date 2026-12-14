# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[PEP 440](https://peps.python.org/pep-0440/).

## [Unreleased]

## [0.1.0] - 2026-12-13

First public release.

### Added
- Core: tag system with compatibility checks, registries with tag injection,
  validated JSON-serialisable configs carrying `model_type`.
- Hub: safetensors save/load, model cards, `push_to_hub`, `AutoModel`.
- Models: InceptionTime (+ ensemble), ResNet1D, PatchTST, TCN, ModernTCN,
  MiniRocket (Cython/OpenMP kernel with PyTorch fallback), AST, ECAPA-TDNN,
  Conv-TasNet, ComplexCNN, ECG-ResNet, EEG-Conformer, Medformer; forecaster
  variants of PatchTST, TCN and ModernTCN.
- Transforms: common, audio, RF and biomedical transforms; serialisable
  `TransformPipeline`.
- Data: UCR/UEA, ESC-50, Speech Commands, PTB-XL, RadioML loaders; WFDB I/O;
  padding collator with attention masks.
- Training: Accelerate-based `SignalTrainer` with mixed precision, resume,
  checkpoint rotation, best-model restore and callbacks.
- Evaluation: classification, multi-label, regression, separation and
  detection metrics; `build_compute_metrics`.
- Inference: `unisignal.pipeline` loading model and saved preprocessing.
- CI: lint, test matrix, no-extension and minimal-dependency jobs; wheels.
- Recurrent layers (`unisignal.nn.recurrent`): sLSTM, mLSTM, minGRU,
  RG-LRU and Mamba-2 mixers with exact chunked streaming, built on parallel
  scan kernels (`unisignal.nn.scan`).
- Foundation-model layer (`unisignal.foundation`): zero-shot `forecast()` API,
  LoRA adapters, a pretrained-checkpoint registry with license gating and
  checksums, and synthetic pretraining data (KernelSynth-style GP, structural
  and signal-like generators, TSMixup).
- Models: `PatchRecurrentForecaster` (TiRex-style pretrainable quantile
  forecaster) and `RecurrentClassifier` (streaming classification).
- Probabilistic forecasting: pinball loss, `wql`, `crps` and `coverage`
  metrics; the trainer collects quantile forecasts.
- `examples/pretrain_forecaster.py` and a foundation-model notebook.
- Fused Triton kernels (`unisignal.kernels`) for the sLSTM recurrence and the
  linear scan, with hand-written backward passes; used automatically on CUDA
  (about 4.6x faster sLSTM forecaster training, up to 58x on long sequences).
- `kernel_synth_bank` builds KernelSynth series in batches on the GPU;
  `SyntheticForecastingDataset` draws GP items from such a bank, so data
  loading no longer limits pretraining (about 200 ms to 60 ms per step).

### Changed
- Renamed the distribution and import package from `signalkit` to
  `unisignal`: the `signalkit` name on PyPI belongs to an unrelated project
  that also installs a top-level `signalkit` module. Environment variables
  are now `UNISIGNAL_NO_EXT` and `UNISIGNAL_FAST`.
- `PatchTSTForecasterConfig` takes `context_length`, like every other
  forecaster. All forecasters now share `context_length` /
  `prediction_length`.

### Deprecated
- `PatchTSTForecasterConfig(seq_length=...)`: use `context_length`. The
  alias still works (with a `DeprecationWarning`) and configs saved by older
  versions load without changes.

[Unreleased]: https://github.com/fnhirwa/unisignal/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/fnhirwa/unisignal/releases/tag/v0.1.0

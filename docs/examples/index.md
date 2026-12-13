# Example notebooks

Each notebook runs end to end on a laptop and can be
[downloaded from the repository](https://github.com/fnhirwa/unisignal/tree/main/examples/notebooks).
The test suite runs every notebook at reduced size (`UNISIGNAL_FAST=1`), so
the code stays in sync with the library.

| Notebook | Domain | What it shows |
|---|---|---|
| [Quickstart](notebooks/01_quickstart_classification.ipynb) | general | datasets and transforms, `SignalTrainer`, metrics, saving, `unisignal.pipeline` |
| [RF modulation recognition](notebooks/02_rf_modulation_recognition.ipynb) | RF | IQ data, channel impairments, `ComplexCNN`, accuracy vs SNR |
| [ECG preprocessing](notebooks/03_ecg_preprocessing.ipynb) | biomedical | zero-phase filtering, notch and baseline removal, multi-label `ECGResNet` |
| [Forecasting](notebooks/04_forecasting.ipynb) | general | `ModernTCN` vs `PatchTST` vs seasonal naive, kernel re-parameterization |
| [Source separation](notebooks/05_source_separation.ipynb) | audio | `Conv-TasNet`, PIT SI-SNR, SI-SNRi, variable-length inference |
| [MiniRocket](notebooks/06_minirocket.ipynb) | general | closed-form training in seconds, compiled vs torch backends |
| [Foundation models](notebooks/07_foundation_models.ipynb) | general | recurrent mixers, synthetic pretraining, zero-shot quantile forecasts, LoRA, streaming classification |

Run them locally:

```bash
pip install -e ".[dev,notebooks]"
jupyter lab examples/notebooks
```

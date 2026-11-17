# Installation

SignalKit requires Python 3.10+ and PyTorch 2.1+.

```bash
pip install signalkit            # from PyPI, once released
pip install -e ".[dev]"          # from a clone, with all extras and dev tools
```

The core install pulls in `torch`, `numpy`, `scipy` and `safetensors`.
Everything else is optional:

| Extra | Installs | Needed for |
|---|---|---|
| `train` | `accelerate` | `SignalTrainer` |
| `hub` | `huggingface-hub` | `push_to_hub`, loading Hub repo ids |
| `audio` | `soundfile` | non-WAV audio formats |
| `rf` | `h5py` | RadioML 2018 |
| `eval` | `scikit-learn` | parity tests only |
| `docs` | `mkdocs-material`, `mkdocstrings` | building this site |
| `dev` | all of the above + `pytest`, `ruff`, `Cython` | development |

!!! tip "GPU builds of PyTorch"
    Install the PyTorch build that matches your CUDA version first (see
    [pytorch.org](https://pytorch.org/get-started/locally/)), then install
    SignalKit. Pip will keep the existing `torch`.

## Compiled kernels

Wheels ship a Cython/OpenMP kernel for MiniRocket. Source installs build it
when a C compiler is available. If the build fails, installation still
succeeds and SignalKit uses the pure-PyTorch implementation instead.

```bash
python setup.py build_ext --inplace     # in a development checkout
SIGNALKIT_NO_EXT=1 pip install .        # skip the build on purpose
```

Check what is available:

```python
from signalkit._ext import HAS_MINIROCKET_EXT

print(HAS_MINIROCKET_EXT)
```

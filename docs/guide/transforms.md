# Transforms

Transforms are callables that take a tensor shaped `(..., time)` or a
`SignalData`. They run on whatever device the input is on, and they cache
constants such as filterbanks, windows, sinc kernels and DCT matrices per
device and dtype, so repeated calls do not rebuild them.

```python
import torch
from unisignal.transforms import MelSpectrogram, Normalize, TransformPipeline

pipe = TransformPipeline([Normalize("peak"), MelSpectrogram(sample_rate=16000, n_mels=64, to_db=True)])
spec = pipe(torch.randn(1, 16000))
print(spec.shape)          # (1, 64, frames)
print(pipe.describe())
```

## Catalogue

=== "Common"

    | Transform | Purpose |
    |---|---|
    | `Normalize(method)` | `zscore`, `minmax`, `peak` or `rms`, per channel |
    | `PadOrTrim(length)`, `CenterCrop`, `RandomCrop` | fix the length |
    | `Resample(target_sr)` | polyphase windowed-sinc resampling |
    | `Spectrogram`, `Frame` | change the representation |
    | `AddGaussianNoise(snr_range)` | noise at a random SNR |
    | `TimeMask`, `RandomGain`, `RandomTimeShift` | augmentation |
    | `Lambda(fn)`, `ToDtype` | utilities |

=== "Audio"

    | Transform | Purpose |
    |---|---|
    | `MelSpectrogram`, `MFCC`, `AmplitudeToDB` | features |
    | `FrequencyMask` | SpecAugment-style frequency masking |
    | `TimeStretch`, `PitchShift`, `SpeedPerturb` | augmentation (phase vocoder, resampling) |

=== "RF"

    | Transform | Purpose |
    |---|---|
    | `IQNormalize` | unit average power |
    | `AWGN(snr_range)` | complex white Gaussian noise |
    | `AddChannelImpairment` | IQ imbalance, Rayleigh/Rician fading, frequency and phase offset, AWGN |
    | `ComplexToReal(method)` / `RealToComplex` | `concat_iq`, `interleave`, `magnitude_phase` |

=== "Biomedical"

    | Transform | Purpose |
    |---|---|
    | `BandpassFilter`, `HighpassFilter`, `LowpassFilter`, `NotchFilter` | zero-phase Butterworth / notch filters |
    | `BaselineWanderRemoval` | median or high-pass baseline removal |
    | `ReferenceElectrode` | common-average, single-channel or bipolar re-referencing (EEG) |

    The IIR filters use scipy's `sosfiltfilt` on CPU and an equivalent FFT
    implementation on GPU, so a CUDA tensor is never copied back to the host.

## Sample rates

Transforms that depend on the sample rate take it as an argument, or read
it from `SignalData` metadata when the argument is omitted:

```python
import torch
from unisignal import SignalData, SignalMetadata
from unisignal.transforms import BandpassFilter

ecg = SignalData(torch.randn(12, 5000), metadata=SignalMetadata(sample_rate=500))
clean = BandpassFilter(0.5, 40.0)(ecg)                 # sample rate from metadata
same = BandpassFilter(0.5, 40.0, sample_rate=500)(ecg.tensor)
print(torch.allclose(clean.tensor, same))
```

## Randomness and composition

Random transforms take a probability `p`. `RandomApply` and `OneOf` compose
other transforms:

```python
from unisignal.transforms import AddGaussianNoise, OneOf, RandomApply, RandomGain, TimeMask

augment = RandomApply([OneOf([AddGaussianNoise(), RandomGain()]), TimeMask(max_mask_length=20)], p=0.8)
```

## Saving preprocessing

A pipeline serializes to JSON. Pass it to the trainer as `preprocessor=`
and it is saved next to every checkpoint. The
[inference pipeline](inference.md) loads it again automatically:

```python
from unisignal.transforms import BandpassFilter, Normalize, TransformPipeline

pipe = TransformPipeline([BandpassFilter(0.5, 40.0, sample_rate=500), Normalize("zscore")])
path = pipe.save("./preproc")                 # ./preproc/preprocessor.json
restored = TransformPipeline.load("./preproc")
print(restored)
```

Only registered transforms can be serialized; see
[Extending UniSignal](extending.md#custom-transforms).

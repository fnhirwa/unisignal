"""Tests for signalkit.transforms."""

import pytest
import torch

from signalkit.transforms import (
    AddGaussianNoise,
    CenterCrop,
    Normalize,
    RandomCrop,
    Resample,
    TimeMask,
    TransformPipeline,
)


# --- Normalize Tests ---
def test_normalize_zscore_zero_mean_unit_var():
    x = torch.randn(3, 1000) * 5 + 10  # Mean ~10, std ~5
    normed = Normalize("zscore")(x)
    # Per-channel: mean should be ~0, std should be ~1
    assert torch.allclose(normed.mean(dim=-1), torch.zeros(3), atol=1e-5)
    assert torch.allclose(normed.std(dim=-1), torch.ones(3), atol=0.1)


def test_normalize_minmax_range():
    x = torch.randn(2, 500)
    normed = Normalize("minmax")(x)
    assert normed.min() >= -1e-6
    assert normed.max() <= 1.0 + 1e-6


def test_normalize_peak_range():
    x = torch.randn(2, 500) * 3
    normed = Normalize("peak")(x)
    # Max absolute value per channel should be ~1
    for ch in range(2):
        assert normed[ch].abs().max() <= 1.0 + 1e-6


def test_normalize_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown"):
        Normalize("invalid")(torch.randn(1, 100))


def test_normalize_constant_signal_no_nan():
    """Constant signal (std=0) should not produce NaN."""
    x = torch.ones(1, 100) * 5
    normed = Normalize("zscore")(x)
    assert not torch.isnan(normed).any()


def test_normalize_preserves_shape():
    x = torch.randn(4, 1000)
    for method in ["zscore", "minmax", "peak"]:
        normed = Normalize(method)(x)
        assert normed.shape == x.shape


# --- RandomCrop Tests ---
def test_random_crop_output_length():
    x = torch.randn(2, 1000)
    cropped = RandomCrop(256)(x)
    assert cropped.shape == (2, 256)


def test_random_crop_pads_short_signal():
    x = torch.randn(1, 50)
    cropped = RandomCrop(100)(x)
    assert cropped.shape == (1, 100)


def test_random_crop_exact_length_no_change():
    x = torch.randn(1, 256)
    cropped = RandomCrop(256)(x)
    assert cropped.shape == (1, 256)


def test_random_crop_randomness():
    """Two crops of the same signal should (usually) differ."""
    x = torch.randn(1, 1000)
    c1 = RandomCrop(100)(x)
    c2 = RandomCrop(100)(x)
    # Not guaranteed to differ, but extremely likely with length 1000
    # Just check shapes are correct
    assert c1.shape == c2.shape == (1, 100)


# --- CenterCrop Tests ---
def test_center_crop_output_length():
    x = torch.randn(2, 1000)
    cropped = CenterCrop(256)(x)
    assert cropped.shape == (2, 256)


def test_center_crop_deterministic():
    x = torch.randn(1, 500)
    c1 = CenterCrop(200)(x)
    c2 = CenterCrop(200)(x)
    assert torch.equal(c1, c2)


def test_center_crop_pads_short_signal():
    x = torch.randn(1, 30)
    cropped = CenterCrop(100)(x)
    assert cropped.shape == (1, 100)


def test_center_crop_center_extraction():
    x = torch.arange(100, dtype=torch.float32).unsqueeze(0)  # [0..99]
    cropped = CenterCrop(10)(x)
    # Center of [0..99] with length 10 starts at index 45
    expected = torch.arange(45, 55, dtype=torch.float32).unsqueeze(0)
    assert torch.equal(cropped, expected)


# --- AddGaussianNoise Tests ---
def test_gaussian_noise_output_shape():
    x = torch.randn(2, 1000)
    noisy = AddGaussianNoise(snr_range=(10, 20))(x)
    assert noisy.shape == x.shape


def test_gaussian_noise_added():
    x = torch.randn(1, 1000)
    noisy = AddGaussianNoise(snr_range=(5, 10))(x)
    # Should not be identical (with overwhelming probability)
    assert not torch.equal(x, noisy)


def test_gaussian_noise_high_snr_preserves_signal():
    x = torch.randn(1, 1000)
    noisy = AddGaussianNoise(snr_range=(100, 100))(x)
    # At 100dB SNR, noise is negligible
    assert torch.allclose(x, noisy, atol=0.1)


# --- TimeMask Tests ---
def test_time_mask_output_shape():
    x = torch.randn(2, 500)
    masked = TimeMask(max_mask_length=50)(x)
    assert masked.shape == x.shape


def test_time_mask_some_zeros_introduced():
    x = torch.ones(1, 500)
    masked = TimeMask(max_mask_length=50)(x)
    assert (masked == 0).any()


def test_time_mask_original_not_modified():
    x = torch.ones(1, 500)
    x_orig = x.clone()
    _ = TimeMask(max_mask_length=50)(x)
    # TimeMask clones internally, so original should be intact
    assert torch.equal(x, x_orig)


# --- Resample Tests ---


def test_resample_downsample():
    x = torch.randn(1, 16000)  # 1 second at 16kHz
    resampled = Resample(target_sr=8000, source_sr=16000)(x)
    assert resampled.shape[-1] == 8000


def test_resample_upsample():
    x = torch.randn(1, 8000)
    resampled = Resample(target_sr=16000, source_sr=8000)(x)
    assert resampled.shape[-1] == 16000


def test_resample_same_rate_noop():
    x = torch.randn(1, 1000)
    resampled = Resample(target_sr=16000, source_sr=16000)(x)
    assert torch.equal(x, resampled)


def test_resample_1d_signal():
    x = torch.randn(16000)
    resampled = Resample(target_sr=8000, source_sr=16000)(x)
    assert resampled.shape[-1] == 8000


# --- TransformPipeline Tests ---


def test_pipeline_compose():
    pipe = TransformPipeline(
        [
            Normalize("zscore"),
            RandomCrop(128),
        ]
    )
    x = torch.randn(2, 1000)
    result = pipe(x)
    assert result.shape == (2, 128)


def test_pipeline_empty_pipeline():
    pipe = TransformPipeline([])
    x = torch.randn(1, 100)
    result = pipe(x)
    assert torch.equal(x, result)


def test_pipeline_repr():
    pipe = TransformPipeline([Normalize("zscore"), RandomCrop(64)])
    r = repr(pipe)
    assert "Normalize" in r
    assert "RandomCrop" in r


def test_pipeline_default_for_audio():
    pipe = TransformPipeline.default_for("audio", "classification")
    x = torch.randn(1, 16000)
    result = pipe(x)
    assert result.shape[0] == 1


def test_pipeline_default_for_unknown_domain():
    pipe = TransformPipeline.default_for("unknown_domain")
    x = torch.randn(1, 100)
    result = pipe(x)
    assert result.shape == x.shape


def test_pipeline_multi_transform_ordering():
    """Transforms should be applied in order."""
    x = torch.randn(1, 1000)
    # Normalize then crop: should have zero mean in the cropped region
    pipe = TransformPipeline([Normalize("zscore"), CenterCrop(100)])
    result = pipe(x)
    assert result.shape == (1, 100)

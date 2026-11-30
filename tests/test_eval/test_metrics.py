"""Tests for unisignal.evaluation.metrics."""

import pytest
import torch

from unisignal.evaluation.metrics import accuracy, f1_macro, mae, mse, si_snr, snr


def test_accuracy_perfect_predictions():
    preds = torch.tensor([0, 1, 2, 3, 4])
    refs = torch.tensor([0, 1, 2, 3, 4])
    assert accuracy(preds, refs) == 1.0


def test_accuracy_all_wrong():
    preds = torch.tensor([1, 2, 3, 4, 0])
    refs = torch.tensor([0, 1, 2, 3, 4])
    assert accuracy(preds, refs) == 0.0


def test_accuracy_half_correct():
    preds = torch.tensor([0, 1, 0, 1])
    refs = torch.tensor([0, 1, 1, 0])
    assert accuracy(preds, refs) == pytest.approx(0.5)


def test_accuracy_single_sample():
    assert accuracy(torch.tensor([3]), torch.tensor([3])) == 1.0
    assert accuracy(torch.tensor([3]), torch.tensor([0])) == 0.0


def test_f1_macro_perfect_predictions():
    preds = torch.tensor([0, 0, 1, 1, 2, 2])
    refs = torch.tensor([0, 0, 1, 1, 2, 2])
    assert f1_macro(preds, refs) == pytest.approx(1.0, abs=1e-6)


def test_f1_macro_all_wrong():
    preds = torch.tensor([1, 1, 2, 2, 0, 0])
    refs = torch.tensor([0, 0, 1, 1, 2, 2])
    assert f1_macro(preds, refs) == pytest.approx(0.0, abs=1e-6)


def test_f1_macro_partial_correct():
    preds = torch.tensor([0, 0, 1, 1])
    refs = torch.tensor([0, 1, 1, 0])
    f1 = f1_macro(preds, refs)
    assert 0 < f1 < 1


def test_f1_macro_binary_case():
    preds = torch.tensor([1, 1, 0, 0, 1, 0])
    refs = torch.tensor([1, 0, 0, 0, 1, 1])
    f1 = f1_macro(preds, refs)
    # Manually: class 0: tp=2, fp=1, fn=1 -> P=2/3, R=2/3, F1=2/3
    #           class 1: tp=2, fp=1, fn=1 -> P=2/3, R=2/3, F1=2/3
    assert f1 == pytest.approx(2 / 3, abs=1e-5)


def test_mse_identical_signals():
    x = torch.randn(10)
    assert mse(x, x) == pytest.approx(0.0, abs=1e-7)


def test_mse_known_value():
    preds = torch.tensor([1.0, 2.0, 3.0])
    refs = torch.tensor([1.0, 2.0, 4.0])
    # MSE = (0 + 0 + 1) / 3
    assert mse(preds, refs) == pytest.approx(1 / 3, abs=1e-6)


def test_mse_symmetric():
    a = torch.randn(100)
    b = torch.randn(100)
    assert mse(a, b) == pytest.approx(mse(b, a), abs=1e-6)


def test_mae_identical_signals():
    x = torch.randn(10)
    assert mae(x, x) == pytest.approx(0.0, abs=1e-7)


def test_mae_known_value():
    preds = torch.tensor([1.0, 2.0, 3.0])
    refs = torch.tensor([1.0, 2.0, 5.0])
    # MAE = (0 + 0 + 2) / 3
    assert mae(preds, refs) == pytest.approx(2 / 3, abs=1e-6)


def test_mae_non_negative():
    a = torch.randn(100)
    b = torch.randn(100)
    assert mae(a, b) >= 0


def test_si_snr_identical_signals():
    x = torch.randn(1, 1000)
    val = si_snr(x, x)
    # SI-SNR of identical signals should be very high
    assert val > 50


def test_si_snr_orthogonal_signals():
    ref = torch.randn(1, 1000)
    est = torch.randn(1, 1000)  # Independent noise
    val = si_snr(est, ref)
    # Should be low (possibly negative)
    assert val < 20


def test_si_snr_scaled_signal():
    ref = torch.randn(1, 1000)
    est = ref * 2.0  # Scaled version
    val = si_snr(est, ref)
    # Scale-invariant: should be very high
    assert val > 50


def test_si_snr_output_is_float():
    ref = torch.randn(1, 500)
    est = torch.randn(1, 500)
    val = si_snr(est, ref)
    assert isinstance(val, float)


def test_snr_identical_signals_high_snr():
    clean = torch.randn(1, 1000)
    val = snr(clean, clean)
    assert val > 50


def test_snr_noisy_signal_lower_snr():
    clean = torch.randn(1, 1000)
    noise = torch.randn(1, 1000) * 0.1
    enhanced = clean + noise
    val = snr(enhanced, clean)
    # Should be positive but finite
    assert 0 < val < 100


def test_snr_output_is_float():
    a = torch.randn(1, 500)
    b = torch.randn(1, 500)
    assert isinstance(snr(a, b), float)

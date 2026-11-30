"""Tests for unisignal.core.registry."""

import pytest
import torch.nn as nn

from unisignal.core.registry import MODEL_REGISTRY, Registry


@pytest.fixture
def reg():
    """Provides a fresh registry for each test."""
    return Registry("test_model")


def test_register_and_get(reg):
    @reg.register(name="dummy", domains=["audio"], tasks=["classification"])
    class DummyModel(nn.Module):
        pass

    assert "dummy" in reg
    assert reg.get("dummy") is DummyModel


def test_get_nonexistent_raises(reg):
    with pytest.raises(KeyError, match="not found"):
        reg.get("nonexistent")


def test_duplicate_registration_raises(reg):
    @reg.register(name="dup")
    class First(nn.Module):
        pass

    with pytest.raises(ValueError, match="already registered"):

        @reg.register(name="dup")
        class Second(nn.Module):
            pass


def test_list_all(reg):
    @reg.register(name="a", domains=["audio"])
    class A(nn.Module):
        pass

    @reg.register(name="b", domains=["rf"])
    class B(nn.Module):
        pass

    assert reg.list() == ["a", "b"]


def test_list_filter_by_domain(reg):
    @reg.register(name="audio_model", domains=["audio"])
    class AM(nn.Module):
        pass

    @reg.register(name="rf_model", domains=["rf"])
    class RM(nn.Module):
        pass

    @reg.register(name="both_model", domains=["audio", "rf"])
    class BM(nn.Module):
        pass

    assert reg.list(domain="audio") == ["audio_model", "both_model"]
    assert reg.list(domain="rf") == ["both_model", "rf_model"]


def test_list_filter_by_task(reg):
    @reg.register(name="cls", tasks=["classification"])
    class C(nn.Module):
        pass

    @reg.register(name="sep", tasks=["separation"])
    class S(nn.Module):
        pass

    assert reg.list(task="classification") == ["cls"]
    assert reg.list(task="separation") == ["sep"]


def test_list_filter_domain_and_task(reg):
    @reg.register(name="x", domains=["audio"], tasks=["classification"])
    class X(nn.Module):
        pass

    @reg.register(name="y", domains=["audio"], tasks=["separation"])
    class Y(nn.Module):
        pass

    assert reg.list(domain="audio", task="separation") == ["y"]


def test_registry_entry_attached_to_class(reg):
    @reg.register(name="tagged", domains=["biomedical"], paper="https://arxiv.org/test")
    class Tagged(nn.Module):
        pass

    entry = Tagged._registry_entry
    assert entry.name == "tagged"
    assert entry.domains == ["biomedical"]
    assert entry.paper == "https://arxiv.org/test"


def test_get_entry(reg):
    @reg.register(name="entry_test", domains=["general"])
    class ET(nn.Module):
        pass

    entry = reg.get_entry("entry_test")
    assert entry.cls is ET


def test_len(reg):
    assert len(reg) == 0

    @reg.register(name="m1")
    class M1(nn.Module):
        pass

    assert len(reg) == 1


def test_all_domain_wildcard(reg):
    @reg.register(name="universal", domains=["all"])
    class U(nn.Module):
        pass

    assert reg.list(domain="audio") == ["universal"]
    assert reg.list(domain="rf") == ["universal"]


# --- Global Model Registry Tests ---
def test_inception_time_registered():
    assert "inception_time" in MODEL_REGISTRY


def test_resnet1d_registered():
    assert "resnet1d" in MODEL_REGISTRY


def test_tcn_registered():
    assert "tcn" in MODEL_REGISTRY


def test_patch_tst_registered():
    assert "patch_tst" in MODEL_REGISTRY


def test_all_general_models_support_audio():
    audio_models = MODEL_REGISTRY.list(domain="audio")
    for name in ["inception_time", "resnet1d", "tcn", "patch_tst"]:
        assert name in audio_models, f"{name} should support audio domain"


def test_all_general_models_support_classification():
    cls_models = MODEL_REGISTRY.list(task="classification")
    for name in ["inception_time", "resnet1d", "tcn", "patch_tst"]:
        assert name in cls_models

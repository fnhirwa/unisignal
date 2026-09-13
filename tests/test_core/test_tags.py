"""Tests for signalkit.core.tags."""

import pytest
import torch.nn as nn

from signalkit.core.signal import SignalMetadata
from signalkit.core.tags import (
    TagMixin,
    check_compatibility,
    filter_by_tags,
    is_compatible,
    validate_tags,
)


class Parent(TagMixin):
    _tags = {"task": "classification", "input_type": "real", "multichannel": True}


class Child(Parent):
    _tags = {"input_type": "complex"}


class GrandChild(Child):
    _tags = {"variable_length": True}


class ModuleWithTags(nn.Module, TagMixin):
    _tags = {"causal": False}


def test_class_tags_inherit_and_override():
    tags = GrandChild.get_class_tags()
    assert tags["task"] == "classification"
    assert tags["input_type"] == "complex"
    assert tags["variable_length"] is True


def test_parent_unaffected_by_child_override():
    assert Parent.get_class_tag("input_type") == "real"


def test_get_class_tag_default():
    assert Parent.get_class_tag("missing", 7) == 7


def test_instance_set_tags_overrides_only_instance():
    a, b = Child(), Child()
    a.set_tags(multichannel=False)
    assert a.get_tag("multichannel") is False
    assert b.get_tag("multichannel") is True


def test_set_tags_on_nn_module():
    m = ModuleWithTags()
    m.set_tags(causal=True)
    assert m.get_tag("causal") is True
    # Must not register as a submodule/parameter
    assert list(m.parameters()) == []


def test_set_tags_validates():
    with pytest.raises(ValueError):
        Parent().set_tags(input_type="bogus")
    with pytest.raises(TypeError):
        Parent().set_tags(multichannel="yes")


def test_validate_tags_domains():
    validate_tags({"domains": ["audio", "rf"]})
    with pytest.raises(ValueError):
        validate_tags({"domains": ["seismic"]})


def test_validate_tags_unknown_tag_allowed():
    validate_tags({"my_custom_flag": object()})


def test_compat_complex_data_real_model():
    meta = SignalMetadata(is_complex=True)
    issues = check_compatibility(Parent, meta)
    assert any("complex" in i for i in issues)


def test_compat_real_data_complex_model():
    assert not is_compatible(Child, SignalMetadata(is_complex=False))


def test_compat_multichannel():
    tags = {"multichannel": False}
    assert not is_compatible(tags, SignalMetadata(num_channels=12))
    assert is_compatible(tags, SignalMetadata(num_channels=1))


def test_compat_domain():
    tags = {"domains": ["audio"]}
    assert not is_compatible(tags, SignalMetadata(domain="rf"))
    assert is_compatible({"domains": ["all"]}, SignalMetadata(domain="rf"))


def test_compat_variable_length_dataset():
    model = {"variable_length": False}
    assert not is_compatible(model, {"signal_length": None})
    assert is_compatible(model, {"signal_length": 1024})


def test_compat_task_mismatch():
    model = {"task": "classification"}
    assert not is_compatible(model, {"task": "forecasting"})
    assert is_compatible(
        {"task": "classification", "tasks": ["forecasting"]}, {"task": "forecasting"}
    )


def test_filter_by_tags():
    items = [Parent, Child, GrandChild]
    assert filter_by_tags(items, input_type="complex") == [Child, GrandChild]
    assert filter_by_tags(items, variable_length=True) == [GrandChild]

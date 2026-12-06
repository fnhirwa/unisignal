"""LoRA and freezing utilities."""

import pytest
import torch
import torch.nn as nn

from unisignal.foundation import (
    LoRALinear,
    apply_lora,
    count_parameters,
    freeze_backbone,
    load_lora_state_dict,
    lora_state_dict,
    merge_lora,
)


def _net():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(8, 16),
        nn.ReLU(),
        nn.Sequential(nn.Linear(16, 16), nn.ReLU()),
        nn.Linear(16, 3),
    )


def test_lora_starts_as_identity_and_merges_exactly():
    net = _net()
    x = torch.randn(5, 8)
    ref = net(x)
    names = apply_lora(net, targets=["0", "2.*"], rank=4)
    assert names == ["0", "2.0"]
    assert torch.allclose(net(x), ref)  # B = 0 at init
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.normal_()
    adapted = net(x)
    assert not torch.allclose(adapted, ref)
    merge_lora(net)
    assert not any(isinstance(m, LoRALinear) for m in net.modules())
    assert torch.allclose(net(x), adapted, atol=1e-5)


def test_only_adapters_and_listed_modules_train():
    net = _net()
    apply_lora(net, targets=["*"], rank=2, trainable=["3"])
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert trainable == {"0.lora_a", "0.lora_b", "2.0.lora_a", "2.0.lora_b", "3.weight", "3.bias"}
    net(torch.randn(4, 8)).sum().backward()
    assert net[0].base.weight.grad is None


def test_apply_twice_does_not_wrap_adapter_bases():
    net = _net()
    apply_lora(net, targets=["0"])
    second = apply_lora(net, targets=["*"])
    assert "0.base" not in second and "0" not in second
    assert net[0].lora_a.requires_grad  # earlier adapters stay trainable
    with pytest.raises(ValueError, match="match"):
        apply_lora(_net(), targets=["nothing"])


def test_lora_state_round_trip():
    a, b = _net(), _net()
    apply_lora(a, targets=["0"])
    apply_lora(b, targets=["0"])
    with torch.no_grad():
        a[0].lora_b.fill_(0.5)
    load_lora_state_dict(b, lora_state_dict(a))
    x = torch.randn(3, 8)
    assert torch.allclose(a(x), b(x))
    with pytest.raises(KeyError):
        load_lora_state_dict(b, {"nope": torch.zeros(1)})


def test_freeze_backbone_counts():
    net = _net()
    n = freeze_backbone(net, ["3"])
    assert n == 16 * 3 + 3 == count_parameters(net, trainable_only=True)
    assert count_parameters(net) > n

"""InceptionTime: Finding AlexNet for Time Series Classification.

Reference: Fawaz et al. (2020), Data Mining and Knowledge Discovery.
Paper: https://arxiv.org/abs/1909.04939

InceptionTime is an ensemble of Inception Networks with residual connections.
Each Inception module applies multiple filters of different kernel sizes in
parallel, enabling multi-scale feature extraction. This is the strongest
CNN baseline for 1D signal classification across domains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import ClassificationConfig
from signalkit.core.registry import register_model
from signalkit.nn.layers import masked_mean


@dataclass
class InceptionTimeConfig(ClassificationConfig):
    model_type = "inception_time"

    in_channels: int = 1
    num_classes: int = 10
    depth: int = 6  # Number of Inception modules
    num_filters: int = 32  # Filters per branch in each module
    kernel_sizes: list[int] = field(default_factory=lambda: [39, 19, 9])
    use_bottleneck: bool = True
    bottleneck_channels: int = 32
    use_residual: bool = True
    ensemble_size: int = 5  # Members in InceptionTimeEnsemble

    def validate(self) -> None:
        super().validate()
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if not self.kernel_sizes or any(k < 1 for k in self.kernel_sizes):
            raise ValueError("kernel_sizes must be a non-empty list of positive ints")
        if self.ensemble_size < 1:
            raise ValueError("ensemble_size must be >= 1")


@dataclass
class InceptionTimeEnsembleConfig(InceptionTimeConfig):
    model_type = "inception_time_ensemble"


class InceptionModule(nn.Module):
    """Single Inception module with multi-scale convolutions."""

    def __init__(
        self,
        in_channels: int,
        num_filters: int,
        kernel_sizes: list[int],
        use_bottleneck: bool = True,
        bottleneck_channels: int = 32,
    ):
        super().__init__()
        # A bottleneck on a 1-channel input only adds parameters.
        self.use_bottleneck = use_bottleneck and in_channels > 1
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            conv_in_channels = bottleneck_channels
        else:
            conv_in_channels = in_channels

        # 'same' padding keeps the length for odd *and* even kernels
        # (the paper's defaults are 40/20/10).
        self.convolutions = nn.ModuleList(
            nn.Conv1d(conv_in_channels, num_filters, kernel_size=ks, padding="same", bias=False)
            for ks in kernel_sizes
        )
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.maxpool_conv = nn.Conv1d(in_channels, num_filters, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(num_filters * (len(kernel_sizes) + 1))

    @property
    def out_channels(self) -> int:
        return self.bn.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_b = self.bottleneck(x) if self.use_bottleneck else x
        branches = [conv(x_b) for conv in self.convolutions]
        branches.append(self.maxpool_conv(self.maxpool(x)))
        return F.relu(self.bn(torch.cat(branches, dim=1)))


class InceptionBlock(nn.Module):
    """Stack of Inception modules with a residual shortcut every 3 modules."""

    def __init__(
        self,
        in_channels: int,
        num_filters: int,
        kernel_sizes: list[int],
        depth: int = 6,
        use_bottleneck: bool = True,
        bottleneck_channels: int = 32,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.depth = depth

        self.modules_list = nn.ModuleList()
        current = in_channels
        for _ in range(depth):
            module = InceptionModule(
                current, num_filters, kernel_sizes, use_bottleneck, bottleneck_channels
            )
            self.modules_list.append(module)
            current = module.out_channels

        if use_residual:
            self.residual_convs = nn.ModuleDict()
            self.residual_bns = nn.ModuleDict()
            res_in = in_channels
            for i in range(depth):
                if (i + 1) % 3 == 0:
                    res_out = self.modules_list[i].out_channels
                    self.residual_convs[str(i)] = nn.Conv1d(res_in, res_out, 1, bias=False)
                    self.residual_bns[str(i)] = nn.BatchNorm1d(res_out)
                    res_in = res_out

        self.out_channels = current

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        for i, module in enumerate(self.modules_list):
            x = module(x)
            if self.use_residual and (i + 1) % 3 == 0:
                key = str(i)
                res = self.residual_bns[key](self.residual_convs[key](residual))
                x = F.relu(x + res)
                residual = x
        return x


@register_model(
    name="inception_time",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1909.04939",
)
class InceptionTime(BaseSignalClassifier):
    """InceptionTime classifier (single network).

    See `InceptionTimeEnsemble` for the full ensemble from the paper.
    """

    config_class = InceptionTimeConfig
    _tags = {"variable_length": True}

    def __init__(self, config: InceptionTimeConfig):
        super().__init__(config)
        self.backbone = InceptionBlock(
            in_channels=config.in_channels,
            num_filters=config.num_filters,
            kernel_sizes=config.kernel_sizes,
            depth=config.depth,
            use_bottleneck=config.use_bottleneck,
            bottleneck_channels=config.bottleneck_channels,
            use_residual=config.use_residual,
        )
        self.classifier = nn.Linear(self.backbone.out_channels, config.num_classes)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.backbone(signal)
        return self.classifier(masked_mean(x, attention_mask))


@register_model(
    name="inception_time_ensemble",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1909.04939",
)
class InceptionTimeEnsemble(BaseSignalClassifier):
    """Ensemble of ``config.ensemble_size`` independently initialised networks.

    Training minimises the *sum* of member losses, so each member gets the
    same gradients it would receive if trained alone. Inference averages
    member probabilities; ``logits`` are the log of that average so that
    softmax(logits) is the ensemble probability.
    """

    config_class = InceptionTimeEnsembleConfig
    _tags = {"variable_length": True}

    def __init__(self, config: InceptionTimeConfig):
        super().__init__(config)
        self.members = nn.ModuleList(InceptionTime(config) for _ in range(config.ensemble_size))

    def _member_logits(self, signal, attention_mask=None) -> torch.Tensor:
        # (ensemble, batch, classes)
        return torch.stack([m._forward_features(signal, attention_mask) for m in self.members])

    @staticmethod
    def _combine(member_logits: torch.Tensor, multi_label: bool) -> torch.Tensor:
        if multi_label:
            p = torch.sigmoid(member_logits).mean(0).clamp(1e-7, 1 - 1e-7)
            return torch.log(p) - torch.log1p(-p)  # logit of mean prob
        k = member_logits.shape[0]
        return torch.logsumexp(F.log_softmax(member_logits, dim=-1), dim=0) - torch.log(
            torch.tensor(float(k), device=member_logits.device)
        )

    def _forward_features(self, signal, attention_mask=None) -> torch.Tensor:
        return self._combine(self._member_logits(signal, attention_mask), self.is_multi_label)

    def forward(self, signal, labels=None, attention_mask=None, **kwargs):
        member_logits = self._member_logits(signal, attention_mask)
        logits = self._combine(member_logits, self.is_multi_label)
        loss = None
        if labels is not None:
            loss = sum(self.compute_loss(ml, labels) for ml in member_logits)
        return {"loss": loss, "logits": logits}

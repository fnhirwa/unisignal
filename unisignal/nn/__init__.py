"""Optimized neural network building blocks shared by UniSignal models."""

from unisignal.nn.attention import (
    FeedForward,
    MultiHeadSelfAttention,
    TransformerEncoder,
    TransformerEncoderLayer,
    make_norm,
)
from unisignal.nn.layers import (
    CausalConv1d,
    ConvNormAct1d,
    MaskedGlobalAvgPool1d,
    RevIN,
    SqueezeExcitation1d,
    masked_mean,
    resize_mask,
    sinusoidal_positions,
)

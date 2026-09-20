"""Optimized neural network building blocks shared by SignalKit models."""

from signalkit.nn.attention import (
    FeedForward,
    MultiHeadSelfAttention,
    TransformerEncoder,
    TransformerEncoderLayer,
    make_norm,
)
from signalkit.nn.layers import (
    CausalConv1d,
    ConvNormAct1d,
    MaskedGlobalAvgPool1d,
    RevIN,
    SqueezeExcitation1d,
    masked_mean,
    resize_mask,
    sinusoidal_positions,
)

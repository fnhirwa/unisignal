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
from unisignal.nn.losses import pinball, quantile_loss
from unisignal.nn.recurrent import (
    MIXERS,
    MLSTM,
    RGLRU,
    SLSTM,
    Mamba2,
    MinGRU,
    MultiHeadNorm,
    RecurrentBlock,
    RecurrentMixer,
    RecurrentStack,
    RMSNorm,
    ShortConv,
    SwiGLU,
    detach_state,
    make_mixer,
)
from unisignal.nn.scan import chunked_gla, gla_step, linear_scan

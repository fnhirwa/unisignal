"""UniSignal: A Unified Deep Learning Library for Signal Processing."""

__version__ = "0.1.0a0"

from unisignal.core.config import BaseConfig
from unisignal.core.registry import register_dataset, register_metric, register_model
from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.inference import SignalPipeline, pipeline

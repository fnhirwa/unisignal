"""SignalKit: A Unified Deep Learning Library for Signal Processing."""

__version__ = "0.1.0a0"

from signalkit.core.config import BaseConfig
from signalkit.core.registry import register_dataset, register_metric, register_model
from signalkit.core.signal import SignalData, SignalMetadata
from signalkit.inference import SignalPipeline, pipeline

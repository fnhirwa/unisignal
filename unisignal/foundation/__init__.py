"""Foundation-model layer: zero-shot interface, adaptation, checkpoints, pretraining data.

* `FoundationForecasterMixin` / `ForecastOutput` - ``model.forecast(context,
  horizon)`` on raw, ragged, NaN-containing series with quantile outputs.
* `apply_lora`, `merge_lora`, `freeze_backbone` - parameter-efficient
  fine-tuning of pretrained models.
* `PretrainedSpec`, `register_pretrained`, `load_pretrained` - named
  checkpoints with license gating and checksum verification.

The pretrainable model itself is
`unisignal.models.PatchRecurrentForecaster` (TiRex-style xLSTM forecaster).
"""

from unisignal.foundation.adapt import (
    LoRALinear,
    apply_lora,
    count_parameters,
    freeze_backbone,
    load_lora_state_dict,
    lora_state_dict,
    merge_lora,
)
from unisignal.foundation.base import (
    ForecastOutput,
    FoundationForecasterMixin,
    interpolate_quantiles,
    pack_series,
)
from unisignal.foundation.pretrained import (
    LicenseNotAcceptedError,
    PretrainedSpec,
    accept_license,
    get_spec,
    list_pretrained,
    load_pretrained,
    register_pretrained,
)

__all__ = [
    "ForecastOutput",
    "FoundationForecasterMixin",
    "LicenseNotAcceptedError",
    "LoRALinear",
    "PretrainedSpec",
    "accept_license",
    "apply_lora",
    "count_parameters",
    "freeze_backbone",
    "get_spec",
    "interpolate_quantiles",
    "list_pretrained",
    "load_lora_state_dict",
    "load_pretrained",
    "lora_state_dict",
    "merge_lora",
    "pack_series",
    "register_pretrained",
]

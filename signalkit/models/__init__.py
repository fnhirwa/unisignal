"""Model zoo. Importing this package registers every built-in model."""

from signalkit.models.auto import AutoModel, create, get, get_config_class, list_models
from signalkit.models.general.inception_time import InceptionTime, InceptionTimeConfig
from signalkit.models.general.patch_tst import PatchTST, PatchTSTConfig
from signalkit.models.general.resnet1d import ResNet1D, ResNet1DConfig
from signalkit.models.general.tcn import TCN, TCNConfig

# `signalkit.models.list(...)` as in the design doc. Defined after imports so the
# builtin `list` is shadowed only on the package namespace.
list = list_models  # noqa: A001

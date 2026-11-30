"""Model zoo. Importing this package registers every built-in model."""

from unisignal.models.audio import *
from unisignal.models.auto import AutoModel, create, get, get_config_class, list_models
from unisignal.models.biomed import *
from unisignal.models.general import *
from unisignal.models.rf import *

# `unisignal.models.list(...)` as in the design doc. Defined after imports so the
# builtin `list` is shadowed only on the package namespace.
list = list_models  # noqa: A001

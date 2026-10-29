"""Model zoo. Importing this package registers every built-in model."""

from signalkit.models.audio import *
from signalkit.models.auto import AutoModel, create, get, get_config_class, list_models
from signalkit.models.biomed import *
from signalkit.models.general import *
from signalkit.models.rf import *

# `signalkit.models.list(...)` as in the design doc. Defined after imports so the
# builtin `list` is shadowed only on the package namespace.
list = list_models  # noqa: A001

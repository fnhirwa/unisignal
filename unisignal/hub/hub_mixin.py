"""Save / load / share models in the Hugging Face Hub layout.

A saved model directory contains::

    config.json          # model config, incl. "model_type"
    model.safetensors    # weights (or pytorch_model.bin without safetensors)
    README.md            # auto-generated model card (optional)

`from_pretrained` accepts a local directory or a Hub repo id. Hub access is
only attempted for paths that do not exist locally, and requires the
optional ``huggingface_hub`` dependency.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import torch

from unisignal.core.config import CONFIG_NAME, BaseConfig
from unisignal.core.imports import is_module_available

logger = logging.getLogger(__name__)

SAFE_WEIGHTS_NAME = "model.safetensors"
WEIGHTS_NAME = "pytorch_model.bin"


def resolve_pretrained_dir(
    path_or_repo: Union[str, Path],
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Return a local directory for a path or Hub repo id."""
    local = Path(path_or_repo)
    if local.is_dir():
        return local
    if not is_module_available("huggingface_hub"):
        raise FileNotFoundError(
            f"'{path_or_repo}' is not a local directory and huggingface_hub is not "
            "installed to download it (pip install unisignal[hub])."
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=str(path_or_repo),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            allow_patterns=[CONFIG_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_NAME, "README.md"],
        )
    )


def save_state_dict(
    state_dict: dict[str, torch.Tensor], directory: Path, safe: bool = True
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if safe and is_module_available("safetensors"):
        from safetensors.torch import save_file

        # safetensors refuses shared/non-contiguous storage; detach + clone is cheap
        # relative to IO and guarantees a valid file.
        tensors = {k: v.detach().contiguous().clone() for k, v in state_dict.items()}
        out = directory / SAFE_WEIGHTS_NAME
        save_file(tensors, str(out), metadata={"format": "pt"})
        return out
    out = directory / WEIGHTS_NAME
    torch.save(state_dict, out)
    return out


def load_state_dict(directory: Path, map_location: Union[str, torch.device] = "cpu") -> dict:
    safe = directory / SAFE_WEIGHTS_NAME
    if safe.exists():
        from safetensors.torch import load_file

        return load_file(str(safe), device=str(map_location))
    legacy = directory / WEIGHTS_NAME
    if legacy.exists():
        return torch.load(legacy, map_location=map_location, weights_only=True)
    raise FileNotFoundError(f"No weights ({SAFE_WEIGHTS_NAME} / {WEIGHTS_NAME}) in {directory}")


class HubMixin:
    """Adds `save_pretrained`, `from_pretrained` and `push_to_hub` to a model.

    The host class must be an ``nn.Module`` with a ``config`` attribute and a
    ``config_class`` class attribute, constructed as ``cls(config)``.
    """

    config_class: type[BaseConfig] = BaseConfig

    def save_pretrained(
        self,
        save_directory: Union[str, Path],
        safe_serialization: bool = True,
        model_card: bool = True,
        model_card_kwargs: Optional[dict[str, Any]] = None,
    ) -> Path:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(directory)
        save_state_dict(self.state_dict(), directory, safe=safe_serialization)
        if model_card:
            from unisignal.hub.model_card import generate_model_card

            card = generate_model_card(self, **(model_card_kwargs or {}))
            (directory / "README.md").write_text(card, encoding="utf-8")
        return directory

    @classmethod
    def from_pretrained(
        cls,
        pretrained: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
        strict: bool = True,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        token: Optional[str] = None,
        **config_overrides: Any,
    ):
        directory = resolve_pretrained_dir(pretrained, revision, cache_dir, token)
        config = cls.config_class.from_pretrained(directory)
        if config_overrides:
            config = config.update(**config_overrides)
        model = cls(config)
        state = load_state_dict(directory, map_location=map_location)
        missing, unexpected = model.load_state_dict(state, strict=strict)
        if missing or unexpected:
            logger.warning("Missing keys: %s; unexpected keys: %s", missing, unexpected)
        return model.to(map_location)

    def push_to_hub(
        self,
        repo_id: str,
        private: bool = False,
        token: Optional[str] = None,
        commit_message: str = "Upload UniSignal model",
        model_card_kwargs: Optional[dict[str, Any]] = None,
    ) -> str:
        if not is_module_available("huggingface_hub"):
            raise ImportError("push_to_hub requires huggingface_hub (pip install unisignal[hub])")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            self.save_pretrained(tmp, model_card_kwargs=model_card_kwargs)
            info = api.upload_folder(
                repo_id=repo_id, folder_path=tmp, commit_message=commit_message
            )
        return str(getattr(info, "commit_url", info))

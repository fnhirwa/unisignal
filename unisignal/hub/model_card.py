"""Auto-generated model cards (README.md with HF Hub YAML front matter)."""

from __future__ import annotations

import json
from typing import Any, Optional


def _fmt_params(n: int) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f}{unit}"
    return str(n)


def generate_model_card(
    model: Any,
    dataset: Optional[str] = None,
    metrics: Optional[dict[str, float]] = None,
    transforms: Optional[Any] = None,
    signal_metadata: Optional[Any] = None,
    description: Optional[str] = None,
) -> str:
    """Render a markdown model card for ``model``."""
    name = type(model).__name__
    entry = getattr(model, "_registry_entry", None)
    tags = model.get_tags() if hasattr(model, "get_tags") else {}
    config = model.config.to_dict() if hasattr(model, "config") else {}
    n_params = sum(p.numel() for p in model.parameters())

    domains = list(getattr(entry, "domains", None) or tags.get("domains") or ["general"])
    tasks = list(getattr(entry, "tasks", None) or [tags.get("task", "classification")])

    front = ["---", "library_name: unisignal", "tags:", "- unisignal", "- signal-processing"]
    front += [f"- {d}" for d in domains if d != "all"]
    front += [f"- {t}" for t in tasks]
    if dataset:
        front += ["datasets:", f"- {dataset}"]
    front.append("---")

    lines = front + ["", f"# {name}", ""]
    if description:
        lines += [description, ""]
    lines += [
        f"- **Architecture:** `{name}` ({_fmt_params(n_params)} parameters)",
        f"- **Tasks:** {', '.join(tasks)}",
        f"- **Domains:** {', '.join(domains)}",
    ]
    if entry is not None and entry.paper:
        lines.append(f"- **Paper:** {entry.paper}")
    if dataset:
        lines.append(f"- **Training data:** {dataset}")
    lines.append("")

    if metrics:
        lines += ["## Evaluation", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v:.4f} |" for k, v in metrics.items()]
        lines.append("")

    if transforms is not None:
        lines += ["## Preprocessing", "", f"```\n{transforms!r}\n```", ""]

    if signal_metadata is not None:
        meta = {
            k: v
            for k, v in vars(signal_metadata).items()
            if v not in (None, {}, []) and not k.startswith("_")
        }
        lines += ["## Signal representation", "", "```json", json.dumps(meta, indent=2), "```", ""]

    if tags:
        shown = {k: v for k, v in tags.items() if isinstance(v, (str, bool, int, float, list))}
        lines += ["## Capability tags", "", "```json", json.dumps(shown, indent=2), "```", ""]

    lines += [
        "## Configuration",
        "",
        "```json",
        json.dumps(config, indent=2, sort_keys=True),
        "```",
        "",
        "## Usage",
        "",
        "```python",
        "from unisignal.models import AutoModel",
        "",
        'model = AutoModel.from_pretrained("<repo_or_path>")',
        "```",
        "",
    ]
    return "\n".join(lines)

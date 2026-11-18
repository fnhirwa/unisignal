"""Execute the code in the documentation and example notebooks.

Every ```python block of a docs page runs, in order, in one namespace per page
inside a temporary directory. Blocks fenced as ```py are illustrative only
(downloads, Hub uploads) and are skipped.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted((ROOT / "docs").rglob("*.md"))
NOTEBOOKS = sorted((ROOT / "examples" / "notebooks").glob("*.ipynb"))
FENCE = re.compile(r"^(?P<indent>[ \t]*)```python[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.M | re.S)


def python_blocks(text: str) -> list[str]:
    blocks = []
    for m in FENCE.finditer(text):
        indent = m.group("indent")
        lines = m.group("body").splitlines()
        blocks.append("\n".join(line[len(indent) :] for line in lines))
    return blocks


def test_fence_parser():
    text = "x\n```python\na = 1\n```\n```py\nskip\n```\n    ```python\n    b = 2\n    ```\n"
    assert python_blocks(text) == ["a = 1", "b = 2"]


@pytest.mark.slow
@pytest.mark.parametrize("page", DOCS, ids=lambda p: str(p.relative_to(ROOT / "docs")))
def test_docs_page_runs(page, tmp_path, monkeypatch):
    blocks = python_blocks(page.read_text(encoding="utf-8"))
    if not blocks:
        pytest.skip("no runnable code")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": f"docs_{page.stem}"}
    for i, code in enumerate(blocks):
        try:
            exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)
        except Exception as err:  # noqa: BLE001
            raise AssertionError(f"{page.name} block {i} failed:\n{code}") from err


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs(notebook, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    nb = json.loads(notebook.read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SIGNALKIT_FAST", "1")  # notebooks shrink their workloads
    namespace: dict = {"__name__": f"nb_{notebook.stem}"}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))
        )
        try:
            exec(compile(source, f"{notebook.name}[cell {i}]", "exec"), namespace)
        except Exception as err:  # noqa: BLE001
            raise AssertionError(f"{notebook.name} cell {i} failed:\n{source}") from err
    plt.close("all")

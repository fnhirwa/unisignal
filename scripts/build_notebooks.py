"""Re-execute the example notebooks in place so committed outputs stay current.

    python scripts/build_notebooks.py                 # all notebooks
    python scripts/build_notebooks.py 04_forecasting  # selected ones

Requires the ``notebooks`` extra plus ``nbclient`` and ``ipykernel``.
Progress bars and warnings written to stderr are stripped from the output.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "examples" / "notebooks"


def build(path: Path) -> float:
    nb = nbformat.read(path, as_version=4)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as work:
        NotebookClient(
            nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": work}}
        ).execute()
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
        if cell.cell_type == "code":
            cell.outputs = [
                o
                for o in cell.outputs
                if not (o.get("output_type") == "stream" and o.get("name") == "stderr")
            ]
    nbformat.write(nb, path)
    return time.perf_counter() - start


def main(names: list[str]) -> None:
    os.environ.pop("UNISIGNAL_FAST", None)  # full-size runs for the published outputs
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
    )
    paths = [NB_DIR / f"{n}.ipynb" for n in names] if names else sorted(NB_DIR.glob("*.ipynb"))
    for path in paths:
        print(f"{path.name}: {build(path):.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

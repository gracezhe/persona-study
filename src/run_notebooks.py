"""Run notebooks in order, saving their outputs, and stop at the first error.

Run from the project folder (persona-study) with the .venv active:

    py src/run_notebooks.py                       # 00_clean_data, then 01_explore_data
    py src/run_notebooks.py 01_explore_data       # just one

Each notebook runs as if you clicked Run All, and is saved with its outputs, so you can open it
in VS Code afterwards and read the results. Close the notebooks in VS Code first, or VS Code
will ask whether to reload them when they change.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
DEFAULT = ["00_clean_data", "01_explore_data"]


def run(name):
    path = NOTEBOOKS / f"{name}.ipynb"
    print(f"running {path.name} ...", flush=True)
    t0 = time.time()
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOKS)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)  # save outputs, including the error if there was one
    print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or DEFAULT:
        try:
            run(name)
        except Exception as e:
            print(f"\nstopped: {name} failed. Open it in VS Code to see the error cell.\n{e}")
            sys.exit(1)
    print("all done")

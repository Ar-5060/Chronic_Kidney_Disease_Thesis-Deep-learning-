"""
Run every notebook in 02_Code in order (01 -> 08) and save the outputs inside them.

Usage (PowerShell, from the project folder, with .venv activated):
    python 02_Code\\run_all.py            # run all
    python 02_Code\\run_all.py 04 05      # run only notebooks starting with 04 and 05
"""
import sys
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

CODE_DIR = Path(__file__).resolve().parent
only = sys.argv[1:]
notebooks = sorted(p for p in CODE_DIR.glob("[0-9][0-9]_*.ipynb")
                   if not only or any(p.name.startswith(o) for o in only))

for nb_path in notebooks:
    start = time.time()
    print(f"Running {nb_path.name} ...", flush=True)
    nb = nbformat.read(nb_path, as_version=4)
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(CODE_DIR)}})
    nbformat.write(nb, nb_path)
    print(f"  done in {time.time() - start:.0f}s", flush=True)
print("All notebooks finished. Results are in 04_Results/.")

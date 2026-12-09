"""Run notebooks end to end in QUICK mode (a few training steps), to check they execute. Usage:
    python tools/smoke_test.py [notebook names...]
Outputs go to results/quick/. For the protein notebook, set DOWNLOAD=False to use the files already in data/pdb."""
import glob
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(HERE, "..", "notebooks")
EXTRA = {"app_protein_backbone": {"DOWNLOAD = True": "DOWNLOAD = False"}}

names = sys.argv[1:] or [os.path.basename(p)[:-6] for p in sorted(glob.glob(os.path.join(NB_DIR, "*.ipynb")))]
failed = []
for name in names:
    nb = nbformat.read(os.path.join(NB_DIR, name + ".ipynb"), as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = c.source.replace("QUICK = False", "QUICK = True")
            for a, b in EXTRA.get(name, {}).items():
                c.source = c.source.replace(a, b)
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": NB_DIR}}).execute()
        print(f"PASS {name} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        failed.append(name)
        print(f"FAIL {name} ({time.time() - t0:.0f}s): {str(e)[-3000:]}", flush=True)
    os.makedirs(os.path.join(HERE, "..", "results", "quick"), exist_ok=True)
    nbformat.write(nb, os.path.join(HERE, "..", "results", "quick", name + ".executed.ipynb"))
sys.exit(1 if failed else 0)

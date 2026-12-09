"""Build notebooks/*.ipynb from notebooks/src/*.py (cells separated by "# %%" lines; "# %% [markdown]" cells are
markdown written as comment lines). Edit the .py sources, then run:  python tools/build_notebooks.py"""
import glob
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "notebooks", "src")
OUT = os.path.join(HERE, "..", "notebooks")


def cells(text):
    blocks, cur, kind = [], [], None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                blocks.append((kind, cur))
            kind, cur = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            cur.append(line)
    if kind is not None:
        blocks.append((kind, cur))
    out = []
    for kind, lines in blocks:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            src = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines)
            out.append(nbformat.v4.new_markdown_cell(src))
        else:
            out.append(nbformat.v4.new_code_cell("\n".join(lines)))
    return out


for path in sorted(glob.glob(os.path.join(SRC, "*.py"))):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells(open(path, encoding="utf-8").read())
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"}
    name = os.path.splitext(os.path.basename(path))[0] + ".ipynb"
    nbformat.write(nb, os.path.join(OUT, name))
    print("wrote", name, len(nb.cells), "cells")

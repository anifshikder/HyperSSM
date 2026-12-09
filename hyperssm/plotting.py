"""Shared figure style, and the source-data export Nature Communications asks for (one sheet per panel)."""
import logging
import os
import zipfile

import matplotlib as mpl
from matplotlib import font_manager

BLUE, FILL, DARK, GREY, LIGHT, ORANGE = "#2a5ca8", "#e8eef8", "#3a3a3a", "#8a8a8a", "#b8b8b8", "#c8691c"
MM = 1 / 25.4                                                   # inches per mm

# line styles shared by the application figures: HyperSSM in blue, everything else in grey
STYLE = {
    "HyperSSM": dict(color=BLUE, lw=2.0, marker="o", ms=3.4),
    "C-diagonal": dict(color=DARK, lw=1.0, marker="s", ms=3.2, mfc="white", mew=0.9),
    "C-stack": dict(color=DARK, lw=1.0, marker="s", ms=3.2, mfc="white", mew=0.9),
    "LSTM": dict(color=DARK, lw=1.0, marker="^", ms=3.6, mfc="white", mew=0.9),
    "reference": dict(color=DARK, ls=(0, (4, 2)), lw=1.1),
    "wrong order": dict(color=GREY, ls=(0, (1.2, 1.6)), lw=1.3),
    "no rotation": dict(color=LIGHT, ls=(0, (6, 2, 1.2, 2)), lw=1.1),
}


def use_style():
    """Helvetica-like sans serif (TeX Gyre Heros / Liberation Sans if installed), small sizes, editable text in PDF/SVG."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for f in font_manager.findSystemFonts():
        if any(k in f.lower() for k in ("heros", "helvet", "liberationsans")):
            try:
                font_manager.fontManager.addfont(f)
            except Exception:
                pass
    mpl.rcParams.update({"font.family": ["TeX Gyre Heros", "Liberation Sans", "DejaVu Sans"], "font.size": 8.5,
                         "axes.linewidth": 0.8, "axes.edgecolor": "#555555", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "xtick.color": DARK, "ytick.color": DARK, "axes.labelcolor": DARK,
                         "mathtext.default": "regular", "legend.frameon": False})


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, stem, out_dir="figures", formats=("pdf", "svg", "png"), dpi=400):
    os.makedirs(out_dir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), dpi=dpi, bbox_inches="tight")


def export_source_data(sheets, stem, out_dir="source_data", extra_files=()):
    """sheets: {sheet name: DataFrame}. Writes <stem>.xlsx (one sheet per panel), one CSV per sheet, and a zip of all
    of them plus extra_files. Returns the zip path."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    xlsx = os.path.join(out_dir, f"{stem}.xlsx")
    with pd.ExcelWriter(xlsx) as xw:
        for k, df in sheets.items():
            df.to_excel(xw, sheet_name=k[:31], index=False)
    csvs = []
    for k, df in sheets.items():
        csvs.append(os.path.join(out_dir, f"{stem}_{k}.csv"))
        df.to_csv(csvs[-1], index=False)
    zpath = os.path.join(out_dir, f"{stem}.zip")
    with zipfile.ZipFile(zpath, "w") as z:
        for f in [xlsx, *csvs, *extra_files]:
            if os.path.exists(f):
                z.write(f, os.path.basename(f))
    return zpath

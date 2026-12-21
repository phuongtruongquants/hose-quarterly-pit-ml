"""Shared look for the dissertation figures: drawn at printed size, same typeface as the text, one accent colour.

The accent always means "quarterly data"; everything else is grey. Titles live in the Word caption, not in the image.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent.parent
TABLES, DIAG, FIGS = ROOT / "outputs/tables", ROOT / "data/diagnostics", ROOT / "outputs/figures"
WIDTH = 6.05  # inches, the width used by the Word builder, so 9 pt here prints as 9 pt

ACCENT, INK, GREY, PALE, HAIR = "#B91C1C", "#111111", "#595959", "#BFBFBF", "#E0E0E0"

_word_fonts = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts")
for _f in ("Calibri.ttf", "Calibrib.ttf", "Calibrii.ttf"):
    if (_word_fonts / _f).exists():
        font_manager.fontManager.addfont(str(_word_fonts / _f))
plt.rcParams.update({
    "font.family": ["Calibri", "Arial"], "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": GREY, "ytick.color": INK, "axes.edgecolor": PALE, "axes.linewidth": 0.7, "axes.unicode_minus": True,
    "legend.fancybox": False,
})


def canvas(height, *args, **kw):
    fig, ax = plt.subplots(*args, figsize=(WIDTH, height), **kw)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.97, bottom=0.05)
    return fig, ax


def quiet(ax, grid=None, left=False):
    """Strip the frame; keep a hairline grid on one axis only."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(left and side == "left")
    ax.tick_params(length=0, pad=4)
    if grid:
        ax.grid(axis=grid, color=HAIR, linewidth=0.6)
    ax.set_axisbelow(True)


def panel_title(ax, text, x=0.0):
    ax.set_title(text, loc="left", x=x, fontweight="bold", color=INK, pad=8)


def save(fig, name, source):
    fig.canvas.draw()
    low = fig.get_tightbbox(fig.canvas.get_renderer()).y0 / fig.get_figheight()
    fig.text(0.005, low - 0.07 / fig.get_figheight(), f"Source: {source}", fontsize=8, color=GREY, ha="left", va="top")
    fig.savefig(FIGS / name, dpi=300, facecolor="white", bbox_inches=_full_width(fig))
    plt.close(fig)


def _full_width(fig):
    """Crop only top and bottom, so the image keeps its printed width and the type keeps its size."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    if box.x0 < -0.03 or box.x1 > WIDTH + 0.03:
        raise ValueError(f"drawing runs off the page: {box.x0:.2f} to {box.x1:.2f} in")
    return Bbox([[0, box.y0 - 0.04], [WIDTH, box.y1 + 0.04]])


def signed(v, digits=1):
    return f"{v:+.{digits}f}".replace("-", "−")

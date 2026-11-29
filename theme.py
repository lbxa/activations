"""Reusable Matplotlib theme. Call apply_style() before creating figures.

Uses bundled Matplotlib fonts. No LaTeX or extra font installation is needed.
Pass explicit colors from COLORS to keep series identities stable across plots.
"""

from pathlib import Path
from typing import cast

import matplotlib as mpl
from cycler import cycler
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

COLORS = {
    "teal": "#167D8D",
    "terracotta": "#C65A3A",
    "indigo": "#6267AC",
    "ochre": "#A47B1F",
    "berry": "#A34F79",
    "olive": "#617C45",
}
PALETTE = list(COLORS.values())
BACKGROUND = "#FFFFFF"
INK = "#242B2A"
MUTED = "#686F6A"
GRID = "#DEDCD3"

ACTIVATION_COLORS = dict(
    zip(
        ("ReLU", "Leaky ReLU", "tanh", "GELU", "SiLU", "Sigmoid"),
        PALETTE,
    )
)

STYLE: dict[RcKeyType, object] = {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "savefig.facecolor": BACKGROUND,
    "savefig.edgecolor": BACKGROUND,
    "savefig.transparent": False,
    "figure.figsize": (7, 4.5),
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "text.usetex": False,
    "mathtext.fontset": "dejavusans",
    "axes.prop_cycle": cycler(color=PALETTE),
    "axes.titlesize": 12,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 16,
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelpad": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.grid.which": "major",
    "axes.unicode_minus": True,
    "axes.xmargin": 0.03,
    "axes.ymargin": 0.08,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "xtick.major.pad": 8,
    "ytick.major.pad": 8,
    "lines.linewidth": 2.2,
    "lines.markersize": 5,
    "lines.solid_capstyle": "round",
    "patch.edgecolor": INK,
    "patch.force_edgecolor": True,
    "patch.linewidth": 0.8,
    "errorbar.capsize": 3,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK,
    "legend.handlelength": 2,
    "legend.borderaxespad": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def apply_style(**overrides: object) -> None:
    """Apply to new figures; override selected rcParams with keyword arguments.

    Example: apply_style(**{"font.size": 12, "lines.linewidth": 2.5})
    For temporary styling, use `with mpl.rc_context(STYLE): ...` instead.
    """
    # Matplotlib validates dynamically supplied rc parameter names on assignment.
    parameters = STYLE | cast(dict[RcKeyType, object], overrides)
    mpl.rcParams.update(parameters)


def save_figure(fig: Figure, name: str, directory: str | Path = "figures") -> None:
    """Export a vector PDF and a 300 dpi PNG at the figure's authored size."""
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(destination / f"{name}.{extension}", dpi=300)

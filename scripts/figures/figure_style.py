"""Shared matplotlib style for experiment figures.

White background, DejaVu Sans,
small gray tick labels, light gray grid, no top/right spines, Okabe-Ito colours, bold "A." / "B." panel labels above
the top-left corner of each panel, frameless small legends, a dashed gray "chance" line, small gray value labels
above bars.

Every figure script imports this module, calls apply_style() once, and saves with save_figure().
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIGURE_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "figures" / "summary"

# Standard figure width, in inches.
TEXT_WIDTH_INCHES = 7.06
# Compact figure width, in inches.
COMPACT_WIDTH_INCHES = 5.5

# Okabe-Ito palette, as in the reference figures.
BLACK = "#000000"
ORANGE = "#E69F00"
SKY_BLUE = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#8C8C8C"
LIGHT_GRAY = "#D9D9D9"

# Fixed colour meaning across all figures.
METHOD_COLORS = {"lora4": SKY_BLUE, "lora16": BLUE, "lora64": GREEN, "full": VERMILLION, "control": GRAY}
METHOD_LABELS = {"lora4": "LoRA-4", "lora16": "LoRA-16", "lora64": "LoRA-64", "full": "full FT", "control": "control"}
SPACE_COLORS = {"raw": BLACK, "sae": BLUE, "bsf": VERMILLION}
SPACE_LABELS = {"raw": "raw activations", "sae": "SAE", "bsf": "BSF"}
TOPOLOGY_COLORS = {"flat_grid": GRAY, "cylinder": SKY_BLUE, "torus": BLUE, "mobius": ORANGE, "klein_bottle": VERMILLION}
TOPOLOGY_LABELS = {"flat_grid": "flat", "cylinder": "cylinder", "torus": "torus", "mobius": "Möbius", "klein_bottle": "Klein"}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 6.5,
        "axes.titlesize": 6.5,
        "axes.labelsize": 6.5,
        "axes.labelcolor": "#222222",
        "axes.edgecolor": "#B0B0B0",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "legend.fontsize": 5.5,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "lines.linewidth": 1.1,
        "lines.markersize": 2.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(axis, letter: str, x_offset: float = -0.02, y_offset: float = 1.06) -> None:
    """Bold 'A.' above the top-left corner of a panel, as in the reference figures."""
    axis.text(x_offset, y_offset, f"{letter}.", transform=axis.transAxes, fontsize=8, fontweight="bold",
              ha="left", va="bottom", color="#111111")


def chance_line(axis, y_value: float, label: str = "chance") -> None:
    """Dashed gray horizontal line with a small gray label, as in the reference figures."""
    axis.axhline(y_value, color=GRAY, linestyle="--", linewidth=0.7, zorder=1)
    axis.text(0.02, y_value, label, transform=axis.get_yaxis_transform(), fontsize=5, color=GRAY, ha="left", va="bottom")


def bar_value_labels(axis, bars, number_format: str = "{:.2f}", rotation: float = 0, offset_points: float = 2.0) -> None:
    """Small gray value above each bar."""
    for bar in bars:
        height = bar.get_height()
        axis.annotate(number_format.format(height), (bar.get_x() + bar.get_width() / 2, height),
                      xytext=(0, offset_points if height >= 0 else -offset_points - 5), textcoords="offset points",
                      ha="center", va="bottom", fontsize=5, color="#555555", rotation=rotation)


def save_figure(figure, name: str) -> Path:
    """Save <name>.pdf (vector) and <name>.png (300 dpi) and return the PDF path."""
    FIGURE_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURE_OUTPUT_DIRECTORY / f"{name}.pdf"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(FIGURE_OUTPUT_DIRECTORY / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return pdf_path

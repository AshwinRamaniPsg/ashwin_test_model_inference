"""Shared chart styling and marks for every report in this project.

Categorical colors are used in a fixed order, text stays in neutral inks,
columns are 24px max with 4px rounded tops, lines are 2px with ringed end dots.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
DPI = 200
PX = DPI / 100      # display pixels per layout px
PT_PER_PX = 0.75    # matplotlib line widths are in points
LINE_W = 2 * PT_PER_PX
REF_LINE = dict(color=INK_2, lw=1.5 * PT_PER_PX, ls=(0, (4, 2.7)), zorder=2)  # dashed reference line

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1 * PT_PER_PX,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1 * PT_PER_PX,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def from_top(fig, inches):
    """Figure-fraction y that sits `inches` below the top edge, whatever the figure height."""
    return 1 - inches / fig.get_figheight()


def header(fig, title, subtitle, left=0.08):
    fig.text(left, from_top(fig, 0.13), title, fontsize=11, weight="bold", va="top")
    fig.text(left, from_top(fig, 0.35), subtitle, color=INK_2, va="top")


def px_to_data(ax):
    """Data units per display pixel along x and y (layout must be final)."""
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(0, 0), (1, 1)])
    return x1 - x0, y1 - y0


def rounded_column(ax, x_left, width, height, color, radius_px=4):
    """A column with 4px rounded top corners and a square base on the baseline (y=0)."""
    dx, dy = px_to_data(ax)
    aspect = dy / dx
    r_x = radius_px * PX * dx
    r_y = r_x * aspect
    # Extend below the baseline by one radius so the rounded bottom is clipped away.
    ax.add_patch(FancyBboxPatch(
        (x_left, -r_y), width, height + r_y,
        boxstyle=f"round,pad=0,rounding_size={r_x}", mutation_aspect=aspect,
        facecolor=color, edgecolor="none", linewidth=0,
    ))


def end_dot(ax, x, y, color):
    ax.plot(x, y, "o", ms=8 * PT_PER_PX, mfc=color, mec=SURFACE, mew=2 * PT_PER_PX, zorder=4)


def line(ax, xs, ys, color, **kw):
    ax.plot(xs, ys, color=color, lw=LINE_W, solid_capstyle="round", solid_joinstyle="round", zorder=3, **kw)
    end_dot(ax, xs[-1], ys[-1], color)

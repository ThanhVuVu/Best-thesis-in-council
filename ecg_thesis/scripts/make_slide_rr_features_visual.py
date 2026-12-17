from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


TEXT = "#101828"
MUTED = "#667085"
LINE = "#98A2B3"
BLUE = "#1D4F9A"
GREEN = "#16803C"
ORANGE = "#B54708"
PURPLE = "#6A4C93"
RED = "#B42318"
BG_BLUE = "#E8F1FF"
BG_GREEN = "#EAF7EF"
BG_ORANGE = "#FFF3E0"
BG_PURPLE = "#F4ECFF"
BG_RED = "#FDECEA"
BG_GRAY = "#F8FAFC"


def _interval(ax, x1, x2, y, label, color, dy=0.0, lw=2.1):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y),
            (x2, y),
            arrowstyle="<->",
            mutation_scale=13,
            linewidth=lw,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )
    ax.text((x1 + x2) / 2, y + dy, label, ha="center", va="center", fontsize=12, color=color, fontweight="bold")


def _pill(ax, x, y, w, h, text, face, edge, color=TEXT, size=11.5):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, fontweight="bold")


def _draw_ecg(ax):
    r_times = np.asarray([0.045, 0.125, 0.215, 0.310, 0.405, 0.500, 0.605, 0.715, 0.815, 0.900, 0.970])
    t = np.linspace(0.035, 0.975, 2400)
    y = 0.64 + 0.012 * np.sin(2 * np.pi * 6.5 * t)
    for rt in r_times:
        y += 0.18 * np.exp(-((t - rt) / 0.0045) ** 2)
        y -= 0.030 * np.exp(-((t - (rt - 0.014)) / 0.010) ** 2)
        y += 0.018 * np.exp(-((t - (rt + 0.025)) / 0.015) ** 2)

    ax.plot(t, y, color=TEXT, linewidth=2.1, solid_capstyle="round")
    ax.plot([0.035, 0.975], [0.64, 0.64], color="#EAECF0", linewidth=1.0, zorder=0)

    focus = 5
    for j, rt in enumerate(r_times):
        if j == focus:
            color = RED
            size = 44
        elif j in {focus - 1, focus + 1}:
            color = BLUE
            size = 34
        else:
            color = LINE
            size = 25
        ax.scatter([rt], [0.64], s=size, color=color, zorder=4)
        ax.vlines(rt, 0.45, 0.83, color=color, linewidth=1.0, alpha=0.34)
        label = "$R_i$" if j == focus else (f"$R_{{i{j - focus:+d}}}$" if abs(j - focus) <= 2 else "")
        if label:
            ax.text(rt, 0.425, label, ha="center", va="center", fontsize=11.5, color=color, fontweight="bold")

    _interval(ax, r_times[focus - 1], r_times[focus], 0.51, r"$RR_{ant}$", BLUE, dy=0.026)
    _interval(ax, r_times[focus], r_times[focus + 1], 0.51, r"$RR_{post}$", GREEN, dy=0.026)
    _interval(ax, r_times[focus - 5], r_times[focus + 5], 0.365, "RR_local = mean(5 trước + 5 sau)", PURPLE, dy=0.032, lw=1.9)

    _pill(ax, 0.50, 0.89, 0.33, 0.055, "RR_avg = mean(RR toàn bản ghi)", BG_GRAY, LINE, TEXT, size=12)


def _draw_table(ax):
    rows = [
        (r"$f_1$", r"$RR_{ant}-RR_{avg}$"),
        (r"$f_2$", r"$RR_{post}-RR_{avg}$"),
        (r"$f_3$", r"$RR_{local}-RR_{avg}$"),
        (r"$f_4$", r"$RR_{ant}/RR_{avg}$"),
        (r"$f_5$", r"$RR_{post}/RR_{avg}$"),
        (r"$f_6$", r"$RR_{local}/RR_{avg}$"),
        (r"$f_7$", r"$RR_{ant}/RR_{post}$"),
    ]
    left = 0.12
    bottom = 0.040
    width = 0.76
    row_h = 0.036
    col1 = 0.16
    top = bottom + row_h * (len(rows) + 1)

    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            top - bottom,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor="white",
            edgecolor="#D0D5DD",
            linewidth=1.25,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (left, top - row_h),
            width,
            row_h,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor="#EEF4FF",
            edgecolor="#D0D5DD",
            linewidth=1.25,
        )
    )
    ax.plot([left + col1, left + col1], [bottom, top], color="#D0D5DD", linewidth=1.0)
    for k in range(1, len(rows) + 1):
        y = top - row_h * (k + 0)
        ax.plot([left, left + width], [y, y], color="#EAECF0", linewidth=0.9)

    ax.text(left + col1 / 2, top - row_h / 2, "Vector", ha="center", va="center", fontsize=12.2, color=BLUE, fontweight="bold")
    ax.text(left + col1 + 0.035, top - row_h / 2, "Công thức", ha="left", va="center", fontsize=12.2, color=BLUE, fontweight="bold")

    colors = [BLUE, GREEN, PURPLE, ORANGE, ORANGE, ORANGE, RED]
    for idx, ((name, formula), color) in enumerate(zip(rows, colors), start=1):
        y = top - row_h * (idx + 0.5)
        ax.text(left + col1 / 2, y, name, ha="center", va="center", fontsize=13, color=color, fontweight="bold")
        ax.text(left + col1 + 0.035, y, formula, ha="left", va="center", fontsize=13, color=TEXT)

    ax.text(
        0.5,
        bottom - 0.023,
        r"$rr\_features=[f_1,f_2,f_3,f_4,f_5,f_6,f_7]$",
        ha="center",
        va="center",
        fontsize=13,
        color=MUTED,
        fontweight="bold",
    )


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_rr_features.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.955, "Các đặc trưng RR", ha="center", va="center", fontsize=27, fontweight="bold", color=TEXT)

    _draw_ecg(ax)
    _draw_table(ax)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

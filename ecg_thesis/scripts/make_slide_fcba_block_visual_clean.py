from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


TEXT = "#101828"
MUTED = "#667085"
LINE = "#8CA0AD"
FREQ = "#2F80ED"
CHAN = "#2E9D49"
SPAT = "#F2994A"
BOX = "#E9F7F7"
OP = "#FFF1D6"
PURPLE = "#E7D9FF"
BLUE_BOX = "#E4F1FF"
GREY_BOX = "#F8FAFC"


def _box(ax, x, y, w, h, label, face=BOX, edge=LINE, size=10.5, weight="bold", color=TEXT):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center", fontsize=size, fontweight=weight, color=color, linespacing=0.9)


def _arrow(ax, x1, y1, x2, y2, color=LINE, lw=1.8, scale=13, shrink=10):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            shrinkA=shrink,
            shrinkB=shrink,
        )
    )


def _stage(ax, x, title, color):
    _box(ax, x, 0.34, 0.16, 0.07, title, face="#FFFFFF", edge=color, size=11.5, color=color)
    _box(ax, x, 0.22, 0.055, 0.055, "×", face=PURPLE, edge=LINE, size=15, color="#5B4B8A")
    _arrow(ax, x, 0.305, x, 0.255, color=color, scale=11, shrink=6)


def _mini_flow(ax, xs, y, labels, faces, colors):
    for i, (x, label, face, color) in enumerate(zip(xs, labels, faces, colors)):
        _box(ax, x, y, 0.13, 0.055, label, face=face, size=9.2, color=color)
        if i < len(xs) - 1:
            _arrow(ax, x + 0.065, y, xs[i + 1] - 0.065, y, scale=10)


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_fcba_block_architecture.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "FCBA Attention Block", ha="center", va="center", fontsize=25, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.885, "Áp dụng trên ASPP feature map [B, C, 1, T]", ha="center", va="center", fontsize=13, color=MUTED)

    # Main feature stream.
    _box(ax, 0.08, 0.22, 0.13, 0.07, "Input X\n[B,C,1,T]", face=GREY_BOX, size=10.2)
    _stage(ax, 0.25, "Chú ý\ntần số", FREQ)
    _stage(ax, 0.48, "Chú ý\nkênh", CHAN)
    _stage(ax, 0.80, "Chú ý\nkhông gian", SPAT)
    _box(ax, 0.92, 0.22, 0.13, 0.07, "Output X_out\n[B,C,1,T]", face=GREY_BOX, size=10.2)

    for x1, x2 in [(0.145, 0.225), (0.28, 0.45), (0.51, 0.77), (0.83, 0.855)]:
        _arrow(ax, x1, 0.22, x2, 0.22, color=LINE, lw=2.2, scale=15, shrink=8)

    # Frequency scale branch.
    ax.text(0.25, 0.75, "Scale tần số", ha="center", va="center", fontsize=13, fontweight="bold", color=FREQ)
    _box(ax, 0.25, 0.66, 0.14, 0.05, "DCT_T\nmỗi kênh", face=OP, size=8.7, color="#986214")
    _box(ax, 0.25, 0.58, 0.12, 0.05, "MLP", face=BOX, size=9.2, color="#206B66")
    _box(ax, 0.25, 0.50, 0.12, 0.05, "Sigmoid", face=BOX, size=9.2, color="#206B66")
    _arrow(ax, 0.25, 0.635, 0.25, 0.606, color=FREQ, scale=10, shrink=5)
    _arrow(ax, 0.25, 0.555, 0.25, 0.526, color=FREQ, scale=10, shrink=5)
    _arrow(ax, 0.25, 0.475, 0.25, 0.38, color=FREQ, scale=10, shrink=7)

    # Channel scale branch.
    ax.text(0.48, 0.75, "Scale kênh", ha="center", va="center", fontsize=13, fontweight="bold", color=CHAN)
    _box(ax, 0.39, 0.66, 0.075, 0.048, "GAP", face=OP, size=9.0, color="#986214")
    _box(ax, 0.55, 0.66, 0.075, 0.048, "GMP", face=OP, size=9.0, color="#986214")
    _box(ax, 0.39, 0.58, 0.095, 0.048, "MLP\nchung", face=BOX, size=7.8, color="#206B66")
    _box(ax, 0.55, 0.58, 0.095, 0.048, "MLP\nchung", face=BOX, size=7.8, color="#206B66")
    _box(ax, 0.47, 0.50, 0.055, 0.048, "+", face=PURPLE, size=12, color="#5B4B8A")
    _box(ax, 0.47, 0.42, 0.105, 0.048, "Sigmoid", face=BOX, size=9.0, color="#206B66")
    _arrow(ax, 0.39, 0.635, 0.39, 0.606, color=CHAN, scale=10, shrink=5)
    _arrow(ax, 0.55, 0.635, 0.55, 0.606, color=CHAN, scale=10, shrink=5)
    _arrow(ax, 0.39, 0.555, 0.452, 0.51, color=CHAN, scale=10, shrink=6)
    _arrow(ax, 0.55, 0.555, 0.488, 0.51, color=CHAN, scale=10, shrink=6)
    _arrow(ax, 0.47, 0.475, 0.47, 0.446, color=CHAN, scale=10, shrink=5)
    _arrow(ax, 0.47, 0.395, 0.48, 0.38, color=CHAN, scale=10, shrink=5)

    # Spatial scale branch.
    ax.text(0.81, 0.75, "Scale không gian", ha="center", va="center", fontsize=13, fontweight="bold", color=SPAT)
    _box(ax, 0.72, 0.66, 0.085, 0.048, "TB theo\nkênh", face=OP, size=7.8, color="#986214")
    _box(ax, 0.88, 0.66, 0.085, 0.048, "Max theo\nkênh", face=OP, size=7.8, color="#986214")
    _box(ax, 0.80, 0.58, 0.105, 0.048, "Concat", face=PURPLE, size=8.8, color="#5B4B8A")
    _box(ax, 0.80, 0.50, 0.145, 0.048, "Conv2D 2→1\n(1×K)", face=BLUE_BOX, size=8.2, color="#2B6CB0")
    _box(ax, 0.80, 0.42, 0.10, 0.048, "Sigmoid", face=BOX, size=8.8, color="#206B66")
    _arrow(ax, 0.72, 0.635, 0.78, 0.594, color=SPAT, scale=10, shrink=6)
    _arrow(ax, 0.88, 0.635, 0.82, 0.594, color=SPAT, scale=10, shrink=6)
    _arrow(ax, 0.80, 0.555, 0.80, 0.526, color=SPAT, scale=10, shrink=5)
    _arrow(ax, 0.80, 0.475, 0.80, 0.446, color=SPAT, scale=10, shrink=5)
    _arrow(ax, 0.80, 0.395, 0.80, 0.38, color=SPAT, scale=10, shrink=5)

    ax.text(
        0.5,
        0.13,
        "Ba attention scale được tính tuần tự và nhân vào feature map sau từng bước.",
        ha="center",
        va="center",
        fontsize=12,
        color=MUTED,
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

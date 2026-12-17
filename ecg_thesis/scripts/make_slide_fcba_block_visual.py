from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


TEXT = "#101828"
MUTED = "#667085"
LINE = "#8CA0AD"
FREQ = "#2F80ED"
CHAN = "#2E9D49"
SPAT = "#F2994A"
BOX = "#E9F7F7"
OP = "#FFF1D6"
PURPLE = "#E7D9FF"


def _box(ax, x, y, w, h, label, face=BOX, edge=LINE, size=10.5, weight="bold", color=TEXT):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.012",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center", fontsize=size, fontweight=weight, color=color)


def _panel(ax, x, y, w, h, label, color):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="none",
        edgecolor=color,
        linewidth=1.4,
        linestyle=(0, (3, 3)),
    )
    ax.add_patch(patch)
    ax.text(x + 0.012, y + h - 0.035, label, ha="left", va="center", fontsize=10.5, fontweight="bold", color=color)


def _arrow(ax, x1, y1, x2, y2, color=LINE, lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def _circle(ax, x, y, label, face=PURPLE, edge=LINE):
    c = Circle((x, y), 0.018, facecolor=face, edgecolor=edge, linewidth=1.2)
    ax.add_patch(c)
    ax.text(x, y, label, ha="center", va="center", fontsize=12, fontweight="bold", color="#5B4B8A")


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_fcba_block_architecture.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 10.5), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "FCBA attention block", ha="center", va="center", fontsize=22, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.935, "triển khai trên feature map [B, C, 1, T]", ha="center", va="center", fontsize=11.5, color=MUTED)

    main_x = 0.30
    branch_x = 0.68
    mult_x = 0.42

    _box(ax, main_x, 0.885, 0.28, 0.052, "ASPP feature X\n[B, C, 1, T]", face="#F8FAFC", size=10.5)
    _panel(ax, 0.08, 0.665, 0.84, 0.18, "Frequency Attention", FREQ)
    _panel(ax, 0.08, 0.425, 0.84, 0.20, "Channel Attention", CHAN)
    _panel(ax, 0.08, 0.185, 0.84, 0.20, "Spatial Attention", SPAT)
    _box(ax, main_x, 0.095, 0.28, 0.052, "Output X_out\n[B, C, 1, T]", face="#F8FAFC", size=10.5)

    # Main vertical feature stream.
    _arrow(ax, main_x, 0.855, main_x, 0.705)
    _arrow(ax, main_x, 0.665, main_x, 0.545)
    _arrow(ax, main_x, 0.425, main_x, 0.305)
    _arrow(ax, main_x, 0.185, main_x, 0.125)

    # Frequency attention.
    _arrow(ax, main_x, 0.815, branch_x, 0.815)
    _box(ax, branch_x, 0.785, 0.28, 0.045, "DCT descriptor", face=OP, color="#986214")
    _box(ax, branch_x, 0.735, 0.28, 0.045, "Frequency MLP", face=BOX, color="#206B66")
    _box(ax, branch_x, 0.685, 0.22, 0.045, "Sigmoid", face=BOX, color="#206B66")
    _arrow(ax, branch_x, 0.765, branch_x, 0.755)
    _arrow(ax, branch_x, 0.715, branch_x, 0.705)
    _circle(ax, mult_x, 0.685, "×")
    _arrow(ax, branch_x - 0.11, 0.685, mult_x + 0.02, 0.685)
    _arrow(ax, main_x, 0.705, mult_x - 0.02, 0.685)
    _arrow(ax, mult_x, 0.665, main_x, 0.625)
    ax.text(branch_x, 0.825, "temporal DCT, per channel", ha="center", va="center", fontsize=8.5, color=MUTED)

    # Channel attention.
    _arrow(ax, main_x, 0.585, branch_x, 0.585)
    _box(ax, branch_x - 0.11, 0.565, 0.13, 0.042, "GAP", face=OP, color="#986214")
    _box(ax, branch_x + 0.11, 0.565, 0.13, 0.042, "GMP", face=OP, color="#986214")
    _box(ax, branch_x - 0.11, 0.510, 0.16, 0.042, "Shared\nMLP", face=BOX, size=9.5, color="#206B66")
    _box(ax, branch_x + 0.11, 0.510, 0.16, 0.042, "Shared\nMLP", face=BOX, size=9.5, color="#206B66")
    _circle(ax, branch_x, 0.465, "+")
    _box(ax, branch_x, 0.445, 0.22, 0.042, "Sigmoid", face=BOX, color="#206B66")
    _arrow(ax, branch_x - 0.11, 0.545, branch_x - 0.11, 0.532)
    _arrow(ax, branch_x + 0.11, 0.545, branch_x + 0.11, 0.532)
    _arrow(ax, branch_x - 0.11, 0.49, branch_x - 0.018, 0.465)
    _arrow(ax, branch_x + 0.11, 0.49, branch_x + 0.018, 0.465)
    _arrow(ax, branch_x, 0.454, branch_x, 0.447)
    _circle(ax, mult_x, 0.445, "×")
    _arrow(ax, branch_x - 0.11, 0.445, mult_x + 0.02, 0.445)
    _arrow(ax, main_x, 0.465, mult_x - 0.02, 0.445)
    _arrow(ax, mult_x, 0.425, main_x, 0.385)

    # Spatial attention.
    _arrow(ax, main_x, 0.345, branch_x, 0.345)
    _box(ax, branch_x - 0.11, 0.325, 0.16, 0.042, "Mean_C", face=OP, color="#986214")
    _box(ax, branch_x + 0.11, 0.325, 0.16, 0.042, "Max_C", face=OP, color="#986214")
    _box(ax, branch_x, 0.278, 0.25, 0.042, "Concat", face=PURPLE, color="#5B4B8A")
    _box(ax, branch_x, 0.230, 0.30, 0.042, "Conv2D 2→1, (1×K)", face="#E4F1FF", color="#2B6CB0")
    _box(ax, branch_x, 0.190, 0.22, 0.042, "Sigmoid", face=BOX, color="#206B66")
    _arrow(ax, branch_x - 0.11, 0.304, branch_x - 0.035, 0.278)
    _arrow(ax, branch_x + 0.11, 0.304, branch_x + 0.035, 0.278)
    _arrow(ax, branch_x, 0.257, branch_x, 0.249)
    _arrow(ax, branch_x, 0.209, branch_x, 0.201)
    _circle(ax, mult_x, 0.190, "×")
    _arrow(ax, branch_x - 0.11, 0.190, mult_x + 0.02, 0.190)
    _arrow(ax, main_x, 0.225, mult_x - 0.02, 0.190)
    _arrow(ax, mult_x, 0.170, main_x, 0.125)

    ax.text(0.5, 0.045, "Scale được nhân tuần tự vào feature map sau từng attention.", ha="center", va="center", fontsize=10.5, color=MUTED)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

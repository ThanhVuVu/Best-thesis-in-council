from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


TEXT = "#101828"
MUTED = "#667085"
LINE = "#8CA0AD"
BLUE = "#1D4F9A"
GREEN = "#16803C"
ORANGE = "#B54708"
PURPLE = "#6A4C93"
GRAY = "#F8FAFC"
BLUE_BG = "#E8F1FF"
GREEN_BG = "#EAF7EF"
ORANGE_BG = "#FFF3E0"
PURPLE_BG = "#F4ECFF"


def _box(ax, x, y, w, h, title, subtitle="", face=GRAY, edge=LINE, color=TEXT, size=11.2):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.014",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.35,
    )
    ax.add_patch(patch)
    title_y = y + (0.018 if subtitle else 0)
    ax.text(
        x,
        title_y,
        title,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        color=color,
        linespacing=0.95,
    )
    if subtitle:
        ax.text(x, y - 0.03, subtitle, ha="center", va="center", fontsize=8.6, color=MUTED, linespacing=0.95)


def _arrow(ax, x1, y1, x2, y2, color=LINE, lw=2.0, shrink=7):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=lw,
            color=color,
            shrinkA=shrink,
            shrinkB=shrink,
        )
    )


def _elbow(ax, points, color=LINE, lw=2.0):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round")
    x1, y1 = points[-2]
    x2, y2 = points[-1]
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=0,
            color=color,
            shrinkA=0,
            shrinkB=7,
        )
    )


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_feature_extractor_architecture.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "Kiến trúc Feature Extractor", ha="center", va="center", fontsize=25, fontweight="bold", color=TEXT)
    ax.text(
        0.5,
        0.885,
        "Nhánh học đặc trưng hình thái ECG trong mô hình FCBA late-fusion RR",
        ha="center",
        va="center",
        fontsize=13,
        color=MUTED,
    )

    y = 0.62
    blocks = [
        (0.07, 0.115, "Input", "[B,1,1,T]", GRAY, LINE, TEXT),
        (0.19, 0.125, "Conv2D", "1→4, k=(1×3)", BLUE_BG, BLUE, BLUE),
        (0.33, 0.145, "ASPP + FCBA", "4 nhánh → 16 kênh", GREEN_BG, GREEN, GREEN),
        (0.47, 0.125, "Residual", "stride=1", ORANGE_BG, ORANGE, ORANGE),
        (0.61, 0.145, "ASPP + FCBA", "4 nhánh → 64 kênh", GREEN_BG, GREEN, GREEN),
        (0.75, 0.125, "Residual", "stride=2", ORANGE_BG, ORANGE, ORANGE),
        (0.88, 0.125, "Transition", "BN + ReLU", PURPLE_BG, PURPLE, PURPLE),
    ]

    for x, w, title, subtitle, face, edge, color in blocks:
        _box(ax, x, y, w, 0.115, title, subtitle, face=face, edge=edge, color=color)

    for (x1, w1, *_), (x2, w2, *__) in zip(blocks, blocks[1:]):
        _arrow(ax, x1 + w1 / 2, y, x2 - w2 / 2, y)

    final_y = 0.38
    final_blocks = [
        (0.52, 0.17, "ASPP + FCBA", "4 nhánh → 256 kênh", GREEN_BG, GREEN, GREEN),
        (0.72, 0.13, "GAP", "global avg pool", BLUE_BG, BLUE, BLUE),
        (0.90, 0.14, "Embedding", "gap_embed [B,256]", GRAY, LINE, TEXT),
    ]
    for x, w, title, subtitle, face, edge, color in final_blocks:
        _box(ax, x, final_y, w, 0.115, title, subtitle, face=face, edge=edge, color=color)

    _elbow(ax, [(0.88, y - 0.065), (0.88, 0.49), (0.52, 0.49), (0.52, final_y + 0.065)])
    _arrow(ax, 0.52 + 0.085, final_y, 0.72 - 0.065, final_y)
    _arrow(ax, 0.72 + 0.065, final_y, 0.90 - 0.07, final_y)

    _box(
        ax,
        0.27,
        0.23,
        0.42,
        0.082,
        "ASPP + FCBA là block lặp lại cùng kiến trúc",
        "ASPP dilation [1, 6, 12, 18] + FCBA attention; khác số kênh đầu ra",
        face="#FFFFFF",
        edge="#D0D5DD",
        color=TEXT,
        size=10.8,
    )

    ax.text(
        0.5,
        0.10,
        "Feature extractor kết thúc ở gap_embed [B,256]. Đặc trưng RR7 được ghép sau đó trong classifier late fusion, không nằm trong nhánh này.",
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

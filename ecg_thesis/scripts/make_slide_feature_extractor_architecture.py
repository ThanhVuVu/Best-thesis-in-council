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


def _box(ax, x, y, w, h, title, subtitle="", face="#F8FAFC", edge=LINE, color=TEXT, size=11.5):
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
    ax.text(
        x,
        y + (0.018 if subtitle else 0),
        title,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        color=color,
        linespacing=0.95,
    )
    if subtitle:
        ax.text(x, y - 0.028, subtitle, ha="center", va="center", fontsize=8.7, color=MUTED, linespacing=0.95)


def _arrow(ax, x1, y1, x2, y2, color=LINE, lw=2.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=lw,
            color=color,
            shrinkA=7,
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

    ax.text(0.5, 0.92, "Kiến trúc Feature Extractor", ha="center", va="center", fontsize=25, fontweight="bold", color=TEXT)
    ax.text(
        0.5,
        0.875,
        "Nhánh morphology trong FCBA late-fusion RR model",
        ha="center",
        va="center",
        fontsize=13,
        color=MUTED,
    )

    y = 0.55
    blocks = [
        (0.075, 0.13, "Input", "[B,1,1,T]", "#F8FAFC", LINE, TEXT),
        (0.205, 0.14, "Conv2D", "1→4, kernel (1×3)", "#E8F1FF", BLUE, BLUE),
        (0.345, 0.155, "ASPP + FCBA", "out: 16 channels", "#EAF7EF", GREEN, GREEN),
        (0.485, 0.14, "Residual", "stride=1", "#FFF3E0", ORANGE, ORANGE),
        (0.625, 0.155, "ASPP + FCBA", "out: 64 channels", "#EAF7EF", GREEN, GREEN),
        (0.765, 0.14, "Residual", "stride=2", "#FFF3E0", ORANGE, ORANGE),
        (0.895, 0.13, "Transition", "BN + ReLU", "#F4ECFF", PURPLE, PURPLE),
    ]

    for x, w, title, subtitle, face, edge, color in blocks:
        _box(ax, x, y, w, 0.115, title, subtitle, face=face, edge=edge, color=color)

    for (x1, w1, *_), (x2, w2, *__) in zip(blocks, blocks[1:]):
        _arrow(ax, x1 + w1 / 2, y, x2 - w2 / 2, y)

    # Final extraction path on a second row to keep the flow readable.
    _arrow(ax, 0.895, y - 0.07, 0.73, 0.34, color=LINE)
    _box(ax, 0.61, 0.34, 0.18, 0.115, "ASPP + FCBA", "out: 256 channels", "#EAF7EF", GREEN, GREEN)
    _box(ax, 0.79, 0.34, 0.13, 0.105, "GAP", "global average pool", "#E8F1FF", BLUE, BLUE)
    _box(ax, 0.93, 0.34, 0.13, 0.105, "Embedding", "z ∈ R^256", "#F8FAFC", LINE, TEXT)
    _arrow(ax, 0.70, 0.34, 0.725, 0.34)
    _arrow(ax, 0.855, 0.34, 0.865, 0.34)

    # Compact legend for repeated block.
    _box(
        ax,
        0.31,
        0.22,
        0.43,
        0.075,
        "ASPP + FCBA là cùng một loại block lặp lại",
        "ASPP dilations [1, 6, 12, 18] + FCBA attention; chỉ khác số kênh đầu ra",
        face="#FFFFFF",
        edge="#D0D5DD",
        color=TEXT,
        size=11,
    )

    ax.text(
        0.5,
        0.095,
        "Feature extractor trả về gap_embed [B,256]; RR7 được ghép sau đó ở classifier late fusion, không nằm trong nhánh này.",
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

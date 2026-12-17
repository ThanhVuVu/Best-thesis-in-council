from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


BLUE = "#1D4F9A"
SOURCE = "#E8F1FF"
TARGET = "#FFF3E0"
EVAL = "#EAF7EF"
TEXT = "#101828"
MUTED = "#667085"
BORDER = "#D0D5DD"


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, face: str, edge: str = BORDER) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)


def _text(ax: plt.Axes, x: float, y: float, text: str, size: float = 12, weight: str = "normal",
          color: str = TEXT, ha: str = "center", va: str = "center") -> None:
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, family="DejaVu Sans")


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = BLUE) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2.2,
        color=color,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)


def _stage_header(ax: plt.Axes, x: float, title: str, subtitle: str, color: str) -> None:
    _text(ax, x, 0.83, title, size=15, weight="bold", color=color)
    _text(ax, x, 0.795, subtitle, size=10.5, color=MUTED)


def _dataset_card(
    ax: plt.Axes,
    x: float,
    y: float,
    title: str,
    line1: str,
    line2: str,
    face: str,
    accent: str = BLUE,
) -> None:
    w, h = 0.205, 0.132
    _box(ax, x - w / 2, y - h / 2, w, h, face)
    _text(ax, x, y + 0.035, title, size=12.5, weight="bold", color=accent)
    _text(ax, x, y, line1, size=10.5, color=TEXT)
    _text(ax, x, y - 0.034, line2, size=9.6, color=MUTED)


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_protocol_training_adaptation_evaluation_lock.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _text(ax, 0.5, 0.94, "Giao thức huấn luyện, thích ứng và đánh giá", size=24, weight="bold")
    _text(ax, 0.5, 0.895, "Nhãn đích bị khóa khi thích ứng, chỉ dùng ở đánh giá cuối", size=13, color=MUTED)

    # Swimlane background.
    ax.add_patch(Rectangle((0.055, 0.52), 0.89, 0.24, facecolor="#F8FBFF", edgecolor="none"))
    ax.add_patch(Rectangle((0.055, 0.245), 0.89, 0.24, facecolor="#FFFCF7", edgecolor="none"))
    ax.plot([0.055, 0.945], [0.505, 0.505], color=BORDER, linewidth=1.2)
    _text(ax, 0.035, 0.64, "Miền nguồn", size=12, weight="bold", color=BLUE, ha="left")
    _text(ax, 0.035, 0.365, "Miền đích", size=12, weight="bold", color="#B54708", ha="left")

    xs = [0.205, 0.5, 0.795]
    _stage_header(ax, xs[0], "1. Huấn luyện nguồn", "Source training", BLUE)
    _stage_header(ax, xs[1], "2. Thích ứng không giám sát", "Unsupervised adaptation", BLUE)
    _stage_header(ax, xs[2], "3. Đánh giá cuối", "Target evaluation", "#16803C")

    _arrow(ax, 0.325, 0.815, 0.39, 0.815)
    _arrow(ax, 0.61, 0.815, 0.675, 0.815)

    _dataset_card(
        ax,
        xs[0],
        0.64,
        "source_train",
        r"$x_s, y_s$",
        "Huấn luyện có giám sát",
        SOURCE,
        accent=BLUE,
    )
    _dataset_card(
        ax,
        xs[1],
        0.64,
        "source_train",
        r"$x_s, y_s$",
        "Loss phân loại + tâm lớp",
        SOURCE,
        accent=BLUE,
    )
    _dataset_card(
        ax,
        xs[1],
        0.405,
        "target_train",
        r"chỉ $x_t$",
        "Pseudo-label + MK-MMD + MCC",
        TARGET,
        accent="#B54708",
    )
    _dataset_card(
        ax,
        xs[1],
        0.27,
        "target_val",
        r"chỉ $x_t$ -> logits",
        "V-Measure chọn checkpoint",
        TARGET,
        accent="#B54708",
    )
    _dataset_card(
        ax,
        xs[2],
        0.365,
        "target_test",
        r"$x_t, y_t$",
        "Chỉ dùng để tính metric",
        EVAL,
        accent="#16803C",
    )

    _arrow(ax, 0.5, 0.57, 0.5, 0.49, color="#B54708")
    _arrow(ax, 0.615, 0.405, 0.675, 0.365, color="#16803C")

    _box(ax, 0.33, 0.125, 0.34, 0.052, "#FDECEA", edge="#FDA29B")
    _text(ax, 0.5, 0.151, "Nhãn đích bị ẩn trong giai đoạn thích ứng", size=10.4, color="#B42318")

    _text(
        ax,
        0.5,
        0.085,
        "Nhãn miền đích bị ẩn ở target_train và target_val; target_test chỉ được dùng sau huấn luyện để báo cáo Accuracy, Macro-F1 và confusion matrix.",
        size=12.2,
        color="#344054",
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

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
RED = "#B42318"


def _box(ax, x, y, w, h, title, subtitle="", face="#F8FAFC", edge=LINE, color=TEXT):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.35,
    )
    ax.add_patch(patch)
    ax.text(x, y + (0.018 if subtitle else 0), title, ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=color, linespacing=0.95)
    if subtitle:
        ax.text(x, y - 0.03, subtitle, ha="center", va="center",
                fontsize=9.5, color=MUTED, linespacing=0.95)


def _arrow(ax, x1, y1, x2, y2, color=LINE, lw=2.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=lw,
            color=color,
            shrinkA=8,
            shrinkB=8,
        )
    )


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_source_pretrain_flow.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "Pretrain trên miền nguồn", ha="center", va="center",
            fontsize=25, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.885, "Huấn luyện classifier ban đầu bằng dữ liệu nguồn có nhãn",
            ha="center", va="center", fontsize=13, color=MUTED)

    # Main left-to-right flow.
    y = 0.53
    xs = [0.09, 0.27, 0.48, 0.68, 0.86]
    _box(ax, xs[0], y, 0.15, 0.13, "source_train", "x_s, rr_s, y_s\nN/S/V labels",
         face="#E8F1FF", edge=BLUE, color=BLUE)
    _box(ax, xs[1], y, 0.18, 0.13, "Đầu vào mô hình", "morphology beat\n+ RR7 features",
         face="#F8FAFC", edge=LINE, color=TEXT)
    _box(ax, xs[2], y, 0.20, 0.15, "FCBA + RR\nlate fusion", "morphology branch\nRR branch -> fusion",
         face="#EEF8F2", edge=GREEN, color=GREEN)
    _box(ax, xs[3], y, 0.16, 0.13, "Logits N/S/V", "dự đoán nhịp ECG",
         face="#FFF3E0", edge=ORANGE, color=ORANGE)
    _box(ax, xs[4], y, 0.16, 0.13, "Weighted CE", "so với y_s",
         face="#F4ECFF", edge=PURPLE, color=PURPLE)

    for a, b in zip(xs, xs[1:]):
        _arrow(ax, a + 0.085, y, b - 0.095, y)

    # Optimization loop.
    _arrow(ax, xs[4], y - 0.075, xs[2], y - 0.075, color=PURPLE, lw=2.2)
    ax.text(0.67, y - 0.12, "Adam cập nhật tham số qua các epoch", ha="center", va="center",
            fontsize=11, color=PURPLE)

    # Validation and checkpoint branch.
    _box(ax, 0.28, 0.25, 0.17, 0.11, "source_val", "x_s, rr_s, y_s",
         face="#E8F1FF", edge=BLUE, color=BLUE)
    _box(ax, 0.50, 0.25, 0.19, 0.11, "Đánh giá validation", "Accuracy + Macro-F1",
         face="#F8FAFC", edge=LINE, color=TEXT)
    _box(ax, 0.73, 0.25, 0.21, 0.11, "Best checkpoint", "chọn theo val Macro-F1",
         face="#EAF7EF", edge=GREEN, color=GREEN)
    _arrow(ax, 0.365, 0.25, 0.405, 0.25, color=BLUE)
    _arrow(ax, 0.595, 0.25, 0.625, 0.25, color=GREEN)
    _arrow(ax, xs[2], y - 0.09, 0.50, 0.31, color=GREEN)

    # Boundary note.
    _box(ax, 0.50, 0.12, 0.46, 0.06, "Không sử dụng target trong pretrain",
         face="#FDECEA", edge="#FDA29B", color=RED)

    ax.text(0.5, 0.045,
            "Checkpoint pretrain này được dùng làm điểm khởi tạo cho giai đoạn thích ứng miền không giám sát.",
            ha="center", va="center", fontsize=12.2, color=MUTED)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

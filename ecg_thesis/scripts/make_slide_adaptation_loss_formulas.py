from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


TEXT = "#101828"
MUTED = "#667085"
LINE = "#D0D5DD"
BLUE = "#1D4F9A"
GREEN = "#16803C"
ORANGE = "#B54708"
PURPLE = "#6A4C93"
RED = "#B42318"
GRAY_BG = "#F8FAFC"
BLUE_BG = "#E8F1FF"
GREEN_BG = "#EAF7EF"
ORANGE_BG = "#FFF3E0"
PURPLE_BG = "#F4ECFF"
RED_BG = "#FDECEA"


def _box(ax, x, y, w, h, title, formula, face, edge, title_color=TEXT, formula_size=14.0):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x - w / 2 + 0.018, y + h / 2 - 0.030, title, ha="left", va="top", fontsize=11.0, color=title_color, fontweight="bold")
    ax.text(x, y - 0.008, formula, ha="center", va="center", fontsize=formula_size, color=TEXT)


def _mcc_box(ax, x, y, w, h):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=RED_BG,
        edgecolor=RED,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x - w / 2 + 0.018, y + h / 2 - 0.030, "Minimum Class Confusion", ha="left", va="top", fontsize=11.0, color=RED, fontweight="bold")
    ax.text(x, y + 0.045, r"$p_i=\mathrm{softmax}(z_i^t/T),\quad T=2.5$", ha="center", va="center", fontsize=11.2, color=TEXT)
    ax.text(
        x,
        y - 0.005,
        r"$H_i=-\sum_c p_{i,c}\log(p_{i,c}+\epsilon),\quad w_i=\frac{B_t(1+\exp(-H_i))}{\sum_j(1+\exp(-H_j))}$",
        ha="center",
        va="center",
        fontsize=9.9,
        color=TEXT,
    )
    ax.text(x, y - 0.055, r"$M=\mathrm{row\_norm}(P^\top\mathrm{diag}(w)P)$", ha="center", va="center", fontsize=11.0, color=TEXT)
    ax.text(
        x,
        y - 0.092,
        r"$\mathcal{L}_{MCC}=\frac{\sum_{i,j}M_{ij}-\mathrm{tr}(M)}{C}$",
        ha="center",
        va="center",
        fontsize=11.4,
        color=TEXT,
    )


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_adaptation_loss_formulas.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(
        ax,
        0.5,
        0.865,
        0.88,
        0.105,
        "Tổng loss",
        r"$\mathcal{L}_{total}=\mathcal{L}_{cls}+0.1\mathcal{L}_{align}+0.1\mathcal{L}_{sep}+0.1\mathcal{L}_{comp}+0.05\mathcal{L}_{MK\mathrm{-}MMD}+0.05\mathcal{L}_{MCC}$",
        BLUE_BG,
        BLUE,
        BLUE,
        formula_size=15.2,
    )

    _box(
        ax,
        0.25,
        0.685,
        0.42,
        0.135,
        "Source classification",
        r"$\mathcal{L}_{cls}=-\frac{1}{B_s}\sum_{i=1}^{B_s}w_{y_i}\log p^s_{i,y_i}$",
        GRAY_BG,
        LINE,
        TEXT,
        formula_size=15.0,
    )
    _box(
        ax,
        0.75,
        0.685,
        0.42,
        0.135,
        "Center alignment",
        r"$\mathcal{L}_{align}=\frac{1}{|\mathcal{C}_{valid}|}\sum_{c\in\mathcal{C}_{valid}}\left\|\mathbf{c}_s^c-\mathbf{c}_t^c\right\|_2$",
        GREEN_BG,
        GREEN,
        GREEN,
        formula_size=14.2,
    )

    _box(
        ax,
        0.25,
        0.495,
        0.42,
        0.145,
        "Class separation",
        r"$\mathcal{L}_{sep}=\frac{1}{|\mathcal{P}|}\sum_{i\ne j}\max\left(0,\,5.0-\left\|\mathbf{c}_m^i-\mathbf{c}_m^j\right\|_2\right)$",
        ORANGE_BG,
        ORANGE,
        ORANGE,
        formula_size=13.2,
    )
    _box(
        ax,
        0.75,
        0.495,
        0.42,
        0.145,
        "Feature compacting",
        r"$\mathcal{L}_{comp}=\frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}}\left\|\mathbf{z}_i-\mathbf{c}_m^{y_i}\right\|_2,\quad \mathbf{c}_m^c=\frac{\mathbf{c}_s^c+\mathbf{c}_t^c}{2}$",
        PURPLE_BG,
        PURPLE,
        PURPLE,
        formula_size=13.0,
    )

    _box(
        ax,
        0.25,
        0.265,
        0.42,
        0.215,
        "Multi-layer linear MK-MMD",
        (
            r"$\mathcal{L}_{MK\mathrm{-}MMD}=0.5\mathcal{L}^{gap}_{mmd}+1.0\mathcal{L}^{late}_{mmd}$"
            "\n"
            r"$\mathcal{L}_{mmd}=\frac{1}{n/2}\sum_{i=1}^{n/2}\sum_{m=1}^{K}\beta_m g_m(i)$"
            "\n"
            r"$g_m=k_m(s_{2i-1},s_{2i})+k_m(t_{2i-1},t_{2i})-k_m(s_{2i-1},t_{2i})-k_m(s_{2i},t_{2i-1})$"
        ),
        BLUE_BG,
        BLUE,
        BLUE,
        formula_size=10.7,
    )
    _mcc_box(ax, 0.75, 0.265, 0.42, 0.215)

    ax.text(
        0.5,
        0.070,
        r"$k_m(a,b)=\exp(-\|a-b\|_2^2/\gamma_m),\quad K=33,\quad C=3,\quad \sum_m\beta_m=1,\ \beta_m\geq0$",
        ha="center",
        va="center",
        fontsize=12.5,
        color=MUTED,
        fontweight="bold",
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

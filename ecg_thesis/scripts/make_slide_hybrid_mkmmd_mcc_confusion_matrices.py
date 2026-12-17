from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TEXT = "#101828"
MUTED = "#667085"
LINE = "#D0D5DD"
BLUE = "#1D4F9A"
RED = "#B42318"
GREEN = "#16803C"
ORANGE = "#B54708"


SCENARIOS = [
    {
        "name": "DS1 → DS2",
        "accuracy": 0.930268796260226,
        "macro_f1": 0.7398214864595755,
        "s_f1": 0.40239043824701193,
        "cm": np.asarray([[7977, 107, 216], [110, 101, 42], [200, 41, 1474]], dtype=np.int64),
    },
    {
        "name": "DS1 → INCART",
        "accuracy": 0.9851998167869003,
        "macro_f1": 0.8908543658498519,
        "s_f1": 0.7178538390379279,
        "cm": np.asarray([[30733, 48, 35], [211, 388, 23], [177, 23, 3294]], dtype=np.int64),
    },
    {
        "name": "DS1 → SVDB",
        "accuracy": 0.8725863362320451,
        "macro_f1": 0.5322054022791232,
        "s_f1": 0.17652199242644917,
        "cm": np.asarray([[30165, 806, 969], [1807, 303, 181], [790, 33, 939]], dtype=np.int64),
    },
    {
        "name": "MIT-BIH → INCART",
        "accuracy": 0.9752089774418871,
        "macro_f1": 0.8547164129226026,
        "s_f1": 0.6744336569579288,
        "cm": np.asarray([[30626, 114, 76], [96, 521, 5], [287, 288, 2919]], dtype=np.int64),
    },
    {
        "name": "MIT-BIH → SVDB",
        "accuracy": 0.7740116133692663,
        "macro_f1": 0.4276903385550079,
        "s_f1": 0.06226479644201163,
        "cm": np.asarray([[26219, 527, 5194], [1850, 91, 350], [199, 14, 1549]], dtype=np.int64),
    },
]


def _row_percentages(cm: np.ndarray) -> np.ndarray:
    totals = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, totals, out=np.zeros_like(cm, dtype=np.float64), where=totals > 0)


def _dominant_error(cm: np.ndarray) -> tuple[str, int, float]:
    labels = ["N", "S", "V"]
    errors: list[tuple[str, int, float]] = []
    row_totals = cm.sum(axis=1)
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            count = int(cm[i, j])
            rate = count / max(int(row_totals[i]), 1)
            errors.append((f"{true_label}→{pred_label}", count, rate))
    return max(errors, key=lambda item: item[1])


def _draw_heatmap(ax, scenario: dict[str, object]) -> None:
    cm = scenario["cm"]
    assert isinstance(cm, np.ndarray)
    pct = _row_percentages(cm)
    ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["N", "S", "V"]
    ax.set_xticks(range(3), labels=[f"Pred {label}" for label in labels], fontsize=8.5)
    ax.set_yticks(range(3), labels=[f"True {label}" for label in labels], fontsize=8.5)
    ax.tick_params(length=0)

    for i in range(3):
        for j in range(3):
            color = "white" if pct[i, j] >= 0.55 else TEXT
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n{pct[i, j] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=8.3,
                color=color,
                fontweight="bold" if i == j else "normal",
            )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(LINE)
        spine.set_linewidth(1.0)

    ax.set_title(
        str(scenario["name"]),
        fontsize=13.0,
        fontweight="bold",
        color=TEXT,
        pad=8,
    )


def main() -> None:
    output = Path("ecg_thesis/docs/figures_thesis_slides/slide_hybrid_mkmmd_mcc_confusion_matrices.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    grid = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

    fig.text(0.5, 0.965, "Confusion matrix N/S/V trên 5 kịch bản Hybrid MK-MMD + MCC", ha="center", va="center", fontsize=22, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.925, "Ô: số mẫu và phần trăm theo từng nhãn thật", ha="center", va="center", fontsize=11.2, color=MUTED)

    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for scenario, pos in zip(SCENARIOS, positions):
        _draw_heatmap(fig.add_subplot(grid[pos]), scenario)

    fig.add_subplot(grid[1, 2]).axis("off")

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")

    for scenario in SCENARIOS:
        cm = scenario["cm"]
        assert isinstance(cm, np.ndarray)
        err, count, rate = _dominant_error(cm)
        scenario_name = str(scenario["name"]).replace("→", "->")
        error_name = err.replace("→", "->")
        print(f"{scenario_name}: dominant_error={error_name} count={count} rate={rate * 100:.1f}%")


if __name__ == "__main__":
    main()

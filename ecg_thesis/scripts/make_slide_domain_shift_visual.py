from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_COLORS = {
    "N": "#12833B",
    "S": "#D96C00",
    "V": "#C51D1A",
}


def _load_domain(path: Path, row: int) -> tuple[np.ndarray, np.ndarray, list[str], np.lib.npyio.NpzFile]:
    data = np.load(path, allow_pickle=True)
    x_all = np.asarray(data["x"], dtype=np.float32)
    if x_all.ndim != 4:
        raise ValueError(f"Expected x shaped [N,C,R,T], got {x_all.shape} in {path}")
    x = x_all[:, 0, row, :]
    y = np.asarray(data["y"], dtype=np.int64)
    class_names = [str(v) for v in data["class_names"].tolist()]
    if class_names != ["N", "S", "V"]:
        raise ValueError(f"Expected class_names ['N', 'S', 'V'], got {class_names} in {path}")
    return x, y, class_names, data


def _representative_waves(x: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict[str, tuple[int, np.ndarray]]:
    reps: dict[str, tuple[int, np.ndarray]] = {}
    for class_id, class_name in enumerate(class_names):
        class_idx = np.flatnonzero(y == class_id)
        if class_idx.size == 0:
            raise ValueError(f"No samples for class {class_name}")
        waves = x[class_idx]
        median_wave = np.median(waves, axis=0)
        distances = np.mean((waves - median_wave[None, :]) ** 2, axis=1)
        idx = int(class_idx[int(np.argmin(distances))])
        reps[class_name] = (idx, x[idx])
    return reps


def _style_wave_axis(ax: plt.Axes) -> None:
    ax.axhline(0.0, color="#D0D5DD", linewidth=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_wave_column(
    axes: list[plt.Axes],
    reps: dict[str, tuple[int, np.ndarray]],
    title: str,
) -> None:
    axes[0].set_title(title, fontsize=18, fontweight="bold", pad=18)
    t = np.arange(128)
    for ax, class_name in zip(axes, ["N", "S", "V"]):
        _, wave = reps[class_name]
        ax.plot(t, wave, color=CLASS_COLORS[class_name], linewidth=2.4)
        ax.text(
            -0.05,
            0.5,
            class_name,
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=18,
            fontweight="bold",
            color=CLASS_COLORS[class_name],
        )
        _style_wave_axis(ax)


def _plot_domain_shift_panel(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")

    ax.text(
        0.5,
        0.61,
        "Dịch chuyển miền",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
        color="#1D4F9A",
    )
    ax.text(
        0.5,
        0.48,
        r"$P_s(X) \ne P_t(X)$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=23,
        fontweight="bold",
        color="#101828",
    )


def _scalar(value: object) -> object:
    return value.item() if hasattr(value, "item") else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a slide visual for ECG domain shift using real NSV waveforms.")
    parser.add_argument(
        "--source",
        default="ecg_thesis/data/processed/phase6_daeac_record_splits_nsv/mitbih_train.npz",
        help="Source NPZ path.",
    )
    parser.add_argument(
        "--target",
        default="ecg_thesis/data/processed/phase6_daeac_record_splits_nsv/svdb_test.npz",
        help="Labeled target NPZ path for representative N/S/V waveform visualization.",
    )
    parser.add_argument("--source-name", default="MIT-BIH", help="Displayed source domain name.")
    parser.add_argument("--target-name", default="SVDB", help="Displayed target domain name.")
    parser.add_argument("--row", type=int, default=0, help="Morphology row to visualize.")
    parser.add_argument(
        "--output",
        default="ecg_thesis/docs/figures_thesis_slides/slide_domain_shift_mitbih_svdb_waveforms.png",
        help="Output PNG path.",
    )
    args = parser.parse_args()

    source_path = Path(args.source)
    target_path = Path(args.target)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    source_x, source_y, class_names, source_data = _load_domain(source_path, args.row)
    target_x, target_y, _, target_data = _load_domain(target_path, args.row)
    source_reps = _representative_waves(source_x, source_y, class_names)
    target_reps = _representative_waves(target_x, target_y, class_names)

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    gs = fig.add_gridspec(
        3,
        5,
        width_ratios=[1.1, 1.1, 1.38, 1.1, 1.1],
        left=0.055,
        right=0.965,
        top=0.84,
        bottom=0.12,
        wspace=0.28,
        hspace=0.22,
    )

    left_axes = [fig.add_subplot(gs[i, 0:2]) for i in range(3)]
    mid_ax = fig.add_subplot(gs[:, 2])
    right_axes = [fig.add_subplot(gs[i, 3:5]) for i in range(3)]

    fig.suptitle(
        "Dịch chuyển miền giữa miền nguồn và miền đích",
        fontsize=25,
        fontweight="bold",
        y=0.94,
        color="#101828",
    )
    _plot_wave_column(left_axes, source_reps, f"Nguồn: {args.source_name}")
    _plot_domain_shift_panel(mid_ax)
    _plot_wave_column(right_axes, target_reps, f"Đích: {args.target_name}")

    arrow_style = dict(arrowstyle="simple", color="#1D4F9A", mutation_scale=28, alpha=0.95)
    mid_ax.annotate("", xy=(-0.07, 0.62), xytext=(-0.21, 0.62), xycoords="axes fraction", arrowprops=arrow_style)
    mid_ax.annotate("", xy=(1.07, 0.62), xytext=(1.21, 0.62), xycoords="axes fraction", arrowprops=arrow_style)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"source={source_path}")
    print(f"target={target_path}")
    for domain_name, reps, data in (
        ("source", source_reps, source_data),
        ("target", target_reps, target_data),
    ):
        for class_name, (idx, _) in reps.items():
            record = _scalar(data["record"][idx]) if "record" in data.files else ""
            symbol = _scalar(data["symbol"][idx]) if "symbol" in data.files else ""
            print(f"{domain_name}.{class_name}: index={idx} record={record} symbol={symbol}")
    print(f"wrote={output}")
    print(f"wrote={output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()

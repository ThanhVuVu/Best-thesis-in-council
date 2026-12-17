from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_COLORS = {
    "N": "#2F6BFF",
    "S": "#C05A00",
    "V": "#138A45",
}


def _resolve_input_key(data: np.lib.npyio.NpzFile) -> str:
    for key in ("x_daeac", "x_macnn", "x", "X", "inputs", "data", "samples", "beats"):
        if key in data.files:
            return key
    raise KeyError(f"No known input key found. Available keys: {data.files}")


def _representative_indices(x: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict[str, int]:
    indices: dict[str, int] = {}
    for class_id, name in enumerate(class_names):
        class_idx = np.flatnonzero(y == class_id)
        if class_idx.size == 0:
            raise ValueError(f"No sample found for class {name!r}.")
        waves = x[class_idx]
        median_wave = np.median(waves, axis=0)
        distances = np.mean((waves - median_wave[None, :]) ** 2, axis=1)
        indices[name] = int(class_idx[int(np.argmin(distances))])
    return indices


def _plot_combined(
    waves: dict[str, np.ndarray],
    metadata: dict[str, dict[str, object]],
    output: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.7), sharey=True)
    t = np.arange(next(iter(waves.values())).shape[0])
    for ax, (name, wave) in zip(axes, waves.items()):
        ax.plot(t, wave, color=CLASS_COLORS.get(name, "#222222"), linewidth=2.4)
        ax.axhline(0.0, color="#D0D5DD", linewidth=0.9)
        class_title = {"N": "N - nhịp bình thường", "S": "S - nhịp trên thất", "V": "V - nhịp thất"}[name]
        ax.set_title(class_title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Mẫu chuẩn hóa", fontsize=9)
        ax.grid(True, axis="y", color="#EAECF0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#98A2B3")
    axes[0].set_ylabel("Biên độ z-score", fontsize=9)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_single(name: str, wave: np.ndarray, metadata: dict[str, object], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    t = np.arange(wave.shape[0])
    ax.plot(t, wave, color=CLASS_COLORS.get(name, "#222222"), linewidth=2.5)
    ax.axhline(0.0, color="#D0D5DD", linewidth=0.9)
    class_title = {"N": "N - nhịp bình thường", "S": "S - nhịp trên thất", "V": "V - nhịp thất"}[name]
    ax.set_title(class_title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Mẫu chuẩn hóa", fontsize=9)
    ax.set_ylabel("Biên độ z-score", fontsize=9)
    ax.grid(True, axis="y", color="#EAECF0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#98A2B3")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export representative N/S/V ECG beat waveforms for thesis slides.")
    parser.add_argument(
        "--npz",
        default="data/processed/phase6_daeac_record_splits_nsv/ds1_train.npz",
        help="NPZ file containing x, y, class_names and optional metadata.",
    )
    parser.add_argument(
        "--output-dir",
        default="docs/figures_thesis_slides",
        help="Directory where PNG figures will be written.",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=0,
        help="Input row to plot. For NSV runs, row 0 is the morphology row.",
    )
    args = parser.parse_args()

    npz_path = Path(args.npz)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(npz_path, allow_pickle=True)
    input_key = _resolve_input_key(data)
    x_all = np.asarray(data[input_key], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    class_names = [str(v) for v in data["class_names"].tolist()]
    if class_names != ["N", "S", "V"]:
        raise ValueError(f"Expected class_names ['N', 'S', 'V'], got {class_names}.")
    if x_all.ndim != 4:
        raise ValueError(f"Expected input shaped [N,C,R,T], got {x_all.shape}.")

    row = int(args.row)
    x = x_all[:, 0, row, :]
    indices = _representative_indices(x, y, class_names)
    waves: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, object]] = {}
    for name, idx in indices.items():
        waves[name] = x[idx].astype(np.float32)
        metadata[name] = {
            "index": idx,
            "record": data["record"][idx].item() if "record" in data.files and hasattr(data["record"][idx], "item") else (data["record"][idx] if "record" in data.files else ""),
            "symbol": data["symbol"][idx].item() if "symbol" in data.files and hasattr(data["symbol"][idx], "item") else (data["symbol"][idx] if "symbol" in data.files else ""),
        }

    _plot_combined(
        waves,
        metadata,
        output_dir / "slide03_representative_nsv_waveforms.png",
        "Hình thái beat ECG đại diện cho ba lớp N/S/V",
    )
    for name, wave in waves.items():
        _plot_single(name, wave, metadata[name], output_dir / f"slide03_waveform_{name}.png")

    print(f"input={npz_path}")
    print(f"input_key={input_key} row={row}")
    for name in class_names:
        info = metadata[name]
        print(f"{name}: index={info['index']} record={info['record']} symbol={info['symbol']}")
    print(f"wrote={output_dir / 'slide03_representative_nsv_waveforms.png'}")


if __name__ == "__main__":
    main()

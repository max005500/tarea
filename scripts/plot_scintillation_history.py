"""Grafica la evolución del entrenamiento de centelleo desde history.json."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history, output):
    if not history:
        raise ValueError("El historial no contiene épocas.")
    epochs = [item["epoch"] for item in history]
    train = [item["train_mse"] for item in history]
    valid = [item["valid_mse"] for item in history]
    if (any(not isinstance(epoch, int) or epoch < 1 for epoch in epochs)
            or any(a >= b for a, b in zip(epochs, epochs[1:]))
            or any(not math.isfinite(value) or value < 0 for value in train + valid)):
        raise ValueError("El historial contiene épocas o pérdidas inválidas.")
    best = min(range(len(valid)), key=valid.__getitem__)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for ax, values, label, color in zip(axes, (train, valid),
                                        ("Entrenamiento", "Validación"),
                                        ("tab:blue", "tab:orange")):
        ax.plot(epochs, values, marker=".", color=color, label=label)
        ax.set_ylabel("MSE (índice²)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[1].scatter([epochs[best]], [valid[best]], color="tab:red", zorder=3,
                    label=f"Mejor validación: época {epochs[best]}")
    axes[1].legend()
    axes[1].set_xlabel("Época")
    fig.suptitle("Evolución del entrenamiento de centelleo")
    temp = output.with_name(f".{output.stem}.tmp.png")
    try:
        fig.savefig(temp, dpi=160)
        temp.replace(output)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("El archivo de salida ya existe.")
    if args.output.suffix.lower() != ".png":
        parser.error("La salida debe ser un archivo PNG.")
    plot_history(json.loads(args.history.read_text()), args.output)
    print(f"Gráfica guardada en: {args.output}")


if __name__ == "__main__":
    main()

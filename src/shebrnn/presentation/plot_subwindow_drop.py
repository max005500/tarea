"""Visualize 10-subwindow per-polarity event thinning and single-window GRU/AR estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from shebrnn.domain.ar_models import ar_per_window, median_positive
from shebrnn.domain.coordinates import reference_xy
from shebrnn.domain.density import seleccionar_eventos
from shebrnn.infrastructure.models.inference import predict_rnn
from shebrnn.infrastructure.models.shebrnn import model_from_checkpoint


def main():
    parser = argparse.ArgumentParser(
        description="Ejemplo de caida por diez subventanas temporales."
    )
    parser.add_argument("mat", type=Path)
    parser.add_argument("--frame", type=int, default=11, help="Indice del frame (desde cero)")
    parser.add_argument("--ventana-ms", type=float, default=20)
    parser.add_argument("--perdida", type=float, default=0.675, help="Fraccion eliminada")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument(
        "--labels", action="store_true", help="Mostrar centroides de la camara normal"
    )
    parser.add_argument("--rnn", type=Path, help="Checkpoint GRU para estimar al final de la ventana")
    parser.add_argument("--ar-params", type=Path, help="Parametros de AR calibrados para esta ventana")
    parser.add_argument("--guardar", type=Path, help="Guardar en vez de abrir una ventana Qt")
    args = parser.parse_args()
    if args.frame < 0 or not np.isfinite(args.ventana_ms) or args.ventana_ms <= 0:
        parser.error("El frame debe ser no negativo y la ventana positiva.")
    if not np.isfinite(args.perdida) or not 0 <= args.perdida <= 1:
        parser.error("La perdida debe estar entre 0 y 1.")

    import matplotlib

    if not args.guardar:
        matplotlib.use("QtAgg")
    import matplotlib.pyplot as plt

    variables = ["events", "tvec_ev"]
    if args.labels:
        variables.extend(["xPos_Frame", "yPos_Frame"])
    data = loadmat(args.mat, simplify_cells=True, variable_names=variables)
    frames = np.asarray(data["tvec_ev"]).ravel()
    if args.frame >= len(frames):
        parser.error(f"El archivo solo tiene {len(frames)} frames.")
    fin = float(frames[args.frame])
    inicio = fin - args.ventana_ms * 1000
    events = {k: np.asarray(data["events"][k]).ravel() for k in ("ts", "x", "y", "p")}
    order = np.argsort(events["ts"], kind="stable")
    events = {k: v[order] for k, v in events.items()}
    ventana = (events["ts"] >= inicio) & (events["ts"] <= fin)
    events = {k: v[ventana] for k, v in events.items()}
    checkpoint = None
    max_events = None
    if args.rnn:
        import torch

        checkpoint = torch.load(args.rnn, map_location="cpu", weights_only=True)
        if checkpoint.get("window_us", 10000) != args.ventana_ms * 1000:
            parser.error("La ventana debe coincidir con la ventana del checkpoint.")
        max_events = checkpoint.get("max_events", 512)
    ar_params = None
    if args.ar_params:
        ar_params = json.loads(args.ar_params.read_text())
        if ar_params["window_us"] != args.ventana_ms * 1000 or ar_params["query_delay_us"] != 0:
            parser.error(
                "Los parametros AR deben estar calibrados para esta ventana y sin desplazamiento."
            )
        if max_events is not None and max_events != ar_params["max_events"]:
            parser.error("El limite de eventos del AR y del checkpoint debe coincidir.")
        max_events = ar_params["max_events"]
    if max_events is not None:
        events = {k: v[-max_events:] for k, v in events.items()}
    if not len(events["ts"]):
        raise ValueError("No hay eventos en la ventana elegida.")
    if args.labels:
        labels = {}
        for coord in ("x", "y"):
            key = f"{coord}Pos_Frame"
            if key not in data:
                raise ValueError(f"El archivo no contiene {key}.")
            labels[coord] = np.asarray(data[key]).ravel()
            if len(labels[coord]) != len(frames):
                raise ValueError(f"{key} y tvec_ev deben tener la misma longitud.")
        frame_mask = (frames >= inicio) & (frames <= fin)
    bordes, subventana, conservar = seleccionar_eventos(
        events["ts"],
        events["p"],
        inicio,
        fin,
        args.perdida,
        np.random.default_rng(args.semilla),
    )
    estimates = {}
    retained = {k: v[conservar] for k, v in events.items()}
    if checkpoint is not None:
        import torch

        if len(retained["ts"]):
            estimates["GRU"] = predict_rnn(
                args.rnn,
                retained["ts"],
                retained["x"],
                retained["y"],
                retained["p"],
                np.array([fin]),
            )[0]
        else:
            model = model_from_checkpoint(checkpoint).eval()
            model.load_state_dict(checkpoint["model"])
            with torch.inference_mode():
                pred = model(torch.zeros((1, 1, 4)), torch.ones(1, dtype=torch.long))[0].numpy()
            estimates["GRU"] = (
                pred
                * checkpoint.get("output_normalization_scale", 1.0)
                / checkpoint.get("target_scale_from_pixels", 1.0)
                + reference_xy(checkpoint)
            )
    if ar_params:
        if len(retained["ts"]):
            batch = {key: value[None, :] for key, value in retained.items()}
            positive = batch["p"] > 0
            all_events = np.ones_like(positive, dtype=bool)
            median = median_positive(batch, positive)[0]
            original = np.empty(2)
            custom = np.empty(2)
            for axis in range(2):
                alpha, offset = ar_params["original_params_xy_alpha_offset"][axis]
                original[axis] = ar_per_window(batch, positive, alpha)[0, axis] + offset
                alpha, weight, offset = ar_params["custom_params_xy_alpha_weight_offset"][axis]
                base = ar_per_window(batch, all_events, alpha)[0, axis]
                custom[axis] = base + weight * (median[axis] - base) + offset
            estimates["AR normal"] = original
            estimates["AR personalizado"] = custom
        else:
            estimates["AR normal"] = estimates["AR personalizado"] = np.full(2, np.nan)
    relative_ms = (events["ts"] - inicio) / 1000
    edge_ms = (bordes - inicio) / 1000
    colors = {1: "#1674c4", -1: "#df554b"}

    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharey="row", layout="constrained")
    counts = np.zeros((2, 2, 10), dtype=int)
    for col, selection in enumerate((np.ones(len(conservar), dtype=bool), conservar)):
        for row, coord in enumerate(("x", "y")):
            ax = axes[row, col]
            for signo in (1, -1):
                mask = selection & (events["p"] == signo)
                ax.scatter(
                    relative_ms[mask],
                    events[coord][mask],
                    s=13,
                    alpha=0.8,
                    color=colors[signo],
                    label=f"Polaridad {signo:+d}",
                )
            if args.labels:
                ax.scatter(
                    (frames[frame_mask] - inicio) / 1000,
                    labels[coord][frame_mask],
                    s=55,
                    marker="x",
                    linewidths=2,
                    color="#efaa00",
                    label="Label camara normal",
                    zorder=4,
                )
            if col == 1:
                for name, marker, color in (
                    ("GRU", "D", "#8e44ad"),
                    ("AR normal", "^", "#087f5b"),
                    ("AR personalizado", "s", "#df7200"),
                ):
                    if name in estimates and np.isfinite(estimates[name][row]):
                        ax.scatter(
                            [args.ventana_ms],
                            [estimates[name][row]],
                            s=70,
                            marker=marker,
                            color=color,
                            edgecolors="white",
                            label=name,
                            zorder=5,
                            clip_on=False,
                        )
            for edge in edge_ms[1:-1]:
                ax.axvline(edge, color="grey", lw=0.7, alpha=0.6)
            ax.set_xlim(
                0,
                args.ventana_ms * 1.03 if (args.labels or estimates) else args.ventana_ms,
            )
            ax.set_ylabel(f"{coord.upper()} (px)")
            ax.grid(axis="y", alpha=0.2)
            if row == 0:
                ax.set_title(
                    ("Original" if col == 0 else "Despues de la caida")
                    + f" ({selection.sum()} eventos)"
                )
                ax.legend(loc="upper right")
        for j, signo in enumerate((1, -1)):
            counts[col, j] = np.bincount(
                subventana[selection & (events["p"] == signo)], minlength=10
            )
        ax = axes[2, col]
        center = (edge_ms[:-1] + edge_ms[1:]) / 2
        width = args.ventana_ms / 10 * 0.8
        ax.bar(center, counts[col, 0], width, color=colors[1], label="+")
        ax.bar(center, counts[col, 1], width, bottom=counts[col, 0], color=colors[-1], label="-")
        ax.set_xticks(center, [str(i) for i in range(1, 11)])
        ax.set_xlabel("Subventana")
        ax.set_ylabel("Cantidad de eventos")
    axes[2, 1].set_ylim(axes[2, 0].get_ylim())
    for ax in axes[1]:
        ax.set_xlabel("Tiempo desde el inicio de la ventana (ms)")
    fig.suptitle(
        f"{args.mat.name} | frame {args.frame} | "
        f"perdida solicitada {args.perdida:.1%} | semilla {args.semilla}"
    )
    print(f"Ventana [{inicio:g}, {fin:g}] us; {args.ventana_ms / 10:g} ms por subventana")
    print("Subventana  originales (+/-)  conservados (+/-)")
    for i in range(10):
        print(
            f"{i + 1:>10}  {counts[0, 0, i]:>7}/{counts[0, 1, i]:<7}"
            f"  {counts[1, 0, i]:>7}/{counts[1, 1, i]:<7}"
        )
    print(
        f"Total: {len(conservar)} originales, {conservar.sum()} conservados; "
        f"perdida real {1 - conservar.mean():.1%}"
    )
    for name, estimate in estimates.items():
        if not np.isfinite(estimate).all():
            print(f"{name}: sin estimacion (no hay eventos positivos suficientes).")
        else:
            detail = ""
            if args.labels:
                error = estimate - np.array([labels[c][args.frame] for c in "xy"])
                detail = f"; error X/Y: {error[0]:+.3f}/{error[1]:+.3f} px"
            print(f"{name}: X/Y = {estimate[0]:.3f}/{estimate[1]:.3f} px{detail}")
    if args.guardar:
        fig.savefig(args.guardar, dpi=160)
        print(f"Figura: {args.guardar}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

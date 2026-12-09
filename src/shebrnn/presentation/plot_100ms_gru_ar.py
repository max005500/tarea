"""Plot a 100 ms interval with 1 ms GRU (20 ms context) and AR estimates under simulated drops."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from shebrnn.domain.ar_models import ar_window_prediction
from shebrnn.domain.density import encode_dt, thin_density_subwindows
from shebrnn.infrastructure.models.shebrnn import model_from_checkpoint

WINDOW_US = 20_000.0
MAX_EVENTS = 1024
DEFAULT_CHECKPOINT = Path("exports/gru_20ms_portable/shebrnn_epoch_19.pt")
DEFAULT_AR_PARAMS = Path(
    "experiments/runs/shebrnn_20ms_subventanas/calibracion_ar_mismas_ventanas.json"
)


def preparar_ventana_20ms(timestamps_us, x, y, polaridad, consulta_us):
    ts = np.asarray(timestamps_us, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(polaridad, dtype=np.float64)
    right = np.searchsorted(ts, consulta_us, side="right")
    left = np.searchsorted(ts, consulta_us - WINDOW_US, side="left")
    start = max(left, right - MAX_EVENTS)
    ts, x_arr, y_arr, p_arr = (a[start:right] for a in (ts, x_arr, y_arr, p_arr))
    count = len(ts)
    features = np.zeros((1, MAX_EVENTS, 4), dtype=np.float32)
    if count:
        features[0, :count, 0] = x_arr
        features[0, :count, 1] = y_arr
        features[0, :count, 2] = np.where(p_arr > 0, 1.0, -1.0)
        dt = np.diff(ts, prepend=ts[0]).astype(np.float32)
        dt = np.clip(dt, 0.0, WINDOW_US)
        features[0, :count, 3] = np.log1p(dt) / np.log1p(WINDOW_US)
    result = torch.from_numpy(features).to(torch.float16).to(torch.float32)
    result[:, :, 3] = torch.expm1(result[:, :, 3] * math.log1p(WINDOW_US)).clamp(
        0, WINDOW_US
    ) / WINDOW_US
    return result, torch.tensor([max(count, 1)], dtype=torch.int64)


def reducir_ventanas(inputs, lengths, bins, perdida, semilla):
    if perdida == 0:
        return inputs, lengths
    stored = inputs.clone()
    dt_log = torch.log1p(stored[:, :, 3] * 20000) / math.log1p(20000)
    stored[:, :, 3] = dt_log.to(torch.float16).to(torch.float32)
    reduced, new_lengths = thin_density_subwindows(
        stored,
        lengths,
        bins,
        torch.full((len(lengths),), perdida),
        20000,
        True,
        torch.Generator().manual_seed(semilla),
    )
    return encode_dt(reduced, 20000, True, "linear"), new_lengths


def main():
    parser = argparse.ArgumentParser(description="Grafica 100 ms con GRU y AR cada 1 ms.")
    parser.add_argument("mat", type=Path, help="Archivo MAT de una subapertura")
    parser.add_argument(
        "--inicio-ms",
        type=float,
        default=80.0,
        help="Inicio del grafico en ms desde el primer frame (por defecto 80)",
    )
    parser.add_argument(
        "--perdidas",
        type=float,
        nargs="+",
        default=[0.0],
        help="Porcentajes de perdida simulada, por ejemplo 0 50 98.5",
    )
    parser.add_argument("--semilla", type=int, default=42, help="Semilla de la reduccion")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--ar-params", type=Path, default=DEFAULT_AR_PARAMS)
    parser.add_argument("--guardar", type=Path, help="Guardar PNG en vez de abrir Qt")
    args = parser.parse_args()
    if not np.isfinite(args.inicio_ms):
        parser.error("--inicio-ms debe ser finito.")
    if any(not np.isfinite(p) or p < 0 or p >= 100 for p in args.perdidas):
        parser.error("Las perdidas deben estar en el intervalo [0, 100).")

    import matplotlib

    matplotlib.use("Agg" if args.guardar else "QtAgg")
    import matplotlib.pyplot as plt

    data = loadmat(
        args.mat,
        simplify_cells=True,
        variable_names=["events", "tvec_ev", "xPos_Frame", "yPos_Frame"],
    )
    frames = np.asarray(data["tvec_ev"], dtype=np.float64).ravel()
    labels = np.column_stack([np.asarray(data[f"{axis}Pos_Frame"]).ravel() for axis in "xy"])
    if not len(frames) or len(frames) != len(labels):
        parser.error("Los tiempos y labels de los frames no son compatibles.")
    events = {key: np.asarray(data["events"][key]).ravel() for key in ("ts", "x", "y", "p")}
    order = np.argsort(events["ts"])
    events = {key: value[order] for key, value in events.items()}
    start = frames[0] + args.inicio_ms * 1000
    query = start + np.arange(101, dtype=np.float64) * 1000
    if query[0] < frames[0] or query[-1] > frames[-1]:
        parser.error("El intervalo de 100 ms debe estar dentro de los tiempos de frames.")

    with args.ar_params.open() as file:
        params = json.load(file)
    if (params["window_us"], params["max_events"], params["query_delay_us"]) != (20000, 1024, 0):
        raise ValueError("Los parametros AR no corresponden a ventanas de 20 ms.")

    samples = [
        preparar_ventana_20ms(events["ts"], events["x"], events["y"], events["p"], t)
        for t in query
    ]
    inputs = torch.cat([sample[0] for sample in samples])
    lengths = torch.cat([sample[1] for sample in samples])
    bins = torch.full((len(query), 1024), 15, dtype=torch.uint8)
    for i, t in enumerate(query):
        right = np.searchsorted(events["ts"], t, side="right")
        left = max(np.searchsorted(events["ts"], t - 20000, side="left"), right - 1024)
        ts = events["ts"][left:right]
        indices = np.clip(np.floor((ts - (t - 20000)) / 2000), 0, 9).astype(np.uint8)
        bins[i, : len(indices)] = torch.from_numpy(indices)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(ckpt).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    output_scale = ckpt.get("output_normalization_scale", 1.0)

    original_count = int((bins < 10).sum())
    results = []
    for perdida in args.perdidas:
        reduced, new_lengths = reducir_ventanas(inputs, lengths, bins, perdida / 100, args.semilla)
        with torch.inference_mode():
            gru = (model(reduced, new_lengths) * output_scale).cpu().numpy()
        ar = ar_window_prediction(
            reduced, new_lengths, params["original_params_xy_alpha_offset"]
        ).numpy()
        custom = ar_window_prediction(
            reduced, new_lengths, params["custom_params_xy_alpha_weight_offset"], True
        ).numpy()
        retained = int((reduced[:, :, 2] != 0).sum())
        results.append((perdida, gru, ar, custom))
        actual = (
            f"{100 * (1 - retained / original_count):.2f}%"
            if original_count
            else "no definida: sin eventos"
        )
        print(
            f"Perdida solicitada {perdida:g}%: {retained}/{original_count} eventos "
            f"retenidos en ventanas (perdida real agregada {actual}). "
            f"Sin AR normal/personalizado: {np.isnan(ar).any(axis=1).sum()}/"
            f"{np.isnan(custom).any(axis=1).sum()}; ventanas vacias: "
            f"{int((reduced[:, :, 2] != 0).sum(dim=1).eq(0).sum())}."
        )

    event_mask = (events["ts"] >= start) & (events["ts"] <= query[-1])
    frame_mask = (frames >= start) & (frames <= query[-1])
    print(f"Intervalo: {args.inicio_ms:g} a {args.inicio_ms + 100:g} ms desde el primer frame.")
    print(
        f"Eventos originales de referencia: {event_mask.sum()}; labels: {frame_mask.sum()}; "
        f"consultas: {len(query)} por modelo y condicion."
    )

    fig, axes = plt.subplots(
        2,
        len(results),
        figsize=(6 * len(results) + 2, 8),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for axis, coord in enumerate("xy"):
        for column, (perdida, gru, ar, custom) in enumerate(results):
            ax = axes[axis, column]
            ax.scatter(
                (events["ts"][event_mask] - start) / 1000,
                events[coord][event_mask],
                s=5,
                alpha=0.12,
                color="#777777",
                label="Eventos originales (referencia)",
            )
            ax.scatter(
                (frames[frame_mask] - start) / 1000,
                labels[frame_mask, axis],
                marker="x",
                s=50,
                linewidths=2,
                color="#d99500",
                label="Labels cámara normal",
                zorder=5,
            )
            for prediction, name, color in (
                (gru, "GRU 20 ms", "#8e44ad"),
                (ar, "AR normal", "#087f5b"),
                (custom, "AR personalizado", "#df7200"),
            ):
                ax.plot(
                    (query - start) / 1000,
                    prediction[:, axis],
                    linewidth=1.2,
                    color=color,
                    label=name,
                    zorder=4,
                )
            if axis == 0:
                ax.set_title(f"Pérdida solicitada: {perdida:g}%")
            if column == 0:
                ax.set_ylabel(f"{coord.upper()} (px locales)")
            if axis == 1:
                ax.set_xlabel("Tiempo desde el inicio (ms)")
            ax.set_xlim(0, 100)
            ax.grid(alpha=0.2)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=5, fontsize=9)
    fig.suptitle("100 ms | estimaciones cada 1 ms | ventanas de 20 ms | AR reiniciados")
    if args.guardar:
        fig.savefig(args.guardar, dpi=160)
        print(f"Figura: {args.guardar}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

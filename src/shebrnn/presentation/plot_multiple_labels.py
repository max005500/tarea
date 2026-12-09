"""Visualize multiple consecutive labels alongside independent-window GRU and AR estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from shebrnn.domain.ar_models import ar_window_prediction
from shebrnn.domain.coordinates import input_scale, reference_xy
from shebrnn.domain.density import encode_dt, seleccionar_eventos
from shebrnn.infrastructure.models.shebrnn import model_from_checkpoint


def reduced_windows(events, frame_times, window_us, max_events, drop, rng):
    windows = []
    for end in frame_times:
        left = np.searchsorted(events["ts"], end - window_us, side="left")
        right = np.searchsorted(events["ts"], end, side="right")
        left = max(left, right - max_events)
        original = {key: value[left:right] for key, value in events.items()}
        _, _, keep = seleccionar_eventos(
            original["ts"], original["p"], end - window_us, end, drop, rng
        )
        windows.append((original, {key: value[keep] for key, value in original.items()}))
    return windows


def predict_windows(windows, checkpoint, ar_params, device):
    window_us = checkpoint.get("window_us", 10000)
    if (
        ar_params["window_us"] != window_us
        or ar_params["max_events"] != checkpoint.get("max_events", 512)
        or ar_params["query_delay_us"] != 0
    ):
        raise ValueError(
            "Los parametros AR deben corresponder al checkpoint y terminar en cada frame."
        )
    lengths = torch.tensor(
        [max(1, len(retained["ts"])) for _, retained in windows], dtype=torch.long
    )
    width = max(lengths).item()
    raw = torch.zeros((len(windows), width, 4), dtype=torch.float32)
    for i, (_, retained) in enumerate(windows):
        count = len(retained["ts"])
        if not count:
            continue
        raw[i, :count, 0] = torch.from_numpy(retained["x"].astype(np.float32))
        raw[i, :count, 1] = torch.from_numpy(retained["y"].astype(np.float32))
        raw[i, :count, 2] = torch.from_numpy(retained["p"].astype(np.float32))
        dt = np.diff(retained["ts"], prepend=retained["ts"][0]).astype(np.float32)
        raw[i, :count, 3] = torch.from_numpy(np.clip(dt, 0, window_us))

    reference = reference_xy(checkpoint)
    features = raw.clone()
    valid = features[:, :, 2] != 0
    for axis in range(2):
        features[:, :, axis] = torch.where(
            valid, (features[:, :, axis] - reference[axis]) * input_scale(checkpoint), 0
        )
    normalize_dt = checkpoint.get("normalize_dt", True)
    if normalize_dt:
        features[:, :, 3] = torch.log1p(features[:, :, 3]) / np.log1p(window_us)
    features = encode_dt(features, window_us, normalize_dt, checkpoint.get("dt_encoding", "log"))
    model = model_from_checkpoint(checkpoint).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    with torch.inference_mode():
        prediction = model(features.to(device), lengths).cpu().numpy()
        prediction *= checkpoint.get("output_normalization_scale", 1.0)
        prediction /= checkpoint.get("target_scale_from_pixels", 1.0)
        prediction += reference
        ar_original = ar_window_prediction(
            raw, lengths, ar_params["original_params_xy_alpha_offset"]
        ).numpy()
        ar_custom = ar_window_prediction(
            raw, lengths, ar_params["custom_params_xy_alpha_weight_offset"], True
        ).numpy()
    return prediction, ar_original, ar_custom


def main():
    parser = argparse.ArgumentParser(
        description="Muestra varios labels y estimaciones sobre ventanas independientes."
    )
    parser.add_argument("mat", type=Path)
    parser.add_argument("--rnn", type=Path, required=True)
    parser.add_argument("--ar-params", type=Path, required=True)
    parser.add_argument("--frame-inicial", type=int, default=8)
    parser.add_argument("--cantidad", type=int, default=10)
    parser.add_argument("--perdida", type=float, default=0.985)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--guardar", type=Path, help="Guardar en vez de abrir Qt")
    args = parser.parse_args()
    if args.frame_inicial < 0 or args.cantidad < 1 or not 0 <= args.perdida <= 1:
        parser.error("Frame, cantidad o fraccion de perdida invalidos.")

    import matplotlib

    if not args.guardar:
        matplotlib.use("QtAgg")
    import matplotlib.pyplot as plt

    data = loadmat(
        args.mat,
        simplify_cells=True,
        variable_names=["events", "tvec_ev", "xPos_Frame", "yPos_Frame"],
    )
    times = np.asarray(data["tvec_ev"], dtype=np.float64).ravel()
    labels = np.column_stack([np.asarray(data[f"{c}Pos_Frame"]).ravel() for c in "xy"])
    if len(labels) != len(times) or args.frame_inicial + args.cantidad > len(times):
        parser.error("La grabacion no contiene la cantidad solicitada de labels.")
    if np.any(np.diff(times) < 0):
        parser.error("Los tiempos de frame deben estar ordenados.")
    times = times[args.frame_inicial : args.frame_inicial + args.cantidad]
    labels = labels[args.frame_inicial : args.frame_inicial + args.cantidad]
    events = {key: np.asarray(data["events"][key]).ravel() for key in ("ts", "x", "y", "p")}
    order = np.argsort(events["ts"], kind="stable")
    events = {key: value[order] for key, value in events.items()}
    checkpoint = torch.load(args.rnn, map_location="cpu", weights_only=True)
    ar_params = json.loads(args.ar_params.read_text())
    window_us = checkpoint.get("window_us", 10000)
    max_events = checkpoint.get("max_events", 512)
    if window_us <= 0 or max_events < 1:
        parser.error("Ventana o limite de eventos invalidos en el checkpoint.")
    windows = reduced_windows(
        events, times, window_us, max_events, args.perdida, np.random.default_rng(args.semilla)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gru, ar, custom = predict_windows(windows, checkpoint, ar_params, device)
    origin = times[0] - window_us
    display = (events["ts"] >= origin) & (events["ts"] <= times[-1])
    frame_ms = (times - origin) / 1000
    retained = {key: np.concatenate([window[1][key] for window in windows]) for key in events}
    print(
        f"Frames {args.frame_inicial}-{args.frame_inicial + args.cantidad - 1}: "
        f"{args.cantidad} labels en {(times[-1] - times[0]) / 1000:.3f} ms; "
        f"contexto GRU {window_us / 1000:g} ms."
    )
    print(
        "Eventos originales/conservados por ventana:",
        [(len(original["ts"]), len(sparse["ts"])) for original, sparse in windows],
    )
    print(
        f"Ventanas sin estimacion AR (sin positivos): "
        f"{np.isnan(ar).any(axis=1).sum()}/{len(times)}."
    )

    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, layout="constrained")
    for axis, coord in enumerate("xy"):
        ax = axes[axis]
        ax.scatter(
            (events["ts"][display] - origin) / 1000,
            events[coord][display],
            color="#a0a0a0",
            s=7,
            alpha=0.12,
            label="Eventos originales",
        )
        for polarity, color in ((1, "#1674c4"), (-1, "#df554b")):
            mask = retained["p"] == polarity
            ax.scatter(
                (retained["ts"][mask] - origin) / 1000,
                retained[coord][mask],
                color=color,
                s=22,
                alpha=0.9,
                label=f"Conservados {polarity:+d}",
                zorder=3,
            )
        ax.scatter(
            frame_ms,
            labels[:, axis],
            marker="x",
            s=65,
            linewidths=2,
            color="#d99500",
            label="Labels cámara normal",
            zorder=5,
        )
        for prediction, name, color in (
            (gru, "GRU 10 ms", "#8e44ad"),
            (ar, "AR normal", "#087f5b"),
            (custom, "AR personalizado", "#df7200"),
        ):
            ax.plot(
                frame_ms,
                prediction[:, axis],
                marker=".",
                linewidth=1.2,
                color=color,
                label=name,
                zorder=4,
            )
        for time in frame_ms:
            ax.axvline(time, color="#888888", linewidth=0.5, alpha=0.3)
        ax.set_ylabel(f"{coord.upper()} (px)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left", ncol=3, fontsize=9)
    axes[1].set_xlabel("Tiempo desde el inicio de la primera ventana (ms)")
    fig.suptitle(
        f"{args.mat.name} | {len(times)} labels | contexto {window_us / 1000:g} ms | "
        f"pérdida solicitada {args.perdida:.1%}"
    )
    if args.guardar:
        fig.savefig(args.guardar, dpi=160)
        print(f"Figura: {args.guardar}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

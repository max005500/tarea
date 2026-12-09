"""Visualize raw .mat event recordings alongside frame centroids, AR(1), and SHEBRNN predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from shebrnn.domain.ar_models import AR1_DELAY_US, _event_ar1, fit_event_ar1
from shebrnn.domain.coordinates import (
    ARCSEC_PER_EVENT_PIXEL,
    coordinate_scale,
    input_scale,
    reference_xy,
)
from shebrnn.infrastructure.models.inference import (
    RNN_MAX_EVENTS,
    RNN_WINDOW_US,
    predict_rnn,
)


def plot_mat(
    path,
    start=None,
    end=None,
    ar1=False,
    rnn=None,
    step_us=100.0,
    unit="pixel",
    reference=(0.0, 0.0),
    arcsec_per_pixel=ARCSEC_PER_EVENT_PIXEL,
    show_reference=False,
    drop_fraction=0.0,
    seed=42,
):
    if not 0 <= drop_fraction < 1:
        raise ValueError("La fraccion eliminada debe estar entre 0 y 1 (sin incluir 1).")
    reference = reference_xy({"reference_xy_pixels": reference})
    if show_reference:
        unit = "arcsec"
    if unit not in {"pixel", "arcsec"}:
        raise ValueError(f"Unidad de visualizacion no soportada: {unit}")
    display_scale = coordinate_scale(unit, arcsec_per_pixel)
    variables = ["events", "tvec_ev", "xPos_Frame", "yPos_Frame"]
    if ar1:
        variables.extend(["xPos_AR1", "yPos_AR1"])
    data = loadmat(
        path,
        simplify_cells=True,
        variable_names=variables,
    )
    if ar1 and not {"xPos_AR1", "yPos_AR1"} <= data.keys():
        raise ValueError("El archivo no contiene xPos_AR1 e yPos_AR1.")
    if (ar1 or rnn) and (not np.isfinite(step_us) or step_us <= 0):
        raise ValueError("--paso-us debe ser positivo.")
    events = data["events"]
    if drop_fraction:
        count = np.asarray(events["ts"]).size
        remove = round(count * drop_fraction)
        keep = np.ones(count, dtype=bool)
        keep[np.random.default_rng(seed).choice(count, remove, replace=False)] = False
        events = {key: np.asarray(events[key]).ravel()[keep] for key in ("ts", "x", "y", "p")}
        if not keep.any():
            raise ValueError("La reduccion dejo la grabacion sin eventos.")
        print(f"Densidad simulada: {keep.sum()}/{count} eventos conservados.")
    raw_event_time = np.asarray(events["ts"], dtype=np.float64).ravel()
    raw_frame_time = np.asarray(data["tvec_ev"], dtype=np.float64).ravel()
    if not raw_frame_time.size:
        raise ValueError("El archivo no contiene tiempos de frames en tvec_ev.")

    # Usar el mismo origen temporal para ambas cámaras.
    origin = raw_frame_time[0]
    event_time = (raw_event_time - origin) / 1e6
    frame_time = (raw_frame_time - origin) / 1e6
    lo = -np.inf if start is None else start
    hi = np.inf if end is None else end
    event_mask = (event_time >= lo) & (event_time <= hi)
    frame_mask = (frame_time >= lo) & (frame_time <= hi)
    if not event_mask.any() and not frame_mask.any():
        raise ValueError("No hay eventos ni frames en el intervalo indicado.")

    if ar1 or rnn:
        order = np.argsort(raw_event_time, kind="stable")
        sorted_time = raw_event_time[order]
        grid_lo = frame_time[0] if start is None else start
        grid_hi = frame_time[-1] if end is None else end
        fine_raw = origin + np.arange(grid_lo * 1e6, grid_hi * 1e6 + step_us / 2, step_us)
        fine_time = (fine_raw - origin) / 1e6
    if rnn:
        rnn_pred = predict_rnn(
            rnn,
            sorted_time,
            np.asarray(events["x"], dtype=np.float32).ravel()[order],
            np.asarray(events["y"], dtype=np.float32).ravel()[order],
            np.asarray(events["p"]).ravel()[order],
            fine_raw,
        )

    fig, axes = plt.subplots(
        2,
        2 if show_reference else 1,
        sharex=True,
        figsize=(16, 8) if show_reference else (12, 7),
        layout="constrained",
        squeeze=False,
    )
    fig.set_facecolor("#0b1220")
    for i, coord in enumerate(("x", "y")):
        event_pos = np.asarray(events[coord]).ravel()
        frame_pos = np.asarray(data[f"{coord}Pos_Frame"]).ravel()
        if ar1:
            positive = np.asarray(events["p"]).ravel()[order] > 0
            sorted_pos = event_pos[order]
            mae, alpha, offset = fit_event_ar1(
                sorted_time,
                sorted_pos,
                positive,
                raw_frame_time,
                np.asarray(data[f"{coord}Pos_AR1"], dtype=np.float64).ravel(),
            )
            print(
                f"AR(1) {coord}: alpha={alpha:.5f}, offset={offset:+.3f} px, "
                f"MAE vs AR(1) guardado={mae:.3f} px"
            )
            ar1_pred = _event_ar1(sorted_time, sorted_pos, positive, fine_raw, alpha, offset)
        for column, ax in enumerate(axes[i]):
            ax.set_facecolor("#101d30")
            ax.tick_params(colors="#e2e8f0")
            for spine in ax.spines.values():
                spine.set_color("#94a3b8")
            crop_view = show_reference and column == 0
            scale = 1.0 if crop_view else display_scale
            # El .mat ya esta centrado; +25 solo reconstruye indices [0, 49] para mostrar la referencia.
            shift = 25.0 if crop_view else -reference[i]
            ax.scatter(
                event_time[event_mask],
                (event_pos[event_mask] + shift) * scale,
                color="#36bfff",
                s=4,
                alpha=0.7,
                linewidths=0,
                label="Cámara de eventos",
            )
            ax.plot(
                frame_time[frame_mask],
                (frame_pos[frame_mask] + shift) * scale,
                color="#ff9f43",
                linewidth=1.5,
                marker=".",
                markersize=4,
                zorder=3,
                label="Centroide cámara normal",
            )
            if ar1:
                ax.plot(
                    fine_time,
                    (ar1_pred + shift) * scale,
                    color="#67e8a2",
                    linewidth=1.2,
                    zorder=2.5,
                    label=f"AR(1) por eventos ({step_us:g} µs)",
                )
            if rnn:
                ax.plot(
                    fine_time,
                    (rnn_pred[:, i] + shift) * scale,
                    color="#d7a1ff",
                    linewidth=1.2,
                    zorder=4,
                    label=f"SHEBRNN ({step_us:g} µs)",
                )
            if show_reference:
                zero = reference[i] + 25.0 if crop_view else 0.0
                ax.axhline(
                    zero,
                    color="#e2e8f0",
                    linestyle="--",
                    linewidth=1,
                    label=f"Referencia: {zero:g} {'px' if crop_view else 'arcsec'}",
                )
                ax.set_title(
                    "Coordenadas del recorte y referencia"
                    if crop_view
                    else "Pendiente angular respecto a la referencia",
                    color="#e2e8f0",
                )
            label = (
                f"{coord.upper()} (px del recorte)"
                if crop_view
                else (
                    f"Pendiente {coord.upper()} (arcsec)"
                    if unit == "arcsec"
                    else f"{coord.upper()} (px locales)"
                )
            )
            ax.set_ylabel(label, color="#e2e8f0")
            ax.grid(color="#94a3b8", alpha=0.2)
            legend = ax.legend(loc="upper right", facecolor="#101d30", edgecolor="#94a3b8")
            for text in legend.get_texts():
                text.set_color("#e2e8f0")

    for ax in axes[-1]:
        ax.set_xlabel("Tiempo desde el primer frame (s)", color="#e2e8f0")
        ax.set_xlim(left=start, right=end)
    title = path.stem
    if drop_fraction:
        title += f" | {drop_fraction:.0%} de eventos eliminados (simulado)"
    fig.suptitle(title, color="#e2e8f0")
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Grafica X e Y de los eventos y las etiquetas de un archivo .mat.",
    )
    parser.add_argument(
        "mat", type=Path, help="Archivo de una subapertura de data/raw/Data_DISTRIBUTE"
    )
    parser.add_argument("--inicio", type=float, help="Inicio en segundos desde el primer frame")
    parser.add_argument("--fin", type=float, help="Fin en segundos desde el primer frame")
    parser.add_argument(
        "--ar1",
        action="store_true",
        help="Agrega el AR(1) por eventos, ajustado al AR(1) del .mat",
    )
    parser.add_argument(
        "--rnn", type=Path, help="Checkpoint SHEBRNN, por ejemplo shebrnn_epoch_100.pt"
    )
    parser.add_argument(
        "--paso-us", type=float, default=100.0, help="Paso temporal de AR(1)/RNN en µs"
    )
    parser.add_argument(
        "--unidad",
        choices=["pixel", "arcsec"],
        default="pixel",
        help="Unidad de todas las coordenadas del grafico",
    )
    parser.add_argument(
        "--ref-x", type=float, default=0.0, help="Referencia X en pixeles locales del .mat"
    )
    parser.add_argument(
        "--ref-y", type=float, default=0.0, help="Referencia Y en pixeles locales del .mat"
    )
    parser.add_argument("--arcsec-per-pixel", type=float, default=ARCSEC_PER_EVENT_PIXEL)
    parser.add_argument(
        "--ver-referencia",
        action="store_true",
        help="Compara posiciones del recorte con pendientes en arcsec",
    )
    parser.add_argument(
        "--guardar", type=Path, help="Guarda la figura en vez de abrir una ventana"
    )
    parser.add_argument(
        "--quitar-eventos",
        type=float,
        default=0.0,
        help="Fraccion de eventos eliminados de la grabacion antes de inferir (ej. 0.7)",
    )
    parser.add_argument("--semilla", type=int, default=42, help="Semilla de la reduccion de eventos")
    args = parser.parse_args()
    if any(t is not None and not np.isfinite(t) for t in (args.inicio, args.fin)):
        parser.error("--inicio y --fin deben ser finitos")
    if args.inicio is not None and args.fin is not None and args.inicio >= args.fin:
        parser.error("--inicio debe ser menor que --fin")

    try:
        fig = plot_mat(
            args.mat,
            args.inicio,
            args.fin,
            ar1=args.ar1,
            rnn=args.rnn,
            step_us=args.paso_us,
            unit=args.unidad,
            reference=(args.ref_x, args.ref_y),
            arcsec_per_pixel=args.arcsec_per_pixel,
            show_reference=args.ver_referencia,
            drop_fraction=args.quitar_eventos,
            seed=args.semilla,
        )
        if args.guardar:
            fig.savefig(args.guardar, dpi=160)
        else:
            plt.show()
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

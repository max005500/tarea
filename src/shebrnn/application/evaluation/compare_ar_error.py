"""Compare SHEBRNN vs fixed AR(1) on thinned validation recordings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shebrnn.domain.ar_models import _event_ar1, compare_errors, fit_event_ar1, metrics
from shebrnn.infrastructure.data.mat_io import load_recording
from shebrnn.infrastructure.models.inference import predict_rnn


def main():
    parser = argparse.ArgumentParser(
        description="Compara SHEBRNN y AR fijo en secuencias de validacion."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="MAT de entrenamiento para ajustar AR contra el baseline guardado, no los labels",
    )
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--drop", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.fraction <= 1 or not 0 <= args.drop < 1:
        parser.error("fraction requiere (0,1] y drop [0,1).")
    manifest = json.loads(args.manifest.read_text())
    ids = sorted(manifest["valid_ids"])
    root = Path(manifest["data_root"])
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Los archivos de salida ya existen.")
    data, events, times, _ = load_recording(args.calibration)
    calibration_id = int(np.asarray(data["dataset_flag"]).item())
    if calibration_id in ids:
        parser.error("La calibracion AR debe provenir de entrenamiento, no de validacion.")
    params = []
    for coord in "xy":
        _, alpha, offset = fit_event_ar1(
            events["ts"],
            events[coord],
            events["p"] > 0,
            times,
            np.asarray(data[f"{coord}Pos_AR1"]).ravel(),
        )
        params.append((alpha, offset))
    rng = np.random.default_rng(args.seed)
    selected = sorted(
        rng.choice(ids, max(1, round(len(ids) * args.fraction)), replace=False).tolist()
    )
    rows = []
    total = 0
    rnn_total = np.zeros(2)
    ar_total = np.zeros(2)
    for dataset_id in selected:
        files = sorted((root / f"Dataset{dataset_id:02d}").glob("*.mat"))
        if not files:
            raise FileNotFoundError(f"No hay MAT para Dataset{dataset_id:02d}.")
        for path in files:
            _, events, times, labels = load_recording(path)
            keep = np.ones(len(events["ts"]), dtype=bool)
            keep[rng.choice(len(keep), round(len(keep) * args.drop), replace=False)] = False
            sparse = {key: value[keep] for key, value in events.items()}
            if not len(sparse["ts"]):
                raise ValueError(f"La reduccion dejo sin eventos la grabacion {path}.")
            rnn = predict_rnn(
                args.checkpoint, sparse["ts"], sparse["x"], sparse["y"], sparse["p"], times
            )
            ar = np.column_stack(
                [
                    _event_ar1(sparse["ts"], sparse[coord], sparse["p"] > 0, times, *params[i])
                    for i, coord in enumerate("xy")
                ]
            )
            count, rnn_sq, ar_sq = compare_errors(labels, rnn, ar)
            rows.append(
                {
                    "file": str(path),
                    "dataset": dataset_id,
                    "frames": count,
                    "excluded_frames": len(times) - count,
                    **metrics(count, rnn_sq, ar_sq),
                }
            )
            total += count
            rnn_total += rnn_sq
            ar_total += ar_sq
        print(f"Dataset {dataset_id:02d}: {len(files)} subaperturas evaluadas", flush=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": "valid",
        "selected_dataset_ids": selected,
        "drop_fraction": args.drop,
        "seed": args.seed,
        "calibration": str(args.calibration),
        "ar_parameters_xy": params,
        "files": len(rows),
        "frames": total,
        "excluded_frames": sum(r["excluded_frames"] for r in rows),
        **metrics(total, rnn_total, ar_total),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

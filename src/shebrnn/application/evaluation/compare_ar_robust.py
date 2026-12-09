"""Multi-seed, multi-density comparison of SHEBRNN against original and tuned AR(1)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shebrnn.domain.ar_models import _event_ar1, compare_errors, fit_event_ar1, metrics
from shebrnn.infrastructure.data.mat_io import load_recording
from shebrnn.infrastructure.models.inference import predict_rnn


def thin(events, drop, rng):
    keep = np.ones(len(events["ts"]), dtype=bool)
    keep[rng.choice(len(keep), round(len(keep) * drop), replace=False)] = False
    return {key: value[keep] for key, value in events.items()}


def tune_ar(recordings, drop, seeds):
    samples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for events, times, labels in recordings:
            samples.append((thin(events, drop, rng), times, labels))
    params = []
    for i, coord in enumerate("xy"):
        best = None
        for alpha in np.geomspace(0.001, 0.9, 50):
            errors = []
            for events, times, labels in samples:
                pred = _event_ar1(events["ts"], events[coord], events["p"] > 0, times, alpha, 0.0)
                valid = np.isfinite(pred) & np.isfinite(labels[:, i])
                errors.append(labels[valid, i] - pred[valid])
            errors = np.concatenate(errors)
            if not len(errors):
                raise ValueError("No hay eventos positivos para calibrar AR.")
            offset = float(errors.mean())
            mse = float(np.mean((errors - offset) ** 2))
            if best is None or mse < best[0]:
                best = mse, float(alpha), offset
        params.append([best[1], best[2]])
    return params


def main():
    parser = argparse.ArgumentParser(
        description="Comparacion por secuencia y semilla con AR ajustado en entrenamiento."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibrations", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--drops", type=float, nargs="+", default=[0.97, 0.99])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.seeds or any(not 0 <= drop < 1 for drop in args.drops):
        parser.error("Las perdidas deben estar en [0,1).")
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Los archivos de salida ya existen.")
    manifest = json.loads(args.manifest.read_text())
    ids = sorted(manifest["valid_ids"])
    selected = sorted(
        np.random.default_rng(42).choice(ids, max(1, round(len(ids) / 2)), replace=False).tolist()
    )
    recordings = []
    original_params = []
    for path in args.calibrations:
        data, events, times, labels = load_recording(path)
        if int(np.asarray(data["dataset_flag"]).item()) in ids:
            parser.error(f"La calibracion {path} pertenece a validacion.")
        recordings.append((events, times, labels))
        if not original_params:
            for coord in "xy":
                _, alpha, offset = fit_event_ar1(
                    events["ts"],
                    events[coord],
                    events["p"] > 0,
                    times,
                    np.asarray(data[f"{coord}Pos_AR1"]).ravel(),
                )
                original_params.append([alpha, offset])
    rows = []
    reports = []
    tuned_parameters = {}
    for drop in args.drops:
        tuned = tune_ar(recordings, drop, [101, 102])
        tuned_parameters[str(drop)] = tuned
        print(f"Perdida {drop}: AR ajustado {tuned}", flush=True)
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            totals = {name: [0, np.zeros(2), np.zeros(2)] for name in ("original", "ajustado")}
            for dataset_id in selected:
                seq = {name: [0, np.zeros(2), np.zeros(2)] for name in totals}
                files = sorted(
                    (Path(manifest["data_root"]) / f"Dataset{dataset_id:02d}").glob("*.mat")
                )
                if not files:
                    raise FileNotFoundError(f"No hay archivos para Dataset{dataset_id:02d}.")
                for path in files:
                    _, events, times, labels = load_recording(path)
                    sparse = thin(events, drop, rng)
                    if not len(sparse["ts"]):
                        raise ValueError(f"No quedan eventos en {path}.")
                    rnn = predict_rnn(
                        args.checkpoint,
                        sparse["ts"],
                        sparse["x"],
                        sparse["y"],
                        sparse["p"],
                        times,
                    )
                    predictions = {}
                    for name, params in (("original", original_params), ("ajustado", tuned)):
                        predictions[name] = np.column_stack(
                            [
                                _event_ar1(
                                    sparse["ts"],
                                    sparse[coord],
                                    sparse["p"] > 0,
                                    times,
                                    *params[i],
                                )
                                for i, coord in enumerate("xy")
                            ]
                        )
                    common = np.isfinite(labels).all(axis=1) & np.isfinite(rnn).all(axis=1)
                    for pred in predictions.values():
                        common &= np.isfinite(pred).all(axis=1)
                    for name, pred in predictions.items():
                        count, rnn_sq, ar_sq = compare_errors(
                            labels[common], rnn[common], pred[common]
                        )
                        for accumulator in (seq[name], totals[name]):
                            accumulator[0] += count
                            accumulator[1] += rnn_sq
                            accumulator[2] += ar_sq
                for name, values in seq.items():
                    rows.append(
                        {
                            "drop": drop,
                            "seed": seed,
                            "dataset": dataset_id,
                            "ar": name,
                            "frames": values[0],
                            **metrics(*values),
                        }
                    )
            reports.append(
                {
                    "drop": drop,
                    "seed": seed,
                    "ar_original": metrics(*totals["original"]),
                    "ar_ajustado": metrics(*totals["ajustado"]),
                    "frames": totals["original"][0],
                }
            )
            print(json.dumps(reports[-1]), flush=True)
        print(f"Completada perdida {drop}", flush=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": "valid",
        "dataset_ids": selected,
        "calibrations": [str(p) for p in args.calibrations],
        "calibration_seeds": [101, 102],
        "alpha_grid": {"min": 0.001, "max": 0.9, "count": 50},
        "tuned_ar_parameters": tuned_parameters,
        "original_ar_parameters": original_params,
        "results": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

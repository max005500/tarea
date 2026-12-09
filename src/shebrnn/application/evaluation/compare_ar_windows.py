"""Calibrate and compare window-reset AR(1) and custom median-blended AR(1)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shebrnn.domain.ar_models import AR1_DELAY_US, ar_per_window, median_positive, positive_balance
from shebrnn.infrastructure.data.mat_io import load_recording


ALPHAS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.75, 1.0)
WEIGHTS = (0.1, 0.25, 0.5, 0.75)


def window_batches(events, query, window_us, max_events, batch_size=128):
    right = np.searchsorted(events["ts"], query, side="right")
    left = np.maximum(
        np.searchsorted(events["ts"], query - window_us, side="left"),
        right - max_events,
    )
    for start in range(0, len(query), batch_size):
        end = min(start + batch_size, len(query))
        lengths = right[start:end] - left[start:end]
        width = max(1, int(lengths.max()))
        positions = np.arange(width)
        valid = positions[None, :] < lengths[:, None]
        indices = np.where(valid, left[start:end, None] + positions, 0)
        batch = {key: values[indices] for key, values in events.items()}
        yield start, end, batch, valid, query[start:end]


def thin_windows(batch, valid, query, window_us, drop, rng):
    if drop == 0:
        return valid.copy()
    n, width = valid.shape
    bins = np.floor((batch["ts"] - (query[:, None] - window_us)) / (window_us / 10))
    bins = np.clip(bins, 0, 9).astype(np.int64)
    groups = np.where(valid, bins * 2 + (batch["p"] > 0), 20)
    row_index = np.arange(n)[:, None] * 21
    counts = np.bincount((row_index + groups).ravel(), minlength=n * 21).reshape(n, 21)
    expected = counts * (1 - drop)
    targets = np.floor(expected).astype(np.int64)
    targets += rng.random(targets.shape) < expected - targets
    targets[:, 20] = 0

    order = np.argsort(groups + rng.random(groups.shape), axis=1)
    sorted_groups = np.take_along_axis(groups, order, axis=1)
    changed = np.concatenate(
        (np.ones((n, 1), dtype=bool), sorted_groups[:, 1:] != sorted_groups[:, :-1]), axis=1
    )
    positions = np.broadcast_to(np.arange(width), (n, width))
    first = np.maximum.accumulate(np.where(changed, positions, 0), axis=1)
    ranks = positions - first
    selected_sorted = ranks < np.take_along_axis(targets, sorted_groups, axis=1)
    keep = np.zeros_like(valid)
    np.put_along_axis(keep, order, selected_sorted, axis=1)
    return keep & valid


def calibrate(paths, window_us, max_events, query_delay_us=AR1_DELAY_US):
    original = np.zeros((2, len(ALPHAS), 3))
    custom = np.zeros((2, len(ALPHAS), len(WEIGHTS), 3))
    for path in paths:
        _, events, times, labels = load_recording(path)
        if not len(events["ts"]):
            raise ValueError(f"No hay eventos en {path}.")
        query = times + query_delay_us
        for drop in (0.0, 0.675, 0.985):
            rng = np.random.default_rng(101 + int(drop * 10000))
            for start, end, batch, valid, q in window_batches(
                events, query, window_us, max_events
            ):
                keep = thin_windows(batch, valid, q, window_us, drop, rng)
                positive = keep & (batch["p"] > 0)
                median = median_positive(batch, positive)
                for ai, alpha in enumerate(ALPHAS):
                    base_original = ar_per_window(batch, positive, alpha)
                    base_custom = ar_per_window(batch, keep, alpha)
                    for axis in range(2):
                        eligible = np.isfinite(base_original[:, axis]) & np.isfinite(
                            labels[start:end, axis]
                        )
                        err = labels[start:end, axis][eligible] - base_original[:, axis][eligible]
                        original[axis, ai] += (len(err), err.sum(), np.dot(err, err))
                        for wi, weight in enumerate(WEIGHTS):
                            pred = base_custom[:, axis] + weight * (
                                median[:, axis] - base_custom[:, axis]
                            )
                            err = labels[start:end, axis][eligible] - pred[eligible]
                            custom[axis, ai, wi] += (len(err), err.sum(), np.dot(err, err))

    def select(accum, use_weights):
        params = []
        for axis in range(2):
            n, total, squared = np.moveaxis(accum[axis], -1, 0)
            if np.any(n == 0):
                raise ValueError("No hay ventanas validas para calibrar.")
            index = np.unravel_index(np.argmin(squared / n - (total / n) ** 2), n.shape)
            offset = float(total[index] / n[index])
            params.append(
                [ALPHAS[index[0]], WEIGHTS[index[1]], offset]
                if use_weights
                else [ALPHAS[index[0]], offset]
            )
        return params

    return select(original, False), select(custom, True)


def evaluate_recording(
    events,
    times,
    labels,
    window_us,
    max_events,
    drop,
    rng,
    original,
    custom,
    query_delay_us=AR1_DELAY_US,
):
    if not len(events["ts"]):
        raise ValueError("La grabacion no contiene eventos.")
    query = times + query_delay_us
    result = {
        "total_frames": len(query),
        "common_frames": 0,
        "positive_free": 0,
        "empty": 0,
        "original_sse": np.zeros(2),
        "custom_sse": np.zeros(2),
        "original_sae": np.zeros(2),
        "custom_sae": np.zeros(2),
        "original_balance": np.zeros(2),
        "custom_balance": np.zeros(2),
    }
    for start, end, batch, valid, q in window_batches(events, query, window_us, max_events):
        keep = thin_windows(batch, valid, q, window_us, drop, rng)
        positive = keep & (batch["p"] > 0)
        result["positive_free"] += int((positive.sum(axis=1) == 0).sum())
        result["empty"] += int((keep.sum(axis=1) == 0).sum())
        medians = median_positive(batch, positive)
        predictions = np.full((end - start, 2, 2), np.nan)
        for axis in range(2):
            predictions[:, 0, axis] = (
                ar_per_window(batch, positive, original[axis][0])[:, axis] + original[axis][1]
            )
            base = ar_per_window(batch, keep, custom[axis][0])[:, axis]
            predictions[:, 1, axis] = (
                base + custom[axis][1] * (medians[:, axis] - base) + custom[axis][2]
            )
        common = np.isfinite(labels[start:end]).all(axis=1) & np.isfinite(predictions).all(
            axis=(1, 2)
        )
        error = predictions[common] - labels[start:end][common, None, :]
        balance = positive_balance(batch, positive, predictions)[common]
        result["common_frames"] += int(common.sum())
        for model, prefix in enumerate(("original", "custom")):
            result[f"{prefix}_sse"] += np.square(error[:, model]).sum(axis=0)
            result[f"{prefix}_sae"] += np.abs(error[:, model]).sum(axis=0)
            result[f"{prefix}_balance"] += balance[:, model].sum(axis=0)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Comparar AR con caida independiente por ventana movil."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--query-delay-us", type=float, default=AR1_DELAY_US)
    parser.add_argument("--solo-calibrar", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Los archivos de salida ya existen.")
    manifest = json.loads(args.manifest.read_text())
    test_ids, valid_ids = set(manifest["test_ids"]), set(manifest["valid_ids"])
    window_us, max_events = float(manifest["window_us"]), int(manifest["max_events"])
    if window_us <= 0 or max_events < 1:
        parser.error("La ventana y max_events del manifest deben ser positivos.")
    if not np.isfinite(args.query_delay_us):
        parser.error("--query-delay-us debe ser finito.")
    for path in args.calibration:
        data, _, _, _ = load_recording(path)
        if int(np.asarray(data["dataset_flag"]).item()) in test_ids | valid_ids:
            parser.error(f"{path} no pertenece al conjunto de entrenamiento.")
    print("Calibrando ambos AR solo con entrenamiento...", flush=True)
    original, custom = calibrate(args.calibration, window_us, max_events, args.query_delay_us)
    print(f"Parametros original {original}; personalizado {custom}", flush=True)
    if args.solo_calibrar:
        report = {
            "calibration_files": [str(p) for p in args.calibration],
            "window_us": window_us,
            "max_events": max_events,
            "query_delay_us": args.query_delay_us,
            "original_params_xy_alpha_offset": original,
            "custom_params_xy_alpha_weight_offset": custom,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        return

    files = []
    root = Path(manifest["data_root"])
    for dataset_id in sorted(test_ids):
        found = sorted((root / f"Dataset{dataset_id:02d}").glob("*.mat"))
        if not found:
            raise FileNotFoundError(f"No hay archivos para Dataset{dataset_id:02d}.")
        files.extend((dataset_id, path) for path in found)

    conditions = [(0.0, args.seeds[0])] + [
        (drop, seed) for drop in (0.675, 0.985) for seed in args.seeds
    ]
    rows = []
    for drop, seed in conditions:
        rng = np.random.default_rng(seed)
        for dataset_id, path in files:
            _, events, times, labels = load_recording(path)
            values = evaluate_recording(
                events,
                times,
                labels,
                window_us,
                max_events,
                drop,
                rng,
                original,
                custom,
                args.query_delay_us,
            )
            row = {"dataset": dataset_id, "file": str(path), "drop": drop, "seed": seed}
            for key, value in values.items():
                if isinstance(value, np.ndarray):
                    row.update(
                        {f"{key}_{coord}": float(value[i]) for i, coord in enumerate("xy")}
                    )
                else:
                    row[key] = value
            rows.append(row)
        print(f"Test completado: perdida {drop:.1%}, semilla {seed}", flush=True)

    results = []
    for drop, seed in conditions:
        selected = [r for r in rows if r["drop"] == drop and r["seed"] == seed]
        total = sum(r["total_frames"] for r in selected)
        common = sum(r["common_frames"] for r in selected)
        if not common:
            raise ValueError(f"No hay frames comunes para perdida {drop}, semilla {seed}.")
        entry = {
            "drop": drop,
            "seed": seed,
            "total_frames": total,
            "common_frames": common,
            "coverage": common / total,
            "positive_free": sum(r["positive_free"] for r in selected),
            "empty": sum(r["empty"] for r in selected),
        }
        for name in ("original", "custom"):
            entry[name] = {
                "rmse_px": [
                    float(np.sqrt(sum(r[f"{name}_sse_{c}"] for r in selected) / common))
                    for c in "xy"
                ],
                "mae_px": [sum(r[f"{name}_sae_{c}"] for r in selected) / common for c in "xy"],
                "mean_balance_error": [
                    sum(r[f"{name}_balance_{c}"] for r in selected) / common for c in "xy"
                ],
            }
        results.append(entry)
    report = {
        "test_ids": sorted(test_ids),
        "test_recordings": len(files),
        "window_us": window_us,
        "max_events_before_drop": max_events,
        "query_alignment_us": args.query_delay_us,
        "method": "Each query window is sampled independently in ten equal temporal bins, separately per polarity, with stochastic rounding. Both methods share each sampled window; overlapping windows may retain different events.",
        "initialization": "Each AR is reset to its first eligible retained event in each window; original uses positive events, custom uses both polarities. No persistent AR state.",
        "coverage": "Common finite labels and predictions; original requires a retained positive event. Empty and positive-free windows are counted separately.",
        "balance_metric": "Absolute deviation from half of positive events below estimate; equal values count half.",
        "calibration_files": [str(p) for p in args.calibration],
        "calibration": "Both AR alphas and offsets and custom median weights selected by pooled MSE on valid training windows from the three density conditions.",
        "alpha_grid": ALPHAS,
        "median_weight_grid": WEIGHTS,
        "original_params_xy_alpha_offset": original,
        "custom_params_xy_alpha_weight_offset": custom,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

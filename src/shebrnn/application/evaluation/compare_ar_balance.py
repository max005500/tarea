"""Compare positive-only AR(1) and spatially-balanced AR(1) on continuous streams."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shebrnn.domain.ar_models import AR1_DELAY_US, _event_ar1, fit_event_ar1
from shebrnn.infrastructure.data.mat_io import load_recording


def positive_window_histograms(ts, x, y, positive, query, window_us):
    """Count positive events by coordinate in each trailing window."""
    positive_ts = ts[positive]
    histograms = []
    for coord in (x[positive], y[positive]):
        values = np.unique(coord)
        counts = np.empty((len(query), len(values)), dtype=np.int32)
        for i, value in enumerate(values):
            event_times = positive_ts[coord == value]
            counts[:, i] = np.searchsorted(event_times, query, side="right") - np.searchsorted(
                event_times, query - window_us, side="left"
            )
        histograms.append((values, counts))
    return histograms


def positive_medians(histograms):
    n = len(histograms[0][1])
    medians = np.full((n, 2), np.nan)
    for axis, (values, counts) in enumerate(histograms):
        if not len(values):
            continue
        cumulative = np.cumsum(counts, axis=1)
        totals = cumulative[:, -1]
        valid = totals > 0
        low = np.argmax(cumulative[valid] > ((totals[valid] - 1) // 2)[:, None], axis=1)
        high = np.argmax(cumulative[valid] > (totals[valid] // 2)[:, None], axis=1)
        medians[valid, axis] = (values[low].astype(float) + values[high]) / 2
    return medians


def balance_from_histograms(histograms, predictions):
    balance = np.full(predictions.shape, np.nan)
    for axis, (values, counts) in enumerate(histograms):
        totals = counts.sum(axis=1)
        valid = totals > 0
        for model in range(predictions.shape[1]):
            estimate = predictions[:, model, axis]
            mask = valid & np.isfinite(estimate)
            below = (counts[mask] * (values[None, :] < estimate[mask, None])).sum(axis=1)
            equal = (counts[mask] * (values[None, :] == estimate[mask, None])).sum(axis=1)
            balance[mask, model, axis] = np.abs((below + 0.5 * equal) / totals[mask] - 0.5)
    return balance


def reduce_stream(events, drop, rng, origin, subwindow_us=2000):
    """Thin a single consistent stream by time bin and polarity, with unbiased rounding."""
    if drop == 0:
        return events
    ts = events["ts"]
    groups = np.floor((ts - origin) / subwindow_us).astype(np.int64) * 2 + (events["p"] > 0)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    expected = counts * (1 - drop)
    keep_counts = np.floor(expected).astype(np.int64)
    keep_counts += rng.random(len(counts)) < expected - keep_counts
    order = np.lexsort((rng.random(len(ts)), inverse))
    sorted_groups = inverse[order]
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    ranks = np.arange(len(ts)) - starts
    kept = np.zeros(len(ts), dtype=bool)
    kept[order[ranks < keep_counts[sorted_groups]]] = True
    return {key: value[kept] for key, value in events.items()}


def custom_prediction(events, query, medians, parameters):
    result = np.empty((len(query), 2), dtype=np.float64)
    for axis, coord in enumerate("xy"):
        alpha, weight, offset = parameters[axis]
        base = _event_ar1(
            events["ts"],
            events[coord],
            np.ones(len(events["ts"]), dtype=bool),
            query,
            alpha,
            0,
        )
        median = medians[:, axis]
        result[:, axis] = base + offset
        valid = np.isfinite(median)
        result[valid, axis] += weight * (median[valid] - base[valid])
    return result


def load_samples(paths, drops, seed, window_us):
    samples = []
    for path in paths:
        _, events, times, labels = load_recording(path)
        for drop in drops:
            rng = np.random.default_rng(seed + int(drop * 10000))
            sparse = reduce_stream(events, drop, rng, times[0] - window_us)
            query = times + AR1_DELAY_US
            histograms = positive_window_histograms(
                sparse["ts"], sparse["x"], sparse["y"], sparse["p"] > 0, query, window_us
            )
            medians = positive_medians(histograms)
            samples.append((sparse, query, labels, medians))
    return samples


def calibrate(samples):
    alphas = (0.0025, 0.005, 0.01, 0.02, 0.04)
    weights = (0.1, 0.25, 0.5, 0.75)
    accum = np.zeros((2, len(alphas), len(weights), 3))
    for events, query, labels, medians in samples:
        all_events = np.ones(len(events["ts"]), dtype=bool)
        for axis, coord in enumerate("xy"):
            for ai, alpha in enumerate(alphas):
                base = _event_ar1(events["ts"], events[coord], all_events, query, alpha, 0)
                correction = np.where(np.isfinite(medians[:, axis]), medians[:, axis] - base, 0)
                for wi, weight in enumerate(weights):
                    error = labels[:, axis] - (base + weight * correction)
                    error = error[np.isfinite(error)]
                    accum[axis, ai, wi] += (len(error), error.sum(), np.dot(error, error))
    params = []
    for axis in range(2):
        n, total, squared = np.moveaxis(accum[axis], -1, 0)
        if np.any(n == 0):
            raise ValueError("No hay suficientes muestras validas para calibrar.")
        loss = squared / n - (total / n) ** 2
        ai, wi = np.unravel_index(np.argmin(loss), loss.shape)
        params.append([alphas[ai], weights[wi], float(total[ai, wi] / n[ai, wi])])
    return params


def main():
    parser = argparse.ArgumentParser(
        description="Comparar AR positivo y AR con equilibrio espacial."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Los archivos de salida ya existen.")
    manifest = json.loads(args.manifest.read_text())
    test_ids, valid_ids = set(manifest["test_ids"]), set(manifest["valid_ids"])
    window_us = float(manifest["window_us"])
    if window_us != 20000:
        parser.error("Esta evaluacion usa ventanas de 20 ms y subventanas fijas de 2 ms.")
    for path in args.calibration:
        data, _, _, _ = load_recording(path)
        dataset_id = int(np.asarray(data["dataset_flag"]).item())
        if dataset_id in test_ids | valid_ids:
            parser.error(f"{path} no pertenece al conjunto de entrenamiento.")

    data, events, times, _ = load_recording(args.calibration[0])
    baseline = []
    for coord in "xy":
        _, alpha, offset = fit_event_ar1(
            events["ts"],
            events[coord],
            events["p"] > 0,
            times,
            np.asarray(data[f"{coord}Pos_AR1"]).ravel(),
        )
        baseline.append([float(alpha), float(offset)])
    print("Calibrando AR personalizado solo con entrenamiento...", flush=True)
    params = calibrate(load_samples(args.calibration, (0, 0.675, 0.985), 101, window_us))
    print(f"Parametros [alpha, peso_mediana, offset] X/Y: {params}", flush=True)

    root = Path(manifest["data_root"])
    files = []
    for dataset_id in sorted(test_ids):
        found = sorted((root / f"Dataset{dataset_id:02d}").glob("*.mat"))
        if not found:
            raise FileNotFoundError(f"No hay grabaciones de test para Dataset{dataset_id:02d}.")
        files.extend((dataset_id, path) for path in found)

    conditions = [(0.0, args.seeds[0])] + [
        (drop, seed) for drop in (0.675, 0.985) for seed in args.seeds
    ]
    rows = []
    for drop, seed in conditions:
        rng = np.random.default_rng(seed)
        for dataset_id, path in files:
            _, events, times, labels = load_recording(path)
            sparse = reduce_stream(events, drop, rng, times[0] - window_us)
            query = times + AR1_DELAY_US
            histograms = positive_window_histograms(
                sparse["ts"], sparse["x"], sparse["y"], sparse["p"] > 0, query, window_us
            )
            median = positive_medians(histograms)
            original = np.column_stack(
                [
                    _event_ar1(
                        sparse["ts"], sparse[coord], sparse["p"] > 0, query, *baseline[i]
                    )
                    for i, coord in enumerate("xy")
                ]
            )
            custom = custom_prediction(sparse, query, median, params)
            predictions = np.stack((original, custom), axis=1)
            balance = balance_from_histograms(histograms, predictions)
            common = np.isfinite(labels).all(axis=1) & np.isfinite(predictions).all(axis=(1, 2))
            if not common.any():
                raise ValueError(
                    f"No hay frames comunes validos en {path}, perdida={drop}, semilla={seed}."
                )
            error = predictions[common] - labels[common, None, :]
            balanced = np.isfinite(balance[common]).all(axis=(1, 2))
            row = {
                "dataset": dataset_id,
                "file": str(path),
                "drop": drop,
                "seed": seed,
                "frames": int(common.sum()),
                "excluded_frames": int((~common).sum()),
                "balance_frames": int(balanced.sum()),
            }
            for model, name in enumerate(("original", "personalizado")):
                for axis, coord in enumerate("xy"):
                    row[f"{name}_{coord}_sse"] = float(np.square(error[:, model, axis]).sum())
                    row[f"{name}_{coord}_sae"] = float(np.abs(error[:, model, axis]).sum())
                    row[f"{name}_{coord}_balance_sum"] = float(
                        balance[common][balanced, model, axis].sum()
                    )
            rows.append(row)
        print(f"Test completado: perdida {drop:.1%}, semilla {seed}", flush=True)

    results = []
    for drop, seed in conditions:
        selected = [r for r in rows if r["drop"] == drop and r["seed"] == seed]
        n = sum(r["frames"] for r in selected)
        b = sum(r["balance_frames"] for r in selected)
        item = {
            "drop": drop,
            "seed": seed,
            "frames": n,
            "excluded_frames": sum(r["excluded_frames"] for r in selected),
            "balance_frames": b,
            "positive_window_coverage": b / n,
        }
        for name in ("original", "personalizado"):
            item[name] = {
                "rmse_px": [
                    float(np.sqrt(sum(r[f"{name}_{c}_sse"] for r in selected) / n))
                    for c in "xy"
                ],
                "mae_px": [sum(r[f"{name}_{c}_sae"] for r in selected) / n for c in "xy"],
                "mean_balance_error": [
                    sum(r[f"{name}_{c}_balance_sum"] for r in selected) / b for c in "xy"
                ]
                if b
                else None,
            }
        results.append(item)
    report = {
        "test_ids": sorted(test_ids),
        "test_recordings": len(files),
        "window_us": window_us,
        "query_alignment_us": AR1_DELAY_US,
        "drop_method": "Fixed nonoverlapping 20ms blocks anchored at first frame minus 20ms, ten 2ms bins; sample each polarity separately with stochastic rounding. One retained stream shared by both AR methods.",
        "balance_metric": "Mean absolute difference from 0.5 of the fraction of positive events below the estimate in each trailing window; ties count half. Excludes windows without positive events.",
        "custom_method": "AR(1) over both polarities, blended with trailing positive-event coordinate median, plus training-calibrated offset; falls back to AR when no positive events.",
        "calibration_files": [str(p) for p in args.calibration],
        "baseline_params_xy": baseline,
        "custom_params_xy_alpha_weight_offset": params,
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

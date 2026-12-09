"""Compare two GRU checkpoints (and optional AR baselines) on identical subwindow-thinned test shards."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from shebrnn.domain.ar_models import ar_window_prediction
from shebrnn.domain.density import encode_dt, thin_density_subwindows, unpack_temporal_bins
from shebrnn.infrastructure.data.mat_io import load_frame_times as frame_times
from shebrnn.infrastructure.models.inference import load_compatible_model as load_model


def evaluation_groups(meta, data_root, window_us):
    datasets = meta["dataset_id"].numpy()
    subaps = meta["subaperture"].numpy()
    frames = meta["frame"].numpy()
    groups = np.empty((len(frames), 3), dtype=np.int64)
    groups[:, 0], groups[:, 1] = datasets, subaps
    for dataset, subap in np.unique(groups[:, :2], axis=0):
        selected = (datasets == dataset) & (subaps == subap)
        times = frame_times(data_root, int(dataset), int(subap))
        idx = frames[selected]
        if np.any(idx < 0) or np.any(idx >= len(times)):
            raise ValueError(
                f"Indices de frame invalidos: dataset {dataset}, subapertura {subap}."
            )
        groups[selected, 2] = np.floor((times[idx] - times[0]) / window_us).astype(np.int64)
    return groups


def accumulate_groups(accum, keys, y, predictions, ar, empty):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    labels = y.cpu().numpy()
    pred = predictions.cpu().numpy()
    arp = ar.cpu().numpy()
    valid = np.isfinite(labels).all(axis=1) & np.isfinite(pred).all(axis=(1, 2))
    common = valid & np.isfinite(arp).all(axis=(1, 2))
    combined = np.concatenate((pred, arp), axis=1)
    errors = (combined - labels[:, None, :]).astype(np.float64)
    stats = np.zeros((len(unique), 28), dtype=np.float64)
    stats[:, 0] = np.bincount(inverse, minlength=len(unique))
    stats[:, 1] = np.bincount(inverse[valid], minlength=len(unique))
    stats[:, 2] = np.bincount(inverse[common], minlength=len(unique))
    stats[:, 3] = np.bincount(inverse[empty], minlength=len(unique))
    for model in range(4):
        for axis in range(2):
            idx = model * 2 + axis
            stats[:, 4 + idx] = np.bincount(
                inverse[common],
                weights=errors[common, model, axis] ** 2,
                minlength=len(unique),
            )
            stats[:, 12 + idx] = np.bincount(
                inverse[common],
                weights=np.abs(errors[common, model, axis]),
                minlength=len(unique),
            )
    for model in range(2):
        for axis in range(2):
            idx = model * 2 + axis
            stats[:, 20 + idx] = np.bincount(
                inverse[valid],
                weights=errors[valid, model, axis] ** 2,
                minlength=len(unique),
            )
            stats[:, 24 + idx] = np.bincount(
                inverse[valid],
                weights=np.abs(errors[valid, model, axis]),
                minlength=len(unique),
            )
    for key, values in zip(unique, stats):
        key = tuple(map(int, key))
        if key in accum:
            accum[key] += values
        else:
            accum[key] = values


def main():
    parser = argparse.ArgumentParser(
        description="Compara dos GRU con ventanas reducidas identicas."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--drops",
        type=float,
        nargs="+",
        default=[0.0, 0.675, 0.985],
        help="Fracciones de perdida a evaluar",
    )
    parser.add_argument(
        "--ar-params",
        type=Path,
        help="Parametros calibrados para las mismas ventanas (consulta en el frame)",
    )
    parser.add_argument(
        "--evaluation-window-ms",
        type=float,
        help="Agrupa metricas por intervalos temporales de esta duracion por grabacion",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size debe ser positivo.")
    if any(not np.isfinite(drop) or not 0 <= drop < 1 for drop in args.drops):
        parser.error("--drops debe contener fracciones finitas en [0, 1).")
    if len(set(args.drops)) != len(args.drops):
        parser.error("--drops no debe contener valores repetidos.")
    if args.evaluation_window_ms is not None and (
        not np.isfinite(args.evaluation_window_ms)
        or args.evaluation_window_ms <= 0
        or not args.ar_params
    ):
        parser.error("--evaluation-window-ms requiere duracion positiva y --ar-params.")
    groups_path = args.output.with_name(args.output.stem + "_ventanas.csv")
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Los archivos de salida ya existen.")
    if args.evaluation_window_ms is not None and groups_path.exists():
        parser.error(f"El archivo de ventanas ya existe: {groups_path}")
    manifest = json.loads(args.manifest.read_text())
    shards = [s for s in manifest["shards"] if s["split"] == "test"]
    if not shards or any("temporal_bins_path" not in s for s in shards):
        parser.error("Se requieren shards de test con subventanas temporales.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = [load_model(path, manifest, device) for path in (args.baseline, args.new)]
    ar_params = None
    if args.ar_params:
        ar_params = json.loads(args.ar_params.read_text())
        if (
            ar_params["window_us"] != manifest["window_us"]
            or ar_params["max_events"] != manifest["max_events"]
            or ar_params["query_delay_us"] != 0
        ):
            parser.error("Los parametros AR no corresponden a estas ventanas de los shards.")
    conditions = [
        (drop, seed)
        for drop in args.drops
        for seed in (args.seeds[:1] if drop == 0 else args.seeds)
    ]
    rows = []
    group_rows = []
    with torch.inference_mode():
        for drop, seed in conditions:
            generator = torch.Generator(device=device).manual_seed(seed)
            grouped = {}
            for shard in shards:
                data = torch.load(shard["path"], map_location="cpu", weights_only=True)
                packed = torch.load(
                    shard["temporal_bins_path"], map_location="cpu", weights_only=True
                )
                bins = unpack_temporal_bins(packed, data["x"].shape[:2])
                if args.evaluation_window_ms is not None:
                    keys = evaluation_groups(
                        data["meta"], manifest["data_root"], args.evaluation_window_ms * 1000
                    )
                squared = np.zeros((2, 2))
                absolute = np.zeros((2, 2))
                samples = empty = 0
                common_squared = np.zeros((4, 2))
                common_samples = 0
                for start in range(0, len(data["x"]), args.batch_size):
                    end = min(start + args.batch_size, len(data["x"]))
                    x = data["x"][start:end].to(device, dtype=torch.float32)
                    y = data["y"][start:end].to(device, dtype=torch.float32)
                    lengths = data["lengths"][start:end].to(device)
                    if drop:
                        x, lengths = thin_density_subwindows(
                            x,
                            lengths,
                            bins[start:end].to(device),
                            torch.full((len(x),), drop, device=device),
                            manifest["window_us"],
                            manifest["normalize_dt"],
                            generator,
                        )
                    empty_mask = (lengths == 1) & (x[:, :, 2].abs().sum(dim=1) == 0)
                    empty += int(empty_mask.sum().item())
                    predictions = []
                    for model, checkpoint in models:
                        encoded = encode_dt(
                            x,
                            manifest["window_us"],
                            manifest["normalize_dt"],
                            checkpoint.get("dt_encoding", "log"),
                        )
                        predictions.append(
                            model(encoded, lengths)
                            * checkpoint.get("output_normalization_scale", 1.0)
                        )
                    predictions = torch.stack(predictions, dim=1)
                    valid = torch.isfinite(y).all(dim=1) & torch.isfinite(predictions).all(
                        dim=(1, 2)
                    )
                    error = (predictions[valid] - y[valid, None, :]).double()
                    squared += error.square().sum(dim=0).cpu().numpy()
                    absolute += error.abs().sum(dim=0).cpu().numpy()
                    samples += int(valid.sum().item())
                    if ar_params:
                        ar = torch.stack(
                            (
                                ar_window_prediction(
                                    x, lengths, ar_params["original_params_xy_alpha_offset"]
                                ),
                                ar_window_prediction(
                                    x,
                                    lengths,
                                    ar_params["custom_params_xy_alpha_weight_offset"],
                                    True,
                                ),
                            ),
                            dim=1,
                        )
                        combined = torch.cat((predictions, ar), dim=1)
                        common = valid & torch.isfinite(ar).all(dim=(1, 2))
                        common_error = (combined[common] - y[common, None, :]).double()
                        common_squared += common_error.square().sum(dim=0).cpu().numpy()
                        common_samples += int(common.sum().item())
                        if args.evaluation_window_ms is not None:
                            accumulate_groups(
                                grouped,
                                keys[start:end],
                                y,
                                predictions,
                                ar,
                                empty_mask.cpu().numpy(),
                            )
                row = {
                    "drop": drop,
                    "seed": seed,
                    "shard": shard["path"],
                    "samples": samples,
                    "total": len(data["x"]),
                    "empty": empty,
                }
                for i, name in enumerate(("baseline", "new")):
                    for axis, coord in enumerate("xy"):
                        row[f"{name}_sse_{coord}"] = float(squared[i, axis])
                        row[f"{name}_sae_{coord}"] = float(absolute[i, axis])
                if ar_params:
                    row["common_samples"] = common_samples
                    for i, name in enumerate(("baseline", "new", "ar_original", "ar_custom")):
                        for axis, coord in enumerate("xy"):
                            row[f"common_{name}_sse_{coord}"] = float(common_squared[i, axis])
                rows.append(row)
            if args.evaluation_window_ms is not None:
                for (dataset, subap, index), stats in sorted(grouped.items()):
                    start_us = frame_times(manifest["data_root"], dataset, subap)[0] + (
                        index * args.evaluation_window_ms * 1000
                    )
                    entry = {
                        "drop": drop,
                        "seed": seed,
                        "dataset": dataset,
                        "subaperture": subap,
                        "window_index": index,
                        "start_us": start_us,
                        "end_us": start_us + args.evaluation_window_ms * 1000,
                        "total": int(stats[0]),
                        "valid": int(stats[1]),
                        "common": int(stats[2]),
                        "empty": int(stats[3]),
                    }
                    for model, name in enumerate(("baseline", "new", "ar_original", "ar_custom")):
                        for axis, coord in enumerate("xy"):
                            idx = model * 2 + axis
                            for metric, offset in (("sse", 4), ("sae", 12)):
                                entry[f"common_{name}_{metric}_{coord}"] = float(
                                    stats[offset + idx]
                                )
                            if model < 2:
                                for metric, offset in (("sse", 20), ("sae", 24)):
                                    entry[f"{name}_{metric}_{coord}"] = float(stats[offset + idx])
                    group_rows.append(entry)
            print(f"Test completado: perdida {drop:.1%}, semilla {seed}", flush=True)

    results = []
    for drop, seed in conditions:
        selected = [r for r in rows if r["drop"] == drop and r["seed"] == seed]
        n = sum(r["samples"] for r in selected)
        if not n:
            raise ValueError(
                f"No hay predicciones finitas para perdida {drop}, semilla {seed}."
            )
        entry = {
            "drop": drop,
            "seed": seed,
            "samples": n,
            "total": sum(r["total"] for r in selected),
            "empty": sum(r["empty"] for r in selected),
        }
        for name in ("baseline", "new"):
            entry[name] = {
                "rmse_px": [
                    float(np.sqrt(sum(r[f"{name}_sse_{c}"] for r in selected) / n))
                    for c in "xy"
                ],
                "mae_px": [sum(r[f"{name}_sae_{c}"] for r in selected) / n for c in "xy"],
            }
        if ar_params:
            common = sum(r["common_samples"] for r in selected)
            entry["common_samples"] = common
            for name in ("baseline", "new", "ar_original", "ar_custom"):
                entry[f"common_{name}_rmse_px"] = (
                    [
                        float(np.sqrt(sum(r[f"common_{name}_sse_{c}"] for r in selected) / common))
                        for c in "xy"
                    ]
                    if common
                    else None
                )
        results.append(entry)
    pooled = []
    for drop in args.drops:
        selected = [r for r in rows if r["drop"] == drop]
        n = sum(r["samples"] for r in selected)
        total = sum(r["total"] for r in selected)
        entry = {
            "drop": drop,
            "samples_across_seeds": n,
            "empty_fraction": sum(r["empty"] for r in selected) / total,
        }
        for name in ("baseline", "new"):
            entry[name] = {
                "rmse_px": [
                    float(np.sqrt(sum(r[f"{name}_sse_{c}"] for r in selected) / n))
                    for c in "xy"
                ],
                "mae_px": [sum(r[f"{name}_sae_{c}"] for r in selected) / n for c in "xy"],
            }
        if ar_params:
            common = sum(r["common_samples"] for r in selected)
            entry["common_samples_across_seeds"] = common
            entry["common_coverage"] = common / total
            for name in ("baseline", "new", "ar_original", "ar_custom"):
                entry[f"common_{name}_rmse_px"] = (
                    [
                        float(np.sqrt(sum(r[f"common_{name}_sse_{c}"] for r in selected) / common))
                        for c in "xy"
                    ]
                    if common
                    else None
                )
        pooled.append(entry)
    mixture = None
    by_drop = {condition["drop"]: condition for condition in pooled}
    if all(drop in by_drop for drop in (0.0, 0.675, 0.985)):
        mixture = {}
        for name in ("baseline", "new"):
            mixture[name] = {
                "rmse_px": [
                    float(
                        np.sqrt(
                            sum(
                                weight * by_drop[drop][name]["rmse_px"][axis] ** 2
                                for weight, drop in zip((0.3, 0.5, 0.2), (0.0, 0.675, 0.985))
                            )
                        )
                    )
                    for axis in range(2)
                ],
                "mae_px": [
                    sum(
                        weight * by_drop[drop][name]["mae_px"][axis]
                        for weight, drop in zip((0.3, 0.5, 0.2), (0.0, 0.675, 0.985))
                    )
                    for axis in range(2)
                ],
            }
    report = {
        "split": "test",
        "test_ids": manifest["test_ids"],
        "window_us": manifest["window_us"],
        "max_events": manifest["max_events"],
        "baseline": str(args.baseline),
        "new": str(args.new),
        "baseline_epoch": models[0][1]["epoch"],
        "new_epoch": models[1][1]["epoch"],
        "density_method": "Each original precomputed window is reduced independently in ten exact temporal bins, separately by polarity, using stochastic rounding; both networks receive identical windows.",
        "results": results,
        "pooled_by_density": pooled,
        "mixture_weighted_30_50_20": mixture,
    }
    if ar_params:
        report["ar_params"] = str(args.ar_params)
        report["ar_comparison"] = "AR reset per window and initialized at its first eligible event, calibrated on training. Common-subset RMSE excludes windows without positive events for the original AR."
    if args.evaluation_window_ms is not None:
        report["evaluation_window_ms"] = args.evaluation_window_ms
        report["evaluation_windows_csv"] = str(groups_path)
        report["evaluation_window_alignment"] = (
            "Non-overlapping intervals anchored at the first frame of each recording; "
            "every actual label is evaluated at its own timestamp. Empty intervals are omitted."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.evaluation_window_ms is not None:
        with groups_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(group_rows[0]))
            writer.writeheader()
            writer.writerows(group_rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Recover exact 10-bin temporal subwindow indices for precomputed shards."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from shebrnn.domain.coordinates import input_scale, reference_xy


@lru_cache(maxsize=4)
def recording(data_root, dataset, subaperture):
    paths = sorted(
        (Path(data_root) / f"Dataset{dataset:02d}").glob(
            f"*Subaperture{subaperture:02d}_DISTRIBUTE.mat"
        )
    )
    if len(paths) != 1:
        raise ValueError(
            f"Se esperaba un unico MAT para dataset {dataset}, subapertura {subaperture}."
        )
    data = loadmat(paths[0], simplify_cells=True, variable_names=["events", "tvec_ev"])
    events = data["events"]
    order = np.argsort(np.asarray(events["ts"]).ravel())
    return (
        {key: np.asarray(events[key]).ravel()[order] for key in ("ts", "x", "y", "p")},
        np.asarray(data["tvec_ev"], dtype=np.float64).ravel(),
    )


def build_bins(shard, manifest):
    x = shard["x"].numpy()
    n, max_events = x.shape[:2]
    meta = shard["meta"]
    datasets = meta["dataset_id"].numpy()
    subaps = meta["subaperture"].numpy()
    frames = meta["frame"].numpy()
    lengths = shard["lengths"].numpy()
    window = manifest["window_us"]
    scale = input_scale(manifest)
    reference = reference_xy(manifest)
    result = np.full((n, max_events), 15, dtype=np.uint8)
    pairs = np.unique(np.column_stack((datasets, subaps)), axis=0)
    for dataset, subap in pairs:
        events, times = recording(manifest["data_root"], int(dataset), int(subap))
        rows = np.flatnonzero((datasets == dataset) & (subaps == subap))
        for start in range(0, len(rows), 256):
            idx = rows[start : start + 256]
            query = times[frames[idx]]
            right = np.searchsorted(events["ts"], query, side="right")
            left = np.maximum(
                np.searchsorted(events["ts"], query - window, side="left"),
                right - max_events,
            )
            counts = right - left
            if not np.array_equal(np.maximum(counts, 1), lengths[idx]):
                raise ValueError(
                    f"Largos incompatibles: dataset {dataset}, subapertura {subap}."
                )
            valid = np.arange(max_events)[None, :] < counts[:, None]
            indices = np.where(valid, left[:, None] + np.arange(max_events), 0)
            for axis, key in enumerate(("x", "y", "p")):
                values = events[key][indices]
                if key == "p":
                    values = np.where(values > 0, 1.0, -1.0)
                else:
                    values = (values.astype(np.float32) - reference[axis]) * scale
                if not np.array_equal(x[idx, :, axis][valid], values.astype(x.dtype)[valid]):
                    raise ValueError(
                        f"Eventos incompatibles: dataset {dataset}, subapertura {subap}, {key}."
                    )
            raw_dt = np.diff(
                events["ts"][indices], axis=1, prepend=events["ts"][indices[:, :1]]
            )
            raw_dt = np.clip(raw_dt.astype(np.float32), 0, window)
            if manifest["normalize_dt"]:
                raw_dt = np.log1p(raw_dt) / np.log1p(float(window))
            if not np.array_equal(x[idx, :, 3][valid], raw_dt.astype(x.dtype)[valid]):
                raise ValueError(
                    f"Tiempos incompatibles: dataset {dataset}, subapertura {subap}."
                )
            bins = np.floor((events["ts"][indices] - (query[:, None] - window)) / (window / 10))
            bins = np.clip(bins, 0, 9).astype(np.uint8)
            result[idx] = np.where(valid, bins, 15)
    packed = result[:, 0::2].copy()
    packed[:, : result[:, 1::2].shape[1]] |= result[:, 1::2] << 4
    return torch.from_numpy(packed)


def main():
    parser = argparse.ArgumentParser(
        description="Recupera subventanas temporales exactas para shards existentes."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error("El directorio de salida debe estar vacio.")
    manifest = json.loads(args.manifest.read_text())
    if not manifest["window_us"] > 0 or not manifest["max_events"] > 0:
        parser.error("La ventana y max_events deben ser positivos.")
    args.out_root.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(manifest["shards"]):
        shard = torch.load(item["path"], map_location="cpu", weights_only=True)
        if shard["x"].shape[1] != manifest["max_events"]:
            raise ValueError(f"max_events incompatible en {item['path']}.")
        packed = build_bins(shard, manifest)
        path = args.out_root / f"bins_{i:06d}.pt"
        torch.save(packed, path)
        item["temporal_bins_path"] = str(path)
        if (i + 1) % 20 == 0 or i + 1 == len(manifest["shards"]):
            print(f"Shards procesados: {i + 1}/{len(manifest['shards'])}", flush=True)
    manifest["temporal_bins"] = {
        "count": 10,
        "encoding": "two_4bit_per_byte",
        "source_manifest": str(args.manifest),
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Manifest: {args.out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()

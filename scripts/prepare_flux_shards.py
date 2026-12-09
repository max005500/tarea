"""Precalcula ventanas de flujo por frame en shards compactos de PyTorch."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from train_flux_frames import frame_windows, sources_from_manifests


def pack_windows(events, lo, hi, targets, window_us):
    empty = lo == hi
    lengths = np.maximum(hi - lo, 1)
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    features = np.zeros((int(offsets[-1]), 4), dtype=np.float32)
    for i, (start, end) in enumerate(zip(lo, hi)):
        if start != end:
            features[offsets[i]:offsets[i + 1]] = events[start:end]
    active = np.repeat(~empty, lengths)
    if (not np.isfinite(features).all()
            or not np.isin(features[active, 2], (-1, 1)).all()
            or np.any(features[:, 3] < 0)):
        raise ValueError("Eventos inválidos en las ventanas.")
    features[offsets[:-1], 3] = 0
    features[:, 3] = np.log1p(features[:, 3]) / math.log1p(window_us)
    return {"events": torch.from_numpy(features), "offsets": torch.from_numpy(offsets),
            "targets": torch.from_numpy(targets.astype(np.float32)),
            "empty": torch.from_numpy(empty)}


def prepare(manifests, out, shard_size):
    if shard_size < 1:
        raise ValueError("El tamaño del shard debe ser positivo.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("El directorio de salida debe estar vacío.")
    first = json.loads(Path(manifests[0]).read_text())
    heldout = Path(first["archivo_eventos"]).name
    sources, window_us = sources_from_manifests(manifests, heldout, include_heldout_filtered=True)
    corrected = ["correccion_alineacion" in json.loads(Path(p).read_text()) for p in manifests]
    if any(corrected) != all(corrected):
        raise ValueError("No se pueden mezclar grabaciones con y sin corrección de alineación.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "shards").mkdir()
    entries, block_id, shard_id = [], 0, 0
    for path, _, recording, variant in tqdm(sources, desc="Bloques", unit="bloque"):
        with np.load(path, allow_pickle=False) as data:
            starts, ends, target, usable, events = frame_windows(data, window_us)
            selected = np.flatnonzero(usable)
            starts, ends, targets = starts.ravel()[selected], ends.ravel()[selected], target.ravel()[selected]
            for first_index in range(0, len(selected), shard_size):
                last_index = min(first_index + shard_size, len(selected))
                lo, hi = starts[first_index:last_index], ends[first_index:last_index]
                rel = f"shards/shard_{shard_id:06d}.pt"
                torch.save(pack_windows(events, lo, hi, targets[first_index:last_index], window_us), out / rel)
                entries.append({"path": rel, "block": block_id, "block_start": first_index,
                                "block_count": len(selected), "count": last_index - first_index,
                                "recording": recording, "variant": variant,
                                "original_split": path.parent.name,
                                "sampling_key": f"{path.parent.parent.name}:{path.name}"})
                shard_id += 1
        block_id += 1
    result = {"schema": "flux-frame-shards-v1", "window_us": window_us,
              "features": ["x_local_px", "y_local_px", "polarity", "log_delta_time"],
              "dt_encoding": "log1p(delta_us)/log1p(window_us)", "target": "mati_normal",
              "empty_window": "un evento ficticio [0,0,0,0]",
              "source_manifests": [str(Path(p).resolve()) for p in manifests],
              "shard_size": shard_size, "shards": entries,
              "limitations": "Media de normalización por bloque no causal; fondo calculado con todo "
                             "el tramo; " + (
                                 "sincronización corregida a posteriori por correlación "
                                 "eventos-flujo, no medida." if all(corrected)
                                 else "sincronización por FPS nominal.")}
    with (out / "manifest.json").open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=8192)
    args = parser.parse_args()
    result = prepare(args.manifests, args.out_root, args.shard_size)
    print(f"Shards: {len(result['shards'])}; muestras: "
          f"{sum(shard['count'] for shard in result['shards'])}; "
          f"manifest: {args.out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()

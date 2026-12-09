"""Lectura de shards de flujo con partición por grabación y por worker."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


def load_flux_shards(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if (manifest.get("schema") != "flux-frame-shards-v1"
            or manifest.get("features") != ["x_local_px", "y_local_px", "polarity", "log_delta_time"]
            or manifest.get("target") != "mati_normal"
            or manifest.get("dt_encoding") != "log1p(delta_us)/log1p(window_us)"
            or manifest.get("empty_window") != "un evento ficticio [0,0,0,0]"
            or not isinstance(manifest.get("window_us"), int) or manifest["window_us"] <= 0):
        raise ValueError(f"Manifest de shards incompatible: {path}")
    blocks, files = {}, set()
    for shard in manifest["shards"]:
        file = (path.parent / shard["path"]).resolve()
        if (not file.is_relative_to(path.parent) or not file.is_file() or file in files
                or shard["variant"] not in ("original", "filtrado")
                or shard["original_split"] not in ("train", "valid", "test")
                or shard["count"] < 1):
            raise ValueError(f"Shard inválido o duplicado: {file}")
        files.add(file)
        blocks.setdefault(shard["block"], []).append(shard)
    if not blocks:
        raise ValueError("No hay shards de flujo.")
    for group in blocks.values():
        group.sort(key=lambda item: item["block_start"])
        first = group[0]
        offset = 0
        for shard in group:
            if (shard["block_start"] != offset
                    or any(shard[k] != first[k] for k in
                           ("recording", "variant", "original_split", "sampling_key", "block_count"))):
                raise ValueError("Shards de bloque incompletos o incompatibles.")
            offset += shard["count"]
        if offset != first["block_count"]:
            raise ValueError("Conteo de bloque incompatible.")
    return manifest


def shard_recordings(manifest):
    return sorted({entry["recording"] for entry in manifest["shards"]})


class FluxShards(IterableDataset):
    def __init__(self, path, manifest, split, heldout, samples_per_block, seed, shuffle=False):
        self.root = Path(path).resolve().parent
        self.shuffle = shuffle
        groups = {}
        for shard in manifest["shards"]:
            rec = shard["recording"]
            actual = ("test" if rec == heldout else
                      "valid" if shard["original_split"] == "valid" else "train")
            if actual != split or (actual == "test" and shard["variant"] != "original"):
                continue
            groups.setdefault(shard["block"], []).append(shard)
        self.tasks = []
        for group in groups.values():
            first = group[0]
            count = first["block_count"]
            picked = None
            if samples_per_block and count > samples_per_block:
                digest = hashlib.sha256(f"{seed}:{first['sampling_key']}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                picked = np.sort(rng.choice(count, samples_per_block, replace=False))
            for shard in group:
                start, n = shard["block_start"], shard["count"]
                indices = None
                if picked is not None:
                    indices = picked[np.searchsorted(picked, start):np.searchsorted(picked, start + n)] - start
                    n = len(indices)
                if n:
                    self.tasks.append((shard, indices, n))
        self.count = sum(task[2] for task in self.tasks)

    def __len__(self):
        return self.count

    def batch_count(self, workers, batch_size):
        workers = max(workers, 1)
        return sum((sum(task[2] for task in self.tasks[i::workers]) + batch_size - 1) // batch_size
                   for i in range(workers))

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        tasks = self.tasks[worker::workers]
        if self.shuffle:
            random.shuffle(tasks)
        pool = []
        for task_index, (entry, indices, n) in enumerate(tasks):
            path = self.root / entry["path"]
            data = torch.load(path, map_location="cpu", weights_only=True)
            events, offsets, targets, empty = (data[key] for key in ("events", "offsets", "targets", "empty"))
            if (events.ndim != 2 or events.shape[1] != 4 or offsets.shape != (entry["count"] + 1,)
                    or targets.shape != (entry["count"],) or empty.shape != (entry["count"],)
                    or events.dtype != torch.float32 or offsets.dtype != torch.int64
                    or targets.dtype != torch.float32 or empty.dtype != torch.bool
                    or offsets[0] != 0 or offsets[-1] != len(events)
                    or torch.any(offsets[1:] <= offsets[:-1])):
                raise ValueError(f"Datos de shard incompatibles: {path}")
            offsets = offsets.tolist()
            order = np.arange(entry["count"]) if indices is None else indices.copy()
            if self.shuffle:
                np.random.shuffle(order)
            if len(order) != n:
                raise ValueError(f"Conteo de shard incompatible: {path}")
            for i in order:
                sample = events[offsets[i]:offsets[i + 1]], targets[i], bool(empty[i])
                if self.shuffle:
                    pool.append(sample)
                else:
                    yield sample
            if self.shuffle and (task_index + 1) % 8 == 0:
                random.shuffle(pool)
                yield from pool
                pool.clear()
        if pool:
            random.shuffle(pool)
            yield from pool

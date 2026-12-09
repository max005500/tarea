"""PyTorch IterableDataset and manifest helpers for precomputed SHEBRNN shards."""

import json
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from shebrnn.domain.density import unpack_temporal_bins


def load_manifest(manifest_path):
    with open(manifest_path, "r") as f:
        return json.load(f)


def get_split_shards(manifest, split):
    shards = [s for s in manifest["shards"] if s["split"] == split]
    if len(shards) == 0:
        raise RuntimeError(f"No hay shards para split={split}")
    return shards


class SHEBRNNPTDataset(IterableDataset):
    def __init__(self, manifest_path, split="train", shuffle=True, include_temporal_bins=False,
                 include_groups=False):
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.shuffle = shuffle
        self.include_temporal_bins = include_temporal_bins
        self.include_groups = include_groups

        manifest = load_manifest(self.manifest_path)
        self.shards = get_split_shards(manifest, split)

        if include_temporal_bins and any("temporal_bins_path" not in s for s in self.shards):
            raise ValueError(
                "El manifest no contiene las subventanas temporales para todos los shards."
            )

        self.total_samples = sum(s["num_samples"] for s in self.shards)

    def __len__(self):
        return self.total_samples

    def __iter__(self):
        worker_info = get_worker_info()

        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        shards = list(enumerate(self.shards))[worker_id::num_workers]

        seed = int(torch.empty((), dtype=torch.int64).random_().item()) + worker_id
        g = torch.Generator()
        g.manual_seed(seed)

        if self.shuffle:
            perm = torch.randperm(len(shards), generator=g).tolist()
            shards = [shards[i] for i in perm]

        for shard_index, shard in shards:
            d = torch.load(shard["path"], map_location="cpu")

            x = d["x"]              # [N, MAX_EVENTS, 4]
            y = d["y"]              # [N, 2]
            lengths = d["lengths"]  # [N]
            if self.include_temporal_bins:
                packed = torch.load(
                    shard["temporal_bins_path"], map_location="cpu", weights_only=True
                )
                bins = unpack_temporal_bins(packed, x.shape[:2])

            n = x.shape[0]
            if self.include_groups:
                meta = d["meta"]
                if any(meta[k].shape != (n,) for k in ("dataset_id", "subaperture")):
                    raise ValueError(f"Metadatos de grupo incompatibles: {shard['path']}")
            order = torch.randperm(n, generator=g) if self.shuffle else torch.arange(n)

            for idx in order:
                sample = (x[idx], y[idx], lengths[idx])
                if self.include_temporal_bins:
                    sample += (bins[idx],)
                if self.include_groups:
                    group = torch.stack((torch.tensor(shard_index), meta["dataset_id"][idx].long(),
                                         meta["subaperture"][idx].long()))
                    sample += (group,)
                yield sample


def shebrnn_pt_collate_fn(batch):
    return tuple(torch.stack(values, dim=0) for values in zip(*batch))

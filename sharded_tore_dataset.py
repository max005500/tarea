import json
import random
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info


class ShardedTOREDataset(IterableDataset):
    def __init__(self, manifest_path, split="train", shuffle=True):
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.shuffle = shuffle

        with open(self.manifest_path, "r") as f:
            manifest = json.load(f)

        self.shards = manifest[split]

        if not self.shards:
            raise RuntimeError(f"No hay shards para split={split}")

        self.total_samples = sum(s["n"] for s in self.shards)

    def __len__(self):
        return self.total_samples

    def __iter__(self):
        worker = get_worker_info()

        shards = self.shards[:]

        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]

        if self.shuffle:
            random.shuffle(shards)

        for shard in shards:
            d = torch.load(shard["path"], map_location="cpu")

            x = d["x"]
            y = d["y"]

            n = x.shape[0]

            if self.shuffle:
                order = torch.randperm(n)
            else:
                order = torch.arange(n)

            for idx in order:
                yield x[idx].float(), y[idx].float()

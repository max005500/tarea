"""Split held-out test datasets from an existing train/valid shard manifest."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch


def separar(manifest_path, out_root, test_ids):
    manifest_path = Path(manifest_path)
    out_root = Path(out_root)
    test_ids = set(test_ids)
    if not test_ids:
        raise ValueError("Se necesita al menos un dataset de test.")
    if out_root.exists() and any(out_root.iterdir()):
        raise ValueError("El directorio de salida debe estar vacio.")
    manifest = json.loads(manifest_path.read_text())
    if any("temporal_bins_path" in item for item in manifest["shards"]):
        raise ValueError("Separa test antes de generar los indices de subventanas.")
    if any(item["split"] not in ("train", "valid") for item in manifest["shards"]):
        raise ValueError("El manifest de origen debe contener solo train y valid.")

    out_root.mkdir(parents=True, exist_ok=True)
    output = []
    counts = Counter()
    found_test = set()
    ids_by_split = {"train": set(), "valid": set(), "test": set()}
    for i, item in enumerate(manifest["shards"]):
        shard = torch.load(item["path"], map_location="cpu", weights_only=True)
        if set(shard) != {"x", "y", "lengths", "meta"}:
            raise ValueError(f"Campos inesperados en {item['path']}.")
        n = item["num_samples"]
        if (
            any(len(shard[key]) != n for key in ("x", "y", "lengths"))
            or any(len(value) != n for value in shard["meta"].values())
            or "dataset_id" not in shard["meta"]
        ):
            raise ValueError(f"Metadatos incompatibles en {item['path']}.")
        ids = shard["meta"]["dataset_id"]
        mask = torch.zeros(n, dtype=torch.bool)
        for dataset_id in test_ids:
            mask |= ids == dataset_id
        if item["split"] == "valid" and mask.any():
            raise ValueError("Un dataset de test tambien aparece en validacion.")
        if item["split"] == "valid":
            groups = [("valid", torch.ones(n, dtype=torch.bool))]
        else:
            groups = [("train", ~mask), ("test", mask)]
        for split, selected in groups:
            count = int(selected.sum())
            if not count:
                continue
            selected_ids = set(ids[selected].tolist())
            ids_by_split[split].update(selected_ids)
            if split == "test":
                found_test.update(selected_ids)
            new_item = dict(item, split=split, num_samples=count)
            if count != n:
                path = out_root / f"shard_{i:06d}_{split}.pt"
                part = {key: shard[key][selected].clone() for key in ("x", "y", "lengths")}
                part["meta"] = {
                    key: value[selected].clone() for key, value in shard["meta"].items()
                }
                torch.save(part, path)
                new_item["path"] = str(path)
            output.append(new_item)
            counts[split] += count
    if found_test != test_ids:
        raise ValueError(
            f"No se encontraron datasets de test: {sorted(test_ids - found_test)}."
        )
    if any(
        ids_by_split[a] & ids_by_split[b]
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))
    ):
        raise ValueError("Un dataset aparece en mas de un split.")
    if any(not counts[split] for split in ids_by_split):
        raise ValueError("Cada split debe contener al menos una muestra.")
    manifest["shards"] = output
    manifest["test_ids"] = sorted(test_ids)
    manifest["split_source_manifest"] = str(manifest_path)
    result = out_root / "manifest.json"
    result.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest: {result}")
    for split in ("train", "valid", "test"):
        print(f"{split}: {counts[split]} muestras; datasets {sorted(ids_by_split[split])}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Reserva datasets de test sin regenerar las ventanas."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--test-ids", nargs="+", type=int, default=[8, 11, 26, 34])
    args = parser.parse_args()
    separar(args.manifest, args.out_root, args.test_ids)


if __name__ == "__main__":
    main()

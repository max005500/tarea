"""Entrena una GRU de centelleo con ventanas de eventos y labels sincronizados."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shebrnn.domain.scintillation import FEATURES, bin_events
from shebrnn.infrastructure.models.scintillation import ScintillationGRU
from plot_scintillation_history import plot_history


def shard_paths(manifest, root):
    result = []
    seen = set()
    for shard in manifest["shards"]:
        split = shard["split"]
        if split not in ("train", "valid", "test"):
            raise ValueError(f"Split desconocido: {split}")
        path = (root / shard["path"]).resolve()
        if path in seen or not path.is_file():
            raise ValueError(f"Shard duplicado o ausente: {path}")
        seen.add(path)
        result.append((split, path))
    return result


def inspect_samples(paths, bin_us, xy_scale_px):
    recording_splits = {}
    counts = {"train": 0, "valid": 0, "test": 0}
    for split, path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or not isinstance(data.get("samples"), list) or not data["samples"]:
            raise ValueError(f"Se requiere una lista de muestras no vacía: {path}")
        for sample in data["samples"]:
            recording = sample["recording_id"]
            if not isinstance(recording, str) or not recording.strip():
                raise ValueError(f"recording_id inválido: {path}")
            if recording in recording_splits and recording_splits[recording] != split:
                raise ValueError(f"Grabación compartida entre splits: {recording}")
            recording_splits[recording] = split
            target = float(sample["target"])
            if not math.isfinite(target) or target < 0:
                raise ValueError(f"Índice inválido: {path}")
            bin_events(sample["events"], sample["duration_us"], bin_us, xy_scale_px)
            counts[split] += 1
    if not counts["train"] or not counts["valid"]:
        raise ValueError("Se requieren muestras de entrenamiento y validación.")
    return counts


class Windows(IterableDataset):
    def __init__(self, paths, split, bin_us, xy_scale_px, shuffle, binned=False):
        self.paths = [path for group, path in paths if group == split]
        self.bin_us, self.xy_scale_px, self.shuffle = bin_us, xy_scale_px, shuffle
        self.binned = binned

    def __iter__(self):
        paths = list(self.paths)
        if self.shuffle:
            random.shuffle(paths)
        for path in paths:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if self.binned:
                indices = list(range(len(data["target"])))
                if self.shuffle:
                    random.shuffle(indices)
                for index in indices:
                    yield data["features"][index], data["target"][index]
                continue
            samples = data["samples"]
            indices = list(range(len(samples)))
            if self.shuffle:
                random.shuffle(indices)
            for index in indices:
                sample = samples[index]
                yield (bin_events(sample["events"], sample["duration_us"],
                                  self.bin_us, self.xy_scale_px),
                       torch.tensor(float(sample["target"]), dtype=torch.float32))


def collate(batch):
    features, targets = zip(*batch)
    lengths = torch.tensor([len(item) for item in features])
    return pad_sequence(features, batch_first=True), lengths, torch.stack(targets)


def run_epoch(model, loader, device, optimizer=None, target_scale=1.):
    model.train(optimizer is not None)
    total, count = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for features, lengths, target in loader:
            features, target = features.to(device), target.to(device)
            pred = model(features, lengths)
            loss = (pred - target / target_scale).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Pérdida no finita.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(target)
            count += len(target)
    if not count:
        raise ValueError("El split no contiene muestras.")
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.hidden_size < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Épocas, tamaño de batch, tamaño oculto y tasa deben ser positivos.")
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error("El directorio de salida debe estar vacío.")
    manifest = json.loads(args.manifest.read_text())
    schema = manifest.get("schema")
    if schema not in ("scintillation-event-windows-v1", "scintillation-binned-v1"):
        parser.error("Schema de manifest desconocido.")
    bin_us, xy_scale_px = manifest["bin_us"], manifest["xy_scale_px"]
    paths = shard_paths(manifest, args.manifest.resolve().parent)
    binned = schema == "scintillation-binned-v1"
    target_scale = manifest["target_scale"] if binned else 1.
    if not math.isfinite(target_scale) or target_scale <= 0:
        parser.error("Escala de labels inválida.")
    if binned:
        if manifest.get("features") != list(FEATURES):
            parser.error("Características de entrada incompatibles.")
        sources = {source["id"]: source for source in manifest["sources"]}
        if len(sources) != len(manifest["sources"]):
            parser.error("IDs de fuente duplicados.")
        recordings = {}
        for source in sources.values():
            rec, split = source["recording"], source["split"]
            if rec in recordings and recordings[rec] != split:
                parser.error(f"Grabación compartida entre splits: {rec}")
            recordings[rec] = split
        counts = {split: 0 for split in ("train", "valid", "test")}
        for split, path in paths:
            data = torch.load(path, map_location="cpu", weights_only=True)
            n = len(data["target"])
            if (data["features"].ndim != 3 or data["features"].shape[0] != n
                    or data["features"].shape[2] != len(FEATURES) or n == 0
                    or data["target"].shape != (n,) or data["source_id"].shape != (n,)
                    or not torch.isfinite(data["features"]).all()
                    or not torch.isfinite(data["target"]).all()
                    or (data["target"] < 0).any()):
                parser.error(f"Shard preprocesado inválido: {path}")
            for source_id in data["source_id"].unique().tolist():
                if source_id not in sources or sources[source_id]["split"] != split:
                    parser.error(f"Fuente o split incorrecto: {path}")
            counts[split] += n
        if counts != manifest["counts"] or not counts["train"] or not counts["valid"]:
            parser.error("Conteos inconsistentes o splits vacíos.")
    else:
        counts = inspect_samples(paths, bin_us, xy_scale_px)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(Windows(paths, "train", bin_us, xy_scale_px, True, binned),
                       batch_size=args.batch_size, collate_fn=collate)
    valid = DataLoader(Windows(paths, "valid", bin_us, xy_scale_px, False, binned),
                       batch_size=args.batch_size, collate_fn=collate)
    model = ScintillationGRU(args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.out_root.mkdir(parents=True, exist_ok=True)
    history = []
    print(f"Dispositivo: {device}; muestras: {counts}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train, device, optimizer, target_scale)
        valid_loss = run_epoch(model, valid, device, target_scale=target_scale)
        train_mse, valid_mse = (train_loss * target_scale ** 2,
                                valid_loss * target_scale ** 2)
        history.append({"epoch": epoch, "train_mse": train_mse, "valid_mse": valid_mse,
                        "train_normalized_mse": train_loss, "valid_normalized_mse": valid_loss})
        checkpoint = {
            "schema": "scintillation-gru-v1", "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "epoch": epoch,
            "hidden_size": args.hidden_size, "bin_us": bin_us,
            "xy_scale_px": xy_scale_px, "features": list(FEATURES),
            "target_scale": target_scale,
            "coordinate_mode": manifest.get("coordinate_mode", "local"),
            "manifest": str(args.manifest.resolve()), "history": list(history),
        }
        torch.save(checkpoint, args.out_root / f"scintillation_epoch_{epoch}.pt")
        (args.out_root / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(history, args.out_root / "loss_curve.png")
        print(f"Época {epoch}: train MSE={train_mse:.6g}, valid MSE={valid_mse:.6g}",
              flush=True)


if __name__ == "__main__":
    main()

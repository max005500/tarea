"""Entrena flujo normalizado por frame con eventos y una GRU tipo SHEBRNN."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shebrnn.infrastructure.models.shebrnn import SHEBRNN
from flux_shards import FluxShards, load_flux_shards, shard_recordings
from train_scintillation import collate


def sources_from_manifests(paths, heldout, include_heldout_filtered=False):
    sources, recordings, seen = [], set(), set()
    common_fps = None
    for path in paths:
        path = Path(path).resolve()
        if path in seen:
            raise ValueError(f"Manifest duplicado: {path}")
        seen.add(path)
        manifest = json.loads(path.read_text())
        schema = manifest.get("schema")
        if schema not in ("optical-flujo-frames-v1", "optical-flujo-frames-v2"):
            raise ValueError(f"Schema incompatible: {path}")
        recording = Path(manifest["archivo_eventos"]).name
        if recording in recordings:
            raise ValueError(f"Grabación duplicada: {recording}")
        recordings.add(recording)
        fps = float(manifest["fps_normal"])
        if not math.isfinite(fps) or fps <= 0 or (common_fps is not None and fps != common_fps):
            raise ValueError("FPS inválido o distinto entre grabaciones.")
        common_fps = fps
        # v2 exporta exactamente el intervalo entre frames consecutivos, sin duración fija.
        if (schema == "optical-flujo-frames-v1"
                and manifest["historia"]["duracion_us"] < round(1_000_000 / fps)):
            raise ValueError("La historia exportada es más corta que un periodo de frame.")
        original = set(manifest["archivos"])
        filtered = set(manifest["archivos_filtrados"])
        for block in manifest["bloques"]:
            relative = Path(block["archivo"])
            if (str(relative) not in original or len(relative.parts) != 2
                    or relative.parts[0] != block["split"]
                    or block["split"] not in ("train", "valid", "test")):
                raise ValueError(f"Bloque incompatible: {path}: {relative}")
            split = ("test" if recording == heldout else
                     "valid" if block["split"] == "valid" else "train")
            for variant, name in (("original", str(relative)),
                                  ("filtrado", str(relative.with_name(relative.stem + "_tonic.npz")))):
                if variant == "filtrado" and (
                        (recording == heldout and not include_heldout_filtered) or name not in filtered):
                    continue
                file = (path.parent / name).resolve()
                if not file.is_relative_to(path.parent) or not file.is_file():
                    raise ValueError(f"Archivo ausente o fuera del dataset: {file}")
                sources.append((file, split, recording, variant))
    if heldout not in recordings or len(recordings) < 2:
        raise ValueError("Se requiere una grabación reservada y otra para entrenamiento.")
    if {source[1] for source in sources} != {"train", "valid", "test"}:
        raise ValueError("Se requieren bloques train, valid y test.")
    return sources, round(1_000_000 / common_fps)


def frame_windows(data, window_us):
    events, times, offsets = data["X"], data["event_t_us"], data["event_offsets"]
    start, end = data["historia_inicio"], data["historia_fin"]
    frames, target, usable = data["t_frame_eventos_us"], data["mati_normal"], data["utilizable"]
    if (events.ndim != 2 or events.shape[1] != 4 or times.shape != (len(events),)
            or start.ndim != 2 or end.shape != start.shape or target.shape != start.shape
            or usable.shape != start.shape or usable.dtype != np.bool_
            or frames.shape != (start.shape[0],) or offsets.shape != (start.shape[1] + 1,)
            or offsets[0] != 0 or offsets[-1] != len(events) or np.any(np.diff(offsets) < 0)):
        raise ValueError("Dimensiones incompatibles en bloque de flujo.")
    if (np.any(usable & ~np.isfinite(target)) or np.any(start < offsets[:-1])
            or np.any(end > offsets[1:]) or np.any(end < start)):
        raise ValueError("Labels o índices de historia inválidos.")
    cropped = np.empty_like(start)
    for roi, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        roi_times = times[lo:hi]
        if np.any(np.diff(roi_times) < 0):
            raise ValueError("Tiempos de eventos no ordenados dentro de la ROI.")
        cropped[:, roi] = np.maximum(start[:, roi],
                                     lo + np.searchsorted(roi_times, frames - window_us))
    if np.any(cropped > end):
        raise ValueError("La historia no coincide con los límites de frame.")
    nonempty = usable & (cropped < end)
    frame_grid = np.broadcast_to(frames[:, None], start.shape)
    if np.any(times[end[nonempty] - 1] >= frame_grid[nonempty]):
        raise ValueError("La historia contiene eventos posteriores al frame.")
    return cropped, end, target, usable, events


class FluxFrames(IterableDataset):
    def __init__(self, sources, split, window_us, samples_per_block, seed, shuffle=False):
        self.sources = [source for source in sources if source[1] == split]
        self.window_us = window_us
        self.samples_per_block = samples_per_block
        self.seed = seed
        self.shuffle = shuffle
        self._count = None

    def __len__(self):
        if self._count is None:
            total = 0
            for path, _, _, _ in self.sources:
                with np.load(path, allow_pickle=False) as data:
                    usable = data["utilizable"]
                    if usable.ndim != 2 or usable.dtype != np.bool_:
                        raise ValueError(f"Máscara de muestras incompatible: {path}")
                    count = int(usable.sum())
                    total += min(count, self.samples_per_block) if self.samples_per_block else count
            self._count = total
        return self._count

    def __iter__(self):
        sources = list(self.sources)
        if self.shuffle:
            random.shuffle(sources)
        for path, _, _, _ in sources:
            with np.load(path, allow_pickle=False) as data:
                start, end, target, usable, events = frame_windows(data, self.window_us)
                selected = np.flatnonzero(usable)
                if self.samples_per_block and len(selected) > self.samples_per_block:
                    name = f"{self.seed}:{path.parent.parent.name}:{path.name}".encode()
                    seed = int.from_bytes(hashlib.sha256(name).digest()[:8], "little")
                    selected = np.random.default_rng(seed).choice(
                        selected, self.samples_per_block, replace=False)
                if self.shuffle:
                    np.random.shuffle(selected)
                for index in selected:
                    frame, roi = np.unravel_index(index, usable.shape)
                    lo, hi = int(start[frame, roi]), int(end[frame, roi])
                    if lo == hi:
                        features = np.zeros((1, 4), dtype=np.float32)
                    else:
                        features = events[lo:hi].copy()
                        if (not np.isfinite(features).all()
                                or not np.isin(features[:, 2], (-1, 1)).all()
                                or np.any(features[:, 3] < 0)):
                            raise ValueError(f"Evento inválido: {path}")
                        features[0, 3] = 0
                        features[:, 3] = np.log1p(features[:, 3]) / math.log1p(self.window_us)
                    yield torch.from_numpy(features), torch.tensor(
                        target[frame, roi], dtype=torch.float32), lo == hi


def collate_flux(batch):
    events, labels, empty = zip(*batch)
    padded, lengths, labels = collate(list(zip(events, labels)))
    return padded, lengths, labels, torch.tensor(empty)


def plot_history(history, output):
    epochs = [item["epoch"] for item in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    try:
        for split, label in (("train", "Entrenamiento"), ("valid", "Validación")):
            metrics = [item[split] for item in history]
            for ax, key in zip(axes.ravel(),
                               ("rmse", "correlation", "bias", "prediction_variance")):
                values = [m[key] if m[key] is not None else np.nan for m in metrics]
                ax.plot(epochs, values, marker=".", label=label)
            axes[0, 0].plot(epochs, [m["baseline_rmse"] for m in metrics],
                            linestyle="--", label=f"Baseline {label.lower()}")
            axes[1, 1].plot(epochs, [m["target_variance"] for m in metrics],
                            linestyle="--", label=f"Etiqueta {label.lower()}")
        best = min(range(len(history)),
                   key=lambda i: history[i].get("selection_score", history[i]["valid"]["mse"]))
        axes[0, 0].scatter(epochs[best], history[best]["valid"]["rmse"],
                           color="tab:red", zorder=3,
                           label=f"Mejor validación: época {epochs[best]}")
        axes[0, 1].set_ylim(-1, 1)
        axes[1, 0].axhline(0, color="gray", linestyle="--", linewidth=1)
        for ax, title in zip(axes.ravel(), ("RMSE", "Correlación de Pearson",
                                            "Sesgo (predicción − etiqueta)", "Varianza")):
            ax.set_title(title)
            ax.set_xlabel("Época")
            ax.grid(True, alpha=.3)
            ax.legend()
        fig.suptitle("Entrenamiento de flujo normalizado")
        temp = output.with_name(f".{output.stem}.tmp.png")
        fig.savefig(temp, dpi=160)
        temp.replace(output)
    finally:
        plt.close(fig)


def training_loss(predictions, labels, variance_weight):
    mse = (predictions - labels).square().mean()
    if variance_weight == 0:
        return mse, mse.new_zeros(())
    variance_penalty = (predictions.var(correction=0) - labels.var(correction=0)).square()
    return mse + variance_weight * variance_penalty, variance_penalty


def run_epoch(model, loader, device, optimizer=None, baseline=0., description="",
              variance_weight=0.):
    model.train(optimizer is not None)
    count = empty_count = 0
    metric_sums = torch.zeros(8, dtype=torch.float64, device=device)
    penalty_sum = torch.zeros((), dtype=torch.float64, device=device)
    with torch.set_grad_enabled(optimizer is not None):
        batches = (loader.dataset.batch_count(loader.num_workers, loader.batch_size)
                   if isinstance(loader.dataset, FluxShards) else len(loader))
        for events, lengths, labels, empty in tqdm(loader, desc=description, total=batches,
                                                   unit="batch", mininterval=5):
            labels = labels.to(device, non_blocking=device.type == "cuda")
            predictions = model(events.to(device, non_blocking=device.type == "cuda"),
                                lengths).squeeze(-1)
            loss, penalty = training_loss(predictions, labels,
                                          variance_weight if optimizer is not None else 0.)
            if not torch.isfinite(loss):
                raise ValueError("Pérdida no finita.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            y, p = labels.detach().double(), predictions.detach().double()
            count += len(labels)
            empty_count += int(empty.sum())
            if optimizer is not None and variance_weight:
                penalty_sum += penalty.detach().double() * len(labels)
            metric_sums += torch.stack((
                y.sum(), y.square().sum(), p.sum(), p.square().sum(),
                (y * p).sum(), (y - p).square().sum(), (y - p).abs().sum(),
                (y - baseline).square().sum(),
            ))
    if not count:
        raise ValueError("El split no contiene muestras.")
    (target_sum, target_sq, pred_sum, pred_sq, cross, sq, absolute,
     base_sq) = metric_sums.cpu().tolist()
    y_mean, p_mean = target_sum / count, pred_sum / count
    y_var = max(target_sq / count - y_mean ** 2, 0.)
    p_var = max(pred_sq / count - p_mean ** 2, 0.)
    corr = ((cross / count - y_mean * p_mean) / math.sqrt(y_var * p_var)
            if y_var > 0 and p_var > 0 else None)
    result = {"count": count, "empty_event_windows": empty_count, "mse": sq / count,
              "rmse": math.sqrt(sq / count), "mae": absolute / count,
              "bias": p_mean - y_mean, "target_mean": y_mean, "prediction_mean": p_mean,
              "target_variance": y_var, "prediction_variance": p_var, "correlation": corr,
              "baseline_rmse": math.sqrt(base_sq / count)}
    if optimizer is not None and variance_weight:
        result["batch_variance_penalty"] = penalty_sum.item() / count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifests", type=Path, nargs="+")
    inputs.add_argument("--shard-manifest", type=Path)
    parser.add_argument("--heldout", required=True, help="Nombre del archivo RAW reservado para test.")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-block", type=int, default=256,
                        help="Límite reproducible por bloque y variante; 0 usa todas las muestras.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Workers de lectura; solo para shards.")
    parser.add_argument("--variance-weight", type=float, default=0.,
                        help="Peso de la penalización de varianza por batch; 0 la desactiva.")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.samples_per_block < 0
            or args.num_workers < 0 or (args.manifests and args.num_workers)
            or not math.isfinite(args.variance_weight) or args.variance_weight < 0
            or (args.variance_weight > 0 and args.batch_size < 2)):
        parser.error("Parámetros de entrenamiento inválidos.")
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error("El directorio de salida debe estar vacío.")
    if args.shard_manifest:
        shard_manifest = load_flux_shards(args.shard_manifest)
        recordings = shard_recordings(shard_manifest)
        if args.heldout not in recordings or len(recordings) < 2:
            parser.error("Se requiere una grabación reservada y otra para entrenamiento.")
        window_us = shard_manifest["window_us"]
        datasets = {split: FluxShards(args.shard_manifest, shard_manifest, split, args.heldout,
                                      args.samples_per_block, args.seed, shuffle=split == "train")
                    for split in ("train", "valid", "test")}
    else:
        sources, window_us = sources_from_manifests(args.manifests, args.heldout)
        datasets = {split: FluxFrames(sources, split, window_us, args.samples_per_block,
                                      args.seed, shuffle=split == "train")
                    for split in ("train", "valid", "test")}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {split: DataLoader(datasets[split], batch_size=args.batch_size, collate_fn=collate_flux,
                                 num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                 persistent_workers=args.num_workers > 0)
               for split in ("train", "valid", "test")}
    counts = {split: len(loader.dataset) for split, loader in loaders.items()}
    if any(count == 0 for count in counts.values()):
        raise ValueError("Un split no contiene muestras utilizables.")
    model = SHEBRNN(hidden_size=32, num_layers=2, output_size=1, bidirectional=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler_config = {"mode": "min", "factor": .5, "patience": 2,
                        "threshold": 1e-4, "threshold_mode": "rel", "min_lr": 1e-5}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_config)
    args.out_root.mkdir(parents=True, exist_ok=True)
    config = {"schema": "flux-frame-shebrnn-v1",
              "manifests": [str(p.resolve()) for p in args.manifests] if args.manifests else None,
              "shard_manifest": str(args.shard_manifest.resolve()) if args.shard_manifest else None,
              "heldout": args.heldout, "window_us": window_us,
              "features": ["x_local_px", "y_local_px", "polarity", "log_delta_time"],
              "dt_encoding": "log1p(delta_us)/log1p(window_us)",
              "empty_window": "un evento ficticio [0,0,0,0]",
              "target": "mati_normal", "samples_per_block": args.samples_per_block,
              "seed": args.seed, "batch_size": args.batch_size, "num_workers": args.num_workers,
              "hidden_size": 32, "num_layers": 2,
              "learning_rate": .001,
              "variance_weight": args.variance_weight,
              "selection_metric": ("valid_mse_plus_global_variance_penalty"
                                   if args.variance_weight else "valid_mse"),
              "scheduler": {"name": "ReduceLROnPlateau",
                            "metric": ("valid_mse_plus_global_variance_penalty"
                                       if args.variance_weight else "valid_mse"),
                            **scheduler_config},
              "split_policy": "test: grabación reservada, solo original; valid: bloques valid "
                              "de otras grabaciones; train: resto de bloques y variantes.",
              "limitations": "Media de normalización por bloque no causal; fondo calculado con todo "
                             "el tramo; sincronización del dataset de origen (FPS nominal "
                             "salvo corrección indicada en su manifest); muestra por frame."}
    (args.out_root / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Dispositivo: {device}; periodo: {window_us} us; batch: {args.batch_size}; "
          f"muestras: {counts}", flush=True)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, loaders["train"], device, optimizer,
                          description=f"Época {epoch}/{args.epochs} train",
                          variance_weight=args.variance_weight)
        valid = run_epoch(model, loaders["valid"], device, baseline=train["target_mean"],
                          description=f"Época {epoch}/{args.epochs} valid")
        score = valid["mse"]
        if args.variance_weight:
            score += args.variance_weight * (valid["prediction_variance"]
                                             - valid["target_variance"]) ** 2
        scheduler.step(score)
        next_learning_rate = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train": train, "valid": valid,
                        "learning_rate": learning_rate, "next_learning_rate": next_learning_rate,
                        "selection_score": score})
        (args.out_root / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        if score < best:
            best = score
            torch.save({"config": config, "epoch": epoch, "model": model.state_dict(),
                        "train_target_mean": train["target_mean"]}, args.out_root / "best.pt")
        plot_history(history, args.out_root / "training_metrics.png")
        print(f"Época {epoch}/{args.epochs}: train MSE={train['mse']:.6g}, "
              f"valid MSE={valid['mse']:.6g}, criterio={score:.6g}, mejor={best:.6g}, "
              f"lr={learning_rate:.6g}, siguiente lr={next_learning_rate:.6g}", flush=True)
    checkpoint = torch.load(args.out_root / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test = run_epoch(model, loaders["test"], device, baseline=checkpoint["train_target_mean"],
                     description="Test")
    result = {"epoch": checkpoint["epoch"], "heldout": args.heldout, "test": test}
    (args.out_root / "test.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

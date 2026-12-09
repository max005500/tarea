"""Entrena flujo normalizado con una GRU de memoria persistente dentro de cada bloque.

La GRU recorre el flujo continuo de eventos de cada spot y su estado se lee en cada
frame. El estado se reinicia en límites de bloque y discontinuidades, y se propaga
entre tramos consecutivos (retropropagación truncada). Sin --heldout ejecuta K-fold.
"""

import argparse
import functools
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_flux_frames import plot_history, sources_from_manifests

SCHEDULER = {"mode": "min", "factor": .5, "patience": 2,
             "threshold": 1e-4, "threshold_mode": "rel", "min_lr": 1e-5}


class StreamGRU(nn.Module):
    def __init__(self, hidden_size=32, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(4, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def initial_state(self, rows, device):
        return torch.zeros(self.gru.num_layers, rows, self.gru.hidden_size, device=device)

    def forward(self, events, lengths, readout, state):
        """events: [suma(lengths), 4] por filas; readout: eventos vistos al leer cada frame."""
        rows, steps = len(lengths), int(lengths.max())
        outputs = state[-1].unsqueeze(1)
        if steps:
            padded = events.new_zeros(rows, steps, 4)
            padded[torch.arange(steps, device=events.device)[None] < lengths[:, None]] = events
            active = lengths > 0
            packed = pack_padded_sequence(padded[active], lengths[active].cpu(),
                                          batch_first=True, enforce_sorted=False)
            packed, last = self.gru(packed, state[:, active].contiguous())
            hidden, _ = pad_packed_sequence(packed, batch_first=True, total_length=steps)
            full = hidden.new_zeros(rows, steps, hidden.shape[-1])
            full[active] = hidden
            state = state.clone()
            state[:, active] = last
            outputs = torch.cat((outputs, full), dim=1)
        index = readout.unsqueeze(-1).expand(-1, -1, outputs.shape[-1])
        return self.head(outputs.gather(1, index)).squeeze(-1), state


class Blocks(Dataset):
    def __init__(self, sources, split, window_us):
        self.sources = [source for source in sources if source[1] == split]
        self.scale = math.log1p(window_us)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        path = self.sources[index][0]
        with np.load(path, allow_pickle=False) as data:
            events, offsets = data["X"].astype(np.float32), data["event_offsets"]
            start, end = data["historia_inicio"], data["historia_fin"]
            aligned = data["alineacion_valida"] & data["intervalo_completo"]
            jumps = data["frames_perdidos_previos"]
            labels, usable = data["mati_normal"], data["utilizable"]
        if (events.ndim != 2 or events.shape[1] != 4 or end.ndim != 2
                or offsets.shape != (end.shape[1] + 1,) or labels.shape != end.shape
                or start.shape != end.shape or aligned.shape != (len(end),)
                or aligned.dtype != np.bool_ or jumps.shape != (len(end),)
                or np.any(usable & ~aligned[:, None])
                or usable.shape != end.shape or usable.dtype != np.bool_
                or offsets[0] != 0 or offsets[-1] != len(events)
                or np.any(np.diff(offsets) < 0)
                or np.any(start < offsets[:-1]) or np.any(start > end)
                or np.any(end < offsets[:-1]) or np.any(end > offsets[1:])
                or np.any(np.diff(end, axis=0) < 0)
                or not np.isfinite(events).all() or np.any(events[:, 3] < 0)
                or np.any(usable & ~np.isfinite(labels))):
            raise ValueError(f"Bloque incompatible con lectura continua: {path}")
        reset = aligned.copy()
        reset[1:] &= ~aligned[:-1] | (jumps[1:] != jumps[:-1])
        events[:, 3] = np.log1p(events[:, 3]) / self.scale
        boundaries = sorted({0, len(end)} | set(np.flatnonzero(reset))
                            | set((np.flatnonzero(aligned[1:] != aligned[:-1]) + 1).tolist()))
        for first, last in zip(boundaries, boundaries[1:]):
            if aligned[first]:
                first_events = start[first]
                nonempty = first_events < end[last - 1]
                events[first_events[nonempty], 3] = 0.
        return {"events": events, "offsets": offsets, "start": start, "end": end,
                "aligned": aligned, "reset": reset, "usable": usable,
                "labels": np.where(usable, labels, 0.).astype(np.float32)}


def make_chunks(blocks, chunk_frames):
    """Divide un grupo de bloques en tramos de frames; cada spot de cada bloque es una fila."""
    rows = sum(block["end"].shape[1] for block in blocks)
    chunks = []
    max_frames = max(len(block["end"]) for block in blocks)
    boundaries = set(range(0, max_frames, chunk_frames)) | {max_frames}
    for block in blocks:
        boundaries.update((np.flatnonzero(block["aligned"][1:] != block["aligned"][:-1]) + 1).tolist())
        boundaries.update(np.flatnonzero(block["reset"]).tolist())
    boundaries = sorted(boundaries)
    for first, last in zip(boundaries, boundaries[1:]):
        frames = last - first
        lengths = np.zeros(rows, dtype=np.int64)
        reset = np.zeros(rows, dtype=bool)
        readout = np.zeros((rows, frames), dtype=np.int64)
        labels = np.zeros((rows, frames), dtype=np.float32)
        usable = np.zeros((rows, frames), dtype=bool)
        parts, row = [], 0
        for block in blocks:
            end, count = block["end"], block["end"].shape[1]
            n = min(frames, len(end) - first)
            if n > 0 and block["aligned"][first]:
                restart = block["reset"][first]
                start = block["start"][first] if restart else end[first - 1]
                readout[row:row + count, :n] = (end[first:first + n] - start).T
                readout[row:row + count, n:] = readout[row:row + count, n - 1:n]
                lengths[row:row + count] = end[first + n - 1] - start
                labels[row:row + count, :n] = block["labels"][first:first + n].T
                usable[row:row + count, :n] = block["usable"][first:first + n].T
                reset[row:row + count] = restart
                for a, b in zip(start, end[first + n - 1]):
                    parts.append(block["events"][a:b])
            row += count
        chunks.append({"events": torch.from_numpy(np.concatenate(parts) if parts
                                                   else np.empty((0, 4), dtype=np.float32)),
                       "lengths": torch.from_numpy(lengths),
                       "reset": torch.from_numpy(reset),
                       "readout": torch.from_numpy(readout),
                       "labels": torch.from_numpy(labels), "usable": torch.from_numpy(usable)})
    return chunks


def stream(model, chunks, device):
    """Recorre los tramos de un grupo propagando el estado, sin gradiente entre tramos."""
    state = model.initial_state(len(chunks[0]["lengths"]), device)
    for chunk in chunks:
        chunk = {key: value.to(device, non_blocking=device.type == "cuda")
                 for key, value in chunk.items()}
        state = state.masked_fill(chunk["reset"][None, :, None], 0.)
        predictions, state = model(chunk["events"], chunk["lengths"], chunk["readout"], state)
        state = state.detach()
        yield predictions, chunk["labels"], chunk["usable"]


def stream_loss(predictions, labels, usable, variance_weight):
    mse = (predictions[usable] - labels[usable]).square().mean()
    if not variance_weight:
        return mse
    counts = usable.sum(dim=1)
    eligible = counts >= 2
    if not eligible.any():
        return mse
    mask = usable[eligible]
    count = counts[eligible, None]
    p = predictions[eligible]
    y = labels[eligible]
    p_mean = (p * mask).sum(1, keepdim=True) / count
    y_mean = (y * mask).sum(1, keepdim=True) / count
    p_var = ((p - p_mean).square() * mask).sum(1) / count.squeeze(1)
    y_var = ((y - y_mean).square() * mask).sum(1) / count.squeeze(1)
    return mse + variance_weight * (p_var - y_var).square().mean()


def spectral_sums(predictions, labels, usable, reset, fps, nperseg=256):
    """Error espectral integrado en tramos contiguos, sin interpolar huecos."""
    error, power, segments = 0., 0., 0
    for p, y, mask, starts in zip(predictions, labels, usable, reset):
        boundaries = np.flatnonzero(starts | np.r_[True, mask[1:] != mask[:-1]])
        for first, last in zip(boundaries, np.r_[boundaries[1:], len(mask)]):
            if not mask[first] or last - first < nperseg:
                continue
            freq, target_psd = welch(y[first:last], fs=fps, nperseg=nperseg)
            _, pred_psd = welch(p[first:last], fs=fps, nperseg=nperseg)
            step = freq[1] - freq[0]
            target_power = float(target_psd.sum() * step)
            if target_power <= 1e-8:
                continue
            error += float(np.abs(pred_psd - target_psd).sum() * step)
            power += target_power
            segments += 1
    return error, power, segments


def run_epoch(model, loader, device, optimizer=None, baseline=0., description="",
              variance_weight=0., min_frames=256, fps=None):
    model.train(optimizer is not None)
    totals = torch.zeros(9, dtype=torch.float64, device=device)
    spots = []
    spectral_error = spectral_power = 0.
    spectral_segments = 0
    with torch.set_grad_enabled(optimizer is not None):
        for chunks in tqdm(loader, desc=description, unit="grupo", mininterval=5):
            rows = None
            spectral = []
            for predictions, labels, usable in stream(model, chunks, device):
                if usable.any() and optimizer is not None:
                    loss = stream_loss(predictions, labels, usable, variance_weight)
                    if not torch.isfinite(loss):
                        raise ValueError("Pérdida no finita.")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                mask = usable.double()
                y, p = labels.double() * mask, predictions.detach().double() * mask
                sums = torch.stack((mask.sum(1), y.sum(1), y.square().sum(1), p.sum(1),
                                    p.square().sum(1), (y * p).sum(1), (y - p).square().sum(1),
                                    (y - p).abs().sum(1),
                                    ((labels.double() - baseline).square() * mask).sum(1)), dim=1)
                rows = sums if rows is None else rows + sums
                if fps is not None and optimizer is None:
                    spectral.append((predictions.detach(), labels, usable))
            totals += rows.sum(0)
            spots.append(rows[rows[:, 0] >= min_frames, :5].cpu())
            if spectral:
                p, y, mask = (torch.cat(items, dim=1).cpu().numpy() for items in zip(*spectral))
                resets = np.concatenate([
                    np.column_stack((chunk["reset"].numpy(),
                                     np.zeros((len(chunk["reset"]), chunk["readout"].shape[1] - 1),
                                              dtype=bool))) for chunk in chunks], axis=1)
                err, power, segments = spectral_sums(p, y, mask, resets, fps)
                spectral_error += err
                spectral_power += power
                spectral_segments += segments
    count, y_sum, y_sq, p_sum, p_sq, cross, sq, absolute, base_sq = totals.cpu().tolist()
    if not count:
        raise ValueError("El split no contiene muestras.")
    y_mean, p_mean = y_sum / count, p_sum / count
    y_var = max(y_sq / count - y_mean ** 2, 0.)
    p_var = max(p_sq / count - p_mean ** 2, 0.)
    result = {"count": int(count), "mse": sq / count, "rmse": math.sqrt(sq / count),
              "mae": absolute / count, "bias": p_mean - y_mean, "target_mean": y_mean,
              "prediction_mean": p_mean, "target_variance": y_var, "prediction_variance": p_var,
              "variance_ratio": p_var / y_var if y_var > 0 else None,
              "r2": 1 - sq / count / y_var if y_var > 0 else None,
              "correlation": ((cross / count - y_mean * p_mean) / math.sqrt(y_var * p_var)
                              if y_var > 0 and p_var > 0 else None),
              "baseline_rmse": math.sqrt(base_sq / count), "scintillation": None,
              "spectrum": ({"relative_l1_error": spectral_error / spectral_power,
                            "segments": spectral_segments, "nperseg": 256, "fps": fps}
                           if spectral_power else None)}
    n, sy, syy, sp, spp = torch.cat(spots).T
    target = (syy / n - (sy / n) ** 2).clamp_min(0)
    estimate = (spp / n - (sp / n) ** 2).clamp_min(0)
    keep = target > 1e-8
    if keep.any():
        target, estimate = target[keep], estimate[keep]
        error = estimate - target
        relative = error.abs() / target
        both = torch.stack((target, estimate))
        target_var = target.var(correction=0)
        result["scintillation"] = {
            "blocks_spots": int(keep.sum()), "min_frames": min_frames,
            "excluded_low_variance": int((~keep).sum()), "min_target_variance": 1e-8,
            "rmse": error.square().mean().sqrt().item(),
            "bias": error.mean().item(),
            "r2": (1 - error.square().mean().item() / target_var.item()
                   if target_var.item() > 0 else None),
            "mean_relative_error": relative.mean().item(),
            "median_relative_error": torch.quantile(relative, .5).item(),
            "mean_ratio": (estimate / target).mean().item(),
            "target_mean": target.mean().item(), "prediction_mean": estimate.mean().item(),
            "correlation": (torch.corrcoef(both)[0, 1].item()
                            if len(target) > 1 and both.std(1).min() > 0 else None)}
    return result


def kfold(args, parser):
    recordings = sorted(Path(json.loads(path.read_text())["archivo_eventos"]).name
                        for path in args.manifests)
    if len(set(recordings)) != len(recordings) or len(recordings) < 2:
        parser.error("Se requieren al menos dos grabaciones diferentes.")
    args.out_root.mkdir(parents=True, exist_ok=True)
    folds = []
    for number, recording in enumerate(recordings, 1):
        out = args.out_root / f"fold_{number}"
        print(f"Fold {number}/{len(recordings)}: test={recording}", flush=True)
        subprocess.run([sys.executable, __file__, "--heldout", recording, "--out-root", str(out),
                        *sys.argv[1:]], check=True)
        folds.append(json.loads((out / "test.json").read_text()))
        (args.out_root / "summary.json").write_text(json.dumps(
            {"folds": folds, "complete": len(folds) == len(recordings)},
            indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Resultados: {args.out_root / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--heldout", action="append",
                        help="Archivo RAW reservado para test; si se omite ejecuta K-fold.")
    parser.add_argument("--out-root", type=Path, action="append", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--blocks-per-batch", type=int, default=1)
    parser.add_argument("--chunk-frames", type=int, default=8,
                        help="Frames por tramo de retropropagación truncada.")
    parser.add_argument("--variance-weight", type=float, default=0.,
                        help="Peso de la penalización de varianza por tramo; 0 la desactiva.")
    parser.add_argument("--min-scintillation-frames", type=int, default=256,
                        help="Frames utilizables mínimos por bloque y spot para medir centelleo.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    # En K-fold cada fold antepone su --heldout y --out-root a los argumentos originales.
    args.out_root = args.out_root[0]
    if args.heldout and len(args.heldout) > 1:
        parser.error("Indique una sola grabación reservada.")
    if (args.epochs < 1 or args.blocks_per_batch < 1 or args.chunk_frames < 1
            or args.num_workers < 0 or args.min_scintillation_frames < 2
            or not math.isfinite(args.variance_weight) or args.variance_weight < 0):
        parser.error("Parámetros de entrenamiento inválidos.")
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error("El directorio de salida debe estar vacío.")
    if not args.heldout:
        return kfold(args, parser)
    heldout = args.heldout[0]
    sources, window_us = sources_from_manifests(args.manifests, heldout)
    fps = float(json.loads(args.manifests[0].read_text())["fps_normal"])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {split: DataLoader(
        Blocks(sources, split, window_us), batch_size=args.blocks_per_batch,
        shuffle=split == "train", num_workers=args.num_workers,
        collate_fn=functools.partial(make_chunks, chunk_frames=args.chunk_frames),
        persistent_workers=args.num_workers > 0) for split in ("train", "valid", "test")}
    model = StreamGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER)
    args.out_root.mkdir(parents=True, exist_ok=True)
    config = {"schema": "flux-stream-gru-v1", "heldout": heldout, "window_us": window_us,
              "manifests": [str(path.resolve()) for path in args.manifests],
              "features": ["x_local_px", "y_local_px", "polarity", "log_delta_time"],
              "dt_encoding": "log1p(delta_us)/log1p(window_us); primer evento de cada tramo: 0",
              "state": "persistente por bloque y tramo alineado; cero al iniciar cada tramo",
              "target": "mati_normal", "hidden_size": 32, "num_layers": 2,
              "spectrum": "Welch, Hann, 256 frames, tramos utilizables contiguos; "
                          "error L1 integrado relativo a potencia objetivo total",
              "blocks_per_batch": args.blocks_per_batch, "chunk_frames": args.chunk_frames,
              "variance_weight": args.variance_weight, "seed": args.seed,
              "learning_rate": .001,
              "scheduler": {"name": "ReduceLROnPlateau",
                            "metric": "valid_scintillation_mean_relative_error", **SCHEDULER},
              "selection_metric": "error relativo medio del centelleo por bloque y spot en "
                                  "validación (best.pt); MSE de validación (best_mse.pt)",
              "scintillation": "varianza de mati_normal sobre los frames utilizables de cada "
                               "bloque y spot, comparada con la varianza de las predicciones",
              "split_policy": "test: grabación reservada, solo original; valid: bloques valid "
                              "de otras grabaciones; train: resto de bloques y variantes.",
              "limitations": "Media de normalización por bloque no causal; sincronización "
                             "corregida a posteriori con las etiquetas; el estado no cruza "
                             "bloques, por lo que los primeros frames tienen poco contexto."}
    (args.out_root / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Dispositivo: {device}; bloques: "
          f"{ {split: len(loader.dataset) for split, loader in loaders.items()} }", flush=True)
    history, best = [], {"best.pt": math.inf, "best_mse.pt": math.inf}
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, loaders["train"], device, optimizer,
                          description=f"Época {epoch}/{args.epochs} train",
                          variance_weight=args.variance_weight,
                          min_frames=args.min_scintillation_frames)
        valid = run_epoch(model, loaders["valid"], device, baseline=train["target_mean"],
                          description=f"Época {epoch}/{args.epochs} valid",
                          min_frames=args.min_scintillation_frames, fps=fps)
        if valid["scintillation"] is None:
            raise ValueError("Validación sin bloques suficientes para medir centelleo.")
        scheduler.step(valid["scintillation"]["mean_relative_error"])
        scores = {"best.pt": valid["scintillation"]["mean_relative_error"],
                  "best_mse.pt": valid["mse"]}
        history.append({"epoch": epoch, "train": train, "valid": valid,
                        "learning_rate": learning_rate,
                        "next_learning_rate": optimizer.param_groups[0]["lr"],
                        "selection_score": scores["best.pt"]})
        (args.out_root / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        for name, score in scores.items():
            if score < best[name]:
                best[name] = score
                torch.save({"config": config, "epoch": epoch, "model": model.state_dict(),
                            "train_target_mean": train["target_mean"]}, args.out_root / name)
        plot_history(history, args.out_root / "training_metrics.png")
        print(f"Época {epoch}/{args.epochs}: train RMSE={train['rmse']:.4f}, "
              f"valid RMSE={valid['rmse']:.4f}, r={valid['correlation']}, "
              f"ratio de varianzas={valid['variance_ratio']}, error de centelleo="
              f"{scores['best.pt']:.3f}, lr={learning_rate:.6g}", flush=True)
    result = {"heldout": heldout}
    for name, key in (("best.pt", "test"), ("best_mse.pt", "test_best_mse")):
        checkpoint = torch.load(args.out_root / name, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        metrics = run_epoch(model, loaders["test"], device, description=f"Test {name}",
                            baseline=checkpoint["train_target_mean"],
                            min_frames=args.min_scintillation_frames, fps=fps)
        result[key] = {"epoch": checkpoint["epoch"], **metrics}
    result["epoch"] = result["test"]["epoch"]
    (args.out_root / "test.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

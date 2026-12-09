"""Evaluate a SHEBRNN checkpoint on precomputed shard datasets."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from shebrnn.domain.coordinates import ARCSEC_PER_EVENT_PIXEL, input_scale, reference_xy
from shebrnn.domain.density import augment_event_density_mix, encode_dt
from shebrnn.infrastructure.data.shard_dataset import get_split_shards, load_manifest
from shebrnn.infrastructure.models.shebrnn import model_from_checkpoint


def predict_from_shards(
    manifest_path,
    checkpoint_path,
    split="valid",
    dataset_id=None,
    subaperture=None,
    coord="x",
    batch_size=512,
    max_samples=None,
    pixel_coords=False,
    event_density_mix=False,
    density_seed=42,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        print("GPU:", torch.cuda.get_device_name(0))

    manifest = load_manifest(manifest_path)
    shards = get_split_shards(manifest, split)
    window_us = manifest.get("window_us")
    normalize_dt = manifest.get("normalize_dt")
    if (
        not isinstance(window_us, (int, float))
        or not np.isfinite(window_us)
        or window_us <= 0
        or not isinstance(normalize_dt, bool)
    ):
        raise ValueError("El manifest requiere window_us y normalize_dt validos.")
    if event_density_mix:
        density_generator = torch.Generator(device=device).manual_seed(density_seed)
    target_unit = manifest.get("target_unit", "pixel")
    target_scale = manifest.get("target_scale_from_pixels", 1.0)
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("El manifest contiene una escala de etiquetas invalida.")

    target_plus_25 = manifest.get("target_plus_25", False)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model = model_from_checkpoint(ckpt).to(device)
    if manifest.get("normalize_xy", True) != ckpt.get("normalize_xy", True):
        raise ValueError(
            "El dataset y el checkpoint usan distinta normalizacion XY. Usa los shards del entrenamiento."
        )
    if (
        manifest.get("input_xy_unit", "pixel") != ckpt.get("input_xy_unit", "pixel")
        or not np.isclose(input_scale(manifest), input_scale(ckpt))
        or not np.array_equal(reference_xy(manifest), reference_xy(ckpt))
    ):
        raise ValueError("El dataset y el checkpoint usan distinta geometria espacial.")
    checkpoint_scale = ckpt.get("target_scale_from_pixels", 1.0)
    if not np.isfinite(checkpoint_scale) or checkpoint_scale <= 0:
        raise ValueError("El checkpoint contiene una escala de etiquetas invalida.")
    output_normalization_scale = ckpt.get("output_normalization_scale", 1.0)
    if not np.isfinite(output_normalization_scale) or output_normalization_scale <= 0:
        raise ValueError("El checkpoint contiene una escala de normalizacion de salida invalida.")
    if (
        manifest.get("window_us", 10_000) != ckpt.get("window_us", 10_000)
        or manifest.get("max_events", 512) != ckpt.get("max_events", 512)
        or manifest.get("normalize_dt", True) != ckpt.get("normalize_dt", True)
    ):
        raise ValueError("El dataset y checkpoint tienen ventanas temporales o max_events distintos.")
    model.load_state_dict(ckpt["model"])
    model.eval()

    print("Loaded checkpoint:", checkpoint_path)
    print("Epoch:", ckpt.get("epoch", "unknown"))

    all_true = []
    all_pred = []
    all_frame = []
    all_time = []
    all_dataset = []
    all_subap = []

    total_collected = 0
    coord_idx = 0 if coord == "x" else 1

    with torch.no_grad():
        for shard in tqdm(shards, desc="Leyendo shards"):
            shard_path = Path(shard["path"])
            d = torch.load(shard_path, map_location="cpu")

            x = d["x"]
            y = d["y"]
            lengths = d["lengths"]
            meta = d.get("meta", None)

            n = x.shape[0]
            mask = torch.ones(n, dtype=torch.bool)

            if meta is not None:
                if dataset_id is not None:
                    mask &= meta["dataset_id"] == dataset_id
                if subaperture is not None:
                    mask &= meta["subaperture"] == subaperture

                frames = meta["frame"]
                datasets = meta["dataset_id"]
                subaps = meta["subaperture"]

                if "t_frame" in meta:
                    times = meta["t_frame"].float()
                else:
                    times = frames.float() / 100.0
            else:
                frames = torch.arange(n)
                times = frames.float()
                datasets = torch.full((n,), -1, dtype=torch.long)
                subaps = torch.full((n,), -1, dtype=torch.long)

            indices = torch.nonzero(mask, as_tuple=False).flatten()
            if len(indices) == 0:
                continue

            for start in range(0, len(indices), batch_size):
                idx = indices[start : start + batch_size]

                xb = x[idx].to(device, dtype=torch.float32, non_blocking=True)
                yb = y[idx].to(device, dtype=torch.float32, non_blocking=True)
                lb = lengths[idx].to(device, non_blocking=True)

                if event_density_mix:
                    xb, lb = augment_event_density_mix(
                        xb, lb, window_us, normalize_dt, generator=density_generator
                    )
                xb = encode_dt(xb, window_us, normalize_dt, ckpt.get("dt_encoding", "log"))
                pred = model(xb, lb)

                y_cpu = yb.cpu()
                pred_cpu = (
                    pred.cpu() * output_normalization_scale * (target_scale / checkpoint_scale)
                )

                all_true.append(y_cpu[:, coord_idx])
                all_pred.append(pred_cpu[:, coord_idx])
                all_frame.append(frames[idx].cpu())
                all_time.append(times[idx].cpu())
                all_dataset.append(datasets[idx].cpu())
                all_subap.append(subaps[idx].cpu())

                total_collected += len(idx)

                if max_samples is not None and total_collected >= max_samples:
                    break

            if max_samples is not None and total_collected >= max_samples:
                break

    if len(all_true) == 0:
        raise RuntimeError("No se encontraron muestras con esos filtros.")

    true = torch.cat(all_true).numpy()
    pred = torch.cat(all_pred).numpy()
    frame = torch.cat(all_frame).numpy()
    time = torch.cat(all_time).numpy()
    dataset_arr = torch.cat(all_dataset).numpy()
    subap_arr = torch.cat(all_subap).numpy()

    order = np.argsort(time)

    return {
        "true": true[order],
        "pred": pred[order],
        "frame": frame[order],
        "time": time[order],
        "dataset": dataset_arr[order],
        "subaperture": subap_arr[order],
        "coord": coord,
        "pixel_coords": pixel_coords,
        "target_unit": target_unit,
        "target_scale_from_pixels": target_scale,
        "arcsec_per_pixel": manifest.get("arcsec_per_pixel", ARCSEC_PER_EVENT_PIXEL),
    }


def plot_timeseries(result, save_path=None):
    true = result["true"]
    pred = result["pred"]
    time = result["time"]
    coord = result["coord"]
    pixel_coords = result["pixel_coords"]
    unit = result.get("target_unit", "pixel")
    unit_label = "arcsec" if unit == "arcsec" else "px"

    error = pred - true

    if unit == "arcsec":
        y_label = f"{coord} [arcsec]"
    elif pixel_coords:
        y_label = f"{coord} [pixel]"
    else:
        y_label = f"{coord} centrado [px]"

    dataset_unique = np.unique(result["dataset"])
    subap_unique = np.unique(result["subaperture"])

    title = f"SHEBRNN: {coord} estimado vs etiqueta"
    if len(dataset_unique) == 1 and dataset_unique[0] != -1:
        title += f" | Dataset {dataset_unique[0]:02d}"
    if len(subap_unique) == 1 and subap_unique[0] != -1:
        title += f" | Subap {subap_unique[0]:02d}"

    plt.figure(figsize=(12, 5))
    plt.plot(time, true, linewidth=1.5, label="Etiqueta")
    plt.plot(time, pred, linewidth=1.2, alpha=0.85, label="Predicción")
    plt.xlabel("Tiempo [s]")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        print("Guardado:", save_path)

    plt.show()

    plt.figure(figsize=(12, 4))
    plt.plot(time, error, linewidth=1.2)
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xlabel("Tiempo [s]")
    plt.ylabel(f"Error {coord} [{unit_label}]")
    plt.title(f"Error temporal: predicción - etiqueta | {coord}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        error_path = str(save_path).replace(".png", "_error.png")
        plt.savefig(error_path, dpi=200)
        print("Guardado:", error_path)

    plt.show()

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    print()
    print("===== MÉTRICAS =====")
    print(f"MAE {coord}:  {mae:.4f} {unit_label}")
    print(f"RMSE {coord}: {rmse:.4f} {unit_label}")
    urad_per_pixel = (
        result.get("arcsec_per_pixel", ARCSEC_PER_EVENT_PIXEL) / ARCSEC_PER_EVENT_PIXEL * 5.0
    )
    urad_scale = urad_per_pixel / result.get("target_scale_from_pixels", 1.0)
    print(f"MAE {coord}:  {mae * urad_scale:.4f} µrad")
    print(f"RMSE {coord}: {rmse * urad_scale:.4f} µrad")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=str, default="data/processed/SHEBRNN_PT/manifest.json"
    )
    parser.add_argument("--checkpoint", type=str, default="shebrnn_epoch_50.pt")
    parser.add_argument(
        "--split", type=str, default="valid", choices=["train", "valid", "test"]
    )
    parser.add_argument(
        "--event-density-mix",
        action="store_true",
        help="Aplica la mezcla de densidades a las ventanas evaluadas",
    )
    parser.add_argument(
        "--density-seed", type=int, default=42, help="Semilla de la mezcla de densidades"
    )
    parser.add_argument("--dataset", type=int, default=None, help="Dataset ID, por ejemplo 4")
    parser.add_argument(
        "--subaperture", type=int, default=None, help="Subapertura, por ejemplo 1"
    )
    parser.add_argument("--coord", type=str, default="x", choices=["x", "y"])
    parser.add_argument(
        "--pixel",
        action="store_true",
        help="Graficar en coordenadas pixel [0,49] en vez de centradas",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save", type=str, default=None)

    args = parser.parse_args()

    result = predict_from_shards(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        split=args.split,
        dataset_id=args.dataset,
        subaperture=args.subaperture,
        coord=args.coord,
        batch_size=512,
        max_samples=args.max_samples,
        pixel_coords=args.pixel,
        event_density_mix=args.event_density_mix,
        density_seed=args.density_seed,
    )

    plot_timeseries(result=result, save_path=args.save)


if __name__ == "__main__":
    main()

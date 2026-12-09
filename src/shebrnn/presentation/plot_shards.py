"""Visualize individual samples from precomputed SHEBRNN .pt shards."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from shebrnn.domain.coordinates import input_scale, reference_xy
from shebrnn.infrastructure.data.shard_dataset import get_split_shards, load_manifest


def denormalize_xy(x, y, normalize_xy=True, manifest=None):
    """Convierte coordenadas guardadas en el .pt a coordenadas centradas."""
    if manifest is not None:
        reference = reference_xy(manifest)
        scale = input_scale(manifest)
        return x / scale + reference[0], y / scale + reference[1]
    if normalize_xy:
        x = x * 25.0
        y = y * 25.0
    return x, y


def target_to_pixel(target, target_plus_25=False):
    """Convierte etiqueta a coordenadas de imagen [0, 49]."""
    if target_plus_25:
        return target
    return target + 25.0


def load_sample(manifest_path, split="train", shard_idx=0, sample_idx=0):
    manifest = load_manifest(manifest_path)
    shards = get_split_shards(manifest, split)

    shard_path = Path(shards[shard_idx]["path"])
    d = torch.load(shard_path, map_location="cpu")

    x = d["x"][sample_idx].float()
    y = d["y"][sample_idx].float()
    length = int(d["lengths"][sample_idx])

    meta = d.get("meta", None)
    sample_meta = {}
    if meta is not None:
        sample_meta = {
            "dataset_id": int(meta["dataset_id"][sample_idx]),
            "subaperture": int(meta["subaperture"][sample_idx]),
            "frame": int(meta["frame"][sample_idx]),
        }

    x = x[:length]
    return x, y, sample_meta, manifest, shard_path


def plot_sample(x_seq, target, sample_meta, manifest, save_path=None):
    normalize_xy = manifest.get("normalize_xy", True)
    target_plus_25 = manifest.get("target_plus_25", False)

    ev_x = x_seq[:, 0].numpy()
    ev_y = x_seq[:, 1].numpy()
    ev_p = x_seq[:, 2].numpy()

    ev_x, ev_y = denormalize_xy(ev_x, ev_y, normalize_xy=normalize_xy, manifest=manifest)
    ev_x_pix = ev_x + 25.0
    ev_y_pix = ev_y + 25.0

    target_np = (
        target.numpy() / manifest.get("target_scale_from_pixels", 1.0) + reference_xy(manifest)
    )
    target_pix = target_to_pixel(target_np, target_plus_25=target_plus_25)

    pos_mask = ev_p > 0
    neg_mask = ev_p <= 0

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(ev_x_pix[pos_mask], ev_y_pix[pos_mask], s=8, alpha=0.45, label="Eventos positivos")
    ax.scatter(ev_x_pix[neg_mask], ev_y_pix[neg_mask], s=8, alpha=0.45, label="Eventos negativos")
    ax.scatter(25, 25, marker="+", s=180, linewidths=2.5, label="Centro subapertura")
    ax.scatter(target_pix[0], target_pix[1], marker="x", s=180, linewidths=2.5, label="Etiqueta frame")

    ax.set_xlim(0, 49)
    ax.set_ylim(0, 49)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    ax.grid(True, alpha=0.3)

    title = "SHEBRNN sample"
    if sample_meta:
        title += (
            f" | Dataset {sample_meta['dataset_id']:02d}"
            f" | Subap {sample_meta['subaperture']:02d}"
            f" | Frame {sample_meta['frame']}"
        )
    ax.set_title(title)
    ax.legend(loc="upper right")

    text = (
        f"N eventos: {len(x_seq)}\n"
        f"Target centrado: ({target_np[0]:.3f}, {target_np[1]:.3f})\n"
        f"Target pixel: ({target_pix[0]:.3f}, {target_pix[1]:.3f})"
    )
    ax.text(
        0.02,
        0.02,
        text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        print("Guardado en:", save_path)
    plt.show()


def plot_temporal_sample(x_seq, target, sample_meta, manifest, save_path=None):
    normalize_xy = manifest.get("normalize_xy", False)
    target_plus_25 = manifest.get("target_plus_25", False)

    ev_x = x_seq[:, 0].numpy()
    ev_y = x_seq[:, 1].numpy()

    ev_x, ev_y = denormalize_xy(ev_x, ev_y, normalize_xy=normalize_xy, manifest=manifest)
    ev_x_pix = ev_x + 25.0
    ev_y_pix = ev_y + 25.0

    target_np = (
        target.numpy() / manifest.get("target_scale_from_pixels", 1.0) + reference_xy(manifest)
    )
    target_pix = target_to_pixel(target_np, target_plus_25=target_plus_25)

    order = np.arange(len(ev_x_pix))
    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(ev_x_pix, ev_y_pix, c=order, s=8, alpha=0.65, cmap="viridis")
    ax.scatter(25, 25, marker="+", s=180, linewidths=2.5, label="Centro subapertura")
    ax.scatter(target_pix[0], target_pix[1], marker="x", s=180, linewidths=2.5, label="Etiqueta frame")

    ax.set_xlim(0, 49)
    ax.set_ylim(0, 49)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Orden temporal del evento")

    title = "SHEBRNN sample temporal"
    if sample_meta:
        title += (
            f" | Dataset {sample_meta['dataset_id']:02d}"
            f" | Subap {sample_meta['subaperture']:02d}"
            f" | Frame {sample_meta['frame']}"
        )
    ax.set_title(title)
    ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        print("Guardado en:", save_path)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=str, default="data/processed/SHEBRNN_PT/manifest.json"
    )
    parser.add_argument("--split", type=str, default="train", choices=["train", "valid", "test"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    x_seq, target, sample_meta, manifest, shard_path = load_sample(
        manifest_path=args.manifest,
        split=args.split,
        shard_idx=args.shard,
        sample_idx=args.sample,
    )

    print("Shard:", shard_path)
    print("X shape:", x_seq.shape)
    print("Target:", target.tolist())
    print("Meta:", sample_meta)
    print("Manifest normalize_xy:", manifest.get("normalize_xy"))
    print("Manifest target_plus_25:", manifest.get("target_plus_25"))

    if args.temporal:
        plot_temporal_sample(
            x_seq=x_seq,
            target=target,
            sample_meta=sample_meta,
            manifest=manifest,
            save_path=args.save,
        )
    else:
        plot_sample(
            x_seq=x_seq,
            target=target,
            sample_meta=sample_meta,
            manifest=manifest,
            save_path=args.save,
        )


if __name__ == "__main__":
    main()

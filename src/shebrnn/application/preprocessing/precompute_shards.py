"""Precompute SHEBRNN PyTorch shards from raw .mat recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from shebrnn.domain.coordinates import ARCSEC_PER_EVENT_PIXEL, coordinate_scale
from shebrnn.infrastructure.data.mat_io import get_events, load_mat, parse_subaperture_id

DATA_ROOT = Path("data/raw/Data_DISTRIBUTE")
OUT_ROOT = Path("data/processed/SHEBRNN_PT")

ALL_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 13, 14, 15, 16, 17,
    19, 22, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35,
]

# Split basado en las secuencias reportadas en la tabla del paper.
VALID_IDS = [2, 3, 4, 6, 25, 28, 32, 35]
TEST_IDS = [8, 11, 26, 34]

WINDOW_US = 10_000
MAX_EVENTS = 512
SHARD_SIZE = 4096

NORMALIZE_DT = True
TARGET_PLUS_25 = False

STORE_FLOAT16 = True
TARGET_UNIT = "pixel"
TARGET_SCALE = 1.0
INPUT_UNIT = "pixel"
INPUT_SCALE = 1.0
REFERENCE_XY = np.zeros(2, dtype=np.float32)


def get_split(dataset_id):
    if dataset_id in VALID_IDS:
        return "valid"
    if dataset_id in TEST_IDS:
        return "test"
    return "train"


def make_sample(ev_x, ev_y, ev_p, ev_ts, t_frame):
    t0 = t_frame - WINDOW_US
    t1 = t_frame

    left = np.searchsorted(ev_ts, t0, side="left")
    right = np.searchsorted(ev_ts, t1, side="right")

    # Tomar los últimos MAX_EVENTS eventos de la ventana.
    start = max(left, right - MAX_EVENTS)

    x = ev_x[start:right]
    y = ev_y[start:right]
    p = ev_p[start:right]
    ts = ev_ts[start:right]

    length = len(ts)

    # Si no hay eventos, dejamos una secuencia dummy de largo 1.
    if length == 0:
        features = np.zeros((MAX_EVENTS, 4), dtype=np.float32)
        length = 1
        return features, length

    dt = np.diff(ts, prepend=ts[0]).astype(np.float32)
    dt = np.clip(dt, 0.0, WINDOW_US)

    if NORMALIZE_DT:
        dt = np.log1p(dt)
        dt = dt / np.log1p(float(WINDOW_US))

    seq = np.stack([x, y, p, dt], axis=1).astype(np.float32)

    features = np.zeros((MAX_EVENTS, 4), dtype=np.float32)
    features[:length] = seq

    return features, length


def flush_shard(buffer, split, shard_id, manifest):
    if len(buffer["x"]) == 0:
        return shard_id

    out_dir = OUT_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_path = out_dir / f"shard_{shard_id:06d}.pt"

    x = torch.from_numpy(np.stack(buffer["x"], axis=0))
    y = torch.from_numpy(np.stack(buffer["y"], axis=0))
    lengths = torch.tensor(buffer["lengths"], dtype=torch.long)

    if STORE_FLOAT16:
        x = x.to(torch.float16)

    meta = {
        "dataset_id": torch.tensor(buffer["dataset_id"], dtype=torch.long),
        "subaperture": torch.tensor(buffer["subaperture"], dtype=torch.long),
        "frame": torch.tensor(buffer["frame"], dtype=torch.long),
    }

    torch.save(
        {
            "x": x,                # [N, MAX_EVENTS, 4]
            "y": y,                # [N, 2]
            "lengths": lengths,    # [N]
            "meta": meta,
        },
        shard_path,
    )

    manifest["shards"].append(
        {
            "split": split,
            "path": str(shard_path),
            "num_samples": int(x.shape[0]),
            "max_events": MAX_EVENTS,
            "window_us": WINDOW_US,
        }
    )

    buffer["x"].clear()
    buffer["y"].clear()
    buffer["lengths"].clear()
    buffer["dataset_id"].clear()
    buffer["subaperture"].clear()
    buffer["frame"].clear()

    return shard_id + 1


def process_mat_file(mat_file, dataset_id, split, buffers, shard_ids, manifest):
    d = load_mat(mat_file)

    ev_x, ev_y, ev_p, ev_ts = get_events(d)

    order = np.argsort(ev_ts)
    ev_x = ev_x[order]
    ev_y = ev_y[order]
    ev_p = ev_p[order]
    ev_ts = ev_ts[order]

    # Preprocesamiento fijo por archivo.
    ev_p = np.where(ev_p > 0, 1.0, -1.0).astype(np.float32)
    ev_x = (ev_x - REFERENCE_XY[0]) * INPUT_SCALE
    ev_y = (ev_y - REFERENCE_XY[1]) * INPUT_SCALE

    tvec_ev = np.asarray(d["tvec_ev"], dtype=np.float64)
    x_pos = np.asarray(d["xPos_Frame"], dtype=np.float32)
    y_pos = np.asarray(d["yPos_Frame"], dtype=np.float32)

    num_frames = int(d["numFrames"])
    subaperture = parse_subaperture_id(mat_file)

    buffer = buffers[split]

    for frame_idx in range(num_frames):
        features, length = make_sample(
            ev_x=ev_x,
            ev_y=ev_y,
            ev_p=ev_p,
            ev_ts=ev_ts,
            t_frame=tvec_ev[frame_idx],
        )

        target = np.array(
            [x_pos[frame_idx], y_pos[frame_idx]],
            dtype=np.float32,
        )

        if TARGET_PLUS_25:
            target = target + 25.0

        target = (target - REFERENCE_XY) * TARGET_SCALE

        buffer["x"].append(features)
        buffer["y"].append(target)
        buffer["lengths"].append(length)
        buffer["dataset_id"].append(dataset_id)
        buffer["subaperture"].append(subaperture)
        buffer["frame"].append(frame_idx)

        if len(buffer["x"]) >= SHARD_SIZE:
            shard_ids[split] = flush_shard(
                buffer=buffer,
                split=split,
                shard_id=shard_ids[split],
                manifest=manifest,
            )


def main():
    global DATA_ROOT, OUT_ROOT, TARGET_UNIT, TARGET_SCALE, INPUT_UNIT, INPUT_SCALE, REFERENCE_XY
    global WINDOW_US, MAX_EVENTS, TEST_IDS
    parser = argparse.ArgumentParser(description="Precomputa secuencias SHEBRNN desde los .mat.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument(
        "--window-ms",
        type=float,
        choices=[10, 20, 50],
        default=10,
        help="Duracion del contexto anterior a cada frame.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=512,
        help="Maximo de eventos recientes conservados por ventana.",
    )
    parser.add_argument(
        "--test-ids",
        type=int,
        nargs="*",
        default=TEST_IDS,
        help="Grabaciones completas reservadas para test.",
    )
    parser.add_argument("--target-unit", choices=["pixel", "arcsec"], default="pixel")
    parser.add_argument(
        "--input-unit",
        choices=["pixel", "arcsec"],
        help="Unidad espacial de entrada; por defecto coincide con target-unit",
    )
    parser.add_argument(
        "--ref-x", type=float, default=0.0, help="Referencia X en pixeles locales del .mat"
    )
    parser.add_argument(
        "--ref-y", type=float, default=0.0, help="Referencia Y en pixeles locales del .mat"
    )
    parser.add_argument("--arcsec-per-pixel", type=float, default=ARCSEC_PER_EVENT_PIXEL)
    args = parser.parse_args()
    if args.max_events < 1:
        parser.error("--max-events debe ser positivo.")
    if set(VALID_IDS) & set(args.test_ids):
        parser.error("Los IDs de test no pueden coincidir con los de validacion.")
    if not set(args.test_ids) <= set(ALL_IDS):
        parser.error("Todos los IDs de test deben pertenecer a ALL_IDS.")
    TEST_IDS = sorted(set(args.test_ids))
    WINDOW_US = int(args.window_ms * 1000)
    MAX_EVENTS = args.max_events
    DATA_ROOT = args.data_root
    TARGET_UNIT = args.target_unit
    INPUT_UNIT = args.input_unit or TARGET_UNIT
    REFERENCE_XY = np.array([args.ref_x, args.ref_y], dtype=np.float32)
    if not np.isfinite(REFERENCE_XY).all():
        parser.error("Las coordenadas de referencia deben ser finitas.")
    try:
        TARGET_SCALE = coordinate_scale(TARGET_UNIT, args.arcsec_per_pixel)
        INPUT_SCALE = coordinate_scale(INPUT_UNIT, args.arcsec_per_pixel)
    except ValueError as exc:
        parser.error(str(exc))
    OUT_ROOT = args.out_root or Path(
        "data/processed/SHEBRNN_PT_arcsec"
        if TARGET_UNIT == "arcsec"
        else "data/processed/SHEBRNN_PT"
    )
    if TARGET_UNIT == "arcsec" and TARGET_PLUS_25:
        parser.error("Las etiquetas angulares requieren TARGET_PLUS_25=False.")
    if not DATA_ROOT.is_dir():
        parser.error(f"No existe el directorio {DATA_ROOT}")
    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()):
        parser.error(f"El directorio de salida debe estar vacio: {OUT_ROOT}")
    for dataset_id in ALL_IDS:
        dataset_dir = DATA_ROOT / f"Dataset{dataset_id:02d}"
        if not any(dataset_dir.glob("*.mat")):
            parser.error(f"No hay archivos .mat en {dataset_dir}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "data_root": str(DATA_ROOT),
        "window_us": WINDOW_US,
        "max_events": MAX_EVENTS,
        "normalize_xy": False,
        "normalize_dt": NORMALIZE_DT,
        "target_plus_25": TARGET_PLUS_25,
        "store_float16": STORE_FLOAT16,
        "target_unit": TARGET_UNIT,
        "target_scale_from_pixels": TARGET_SCALE,
        "input_xy_unit": INPUT_UNIT,
        "reference_xy_pixels": REFERENCE_XY.tolist(),
        "arcsec_per_pixel": args.arcsec_per_pixel,
        "valid_ids": VALID_IDS,
        "test_ids": TEST_IDS,
        "all_ids": ALL_IDS,
        "shards": [],
    }

    buffers = {
        split: {
            "x": [],
            "y": [],
            "lengths": [],
            "dataset_id": [],
            "subaperture": [],
            "frame": [],
        }
        for split in ("train", "valid", "test")
    }

    shard_ids = {"train": 0, "valid": 0, "test": 0}

    for dataset_id in ALL_IDS:
        dataset_dir = DATA_ROOT / f"Dataset{dataset_id:02d}"
        mat_files = sorted(dataset_dir.glob("*.mat"))

        split = get_split(dataset_id)

        print(f"Dataset {dataset_id:02d} -> {split} | files={len(mat_files)}")

        for mat_file in tqdm(mat_files, desc=f"Dataset {dataset_id:02d}"):
            process_mat_file(
                mat_file=mat_file,
                dataset_id=dataset_id,
                split=split,
                buffers=buffers,
                shard_ids=shard_ids,
                manifest=manifest,
            )

    for split in ["train", "valid", "test"]:
        shard_ids[split] = flush_shard(
            buffer=buffers[split],
            split=split,
            shard_id=shard_ids[split],
            manifest=manifest,
        )

    manifest_path = OUT_ROOT / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("Done.")
    print("Manifest:", manifest_path)
    print("Total shards:", len(manifest["shards"]))


if __name__ == "__main__":
    main()

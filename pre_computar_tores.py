# %%
import json
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from datacleaner import add_xy_channels, events_to_tore_feature, load_mat

# =================================================
# Crear carpeta TORE_Shards para entrenar y validar
# =================================================
DATA_ROOT = Path("Data_DISTRIBUTE")
OUT_ROOT = Path("TORE_Shards")

ALL_IDS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    19,
    22,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
]

VALID_IDS = [4, 17, 35]
TRAIN_IDS = [x for x in ALL_IDS if x not in VALID_IDS]

SAMPLES_PER_SHARD = 2048
USE_FLOAT16 = True


def get_split(dataset_id: int) -> str:
    return "valid" if dataset_id in VALID_IDS else "train"


def flush_shard(buffer_x, buffer_y, buffer_meta, split, shard_id, manifest):
    if not buffer_x:
        return shard_id

    out_dir = OUT_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)

    x = torch.stack(buffer_x, dim=0)
    y = torch.stack(buffer_y, dim=0)

    meta = {
        "dataset_id": torch.tensor(
            [m["dataset_id"] for m in buffer_meta], dtype=torch.int16
        ),
        "subaperture": torch.tensor(
            [m["subaperture"] for m in buffer_meta], dtype=torch.int16
        ),
        "frame": torch.tensor([m["frame"] for m in buffer_meta], dtype=torch.int32),
    }

    shard_name = f"shard_{shard_id:06d}.pt"
    shard_path = out_dir / shard_name

    torch.save(
        {
            "x": x,
            "y": y,
            "meta": meta,
        },
        shard_path,
    )

    manifest[split].append(
        {
            "path": str(shard_path),
            "n": int(x.shape[0]),
        }
    )

    print(f"Guardado {shard_path} | samples={x.shape[0]} | x={x.dtype}")

    return shard_id + 1


def process_dataset(dataset_id, buffer_x, buffer_y, buffer_meta):
    dataset_dir = DATA_ROOT / f"Dataset{dataset_id:02d}"
    files = sorted(dataset_dir.glob("*.mat"))

    if not files:
        print(f"[WARN] No encontré archivos en {dataset_dir}")
        return

    for mat_file in tqdm(files, desc=f"Dataset {dataset_id:02d}"):
        d = load_mat(mat_file)

        events = d["events"]

        # Data_DISTRIBUTE viene centrado aprox. en [-25, 24].
        # Python usa índices [0, 49].
        ev_x = np.asarray(events["x"], dtype=np.float64)
        ev_y = np.asarray(events["y"], dtype=np.float64)
        ev_ts = np.asarray(events["ts"], dtype=np.float64)
        ev_p = np.asarray(events["p"], dtype=np.float64)

        ev_x = np.round(ev_x).astype(np.int64) + 25
        ev_y = np.round(ev_y).astype(np.int64) + 25

        valid = (ev_x >= 0) & (ev_x < 50) & (ev_y >= 0) & (ev_y < 50)

        ev_x = ev_x[valid]
        ev_y = ev_y[valid]
        ev_ts = ev_ts[valid]
        ev_p = ev_p[valid]

        tvec_ev = np.asarray(d["tvec_ev"], dtype=np.float64)

        # [T, 8, 50, 50]
        x_tore = events_to_tore_feature(
            ev_x,
            ev_y,
            ev_ts,
            ev_p,
            tvec_ev,
            k=4,
            frame_size=(50, 50),
        )

        # [T, 10, 50, 50]
        x_all = add_xy_channels(x_tore)

        y_all = np.stack(
            [
                np.asarray(d["xPos_Frame"], dtype=np.float32),
                np.asarray(d["yPos_Frame"], dtype=np.float32),
            ],
            axis=1,
        )

        subaperture = int(d["subaperture_flag"])
        dataset_flag = int(d["dataset_flag"])

        num_frames = x_all.shape[0]

        for frame_idx in range(num_frames):
            x = torch.from_numpy(x_all[frame_idx])

            if USE_FLOAT16:
                x = x.half()
            else:
                x = x.float()

            y = torch.from_numpy(y_all[frame_idx]).float()

            buffer_x.append(x)
            buffer_y.append(y)
            buffer_meta.append(
                {
                    "dataset_id": dataset_flag,
                    "subaperture": subaperture,
                    "frame": frame_idx,
                }
            )


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "train": [],
        "valid": [],
    }

    shard_ids = {
        "train": 0,
        "valid": 0,
    }

    buffers = {
        "train": {
            "x": [],
            "y": [],
            "meta": [],
        },
        "valid": {
            "x": [],
            "y": [],
            "meta": [],
        },
    }

    dataset_ids = ALL_IDS[:]
    random.shuffle(dataset_ids)

    for dataset_id in dataset_ids:
        split = get_split(dataset_id)
        b = buffers[split]

        process_dataset(dataset_id, b["x"], b["y"], b["meta"])

        while len(b["x"]) >= SAMPLES_PER_SHARD:
            shard_x = b["x"][:SAMPLES_PER_SHARD]
            shard_y = b["y"][:SAMPLES_PER_SHARD]
            shard_meta = b["meta"][:SAMPLES_PER_SHARD]

            shard_ids[split] = flush_shard(
                shard_x,
                shard_y,
                shard_meta,
                split,
                shard_ids[split],
                manifest,
            )

            b["x"] = b["x"][SAMPLES_PER_SHARD:]
            b["y"] = b["y"][SAMPLES_PER_SHARD:]
            b["meta"] = b["meta"][SAMPLES_PER_SHARD:]

            buffers[split] = b

    for split in ["train", "valid"]:
        b = buffers[split]
        shard_ids[split] = flush_shard(
            b["x"],
            b["y"],
            b["meta"],
            split,
            shard_ids[split],
            manifest,
        )

    manifest_path = OUT_ROOT / "manifest.json"

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest guardado en {manifest_path}")


# %%
if __name__ == "__main__":
    main()

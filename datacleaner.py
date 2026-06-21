# %%
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


def load_mat(path: str | Path):
    """
    Carga archivos .mat no-v7.3.
    Los Data_DISTRIBUTE parecen compatibles con scipy.io.loadmat.
    """
    return sio.loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
        simplify_cells=True,
    )


def events_to_tore_feature(
    x: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    pol: np.ndarray,
    sample_times: np.ndarray,
    k: int = 4,
    frame_size: tuple[int, int] = (50, 50),
) -> np.ndarray:
    """
    Versión Python de events2ToreFeature.m.

    Retorna:
        Xtore: [T, C, H, W], donde C = 2*k.
    """
    h, w = frame_size
    num_frames = len(sample_times)

    old_pos = np.full((h, w, k), np.inf, dtype=np.float32)
    old_neg = np.full((h, w, k), np.inf, dtype=np.float32)

    xtore = np.zeros((num_frames, 2 * k, h, w), dtype=np.float32)

    prior_sample_time = -np.inf

    x = x.astype(np.int64)
    y = y.astype(np.int64)
    ts = ts.astype(np.float64)
    pol = pol.astype(np.float32)

    # Asegurar orden temporal
    order = np.argsort(ts)
    x, y, ts, pol = x[order], y[order], ts[order], pol[order]

    for frame_idx, current_time in enumerate(sample_times):
        idx = (ts >= prior_sample_time) & (ts < current_time)

        dt = current_time - prior_sample_time
        if np.isfinite(dt):
            old_pos += dt
            old_neg += dt

        if np.any(idx):
            xi = x[idx]
            yi = y[idx]
            ti = ts[idx]
            pi = pol[idx]

            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            xi, yi, ti, pi = xi[valid], yi[valid], ti[valid], pi[valid]

            age = (current_time - ti).astype(np.float32)

            for polarity_value, old_surface in [(1, old_pos), (-1, old_neg)]:
                if polarity_value > 0:
                    pidx = pi > 0
                else:
                    pidx = pi <= 0

                if not np.any(pidx):
                    continue

                for px, py, pa in zip(xi[pidx], yi[pidx], age[pidx]):
                    vals = np.concatenate(
                        [old_surface[py, px], np.array([pa], dtype=np.float32)]
                    )
                    vals = np.sort(vals)[:k]
                    old_surface[py, px] = vals

        frame = np.concatenate([old_pos, old_neg], axis=2)  # [H, W, 2k]
        xtore[frame_idx] = np.transpose(frame, (2, 0, 1))  # [2k, H, W]

        prior_sample_time = current_time

    # Normalización logarítmica igual al MATLAB original
    min_time = 150.0
    max_time = 5e6

    xtore[np.isinf(xtore)] = max_time
    xtore[np.isnan(xtore)] = max_time
    xtore = np.clip(xtore, 0, max_time)
    xtore = np.log(xtore + 1.0)
    xtore = xtore - np.log(min_time + 1.0)
    xtore[xtore < 0] = 0

    return xtore.astype(np.float32)


def add_xy_channels(x_tore: np.ndarray) -> np.ndarray:
    """
    x_tore: [T, 8, 50, 50]
    return: [T, 10, 50, 50]
    """
    _, _, h, w = x_tore.shape

    xs = np.arange(-25, 25, dtype=np.float32)
    ys = np.arange(-25, 25, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    xx = np.broadcast_to(xx, (x_tore.shape[0], 1, h, w))
    yy = np.broadcast_to(yy, (x_tore.shape[0], 1, h, w))

    return np.concatenate([x_tore, xx, yy], axis=1).astype(np.float32)


@lru_cache(maxsize=8)
def load_subaperture_as_tensors(path: str):
    """
    Carga un archivo .mat de Data_DISTRIBUTE y genera:
        X: [T, 10, 50, 50]
        Y: [T, 2]
    """
    d = load_mat(path)

    events = d["events"]

    # En Data_DISTRIBUTE los eventos ya vienen centrados aprox. en [-25, 24].
    # Los pasamos a índices Python [0, 49].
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

    x_tore = events_to_tore_feature(
        ev_x,
        ev_y,
        ev_ts,
        ev_p,
        tvec_ev,
        k=4,
        frame_size=(50, 50),
    )

    x = add_xy_channels(x_tore)

    y = np.stack(
        [
            np.asarray(d["xPos_Frame"], dtype=np.float32),
            np.asarray(d["yPos_Frame"], dtype=np.float32),
        ],
        axis=1,
    )

    return torch.from_numpy(x), torch.from_numpy(y)


class EBWFDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        dataset_ids: list[int],
    ):
        self.root = Path(root)
        self.items: list[tuple[str, int]] = []

        for dataset_id in dataset_ids:
            dataset_dir = self.root / f"Dataset{dataset_id:02d}"
            files = sorted(dataset_dir.glob("*.mat"))

            if not files:
                print(f"[WARN] No encontré archivos en {dataset_dir}")
                continue

            for file in files:
                d = load_mat(file)
                num_frames = int(d["numFrames"])

                for frame_idx in range(num_frames):
                    self.items.append((str(file), frame_idx))

        if not self.items:
            raise RuntimeError("Dataset vacío. Revisa la ruta a Data_DISTRIBUTE.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        path, frame_idx = self.items[idx]

        x_all, y_all = load_subaperture_as_tensors(path)

        x = x_all[frame_idx]  # [10, 50, 50]
        y = y_all[frame_idx]  # [2]

        return x, y

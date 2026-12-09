"""MATLAB (.mat) recording readers for Shack-Hartmann event datasets."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import scipy.io as sio


def load_mat(path, variable_names=None):
    kwargs = dict(
        squeeze_me=True,
        struct_as_record=False,
        simplify_cells=True,
    )
    if variable_names is not None:
        kwargs["variable_names"] = variable_names
    return sio.loadmat(path, **kwargs)


def get_events(data):
    events = data["events"]
    if isinstance(events, dict):
        x = events["x"]
        y = events["y"]
        p = events["p"]
        ts = events["ts"]
    else:
        x = events.x
        y = events.y
        p = events.p
        ts = events.ts

    return (
        np.asarray(x, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(p, dtype=np.float32),
        np.asarray(ts, dtype=np.float64),
    )


def parse_subaperture_id(path):
    match = re.search(r"Subaperture(\d+)", Path(path).name)
    if match is None:
        return -1
    return int(match.group(1))


def load_recording(path):
    data = sio.loadmat(path, simplify_cells=True)
    events = data["events"]
    order = np.argsort(np.asarray(events["ts"]).ravel(), kind="stable")
    events = {key: np.asarray(events[key]).ravel()[order] for key in ("ts", "x", "y", "p")}
    times = np.asarray(data["tvec_ev"], dtype=np.float64).ravel()
    labels = np.column_stack([np.asarray(data[f"{c}Pos_Frame"]).ravel() for c in "xy"])
    return data, events, times, labels


@lru_cache(maxsize=256)
def load_frame_times(data_root, dataset, subaperture):
    paths = sorted(
        (Path(data_root) / f"Dataset{dataset:02d}").glob(
            f"*Subaperture{subaperture:02d}_DISTRIBUTE.mat"
        )
    )
    if len(paths) != 1:
        raise ValueError(
            f"Se esperaba un unico MAT para dataset {dataset}, subapertura {subaperture}."
        )
    times = np.asarray(
        sio.loadmat(paths[0], simplify_cells=True, variable_names=["tvec_ev"])["tvec_ev"],
        dtype=np.float64,
    ).ravel()
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError(f"Tiempos de frames invalidos en {paths[0]}.")
    return times

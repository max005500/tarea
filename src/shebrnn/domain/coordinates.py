"""Coordinate conversions between local pixels and arcseconds."""

import math

import numpy as np


ARCSEC_PER_EVENT_PIXEL = 5e-6 * (180.0 / math.pi) * 3600.0


def coordinate_scale(unit, arcsec_per_pixel=ARCSEC_PER_EVENT_PIXEL):
    if not np.isfinite(arcsec_per_pixel) or arcsec_per_pixel <= 0:
        raise ValueError("arcsec_per_pixel debe ser positivo y finito.")
    if unit not in {"pixel", "arcsec"}:
        raise ValueError(f"Unidad espacial no soportada: {unit}")
    return arcsec_per_pixel if unit == "arcsec" else 1.0


def reference_xy(metadata):
    reference = np.asarray(metadata.get("reference_xy_pixels", [0.0, 0.0]), dtype=np.float64)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError("reference_xy_pixels debe contener dos coordenadas locales finitas.")
    return reference


def input_scale(metadata):
    unit = metadata.get("input_xy_unit", "pixel")
    scale = coordinate_scale(unit, metadata.get("arcsec_per_pixel", ARCSEC_PER_EVENT_PIXEL))
    normalize_xy = metadata.get("normalize_xy", True)
    if not isinstance(normalize_xy, bool):
        raise ValueError("normalize_xy debe ser un booleano.")
    if normalize_xy and unit != "pixel":
        raise ValueError("La division legacy por 25 solo corresponde a entradas en pixeles.")
    return scale / 25.0 if normalize_xy else scale

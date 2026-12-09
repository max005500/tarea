"""Corrige la sincronización frame-eventos de exportaciones optical-flujo-frames-v2.

Modelo: t_frame(f) = T0 + (f * (1 + beta) + delta + L(f)) * P0, con P0 = 1e6 / fps_inicial,
L(f) entero y constante por tramos (frames perdidos por la cámara normal). Los parámetros
se miden maximizando la correlación entre el conteo de eventos por intervalo y mati_normal.
No modifica los datos originales: escribe una copia corregida en otra carpeta.
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

SCHEMA = "optical-flujo-frames-v2"
SUB = 10          # subdivisiones del periodo para medir desplazamientos fraccionarios
WINDOW = 256      # frames por ventana de rastreo
HOP = 64
GUARD = 32        # frames descartados a cada lado de un cambio de tramo


def label_valid(data):
    return data["validez_flujo_normal"] & ~data["frames_saturados_normal"]


def sorted_blocks(manifest):
    blocks = sorted(manifest["bloques"], key=lambda b: b["frame_inicio"])
    if blocks[0]["frame_inicio"] != 0 or any(
            a["frame_fin"] != b["frame_inicio"] or a["fin_eventos_us"] != b["inicio_eventos_us"]
            for a, b in zip(blocks, blocks[1:])):
        raise ValueError("Los bloques no son contiguos.")
    return blocks


def load_recording(root, fps0):
    """Carga etiquetas y un histograma acumulado fino de eventos por ROI."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Schema incompatible: {root}")
    blocks = sorted_blocks(manifest)
    t0, t1 = blocks[0]["inicio_eventos_us"], blocks[-1]["fin_eventos_us"]
    p0 = 1e6 / fps0
    bins = int(np.ceil((t1 - t0) / p0)) * SUB
    labels, valid, hist = [], [], None
    for block in blocks:
        with np.load(root / block["archivo"], allow_pickle=False) as data:
            if not np.array_equal(data["frames_normal"],
                                  np.arange(block["frame_inicio"], block["frame_fin"])):
                raise ValueError(f"Frames no contiguos: {block['archivo']}")
            labels.append(data["mati_normal"].astype(np.float32))
            valid.append(label_valid(data))
            offsets, times = data["event_offsets"], data["event_t_us"]
            if hist is None:
                hist = np.zeros((bins, len(offsets) - 1), dtype=np.int32)
            for roi, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
                index = np.floor((times[lo:hi] - t0) * (SUB / p0)).astype(np.int64)
                index = index[(index >= 0) & (index < bins)]
                hist[:, roi] += np.bincount(index, minlength=bins).astype(np.int32)
    cum = np.zeros((bins + 1, hist.shape[1]), dtype=np.int64)
    np.cumsum(hist, axis=0, out=cum[1:])
    return {"root": root, "manifest": manifest, "blocks": blocks, "t0": t0, "t1": t1, "p0": p0,
            "labels": np.concatenate(labels), "valid": np.concatenate(valid), "cum": cum}


def window_counts(cum, u_end):
    """Eventos en [u_end - 1, u_end) periodos desde T0; ok indica cobertura completa."""
    index = np.rint(np.asarray(u_end) * SUB).astype(np.int64)
    ok = (index >= SUB) & (index < len(cum))
    index = np.clip(index, SUB, len(cum) - 1)
    return (cum[index] - cum[index - SUB]).astype(np.float32), ok


def mean_correlation(labels, valid, counts, ok):
    """Correlación de Pearson por ROI, promediada entre ROIs."""
    mask = valid & ok[:, None]
    n = mask.sum(0)
    y, c = np.where(mask, labels, 0.), np.where(mask, counts, 0.)
    with np.errstate(invalid="ignore", divide="ignore"):
        ym, cm = y.sum(0) / n, c.sum(0) / n
        cov = (y * c).sum(0) / n - ym * cm
        var = ((y * y).sum(0) / n - ym ** 2) * ((c * c).sum(0) / n - cm ** 2)
        r = np.where((n >= 32) & (var > 0), cov / np.sqrt(var), np.nan)
    return float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")


def track(rec):
    """Desfase entero y pico de correlación de cada ventana contra todo el registro."""
    labels, valid, cum = rec["labels"], rec["valid"], rec["cum"]
    grid = (cum[SUB::SUB] - cum[:-SUB:SUB]).astype(np.float32)
    periods = len(grid)
    size = 1 << int(np.ceil(np.log2(periods + WINDOW)))
    scale = grid.std(0) + 1e-9
    spectrum = np.fft.rfft(grid - grid.mean(0), n=size, axis=0)
    rows = []
    for start in range(0, len(labels) - WINDOW + 1, HOP):
        mask = valid[start:start + WINDOW]
        y = np.where(mask, labels[start:start + WINDOW], 0.)
        y = np.where(mask, y - y.sum(0) / np.maximum(mask.sum(0), 1), 0.)
        norm = np.sqrt((y ** 2).sum(0)) + 1e-9
        corr = np.fft.irfft(np.conj(np.fft.rfft(y, n=size, axis=0)) * spectrum, n=size, axis=0)
        corr = (corr / (norm * scale * np.sqrt(WINDOW))).mean(1)[:max(periods - WINDOW + 1, 1)]
        best = int(corr.argmax())
        rows.append((start, best - start + 1, float(corr[best])))   # u_end = f + shift
    return np.array(rows)


def clusters(tracked, threshold, min_windows=3):
    """Agrupa desplazamientos enteros contiguos de ventanas confiables; devuelve tramos."""
    confident = tracked[:, 2] >= threshold
    shifts = np.unique(tracked[confident, 1].astype(int))
    groups = np.split(shifts, np.flatnonzero(np.diff(shifts) > 1) + 1) if len(shifts) else []
    runs = []
    for group in groups:
        member = confident & np.isin(tracked[:, 1].astype(int), group)
        index = np.flatnonzero(member)
        for run in np.split(index, np.flatnonzero(np.diff(index) > 1) + 1):
            if len(run) >= min_windows:
                lo = int(tracked[run[0], 0]) + WINDOW // 2
                hi = int(tracked[run[-1], 0]) + WINDOW // 2
                runs.append({"shift": float(np.median(tracked[run, 1])), "lo": lo, "hi": hi,
                             "windows": len(run)})
    return runs


def subframe_peak(rec, lo, hi, center):
    """Desplazamiento fraccionario que maximiza la correlación en frames [lo, hi)."""
    shifts = center + np.arange(-20, 21) / SUB
    frames = np.arange(lo, hi)
    r = np.array([mean_correlation(rec["labels"][lo:hi], rec["valid"][lo:hi],
                                   *window_counts(rec["cum"], frames + s)) for s in shifts])
    if not np.isfinite(r).any():
        return None
    k = int(np.nanargmax(r))
    if k < 3 or k > len(r) - 4 or not np.isfinite(r[k - 3:k + 4]).all():
        return None
    a, b, _ = np.polyfit(shifts[k - 3:k + 4] - shifts[k], r[k - 3:k + 4], 2)
    if a >= 0:
        return None
    return shifts[k] + float(np.clip(-b / (2 * a), -.3, .3)), float(r[k])


def fit_timeline(rec, runs, chunk=512):
    """Ajusta delta y beta con los tramos confiables y asigna el salto entero de cada tramo."""
    main = max(runs, key=lambda run: run["windows"])
    points = []
    for number, run in enumerate(runs):
        for lo in range(run["lo"], run["hi"], chunk):
            hi = min(lo + chunk, run["hi"])
            if hi - lo < 128:
                continue
            peak = subframe_peak(rec, lo, hi, run["shift"])
            if peak:
                points.append((.5 * (lo + hi - 1), peak[0], peak[1], run is main, number))
    points = np.array(points, dtype=float)
    base = points[points[:, 3] == 1]
    if len(base) < 2:
        raise ValueError("Tramos confiables insuficientes para ajustar la línea de tiempo.")
    keep = np.ones(len(base), dtype=bool)
    for _ in range(3):
        beta, delta = np.polyfit(base[keep, 0], base[keep, 1], 1) if keep.sum() > 2 else (
            0., float(np.median(base[keep, 1])))
        residual = base[:, 1] - (delta + beta * base[:, 0])
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep]))) + 1e-3
        keep = np.abs(residual) < max(4 * spread, .15)
    jumps = []
    for number in range(len(runs)):
        own = points[points[:, 4] == number]
        if len(own):
            jumps.append(int(np.rint(np.median(own[:, 1] - (delta + beta * own[:, 0])))))
    residual = points[:, 1] - (delta + beta * points[:, 0])
    residual -= np.rint(residual)
    return float(delta), float(beta), sorted(set(jumps)), {
        "chunks": len(points), "residual_subframe_rms": float(np.sqrt(np.mean(residual ** 2))),
        "residual_subframe_max": float(np.abs(residual).max())}


def local_z(values, mask, half=128):
    """Estandariza por columna con media y desviación locales (ventana móvil)."""
    def moving(a):
        c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype=np.float64)])
        index = np.arange(len(a))
        return c[np.minimum(index + half + 1, len(a))] - c[np.maximum(index - half, 0)]
    x = np.where(mask, values, 0.).astype(np.float64)
    n = np.maximum(moving(mask.astype(np.float64)), 1.)
    mean = moving(x) / n
    var = np.maximum(moving(x * x) / n - mean ** 2, 1e-12)
    return np.where(mask, (x - mean) / np.sqrt(var), 0.)


def segment(rec, delta, beta, jumps, switch_frames=25., none_fraction=.35):
    """Asigna a cada frame un salto entero o ninguno (sin sincronía) con programación dinámica."""
    labels, valid, cum = rec["labels"], rec["valid"], rec["cum"]
    frames = np.arange(len(labels))
    states = sorted({jump + d for jump in jumps for d in (-1, 0, 1)})
    zy = local_z(labels, valid)
    scores = np.full((len(frames), len(states) + 1), -10.)
    for k, jump in enumerate(states):
        counts, ok = window_counts(cum, frames * (1 + beta) + delta + jump)
        mask = valid & ok[:, None]
        zc = local_z(counts, mask)
        with np.errstate(invalid="ignore"):
            s = (zy * zc).sum(1) / mask.sum(1)
        scores[ok & mask.any(1), k] = s[ok & mask.any(1)]
    level = float(np.median(scores[:, :-1].max(1)[scores[:, :-1].max(1) > -10]))
    scores[:, -1] = none_fraction * level
    penalty = switch_frames * level
    best = scores[0].copy()
    back = np.zeros(scores.shape, dtype=np.int16)
    index = np.arange(scores.shape[1])
    for f in range(1, len(frames)):
        top = int(best.argmax())
        switch = best[top] - penalty
        stay = best >= switch
        back[f] = np.where(stay, index, top)
        best = np.where(stay, best, switch) + scores[f]
    path = np.empty(len(frames), dtype=np.int64)
    path[-1] = int(best.argmax())
    for f in range(len(frames) - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    none = path == len(states)
    jump = np.array(states + [0])[path]
    change = np.flatnonzero(path[1:] != path[:-1]) + 1
    aligned = ~none
    for c in change:
        aligned[max(c - GUARD, 0):c + GUARD] = False
    # Los frames sin sincronía heredan el salto del tramo válido más cercano anterior.
    filled = jump.copy()
    last = jump[~none][0] if (~none).any() else 0
    for f in range(len(frames)):
        if none[f]:
            filled[f] = last
        else:
            last = jump[f]
    runs, start = [], 0
    for end in list(change) + [len(frames)]:
        runs.append({"frame_inicio": int(start), "frame_fin": int(end),
                     "frames_perdidos": None if none[start] else int(jump[start])})
        start = end
    return filled, aligned, runs


def measure(root, fps0, threshold):
    rec = load_recording(root, fps0)
    tracked = track(rec)
    runs = clusters(tracked, threshold)
    if not runs:
        raise ValueError(f"No se encontró sincronía en {root}")
    delta, beta, jumps, quality = fit_timeline(rec, runs)
    jump, aligned, segments = segment(rec, delta, beta, jumps)
    frames = np.arange(len(jump))
    u_end = frames * (1 + beta) + delta + jump
    period = rec["p0"] * (1 + beta)
    t_frame = np.rint(rec["t0"] + u_end * rec["p0"]).astype(np.int64)
    t_start = np.rint(rec["t0"] + u_end * rec["p0"] - period).astype(np.int64)
    complete = (t_start >= rec["t0"]) & (t_frame <= rec["t1"])
    base = min(s["frames_perdidos"] for s in segments if s["frames_perdidos"] is not None)
    for s in segments:
        if s["frames_perdidos"] is not None:
            s["frames_perdidos"] -= base
    rec.update({"t_frame": t_frame, "t_start": t_start, "complete": complete,
                "aligned": aligned, "jump": jump - base,
                "correction": {
                    "metodo": "máxima correlación entre conteo de eventos por intervalo y "
                              "mati_normal; saltos enteros por frames perdidos",
                    "fps_efectivo": 1e6 / period, "periodo_us": period,
                    "t_frame_0_menos_inicio_eventos_us": float((delta + base) * rec["p0"]),
                    "tramos": segments, "guarda_frames": GUARD,
                    "frames_alineados": int((aligned & complete).sum()),
                    "frames_sin_sincronia": int((~aligned).sum()),
                    "frames_sin_cobertura_eventos": int((aligned & ~complete).sum()),
                    "ajuste": quality, "origen": str(rec["root"].resolve())}})
    for key in ("cum", "labels", "valid"):
        del rec[key]
    return rec


class EventSource:
    """Acceso por rango temporal a los eventos de una variante, bloque a bloque."""

    def __init__(self, root, blocks, suffix):
        self.items = [(b["inicio_eventos_us"], b["fin_eventos_us"],
                       root / (b["archivo"][:-4] + suffix + ".npz")) for b in blocks]
        self.cache = OrderedDict()

    def _load(self, index):
        if index not in self.cache:
            lo, hi, path = self.items[index]
            with np.load(path, allow_pickle=False) as data:
                x, t, offsets = data["X"], data["event_t_us"], data["event_offsets"]
            if len(t) and (t.min() < lo or t.max() >= hi):
                raise ValueError(f"Eventos fuera del rango del bloque: {path}")
            self.cache[index] = (x, t, offsets)
            while len(self.cache) > 3:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def slice(self, start, end):
        parts = None
        for index, (lo, hi, _) in enumerate(self.items):
            if hi <= start or lo >= end:
                continue
            x, t, offsets = self._load(index)
            if parts is None:
                parts = [([], []) for _ in range(len(offsets) - 1)]
            for roi, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
                i, j = a + np.searchsorted(t[a:b], (start, end))
                parts[roi][0].append(x[i:j])
                parts[roi][1].append(t[i:j])
        return parts


def write_block(rec, block, source, path, original):
    lo, hi = block["frame_inicio"], block["frame_fin"]
    t_frame, t_start = rec["t_frame"][lo:hi], rec["t_start"][lo:hi]
    complete, aligned = rec["complete"][lo:hi], rec["aligned"][lo:hi]
    start = int(np.clip(t_start.min(), rec["t0"], rec["t1"]))
    end = int(np.clip(t_frame.max(), start, rec["t1"]))
    with np.load(original, allow_pickle=False) as data:
        out = {key: data[key] for key in data.files}
    valid = label_valid(out)
    if not np.array_equal(out["utilizable"], valid & out["intervalo_completo"][:, None]):
        raise ValueError(f"Máscara utilizable inesperada: {original}")
    rois = valid.shape[1]
    parts = source.slice(start, end) if end > start else None
    xs, ts, offsets = [], [], [0]
    for roi in range(rois):
        x = np.concatenate(parts[roi][0]) if parts and parts[roi][0] else np.zeros((0, 4), np.float32)
        t = np.concatenate(parts[roi][1]) if parts and parts[roi][1] else np.zeros(0, np.int64)
        if np.any(np.diff(t) < 0):
            raise ValueError(f"Eventos desordenados al unir bloques: {original}")
        x = x.astype(np.float32, copy=True)
        if len(x):
            x[0, 3] = 0
            x[1:, 3] = np.diff(t)
        xs.append(x)
        ts.append(t)
        offsets.append(offsets[-1] + len(t))
    offsets = np.array(offsets, dtype=np.int64)
    times = np.concatenate(ts).astype(np.int64)
    h_start = np.empty(valid.shape, dtype=np.int64)
    h_end = np.empty(valid.shape, dtype=np.int64)
    for roi in range(rois):
        h_start[:, roi] = offsets[roi] + np.searchsorted(ts[roi], t_start)
        h_end[:, roi] = offsets[roi] + np.searchsorted(ts[roi], t_frame)
    usable = valid & (complete & aligned)[:, None]
    out.update({
        "t_frame_eventos_us_nominal": out["t_frame_eventos_us"],
        "t_frame_eventos_us": t_frame, "t_inicio_intervalo_eventos_us": t_start,
        "intervalo_completo": complete, "alineacion_valida": aligned,
        "frames_perdidos_previos": rec["jump"][lo:hi],
        "X": np.concatenate(xs), "event_t_us": times, "event_offsets": offsets,
        "historia_inicio": h_start, "historia_fin": h_end,
        "actividad_eventos": h_end > h_start, "utilizable": usable})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez_compressed(file, **out)
    return {"inicio_eventos_us": start, "fin_eventos_us": end,
            "utilizables": int(usable.sum()), "incompletos": int((~complete).sum()),
            "sin_sincronia": int((~aligned).sum()),
            "sin_eventos": int((usable & (h_end == h_start)).sum())}


def write_recording(rec, out, fps_common):
    root, manifest = rec["root"], json.loads(json.dumps(rec["manifest"]))
    stats = {"": {}, "_tonic": {}}
    for suffix in stats:
        source = EventSource(root, rec["blocks"], suffix)
        for block in rec["blocks"]:
            name = block["archivo"][:-4] + suffix + ".npz"
            stats[suffix][block["archivo"]] = write_block(rec, block, source, out / name, root / name)
    partitions = {}
    for block in manifest["bloques"]:
        info, filtered = stats[""][block["archivo"]], stats["_tonic"][block["archivo"]]
        block["inicio_eventos_us"], block["fin_eventos_us"] = info["inicio_eventos_us"], info["fin_eventos_us"]
        block["muestras_utilizables"] = info["utilizables"]
        part = partitions.setdefault(block["split"], {
            "bloques": 0, "frames": 0, "muestras_utilizables": 0, "intervalos_incompletos": 0,
            "frames_sin_sincronia": 0, "muestras_sin_eventos": 0,
            "muestras_utilizables_filtradas": 0, "muestras_sin_eventos_filtradas": 0})
        part["bloques"] += 1
        part["frames"] += block["frame_fin"] - block["frame_inicio"]
        part["muestras_utilizables"] += info["utilizables"]
        part["intervalos_incompletos"] += info["incompletos"]
        part["frames_sin_sincronia"] += info["sin_sincronia"]
        part["muestras_sin_eventos"] += info["sin_eventos"]
        part["muestras_utilizables_filtradas"] += filtered["utilizables"]
        part["muestras_sin_eventos_filtradas"] += filtered["sin_eventos"]
    manifest.update({
        "particiones": partitions, "fps_normal": fps_common,
        "fps_normal_nominal": rec["manifest"]["fps_normal"],
        "muestras_utilizables": sum(p["muestras_utilizables"] for p in partitions.values()),
        "muestras_utilizables_filtradas": sum(p["muestras_utilizables_filtradas"]
                                              for p in partitions.values()),
        "correccion_alineacion": rec["correction"],
        "advertencias": manifest["advertencias"] + " Sincronización corregida a posteriori por "
        "correlación eventos-flujo (ver correccion_alineacion): no es una marca de tiempo medida; "
        "fps_normal es un valor común aproximado y los tiempos usan el periodo efectivo de cada "
        "grabación. Los frames sin sincronía verificable o sin cobertura de eventos no son "
        "utilizables. Los bloques con frames perdidos incluyen eventos sin frame asociado."})
    with (out / "manifest.json").open("x") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False, allow_nan=False)
    return manifest


def audit(root, shifts=(-2, -1, 0, 1, 2)):
    """Comprueba en los archivos escritos que el máximo de correlación está en desfase 0."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for suffix in ("", "_tonic"):
        for block in sorted(manifest["bloques"], key=lambda b: b["frame_inicio"]):
            with np.load(root / (block["archivo"][:-4] + suffix + ".npz"), allow_pickle=False) as data:
                counts = (data["historia_fin"] - data["historia_inicio"]).astype(np.float32)
                labels, usable = data["mati_normal"], data["utilizable"]
            frames = usable.any(1)
            if frames.sum() < 128:
                continue
            r = []
            for shift in shifts:
                index = np.arange(len(labels)) + shift
                ok = (index >= 0) & (index < len(labels))
                index = np.clip(index, 0, len(labels) - 1)
                r.append(mean_correlation(labels, usable & usable[index], counts[index], ok))
            rows.append({"archivo": block["archivo"], "variante": "filtrado" if suffix else "original",
                         "frames": int(frames.sum()), "r0": r[shifts.index(0)],
                         "mejor_desfase": int(shifts[int(np.nanargmax(r))])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--fps-inicial", type=float, default=447.07,
                        help="FPS aproximado de la cámara normal medido contra el reloj de eventos.")
    parser.add_argument("--umbral", type=float, default=.3,
                        help="Correlación mínima de una ventana para considerarla sincronizada.")
    parser.add_argument("--solo-medir", action="store_true")
    args = parser.parse_args()
    roots = [path.resolve().parent for path in args.manifests]
    if len({root.name for root in roots}) != len(roots):
        parser.error("Carpetas de grabación duplicadas.")
    if not args.solo_medir:
        if args.out_root.exists() and any(args.out_root.iterdir()):
            parser.error("El directorio de salida debe estar vacío.")
        if any(args.out_root.resolve().is_relative_to(root) for root in roots):
            parser.error("La salida debe estar fuera de los datos originales.")
    recordings = []
    for root in roots:
        rec = measure(root, args.fps_inicial, args.umbral)
        recordings.append(rec)
        c = rec["correction"]
        print(f"{Path(rec['manifest']['archivo_eventos']).name}: fps={c['fps_efectivo']:.4f}, "
              f"t_frame(0)-T0={c['t_frame_0_menos_inicio_eventos_us'] / 1000:+.2f} ms, alineados="
              f"{c['frames_alineados']}/{len(rec['t_frame'])}, residuo subframe RMS="
              f"{c['ajuste']['residual_subframe_rms']:.3f}", flush=True)
        for s in c["tramos"]:
            print(f"   frames {s['frame_inicio']:6d}..{s['frame_fin']:6d}: "
                  + ("sin sincronía" if s["frames_perdidos"] is None
                     else f"frames perdidos acumulados={s['frames_perdidos']}"), flush=True)
    fps_common = round(float(np.mean([rec["correction"]["fps_efectivo"] for rec in recordings])), 2)
    print(f"FPS común declarado: {fps_common}", flush=True)
    if args.solo_medir:
        return
    args.out_root.mkdir(parents=True, exist_ok=True)
    report = {}
    for rec in recordings:
        root = rec["root"]
        out = args.out_root / root.name
        out.mkdir()
        write_recording(rec, out, fps_common)
        rows = audit(out)
        report[root.name] = rows
        bad = [row for row in rows if row["mejor_desfase"] != 0]
        print(f"{root.name}: {len(rows)} bloques auditados, r0 mínimo="
              f"{min(row['r0'] for row in rows):.3f}, con desfase distinto de 0: {len(bad)}", flush=True)
    with (args.out_root / "auditoria.json").open("x") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

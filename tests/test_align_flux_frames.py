import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from align_flux_frames import audit, measure, write_recording
from flux_shards import load_flux_shards
from prepare_flux_shards import prepare
from train_flux_frames import frame_windows, sources_from_manifests

FRAMES, ROIS, BLOCK, T0 = 6000, 6, 1500, 1_000_000
TRUE_FPS, NOMINAL_FPS, OFFSET, JUMP_AT, LOST = 447.05, 449., 6.4, 3000, 40


def true_times(period):
    frames = np.arange(FRAMES)
    return T0 + (frames + OFFSET + LOST * (frames >= JUMP_AT)) * period


def recording(root, name, seed):
    """Exportación v2 sintética con FPS nominal erróneo, desfase y frames perdidos."""
    rng = np.random.default_rng(seed)
    period = 1e6 / TRUE_FPS
    t_true = true_times(period)
    flux = rng.normal(size=(FRAMES, ROIS))
    end = T0 + FRAMES * 1e6 / NOMINAL_FPS
    events = []
    for roi in range(ROIS):
        counts = rng.poisson(8 * np.exp(.5 * flux[:, roi]))
        t = np.repeat(t_true, counts) - rng.uniform(0, .9 * period, counts.sum())
        t = np.sort(np.r_[t, rng.uniform(T0, end, 2000)]).astype(np.int64)
        events.append(t[(t >= T0) & (t < end)])
    nominal = np.rint(T0 + np.arange(FRAMES) * 1e6 / NOMINAL_FPS).astype(np.int64)
    blocks, files = [], []
    for i, lo in enumerate(range(0, FRAMES, BLOCK)):
        split = ("train", "valid", "test", "train")[i]
        hi = lo + BLOCK
        a, b = int(T0 + lo * 1e6 / NOMINAL_FPS), int(T0 + hi * 1e6 / NOMINAL_FPS)
        parts = [t[(t >= a) & (t < b)] for t in events]
        offsets = np.r_[0, np.cumsum([len(p) for p in parts])]
        times = np.concatenate(parts)
        x = rng.uniform(-10, 10, (len(times), 4)).astype(np.float32)
        x[:, 2] = rng.choice([-1., 1.], len(times))
        x[:, 3] = 0
        complete = np.arange(lo, hi) > 0
        valid = np.ones((BLOCK, ROIS), dtype=bool)
        data = {
            "frames_normal": np.arange(lo, hi), "mati_normal": .3 * flux[lo:hi],
            "validez_flujo_normal": valid, "frames_saturados_normal": ~valid,
            "intervalo_completo": complete, "utilizable": valid & complete[:, None],
            "t_frame_eventos_us": nominal[lo:hi],
            "t_inicio_intervalo_eventos_us": nominal[lo:hi] - 2227,
            "X": x, "event_t_us": times, "event_offsets": offsets,
            "historia_inicio": np.zeros((BLOCK, ROIS), dtype=np.int64),
            "historia_fin": np.zeros((BLOCK, ROIS), dtype=np.int64),
            "actividad_eventos": np.zeros((BLOCK, ROIS), dtype=bool)}
        file = f"{split}/bloque_{i:06d}.npz"
        (root / split).mkdir(parents=True, exist_ok=True)
        for suffix in ("", "_tonic"):
            np.savez(root / file.replace(".npz", suffix + ".npz"), **data)
        files.append(file)
        blocks.append({"archivo": file, "split": split, "frame_inicio": lo, "frame_fin": hi,
                       "inicio_eventos_us": a, "fin_eventos_us": b})
    manifest = {"schema": "optical-flujo-frames-v2", "archivo_eventos": f"/{name}.raw",
                "fps_normal": NOMINAL_FPS, "historia": {}, "advertencias": "Sintético.",
                "archivos": files, "bloques": blocks,
                "archivos_filtrados": [f.replace(".npz", "_tonic.npz") for f in files]}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return events


def test_alignment_recovers_fps_offset_and_lost_frames(tmp_path):
    manifests, usable_total = [], 0
    for name, seed in (("a", 1), ("b", 2)):
        source = tmp_path / "src" / name
        source.mkdir(parents=True)
        events = recording(source, name, seed)
        rec = measure(source, 447.07, .3)
        correction = rec["correction"]
        assert abs(correction["fps_efectivo"] - TRUE_FPS) < .02
        aligned = [s for s in correction["tramos"] if s["frames_perdidos"] is not None]
        assert [s["frames_perdidos"] for s in aligned] == [0, LOST]
        assert abs(aligned[0]["frame_fin"] - JUMP_AT) <= 8
        assert abs(aligned[1]["frame_inicio"] - JUMP_AT) <= 8

        out = tmp_path / "fix" / name
        out.mkdir(parents=True)
        manifest = write_recording(rec, out, 447.07)
        manifests.append(out / "manifest.json")
        assert manifest["fps_normal"] == 447.07 and manifest["fps_normal_nominal"] == NOMINAL_FPS
        rows = audit(out)
        assert len(rows) == 8
        assert all(row["mejor_desfase"] == 0 and row["r0"] > .5 for row in rows)

        period = 1e6 / TRUE_FPS
        t_true, usable_frames = true_times(period), 0
        for block in manifest["bloques"]:
            with np.load(out / block["archivo"]) as data:
                data = {key: data[key] for key in data.files}
            start, end, _, usable, _ = frame_windows(data, 2237)
            frames = data["frames_normal"]
            ok = usable.any(1)
            usable_frames += int(ok.sum())
            usable_total += 2 * int(usable.sum())
            # Tiempos corregidos dentro de una fracción del periodo respecto de la verdad.
            assert np.abs(data["t_frame_eventos_us"][ok] - t_true[frames[ok]]).max() < .25 * period
            assert not ok[np.abs(frames - JUMP_AT) < 16].any()
            # Los índices de historia cuentan exactamente los eventos del intervalo corregido.
            t_end, t_start = data["t_frame_eventos_us"], data["t_inicio_intervalo_eventos_us"]
            expected = np.searchsorted(events[0], t_end) - np.searchsorted(events[0], t_start)
            np.testing.assert_array_equal((end - start)[ok, 0], expected[ok])
            lo, hi = data["event_offsets"][:2]
            np.testing.assert_array_equal(data["X"][lo + 1:hi, 3], np.diff(data["event_t_us"][lo:hi]))
            np.testing.assert_array_equal(data["t_frame_eventos_us_nominal"],
                                          np.rint(T0 + frames * 1e6 / NOMINAL_FPS))
        # Solo se pierden los bordes sin cobertura y la guarda alrededor del salto.
        assert FRAMES - 250 < usable_frames < FRAMES - 60
        assert manifest["muestras_utilizables"] == usable_frames * ROIS

    sources, window_us = sources_from_manifests(manifests, "b.raw")
    assert window_us == 2237 and len(sources) == 4 * 2 + 4
    shards = prepare(manifests, tmp_path / "shards", shard_size=4096)
    assert "corregida" in shards["limitations"]
    loaded = load_flux_shards(tmp_path / "shards" / "manifest.json")
    assert sum(shard["count"] for shard in loaded["shards"]) == usable_total

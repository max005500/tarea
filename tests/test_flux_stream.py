import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_flux_stream import Blocks, StreamGRU, make_chunks, spectral_sums, stream, stream_loss

FRAMES, ROIS, PERIOD = 40, 3, 2237


def write_block(path, seed):
    rng = np.random.default_rng(seed)
    parts, ends = [], np.zeros((FRAMES, ROIS), dtype=np.int64)
    offsets = [0]
    for roi in range(ROIS):
        # El spot 1 no tiene eventos en los primeros frames ni en algunos intermedios.
        counts = rng.poisson(3, FRAMES) * (rng.random(FRAMES) > .2)
        if roi == 1:
            counts[:5] = 0
        times = np.sort(np.concatenate(
            [f * PERIOD + rng.integers(0, PERIOD, n) for f, n in enumerate(counts)])).astype(np.int64)
        x = rng.uniform(-10, 10, (len(times), 4)).astype(np.float32)
        x[:, 2] = rng.choice([-1., 1.], len(times))
        x[:, 3] = np.r_[0, np.diff(times)][:len(times)]
        ends[:, roi] = offsets[-1] + np.cumsum(counts)
        parts.append(x)
        offsets.append(offsets[-1] + len(times))
    usable = np.ones((FRAMES, ROIS), dtype=bool)
    usable[0] = False
    labels = rng.normal(size=(FRAMES, ROIS))
    labels[0] = np.nan
    starts = np.vstack([np.array(offsets[:-1]), ends[:-1]])
    np.savez(path, X=np.concatenate(parts), event_offsets=np.array(offsets),
             historia_inicio=starts, historia_fin=ends, alineacion_valida=np.ones(FRAMES, bool),
             intervalo_completo=np.ones(FRAMES, bool), frames_perdidos_previos=np.zeros(FRAMES),
             mati_normal=labels, utilizable=usable)


def test_state_persists_across_chunks_and_resets_per_block(tmp_path):
    for i in range(2):
        write_block(tmp_path / f"{i}.npz", i)
    dataset = Blocks([(tmp_path / f"{i}.npz", "train", "a.raw", "original") for i in range(2)],
                     "train", PERIOD)
    blocks = [dataset[0], dataset[1]]
    torch.manual_seed(0)
    model = StreamGRU().eval()
    device = torch.device("cpu")

    def predict(group, chunk_frames):
        with torch.no_grad():
            return torch.cat([p for p, _, _ in stream(model, make_chunks(group, chunk_frames), device)], 1)

    whole = predict(blocks, FRAMES)
    assert whole.shape == (2 * ROIS, FRAMES)
    # Dividir en tramos no cambia las predicciones: el estado se propaga entre tramos.
    for chunk_frames in (1, 7, 16):
        torch.testing.assert_close(predict(blocks, chunk_frames), whole, atol=1e-5, rtol=1e-5)
    # Cada bloque empieza con estado cero: agruparlos no mezcla sus filas.
    torch.testing.assert_close(predict(blocks[1:], 7), whole[ROIS:], atol=1e-5, rtol=1e-5)
    # Sin eventos previos se lee el estado inicial; el estado depende de frames anteriores.
    assert torch.all(whole[1, :5] == model.head.bias)
    data = dict(np.load(tmp_path / "0.npz"))
    first = int(data["historia_fin"][20, 0])
    with torch.no_grad():
        events = torch.from_numpy(blocks[0]["events"][:first])
        _, hidden = model.gru(events[None])
        assert model.head(hidden[-1]).item() == pytest.approx(whole[0, 20].item(), abs=1e-5)
    chunk = make_chunks(blocks, 16)[1]
    assert chunk["labels"].shape == (2 * ROIS, 16) and not np.isnan(chunk["labels"]).any()
    assert not make_chunks(blocks, 16)[0]["usable"][:, 0].any()


def test_state_resets_after_unsynchronized_gap(tmp_path):
    path = tmp_path / "gap.npz"
    write_block(path, 3)
    with np.load(path) as data:
        original = {key: data[key] for key in data.files}
    original["alineacion_valida"][10:15] = False
    original["utilizable"][10:15] = False
    np.savez(path, **original)
    source = [(path, "train", "a.raw", "original")]
    model = StreamGRU().eval()

    def predictions():
        block = Blocks(source, "train", PERIOD)[0]
        with torch.no_grad():
            return torch.cat([p for p, _, _ in stream(model, make_chunks([block], 7),
                                                       torch.device("cpu"))], 1)

    before = predictions()
    events = original["X"].copy()
    for roi in range(ROIS):
        events[original["event_offsets"][roi]:original["historia_fin"][14, roi], :2] += 100
    original["X"] = events
    np.savez(path, **original)
    after = predictions()
    assert not torch.allclose(before[:, 5:10], after[:, 5:10])
    torch.testing.assert_close(before[:, 15:], after[:, 15:])


def test_reset_on_incomplete_interval_and_jump(tmp_path):
    path = tmp_path / "gap.npz"
    write_block(path, 9)
    with np.load(path) as data:
        original = {key: data[key] for key in data.files}
    original["intervalo_completo"][5] = False
    original["utilizable"][5] = False
    original["frames_perdidos_previos"][20:] = 1
    np.savez(path, **original)
    block = Blocks([(path, "train", "a.raw", "original")], "train", PERIOD)[0]
    assert np.flatnonzero(block["reset"]).tolist() == [0, 6, 20]
    chunks = make_chunks([block], 40)
    assert [int(chunk["reset"].sum()) for chunk in chunks] == [ROIS, 0, ROIS, ROIS]
    for chunk in (chunks[2], chunks[3]):
        events, lengths = chunk["events"], chunk["lengths"]
        offsets = np.concatenate(([0], lengths.cumsum()[:-1]))
        assert np.all(events[offsets[lengths > 0], 3] == 0)


def test_variance_loss_is_per_spot_and_ignores_singletons():
    pred = torch.tensor([[0., 2., 4.], [10., 10., 20.]])
    target = torch.tensor([[0., 1., 2.], [0., 0., 0.]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    mse = (pred[mask] - target[mask]).square().mean()
    expected = (pred[0].var(correction=0) - target[0].var(correction=0)).square()
    torch.testing.assert_close(stream_loss(pred, target, mask, .5), mse + .5 * expected)
    torch.testing.assert_close(stream_loss(pred, target, mask, 0), mse)


def test_first_event_after_gap_resets_delta_even_if_delayed(tmp_path):
    path = tmp_path / "delayed.npz"
    np.savez(path, X=np.array([[0, 0, 1, 0], [1, 1, 1, 100]], np.float32),
             event_offsets=np.array([0, 2]),
             historia_inicio=np.array([[0], [1], [1], [1], [1], [1]]),
             historia_fin=np.array([[1], [1], [1], [1], [1], [2]]),
             alineacion_valida=np.array([True, False, True, True, True, True]),
             intervalo_completo=np.ones(6, bool), frames_perdidos_previos=np.zeros(6),
             mati_normal=np.zeros((6, 1)), utilizable=np.array([[1], [0], [1], [1], [1], [1]], bool))
    block = Blocks([(path, "train", "a.raw", "original")], "train", PERIOD)[0]
    assert block["events"][1, 3] == 0
    chunks = make_chunks([block], 1)
    assert chunks[-1]["events"][0, 3] == 0


def test_spectrum_uses_only_contiguous_valid_segments():
    time = np.arange(600)
    target = np.sin(2 * np.pi * time / 16)[None, :]
    mask = np.ones_like(target, dtype=bool)
    reset = np.zeros_like(mask)
    error, power, count = spectral_sums(target, target, mask, reset, 447.07)
    assert count == 1 and power > 0 and error == 0
    error, power, count = spectral_sums(2 * target, target, mask, reset, 447.07)
    assert count == 1 and error / power == pytest.approx(3.)
    mask[:, 200:400] = False
    assert spectral_sums(target, target, mask, reset, 447.07)[2] == 0
    mask[:] = True
    reset[:, 300] = True
    assert spectral_sums(target, target, mask, reset, 447.07)[2] == 2


def test_workers_do_not_exhaust_file_descriptors(tmp_path):
    pytest.importorskip("resource")
    path = tmp_path / "block.npz"
    write_block(path, 17)
    code = """
import functools, resource, sys
from pathlib import Path
from torch.utils.data import DataLoader
from train_flux_stream import Blocks, make_chunks
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (128 if soft == -1 else min(soft, 128), hard))
sources = [(Path(sys.argv[1]), "train", "a.raw", "original")] * 4
loader = DataLoader(Blocks(sources, "train", 2237), batch_size=1, num_workers=2,
                    collate_fn=functools.partial(make_chunks, chunk_frames=1))
assert sum(len(chunks) for chunks in loader) == 160
"""
    subprocess.run([sys.executable, "-c", code, str(path)],
                   env=dict(os.environ, PYTHONPATH=str(ROOT / "scripts"), OMP_NUM_THREADS="1"),
                   check=True, capture_output=True, text=True, timeout=45)


def test_stream_kfold_reports_scintillation(tmp_path):
    manifests = []
    for r, rec in enumerate(("a", "b")):
        root = tmp_path / rec
        files, blocks = [], []
        for i, split in enumerate(("train", "valid", "test", "train")):
            (root / split).mkdir(parents=True, exist_ok=True)
            name = f"{split}/bloque_{i:06d}.npz"
            write_block(root / name, 10 * r + i)
            write_block(root / name.replace(".npz", "_tonic.npz"), 100 + 10 * r + i)
            files.append(name)
            blocks.append({"archivo": name, "split": split})
        (root / "manifest.json").write_text(json.dumps({
            "schema": "optical-flujo-frames-v2", "archivo_eventos": f"/{rec}.raw",
            "fps_normal": 447.07, "historia": {}, "archivos": files, "bloques": blocks,
            "archivos_filtrados": [f.replace(".npz", "_tonic.npz") for f in files]}))
        manifests.append(root / "manifest.json")
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(ROOT / "scripts/train_flux_stream.py"),
                    "--manifests", *map(str, manifests), "--out-root", str(out), "--epochs", "2",
                    "--blocks-per-batch", "3", "--chunk-frames", "16", "--variance-weight", ".5",
                    "--min-scintillation-frames", "20", "--num-workers", "1"],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
                   check=True, capture_output=True, text=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] and [f["heldout"] for f in summary["folds"]] == ["a.raw", "b.raw"]
    for i, fold in enumerate(summary["folds"], 1):
        # Test: 4 bloques originales de la grabación reservada, sin el frame 0.
        assert fold["test"]["count"] == fold["test_best_mse"]["count"] == 4 * (FRAMES - 1) * ROIS
        assert fold["test"]["scintillation"]["blocks_spots"] == 4 * ROIS
        history = json.loads((out / f"fold_{i}" / "history.json").read_text())
        assert history[0]["train"]["count"] == 2 * 3 * (FRAMES - 1) * ROIS
        assert history[0]["valid"]["count"] == 2 * (FRAMES - 1) * ROIS
        errors = [e["valid"]["scintillation"]["mean_relative_error"] for e in history]
        assert [e["selection_score"] for e in history] == errors
        assert fold["epoch"] == 1 + int(np.argmin(errors))
        assert fold["test_best_mse"]["epoch"] == 1 + int(np.argmin([e["valid"]["mse"] for e in history]))
        for name in ("best.pt", "best_mse.pt", "training_metrics.png"):
            assert (out / f"fold_{i}" / name).is_file()

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.image as mpimg
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_flux_frames import FluxFrames, frame_windows, sources_from_manifests
import train_flux_frames
from flux_shards import FluxShards, load_flux_shards
from prepare_flux_shards import prepare


def test_training_mixes_shards_without_losing_samples(tmp_path):
    entries = []
    for i in range(10):
        count = 16
        name = f"{i}.pt"
        torch.save({"events": torch.zeros(count, 4),
                    "offsets": torch.arange(count + 1),
                    "targets": torch.full((count,), float(i)),
                    "empty": torch.ones(count, dtype=torch.bool)}, tmp_path / name)
        entries.append({"path": name, "block": i, "block_start": 0,
                        "block_count": count, "count": count, "recording": "a.raw",
                        "variant": "original", "original_split": "train",
                        "sampling_key": name})
    manifest = {"shards": entries}
    plain = FluxShards(tmp_path / "manifest.json", manifest, "train", "b.raw", 0, 1)
    mixed = FluxShards(tmp_path / "manifest.json", manifest, "train", "b.raw", 0, 1,
                       shuffle=True)
    random.seed(42)
    np.random.seed(42)
    labels = [float(y) for _, y, _ in mixed]
    assert sorted(labels) == [float(y) for _, y, _ in plain]
    assert len(set(labels[:16])) > 1
    assert len(set(labels[128:])) == 2
    assert len(labels) == len(mixed) == 160
    worker_labels = [float(y) for _, y, _ in DataLoader(mixed, batch_size=None, num_workers=2)]
    assert sorted(worker_labels) == sorted(labels)


def block():
    times = np.array([2000, 2773, 3000, 4999, 5000, 6000, 7000, 8000])
    return {
        "X": np.column_stack((np.arange(8), np.zeros(8), np.ones(8),
                              np.r_[0, np.diff(times)])).astype(np.float32),
        "event_t_us": times, "event_offsets": np.array([0, 8]),
        "historia_inicio": np.zeros((3, 1), dtype=np.int64),
        "historia_fin": np.array([[4], [7], [8]]),
        "t_frame_eventos_us": np.array([5000, 8000, 11000]),
        "mati_normal": np.array([[-.5], [.1], [.7]]),
        "utilizable": np.ones((3, 1), dtype=bool),
    }


def test_variance_penalty_encourages_spread_and_handles_small_batches():
    labels = torch.tensor([-1., 1.])
    predictions = torch.tensor([-.5, .5], requires_grad=True)
    mse, penalty = train_flux_frames.training_loss(predictions, labels, 0.)
    assert mse.item() == pytest.approx(.25) and penalty.item() == 0
    objective, penalty = train_flux_frames.training_loss(predictions, labels, .5)
    assert penalty.item() == pytest.approx(.75 ** 2)
    assert objective.item() == pytest.approx(.25 + .5 * .75 ** 2)
    objective.backward()
    assert predictions.grad[0] > 0 and predictions.grad[1] < 0
    singleton = torch.tensor([.2], requires_grad=True)
    loss, penalty = train_flux_frames.training_loss(singleton, torch.tensor([1.]), .5)
    loss.backward()
    assert penalty.item() == 0 and torch.isfinite(singleton.grad).all()


def test_selection_score_accounts_for_validation_variance(tmp_path, monkeypatch):
    data_path = tmp_path / "block.npz"
    np.savez(data_path, **block())
    sources = [(data_path, split, "a.raw", "original") for split in ("train", "valid", "test")]
    monkeypatch.setattr(train_flux_frames, "sources_from_manifests", lambda *args: (sources, 2227))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_flux_frames, "plot_history", lambda *args: None)
    validation = iter([{"mse": .1, "prediction_variance": 0., "target_variance": 1.},
                       {"mse": .2, "prediction_variance": 1., "target_variance": 1.}])
    weights = []

    def epoch(model, loader, device, optimizer=None, **kwargs):
        if optimizer is not None:
            weights.append(kwargs["variance_weight"])
            return {"mse": 0., "target_mean": 0.}
        if loader.dataset.sources[0][1] == "valid":
            return next(validation)
        return {"mse": 999.}

    monkeypatch.setattr(train_flux_frames, "run_epoch", epoch)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_flux_frames", "--manifests", "unused.json",
                                     "--heldout", "b.raw", "--out-root", str(out),
                                     "--epochs", "2", "--variance-weight", ".5"])
    train_flux_frames.main()
    history = json.loads((out / "history.json").read_text())
    assert [e["selection_score"] for e in history] == pytest.approx([.6, .2])
    assert weights == [.5, .5]
    assert json.loads((out / "test.json").read_text())["epoch"] == 2
    assert json.loads((out / "config.json").read_text())["variance_weight"] == .5


def test_scheduler_uses_validation_and_applies_reduced_rate_next_epoch(tmp_path, monkeypatch):
    data_path = tmp_path / "block.npz"
    np.savez(data_path, **block())
    sources = [(data_path, split, "a.raw", "original") for split in ("train", "valid", "test")]
    monkeypatch.setattr(train_flux_frames, "sources_from_manifests",
                        lambda *args: (sources, 2227))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_flux_frames, "plot_history", lambda *args: None)
    rates = []
    validation = iter([1., 1.1, 1.2, 1.3, .8])

    def epoch(model, loader, device, optimizer=None, **kwargs):
        if optimizer is not None:
            rates.append(optimizer.param_groups[0]["lr"])
            return {"mse": 0., "target_mean": 0.}
        if loader.dataset.sources[0][1] == "valid":
            return {"mse": next(validation)}
        return {"mse": 100.}

    monkeypatch.setattr(train_flux_frames, "run_epoch", epoch)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_flux_frames", "--manifests", "unused.json",
                                     "--heldout", "b.raw", "--out-root", str(out),
                                     "--epochs", "5"])
    train_flux_frames.main()
    history = json.loads((out / "history.json").read_text())
    assert rates == pytest.approx([.001, .001, .001, .001, .0005])
    assert [e["learning_rate"] for e in history] == rates
    assert [e["next_learning_rate"] for e in history] == pytest.approx(
        [.001, .001, .001, .0005, .0005])
    assert json.loads((out / "test.json").read_text())["epoch"] == 5
    assert json.loads((out / "config.json").read_text())["scheduler"]["metric"] == "valid_mse"


def test_frame_windows_are_causal_and_reset_delta(tmp_path):
    data = block()
    start, end, *_ = frame_windows(data, 2227)
    np.testing.assert_array_equal(start[:, 0], [1, 5, 8])
    np.testing.assert_array_equal(end[:, 0], [4, 7, 8])
    path = tmp_path / "bloque.npz"
    np.savez(path, **data)
    dataset = FluxFrames([(path, "train", "a.raw", "original")], "train", 2227, 0, 1)
    assert len(dataset) == 3
    items = list(dataset)
    assert len(items) == 3 and items[0][1].item() == pytest.approx(-.5)
    np.testing.assert_array_equal(items[0][0][:, 0], [1, 2, 3])
    assert items[0][0][0, 3].item() == 0
    assert items[0][0][1, 3].item() == pytest.approx(np.log1p(227) / np.log1p(2227))
    np.testing.assert_array_equal(items[2][0], np.zeros((1, 4)))
    assert items[2][2]
    sampled = FluxFrames([(path, "train", "a.raw", "original")], "train", 2227, 2, 1)
    assert len(sampled) == 2 and len(list(sampled)) == 2
    data["historia_fin"][0, 0] = 5
    with pytest.raises(ValueError, match="posteriores"):
        frame_windows(data, 2227)


def test_flux_train_reserves_recording_and_predicts_signed_values(tmp_path):
    manifests = []
    for rec in ("a", "b"):
        root = tmp_path / rec
        root.mkdir()
        files, blocks = [], []
        for i, split in enumerate(("train", "valid", "test")):
            (root / split).mkdir()
            name = f"{split}/bloque_{i:06d}.npz"
            np.savez(root / name, **block())
            files.append(name)
            blocks.append({"archivo": name, "split": split})
        manifest = {"schema": "optical-flujo-frames-v1", "archivo_eventos": f"/{rec}.raw",
                    "fps_normal": 449, "historia": {"duracion_us": 2000000},
                    "archivos": files, "archivos_filtrados": [], "bloques": blocks}
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
        manifests.append(path)
    sources, period = sources_from_manifests(manifests, "b.raw")
    assert period == 2227
    assert {rec for _, split, rec, _ in sources if split == "test"} == {"b.raw"}
    assert {rec for _, split, rec, _ in sources if split != "test"} == {"a.raw"}
    assert [sum(source[1] == split for source in sources) for split in
            ("train", "valid", "test")] == [2, 1, 3]
    out = tmp_path / "run"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    training = subprocess.run(
        [sys.executable, str(ROOT / "scripts/train_flux_frames.py"),
         "--manifests", *(str(path) for path in manifests), "--heldout", "b.raw",
         "--out-root", str(out), "--epochs", "1", "--batch-size", "3",
         "--samples-per-block", "0"], env=env, check=True, capture_output=True, text=True)
    assert "100%" in training.stderr and "Época 1/1 train" in training.stderr
    result = json.loads((out / "test.json").read_text())
    assert result["epoch"] == 1 and result["test"]["count"] == 9
    assert result["test"]["empty_event_windows"] == 3
    assert result["test"]["target_mean"] == pytest.approx(.1)
    assert (out / "best.pt").is_file()
    image = mpimg.imread(out / "training_metrics.png")
    assert image.shape[0] > 0 and image.shape[1] > 0 and image.std() > 0
    kfold = tmp_path / "kfold"
    subprocess.run([sys.executable, str(ROOT / "scripts/kfold_flux_frames.py"),
                    "--manifests", *(str(path) for path in manifests), "--out-root", str(kfold),
                    "--epochs", "1", "--batch-size", "3", "--samples-per-block", "0",
                    "--variance-weight", ".5"],
                   env=env, check=True, capture_output=True, text=True)
    summary = json.loads((kfold / "summary.json").read_text())
    assert summary["complete"] is True
    assert [fold["heldout"] for fold in summary["folds"]] == ["a.raw", "b.raw"]
    assert all(fold["test"]["count"] == 9 for fold in summary["folds"])
    assert all((kfold / f"fold_{i}" / "training_metrics.png").is_file() for i in (1, 2))
    for i in (1, 2):
        config = json.loads((kfold / f"fold_{i}" / "config.json").read_text())
        history = json.loads((kfold / f"fold_{i}" / "history.json").read_text())
        assert config["variance_weight"] == .5
        assert history[0]["train"]["batch_variance_penalty"] >= 0

    for path in manifests:
        manifest = json.loads(path.read_text())
        manifest["archivos_filtrados"] = []
        for original in manifest["archivos"]:
            filtered = original.replace(".npz", "_tonic.npz")
            np.savez(path.parent / filtered, **block())
            manifest["archivos_filtrados"].append(filtered)
        path.write_text(json.dumps(manifest))
    shard_root = tmp_path / "shards"
    prepare(manifests, shard_root, shard_size=2)
    shard_path = shard_root / "manifest.json"
    shard_manifest = load_flux_shards(shard_path)
    sources, _ = sources_from_manifests(manifests, "b.raw")
    for split in ("train", "valid", "test"):
        for cap in (0, 2):
            raw = FluxFrames(sources, split, period, cap, 12345)
            shards = FluxShards(shard_path, shard_manifest, split, "b.raw", cap, 12345)

            def canonical(samples):
                return sorted((float(y), bool(empty), x.numpy().tobytes()) for x, y, empty in samples)

            assert len(raw) == len(shards)
            assert canonical(raw) == canonical(shards)
            loader = DataLoader(shards, batch_size=None, num_workers=2)
            assert canonical(loader) == canonical(raw)
            assert shards.batch_count(2, 3) >= (len(shards) + 2) // 3
    shard_run = tmp_path / "shard-kfold"
    subprocess.run([sys.executable, str(ROOT / "scripts/kfold_flux_frames.py"),
                    "--shard-manifest", str(shard_path), "--out-root", str(shard_run),
                    "--epochs", "1", "--batch-size", "3", "--num-workers", "2"],
                   env=env, check=True, capture_output=True, text=True)
    shard_summary = json.loads((shard_run / "summary.json").read_text())
    assert shard_summary["complete"]
    assert all(fold["test"]["count"] == 9 for fold in shard_summary["folds"])

"""Entrena y evalúa flujo por frame dejando una grabación fuera en cada fold."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from flux_shards import load_flux_shards, shard_recordings
from train_flux_frames import sources_from_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifests", type=Path, nargs="+")
    inputs.add_argument("--shard-manifest", type=Path)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-block", type=int, default=0,
                        help="Límite por bloque y variante; 0 usa todas las muestras.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--variance-weight", type=float, default=0.,
                        help="Peso de la penalización de varianza por batch; 0 la desactiva.")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.samples_per_block < 0
            or args.num_workers < 0 or (args.manifests and args.num_workers)
            or not math.isfinite(args.variance_weight) or args.variance_weight < 0
            or (args.variance_weight > 0 and args.batch_size < 2)):
        parser.error("Parámetros de entrenamiento inválidos.")
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error("El directorio de salida debe estar vacío.")
    if args.shard_manifest:
        recordings = shard_recordings(load_flux_shards(args.shard_manifest))
        if len(recordings) < 2:
            parser.error("Se requieren al menos dos grabaciones.")
        input_args = ["--shard-manifest", str(args.shard_manifest)]
    else:
        recordings = []
        for path in args.manifests:
            manifest = json.loads(path.read_text())
            recordings.append(Path(manifest["archivo_eventos"]).name)
        if len(set(recordings)) != len(recordings):
            parser.error("Las grabaciones deben ser diferentes.")
        recordings.sort()
        for recording in recordings:
            sources_from_manifests(args.manifests, recording)
        input_args = ["--manifests", *(str(path) for path in args.manifests)]
    args.out_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for number, recording in enumerate(recordings, 1):
        out = args.out_root / f"fold_{number}"
        print(f"Fold {number}/{len(recordings)}: test={recording}", flush=True)
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("train_flux_frames.py")),
             *input_args,
             "--heldout", recording, "--out-root", str(out), "--epochs", str(args.epochs),
             "--batch-size", str(args.batch_size), "--samples-per-block",
             str(args.samples_per_block), "--seed", str(args.seed),
             "--num-workers", str(args.num_workers),
             "--variance-weight", str(args.variance_weight)], check=True)
        result = json.loads((out / "test.json").read_text())
        summaries.append(result)
        (args.out_root / "summary.json").write_text(json.dumps(
            {"folds": summaries, "complete": len(summaries) == len(recordings),
             "limitations": "La normalización por bloque usa frames futuros; fondo calculado "
                            "en el tramo completo; sincronización del dataset de origen "
                            "(FPS nominal salvo corrección indicada en su manifest)."},
            indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Resultados: {args.out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

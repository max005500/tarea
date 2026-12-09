"""Training pipeline for SHEBRNN on precomputed shard manifests."""

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from tqdm import tqdm

from shebrnn.domain.coordinates import (
    ARCSEC_PER_EVENT_PIXEL,
    coordinate_scale,
    input_scale,
    reference_xy,
)
from shebrnn.domain.density import (
    augment_event_count,
    augment_event_density,
    augment_event_density_mix,
    augment_event_density_subwindow_mix,
    encode_dt,
)
from shebrnn.infrastructure.data.shard_dataset import SHEBRNNPTDataset, shebrnn_pt_collate_fn
from shebrnn.infrastructure.models.shebrnn import model_config_from_checkpoint, model_from_checkpoint


PAPER_SPOT_RADIUS = 18.5976 / 2


def grouped_std_loss(pred, target, groups):
    if pred.ndim != 2 or pred.shape != target.shape or pred.shape[1] != 2:
        raise ValueError("Predicciones y labels deben tener forma [B, 2].")
    if groups.ndim != 2 or groups.shape[0] != pred.shape[0]:
        raise ValueError("Los grupos deben tener forma [B, K].")
    _, inverse, counts = torch.unique(groups, dim=0, return_inverse=True, return_counts=True)
    weights = counts.to(pred.dtype)
    num_groups = len(counts)
    pred_sum = pred.new_zeros((num_groups, 2)).index_add(0, inverse, pred)
    target_sum = target.new_zeros((num_groups, 2)).index_add(0, inverse, target)
    pred_centered = pred - (pred_sum / weights[:, None])[inverse]
    target_centered = target - (target_sum / weights[:, None])[inverse]
    pred_var = pred.new_zeros((num_groups, 2)).index_add(0, inverse, pred_centered.square())
    target_var = target.new_zeros((num_groups, 2)).index_add(0, inverse, target_centered.square())
    pred_std = (pred_var / weights[:, None] + 1e-6).sqrt()
    target_std = (target_var / weights[:, None] + 1e-6).sqrt()
    weights = torch.where(counts > 1, weights, 0)
    return ((pred_std - target_std).square().mean(dim=1) * weights).sum() / weights.sum().clamp_min(1)


def load_finetune_weights(model, checkpoint, source, target, model_config,
                          dt_encoding, output_scale, paper_mode):
    """Load pretrained weights, preserving predictions across XY input scales."""
    for key in ("window_us", "max_events", "normalize_dt", "target_plus_25"):
        if source.get(key) != target.get(key):
            raise ValueError(f"Preprocesamiento incompatible: {key}")
        if key in checkpoint and checkpoint[key] != source[key]:
            raise ValueError(f"Checkpoint incompatible con manifest de origen: {key}")
    for key, default in (("target_unit", "pixel"), ("input_xy_unit", "pixel"),
                         ("target_scale_from_pixels", 1.0)):
        if source.get(key, default) != target.get(key, default):
            raise ValueError(f"Unidades incompatibles: {key}")
        if key in checkpoint and checkpoint[key] != source.get(key, default):
            raise ValueError(f"Checkpoint incompatible con manifest de origen: {key}")
    if "normalize_xy" in checkpoint and checkpoint["normalize_xy"] != source.get("normalize_xy", True):
        raise ValueError("Checkpoint incompatible con manifest de origen: normalize_xy")
    if not (reference_xy(source) == reference_xy(target)).all():
        raise ValueError("Referencias espaciales incompatibles.")
    if "reference_xy_pixels" in checkpoint and not (
        reference_xy(checkpoint) == reference_xy(source)
    ).all():
        raise ValueError("Referencia del checkpoint incompatible con el manifest de origen.")
    if (model_config_from_checkpoint(checkpoint) != model_config
            or checkpoint.get("dt_encoding", "log") != dt_encoding
            or checkpoint.get("paper_mode", False) != paper_mode
            or paper_mode
            or not math.isclose(checkpoint.get("output_normalization_scale", 1.0), output_scale)):
        raise ValueError("Arquitectura, codificación temporal o escala de salida incompatibles.")
    source_scale, target_scale = input_scale(source), input_scale(target)
    model.load_state_dict(checkpoint["model"], strict=True)
    with torch.no_grad():
        model.gru.weight_ih_l0[:, :2].mul_(source_scale / target_scale)


def paper_training_batch(x, y, radius):
    """Apply the paper's independent translation and optical-radius augmentation."""
    translation = torch.randint(-10, 11, (len(x), 2), device=x.device).to(x.dtype)
    pitch = torch.randint(100, 501, (len(x),), device=x.device).to(x.dtype) * 1e-6
    focal = torch.randint(50, 1001, (len(x),), device=x.device).to(x.dtype) * 1e-4
    pixel = torch.tensor([15e-6, 4.86e-6], device=x.device, dtype=x.dtype)
    pixel = pixel[torch.randint(0, 2, (len(x),), device=x.device)]
    random_radius = 1.22 * 625e-9 / pitch * focal / pixel
    augmented = x.clone()
    augmented[:, :, :2] = ((x[:, :, :2] + translation[:, None, :])
                            * (radius / random_radius)[:, None, None])
    return augmented, (y + translation) / random_radius[:, None], translation, random_radius


def main():
    parser = argparse.ArgumentParser(description="Entrena SHEBRNN con las unidades del manifest.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/SHEBRNN_PT/manifest.json")
    )
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--keep-last-batch", action="store_true",
        help="Conserva los lotes incompletos de entrenamiento de cada worker.",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument(
        "--paper-mode", action="store_true",
        help="GRU unidireccional y preprocesamiento/augmentacion del helper del paper",
    )
    parser.add_argument(
        "--unidirectional",
        action="store_true",
        help="Desactiva la bidireccionalidad (por defecto, GRU bidireccional)",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--spot-radius",
        type=float,
        default=25.0,
        help="Radio usado para normalizar las etiquetas como en el script original",
    )
    parser.add_argument(
        "--disable-output-normalization",
        action="store_true",
        help="No divide las etiquetas por el radio del spot",
    )
    parser.add_argument(
        "--dt-encoding",
        choices=["linear", "log"],
        default="linear",
        help="Codificacion temporal que recibe la GRU",
    )
    parser.add_argument(
        "--validation-augmentation",
        action="store_true",
        help="Aplica tambien en validacion el aumento de densidad solicitado",
    )
    parser.add_argument(
        "--resume", type=Path, help="Checkpoint para retomar desde la siguiente epoca"
    )
    parser.add_argument("--finetune-from", type=Path, help="Checkpoint para iniciar un fine-tuning.")
    parser.add_argument("--finetune-source-manifest", type=Path,
                        help="Manifest usado para preentrenar el checkpoint.")
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--lr-gamma", type=float, default=0.75)
    parser.add_argument("--variance-weight", type=float, default=0.0,
                        help="Peso de la pérdida de desviación estándar por exportación.")
    parser.add_argument(
        "--event-dropout",
        type=float,
        default=0.0,
        help="Fraccion maxima de eventos eliminados por muestra seleccionada (0 desactiva)",
    )
    parser.add_argument(
        "--event-count-range",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="Limita cada ventana seleccionada a un conteo aleatorio de eventos",
    )
    parser.add_argument(
        "--event-density-mix",
        action="store_true",
        help="Mezcla 30%% original, 50%% perdida 65-70%% y 20%% perdida 98-99%%",
    )
    parser.add_argument(
        "--subwindow-density",
        action="store_true",
        help="Aplicar la mezcla en diez subventanas por polaridad",
    )
    parser.add_argument(
        "--event-drop-min",
        type=float,
        help="Fraccion minima de eventos eliminados por muestra seleccionada",
    )
    parser.add_argument(
        "--event-drop-prob",
        type=float,
        help="Probabilidad de seleccionar muestras en entrenamiento y validacion opcional",
    )
    parser.add_argument(
        "--validation-drop-seed",
        type=int,
        default=42,
        help="Semilla para repetir la reduccion de validacion en cada epoca",
    )
    args = parser.parse_args()
    if args.paper_mode:
        if (args.disable_output_normalization or args.dt_encoding != "linear"
                or args.event_dropout or args.event_count_range or args.event_density_mix
                or args.subwindow_density or args.validation_augmentation
                or args.event_drop_min is not None or args.event_drop_prob is not None
                or args.spot_radius not in (25.0, PAPER_SPOT_RADIUS)):
            parser.error(
                "--paper-mode requiere dt lineal, radio fijo 9.2988, normalizacion "
                "y sin reduccion de eventos."
            )
        args.unidirectional = True
        args.spot_radius = PAPER_SPOT_RADIUS
    if args.subwindow_density and not args.event_density_mix:
        parser.error("--subwindow-density requiere --event-density-mix.")
    if args.event_density_mix and (
        args.event_dropout
        or args.event_count_range
        or args.event_drop_min is not None
        or args.event_drop_prob is not None
    ):
        parser.error("--event-density-mix no se puede combinar con otras opciones de reduccion.")
    if args.event_drop_min is None:
        args.event_drop_min = 0.5
    if args.event_drop_prob is None:
        args.event_drop_prob = 0.5
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.num_workers < 0
        or args.hidden_size < 1
        or not math.isfinite(args.spot_radius)
        or args.spot_radius <= 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not math.isfinite(args.lr_gamma)
        or not 0 < args.lr_gamma <= 1
        or not math.isfinite(args.variance_weight)
        or args.variance_weight < 0
    ):
        parser.error(
            "epochs, batch-size, hidden-size, spot-radius y learning-rate deben ser positivos; "
            "num-workers no puede ser negativo y lr-gamma debe estar en (0, 1]."
        )
    if bool(args.finetune_from) != bool(args.finetune_source_manifest) or (
        args.finetune_from and args.resume
    ):
        parser.error("--finetune-from requiere --finetune-source-manifest y no admite --resume.")
    if args.variance_weight and (args.paper_mode or not args.disable_output_normalization):
        parser.error("--variance-weight requiere salida en píxeles sin normalizar y sin --paper-mode.")
    if args.validation_augmentation and not (
        args.event_dropout or args.event_count_range or args.event_density_mix
    ):
        parser.error("--validation-augmentation requiere una opcion de aumento de eventos.")
    if not (
        0 <= args.event_dropout <= 1
        and 0 <= args.event_drop_min <= 1
        and 0 <= args.event_drop_prob <= 1
    ):
        parser.error("event-dropout, event-drop-min y event-drop-prob deben estar entre 0 y 1.")
    if args.event_dropout and args.event_drop_min > args.event_dropout:
        parser.error("event-drop-min no puede ser mayor que event-dropout.")
    if args.event_count_range:
        if args.event_dropout:
            parser.error("--event-count-range y --event-dropout no se pueden combinar.")
        if not 1 <= args.event_count_range[0] <= args.event_count_range[1]:
            parser.error("--event-count-range requiere 1 <= MIN <= MAX.")
    with args.manifest.open() as f:
        manifest = json.load(f)
    window_us = manifest.get("window_us")
    max_events = manifest.get("max_events", 512)
    if (
        not isinstance(window_us, (int, float))
        or not math.isfinite(window_us)
        or window_us <= 0
        or not isinstance(max_events, int)
        or max_events < 1
    ):
        parser.error("window_us y max_events del manifest deben ser validos.")
    normalize_dt = manifest.get("normalize_dt")
    if not isinstance(normalize_dt, bool):
        parser.error("normalize_dt debe ser un booleano en el manifest.")
    target_unit = manifest.get("target_unit", "pixel")
    if target_unit not in {"pixel", "arcsec"}:
        parser.error(f"Unidad de etiquetas no soportada: {target_unit}")
    target_scale = manifest.get("target_scale_from_pixels", 1.0)
    try:
        expected_scale = coordinate_scale(
            target_unit, manifest.get("arcsec_per_pixel", ARCSEC_PER_EVENT_PIXEL)
        )
        spatial_scale = input_scale(manifest)
        reference = reference_xy(manifest)
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isclose(target_scale, expected_scale, rel_tol=1e-9):
        parser.error("La escala de etiquetas del manifest no corresponde a su unidad.")
    if target_unit == "arcsec" and manifest.get("target_plus_25", False):
        parser.error("Las etiquetas angulares deben estar centradas (target_plus_25=False).")
    output_normalization_scale = (
        1.0 if args.disable_output_normalization else args.spot_radius * target_scale
    )
    normalize_xy = manifest.get("normalize_xy", True)
    if not isinstance(normalize_xy, bool):
        parser.error("normalize_xy debe ser un booleano en el manifest.")
    if args.paper_mode and (
        normalize_xy or target_unit != "pixel" or manifest.get("input_xy_unit") != "pixel"
        or manifest.get("target_plus_25", False) or not math.isclose(target_scale, 1.0)
    ):
        parser.error("--paper-mode requiere entradas y labels locales en pixeles sin normalizar.")
    model_config = {
        "input_size": 4,
        "hidden_size": args.hidden_size,
        "output_size": 2,
        "num_layers": 1,
        "bidirectional": not args.unidirectional,
    }
    out_root = args.out_root or Path(f"experiments/runs/shebrnn_{target_unit}")
    if out_root.exists() and any(out_root.iterdir()):
        parser.error(f"El directorio de salida debe estar vacio: {out_root}")
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        required = {"model", "optimizer", "scheduler", "epoch", "history"}
        if not required <= resume.keys():
            parser.error("El checkpoint no contiene el estado completo del entrenamiento.")
        try:
            compatible = (
                resume.get("target_unit", "pixel") == target_unit
                and math.isclose(resume.get("target_scale_from_pixels", 1.0), target_scale)
                and resume.get("input_xy_unit", "pixel") == manifest.get("input_xy_unit", "pixel")
                and math.isclose(input_scale(resume), spatial_scale)
                and (reference_xy(resume) == reference).all()
                and resume.get("normalize_xy", True) == normalize_xy
                and resume.get("window_us", 10_000) == window_us
                and resume.get("max_events", 512) == max_events
                and resume.get(
                    "model_config",
                    {
                        "input_size": 4,
                        "hidden_size": 32,
                        "output_size": 2,
                        "num_layers": 1,
                        "bidirectional": False,
                    },
                )
                == model_config
                and math.isclose(
                    resume.get("output_normalization_scale", 1.0),
                    output_normalization_scale,
                )
                and resume.get("dt_encoding", "log") == args.dt_encoding
                and resume.get("paper_mode", False) == args.paper_mode
                and math.isclose(resume.get("variance_weight", 0.0), args.variance_weight)
            )
        except ValueError as exc:
            parser.error(str(exc))
        if not compatible:
            parser.error(
                "El checkpoint y la configuracion actual tienen unidades, arquitectura "
                "o preprocesado incompatibles."
            )
        if args.epochs <= resume["epoch"]:
            parser.error("--epochs es la epoca final y debe ser mayor que la del checkpoint.")
        required_history = {
            "epoch",
            "train_loss",
            "valid_loss",
            "train_euclidean_error",
            "valid_euclidean_error",
        }
        if not required_history <= resume["history"].keys():
            parser.error("El checkpoint no contiene el historial de metricas requerido.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print("Device:", device)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        print("GPU:", torch.cuda.get_device_name(0))

    manifest_path = args.manifest

    train_ds = SHEBRNNPTDataset(
        manifest_path=manifest_path,
        split="train",
        shuffle=True,
        include_temporal_bins=args.subwindow_density,
        include_groups=args.variance_weight > 0,
    )

    valid_ds = SHEBRNNPTDataset(
        manifest_path=manifest_path,
        split="valid",
        shuffle=False,
        include_temporal_bins=args.subwindow_density,
    )

    print("Train samples:", len(train_ds))
    print("Valid samples:", len(valid_ds))
    if len(train_ds) < args.batch_size:
        parser.error("El split de entrenamiento debe contener al menos un batch completo.")
    print(
        f"Target unit: {target_unit} | output scale: {output_normalization_scale:g} "
        f"| Output: {out_root}"
    )
    print(
        f"Input coordinates: {manifest.get('input_xy_unit', 'pixel')} | "
        f"scale={spatial_scale:g} | reference={reference.tolist()} px locales"
    )
    if args.event_dropout:
        print(
            f"Aumento de densidad: prob={args.event_drop_prob:g}, "
            f"fraccion eliminada uniforme entre {args.event_drop_min:g} y {args.event_dropout:g}"
        )
    if args.event_count_range:
        print(
            f"Aumento de densidad: prob={args.event_drop_prob:g}, "
            f"maximo aleatorio de {args.event_count_range[0]} a {args.event_count_range[1]} eventos"
        )
    if args.event_density_mix:
        print("Mezcla de densidad: 30% original, 50% perdida 65-70%, 20% perdida 98-99%")
    if args.subwindow_density:
        print("Reduccion por diez subventanas temporales y por polaridad.")
    print(f"Modelo: {model_config} | dt={args.dt_encoding} | seed={args.seed}")
    if args.paper_mode:
        print("Modo paper: dt en ms, radio fijo 9.2988 px, aumento espacial y estado inicial aleatorio.")
    out_root.mkdir(parents=True, exist_ok=True)
    worker_options = {"prefetch_factor": 2} if args.num_workers else {}
    train_generator = torch.Generator().manual_seed(args.seed)
    valid_generator = torch.Generator().manual_seed(args.seed + 1)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        drop_last=not args.keep_last_batch,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=shebrnn_pt_collate_fn,
        generator=train_generator,
        **worker_options,
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=shebrnn_pt_collate_fn,
        generator=valid_generator,
        **worker_options,
    )

    model_metadata = {
        "model_config": model_config, "paper_mode": args.paper_mode,
        "output_normalization_scale": output_normalization_scale,
        "window_us": window_us, "dt_encoding": args.dt_encoding,
        "normalize_xy": normalize_xy, "input_xy_unit": manifest.get("input_xy_unit", "pixel"),
        "target_unit": target_unit, "target_scale_from_pixels": target_scale,
    }
    model = model_from_checkpoint(model_metadata).to(device)
    finetune_info = None
    if args.finetune_from:
        checkpoint = torch.load(args.finetune_from, map_location="cpu", weights_only=True)
        source_manifest = json.loads(args.finetune_source_manifest.read_text())
        try:
            load_finetune_weights(model, checkpoint, source_manifest, manifest,
                                  model_config, args.dt_encoding, output_normalization_scale,
                                  args.paper_mode)
        except (ValueError, KeyError, RuntimeError) as exc:
            parser.error(f"No se puede iniciar el fine-tuning: {exc}")
        finetune_info = {"checkpoint": str(args.finetune_from.resolve()),
                         "source_manifest": str(args.finetune_source_manifest.resolve()),
                         "source_epoch": checkpoint.get("epoch"),
                         "input_xy_scale_ratio": input_scale(source_manifest) / spatial_scale}
        print(f"Fine-tuning desde {args.finetune_from}, epoca {checkpoint.get('epoch')}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", num_params)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    loss_fn = torch.nn.MSELoss()

    epochs = args.epochs

    history = {
        "target_unit": target_unit,
        "loss_unit": ("normalized MSE + grouped std penalty" if args.variance_weight
                      else "normalized MSE"),
        "output_normalization_scale": output_normalization_scale,
        "epoch": [],
        "train_loss": [],
        "valid_loss": [],
        "train_euclidean_error": [],
        "valid_euclidean_error": [],
    }

    start_epoch = 1
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        history = resume["history"]
        finetune_info = resume.get("finetune")
        start_epoch = resume["epoch"] + 1
        print(
            f"Retomando {args.resume} desde epoca {start_epoch}, "
            f"lr={optimizer.param_groups[0]['lr']:.6e}"
        )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        train_error = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} train")

        for batch in pbar:
            x, y, lengths = batch[:3]
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            bins = batch[3].to(device, non_blocking=True) if args.subwindow_density else None
            if args.event_dropout:
                x, lengths = augment_event_density(
                    x,
                    lengths,
                    args.event_drop_prob,
                    args.event_drop_min,
                    args.event_dropout,
                    window_us,
                    normalize_dt,
                )
            elif args.event_count_range:
                x, lengths = augment_event_count(
                    x,
                    lengths,
                    args.event_drop_prob,
                    *args.event_count_range,
                    window_us,
                    normalize_dt,
                )
            elif args.event_density_mix:
                if args.subwindow_density:
                    x, lengths = augment_event_density_subwindow_mix(
                        x, lengths, bins, window_us, normalize_dt
                    )
                else:
                    x, lengths = augment_event_density_mix(x, lengths, window_us, normalize_dt)

            x = encode_dt(x, window_us, normalize_dt, args.dt_encoding)
            if args.paper_mode:
                x, normalized_y, translation, random_radius = paper_training_batch(
                    x, y, output_normalization_scale
                )
            else:
                normalized_y = y / output_normalization_scale
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                pred = model(x, lengths)
                loss = loss_fn(pred, normalized_y)

            if args.variance_weight:
                loss = loss.float() + args.variance_weight * grouped_std_loss(
                    pred.float(), normalized_y.float(), batch[-1].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not args.paper_mode:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            train_loss += loss.item() * bs
            predicted_position = pred.detach().float()
            if args.paper_mode:
                predicted_position = predicted_position * random_radius[:, None] - translation
            else:
                predicted_position = predicted_position * output_normalization_scale
            train_error += torch.linalg.vector_norm(predicted_position - y, dim=1).sum().item()
            seen += bs

            pbar.set_postfix(loss=loss.item())

        train_loss /= seen
        train_error /= seen

        model.eval()
        valid_loss = 0.0
        valid_error = 0.0
        seen = 0
        validation_generator = torch.Generator(device=device)
        validation_generator.manual_seed(args.validation_drop_seed)

        with torch.no_grad():
            for batch in tqdm(valid_loader, desc=f"Epoch {epoch} valid"):
                x, y, lengths = batch[:3]
                x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, dtype=torch.float32, non_blocking=True)
                lengths = lengths.to(device, non_blocking=True)
                bins = batch[3].to(device, non_blocking=True) if args.subwindow_density else None
                if args.validation_augmentation and args.event_dropout:
                    x, lengths = augment_event_density(
                        x,
                        lengths,
                        args.event_drop_prob,
                        args.event_drop_min,
                        args.event_dropout,
                        window_us,
                        normalize_dt,
                        generator=validation_generator,
                    )
                elif args.validation_augmentation and args.event_count_range:
                    x, lengths = augment_event_count(
                        x,
                        lengths,
                        args.event_drop_prob,
                        *args.event_count_range,
                        window_us,
                        normalize_dt,
                        generator=validation_generator,
                    )
                elif args.validation_augmentation and args.event_density_mix:
                    if args.subwindow_density:
                        x, lengths = augment_event_density_subwindow_mix(
                            x,
                            lengths,
                            bins,
                            window_us,
                            normalize_dt,
                            generator=validation_generator,
                        )
                    else:
                        x, lengths = augment_event_density_mix(
                            x,
                            lengths,
                            window_us,
                            normalize_dt,
                            generator=validation_generator,
                        )

                x = encode_dt(x, window_us, normalize_dt, args.dt_encoding)
                normalized_y = y / output_normalization_scale
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    pred = model(x, lengths)
                    loss = loss_fn(pred, normalized_y)

                bs = x.size(0)
                valid_loss += loss.item() * bs
                valid_error += torch.linalg.vector_norm(
                    pred.float() * output_normalization_scale - y,
                    dim=1,
                ).sum().item()
                seen += bs

        valid_loss /= seen
        valid_error /= seen
        scheduler.step()

        print(
            f"Epoch {epoch}: "
            f"train={train_loss:.6f}, "
            f"valid={valid_loss:.6f}, "
            f"valid_error={valid_error:.6f} {target_unit}, "
            f"lr={optimizer.param_groups[0]['lr']:.6e}"
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        history["train_euclidean_error"].append(train_error)
        history["valid_euclidean_error"].append(valid_error)

        with (out_root / "shebrnn_loss_history.json").open("w") as f:
            json.dump(history, f, indent=2)

        plt.figure(figsize=(8, 5))
        plt.plot(history["epoch"], history["train_loss"], marker="o", label="Train Loss")
        plt.plot(history["epoch"], history["valid_loss"], marker="o", label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Pérdida (validación: MSE)")
        plt.title("SHEBRNN Loss")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_root / "shebrnn_loss_curve.png", dpi=200)
        plt.close()

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "history": history,
                "target_unit": target_unit,
                "target_scale_from_pixels": target_scale,
                "output_normalization_scale": output_normalization_scale,
                "spot_radius": args.spot_radius,
                "model_config": model_config,
                "dt_encoding": args.dt_encoding,
                "paper_mode": args.paper_mode,
                "seed": args.seed,
                "keep_last_batch": args.keep_last_batch,
                "optimizer_config": {
                    "name": "AdamW",
                    "lr": (resume.get("optimizer_config", {}).get("lr", args.learning_rate)
                           if resume is not None else args.learning_rate),
                    "weight_decay": 1e-4,
                    "scheduler": "ExponentialLR",
                    "scheduler_gamma": scheduler.gamma,
                },
                "finetune": finetune_info,
                "variance_weight": args.variance_weight,
                "manifest_path": str(manifest_path),
                "window_us": window_us,
                "max_events": max_events,
                "normalize_dt": manifest.get("normalize_dt", True),
                "normalize_xy": normalize_xy,
                "input_xy_unit": manifest.get("input_xy_unit", "pixel"),
                "reference_xy_pixels": reference.tolist(),
                "arcsec_per_pixel": manifest.get("arcsec_per_pixel", ARCSEC_PER_EVENT_PIXEL),
                "event_density_augmentation": {
                    "max_drop_fraction": None if args.event_density_mix else args.event_dropout,
                    "min_drop_fraction": None if args.event_density_mix else args.event_drop_min,
                    "event_count_range": args.event_count_range,
                    "sample_probability": None if args.event_density_mix else args.event_drop_prob,
                    "density_mix": (
                        [
                            {"probability": 0.3, "drop_range": [0.0, 0.0]},
                            {"probability": 0.5, "drop_range": [0.65, 0.70]},
                            {"probability": 0.2, "drop_range": [0.98, 0.99]},
                        ]
                        if args.event_density_mix
                        else None
                    ),
                    "validation_enabled": args.validation_augmentation,
                    "validation_seed": args.validation_drop_seed,
                    **(
                        {"temporal_subwindows": 10, "separate_polarities": True}
                        if args.subwindow_density
                        else {}
                    ),
                },
            },
            out_root / f"shebrnn_epoch_{epoch}.pt",
        )


if __name__ == "__main__":
    mp.freeze_support()
    main()

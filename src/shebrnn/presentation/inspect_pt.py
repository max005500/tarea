"""Inspect the structure and tensor shapes of a PyTorch .pt shard or checkpoint."""

import argparse
import torch


def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def describe(obj, name="root", indent=0):
    prefix = " " * indent

    if torch.is_tensor(obj):
        print(
            f"{prefix}{name}: Tensor "
            f"shape={tuple(obj.shape)} "
            f"dtype={obj.dtype} "
            f"min={obj.min().item() if obj.numel() > 0 else 'empty'} "
            f"max={obj.max().item() if obj.numel() > 0 else 'empty'}"
        )

    elif isinstance(obj, dict):
        print(f"{prefix}{name}: dict con keys={list(obj.keys())}")
        for k, v in obj.items():
            describe(v, name=str(k), indent=indent + 2)

    elif isinstance(obj, list):
        print(f"{prefix}{name}: list len={len(obj)}")
        if len(obj) > 0:
            describe(obj[0], name=f"{name}[0]", indent=indent + 2)

    elif isinstance(obj, tuple):
        print(f"{prefix}{name}: tuple len={len(obj)}")
        for i, v in enumerate(obj):
            describe(v, name=f"{name}[{i}]", indent=indent + 2)

    else:
        print(f"{prefix}{name}: {type(obj)} = {obj}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=str)
    args = parser.parse_args()

    d = load_pt(args.path)

    print("Archivo:", args.path)
    print("Tipo raíz:", type(d))
    print()

    describe(d)

    print()
    print("===== MUESTRA SI ES SHARD SHEBRNN =====")

    if isinstance(d, dict) and "x" in d and "y" in d and "lengths" in d:
        x = d["x"]
        y = d["y"]
        lengths = d["lengths"]

        idx = 0
        length = int(lengths[idx])

        print("x shape:", x.shape)
        print("y shape:", y.shape)
        print("lengths shape:", lengths.shape)
        print("Primera muestra:")
        print("  x[0] shape completa:", x[idx].shape)
        print("  length:", length)
        print("  x[0] sin padding shape:", x[idx, :length].shape)
        print("  y[0]:", y[idx].tolist())
        print("  primeros eventos:")
        print(x[idx, : min(length, 10)])

        if "meta" in d:
            print()
            print("Meta primera muestra:")
            for k, v in d["meta"].items():
                if torch.is_tensor(v):
                    print(f"  {k}: {v[idx].item()}")
                else:
                    print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

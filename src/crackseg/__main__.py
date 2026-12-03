"""Small command-line smoke test for the reference LightNet model."""

from __future__ import annotations

import argparse

import torch

from .models import LightNet, count_trainable_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the LightNet reference implementation."
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Square input size used for the shape smoke test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image_size < 32 or args.image_size % 16:
        raise SystemExit("--image-size must be at least 32 and divisible by 16")

    model = LightNet().eval()
    inputs = torch.randn(1, 3, args.image_size, args.image_size)
    with torch.inference_mode():
        outputs = model(inputs)

    parameters = count_trainable_parameters(model)
    print(f"trainable parameters: {parameters / 1_000_000:.3f}M")
    print(f"input shape:  {tuple(inputs.shape)}")
    print(f"output shape: {tuple(outputs.shape)}")


if __name__ == "__main__":
    main()

import argparse

import torch

from config import load_config

from model import ModernTransformer


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/tiny_config.yaml"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None
    )

    return parser.parse_args()


def validate(args):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    config = load_config(args.config)

    model = ModernTransformer(
        config
    ).to(device)

    # Load Checkpoint
    if args.checkpoint is not None:

        state = torch.load(
            args.checkpoint,
            map_location=device
        )

        model.load_state_dict(state)

        print("Checkpoint Loaded")

    model.eval()

    # Dummy Input
    x = torch.randint(
        0,
        config.vocab_size,
        (2,128),
        device=device
    )

    # Forward
    with torch.no_grad():

        logits = model(x)

    # Shaoe
    assert logits.shape == (
        2,
        128,
        config.vocab_size
    )

    # NaN
    assert torch.isfinite(logits).all()

    # Parameter Count
    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Parameters: {params:,}"
    )

    # PASS
    print("Shape Validation PASS")

    print("Forward Validation PASS")

    print("No NaN PASS")


if __name__ == "__main__":

    args = parse_args()

    validate(args)
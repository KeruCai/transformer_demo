import os
import argparse

import torch

from torch.utils.tensorboard import SummaryWriter

from config import load_config

from model import ModernTransformer

from utils.dataset import build_dataloader

from utils.tokenizer import build_tokenizer


# Conmmand Line Arguments
def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="configs/tiny_config.yaml"
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        default=500
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=[
            "adamw",
            "lion",
            "sophia"
        ]
    )

    return parser.parse_args()


# Optimizer Builder
def build_optimizer(
    model,
    name,
    lr
):
    # AdanW
    if name == "adamw":

        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=0.01
        )
    # # Lion
    # elif name == "lion":

    #     from optimizers.lion import Lion

    #     return Lion(
    #         model.parameters(),
    #         lr=lr
    #     )
    # # Sophia
    # elif name == "sophia":

    #     from optimizers.sophia import Sophia

    #     return Sophia(
    #         model.parameters(),
    #         lr=lr
    #     )
    
    raise ValueError(
        f"Unknown optimizer {name}"
    )


# Training Pipeline
def train(args):

    # Device
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    tokenizer = build_tokenizer()

    config = load_config(args.config)
    model = ModernTransformer(
        config
    ).to(device)

    # print(f"Tokenizer vocab size: {len(tokenizer)}")
    # print(f"Model config vocab size: {config.vocab_size}")
    # print(f"Pad token ID: {tokenizer.pad_token_id}")

    # Parameter Count
    num_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Parameters: {num_params/1e6:.2f}M"
    )

    # DataLoader
    train_loader = build_dataloader(
        tokenizer,
        batch_size=args.batch_size,
        split="train"
    )

    optimizer = build_optimizer(
        model,
        args.optimizer,
        args.lr
    )

    # Tensor Board
    writer = SummaryWriter(
        f"runs/{args.optimizer}"
    )

    # Checkpoint Directory
    os.makedirs(
        "checkpoints",
        exist_ok=True
    )


    # Training Loop
    global_step = 0

    model.train() # Training Mode

    # Epoch Loop
    while global_step < args.steps:
            
        # Batch Loop
        for x, y in train_loader:
                        
            x = x.to(device)
            y = y.to(device)

            # Forward
            logits, loss = model(
                x,
                y
            )

            # Backward
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            # Logging
            writer.add_scalar(
                "loss",
                loss.item(),
                global_step
            )

            # Print Loss
            if global_step % 50 == 0:
                print(
                    f"step={global_step} "
                    f"loss={loss.item():.4f}"
                )
            
            # Save Checkpoint
            if global_step % 100 == 0:
                torch.save(
                    model.state_dict(),
                    f"checkpoints/step_{global_step}.pt"
                )
            
            
            global_step += 1

            if global_step >= args.steps:
                break

    print(f"Final loss at step {global_step}: {loss.item():.4f}")

    torch.save(
        model.state_dict(),
        "checkpoints/final.pt"
    )

    writer.close()

    # Training Finished
    print(
        "\nTraining Complete"
    )


if __name__ == "__main__":

    args = parse_args()

    train(args)
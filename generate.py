import argparse

import torch

from config import load_config

from model import ModernTransformer

from utils.tokenizer import build_tokenizer


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/tiny_config.yaml"
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--prompt",
        default="Once upon a time"
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (higher = more random)"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=30,
        help="Number of highest probability tokens to keep for sampling"
    )

    # parser.add_argument(
    #     "--repetition_penalty",
    #     type=float,
    #     default=1.0,
    #     help="Penalty for repeated tokens (>1 discourages repetition)")

    return parser.parse_args()


def generate(args):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    config = load_config(args.config)

    model = ModernTransformer(
        config
    ).to(device)

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location=device
        )
    )

    model.eval()

    # Tokenizer
    tokenizer = build_tokenizer()

    # Encode
    encoded = tokenizer.encode(
        args.prompt
    )
    tokens = encoded.ids if hasattr(encoded, 'ids') else encoded

    tokens = torch.tensor(
        tokens,
        device=device
    ).unsqueeze(0)


    # Forward
    input_ids = tokens
    logits, kv_cache = model(
        input_ids,
        use_cache=True
    )

    # Parameters
    temperature = args.temperature
    top_k = args.top_k
    # repetition_penalty = args.repetition_penalty
    
    # Top-k + Temperature Sampling
    for _ in range(args.max_new_tokens):

        current_logits = logits[:, -1, :]

        # # Repetition Penalty
        # if repetition_penalty != 1.0:
        #     for token_id in set(tokens[0].tolist()):
        #         current_logits[0, token_id] /= repetition_penalty

        # Temperature
        if temperature > 0:
            current_logits = current_logits / temperature
        else:
            # Greedy
            next_token = current_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
            logits, kv_cache = model(next_token, kv_cache=kv_cache, use_cache=True)
            continue

        # Top‑k
        if top_k > 0:
            top_k_values, top_k_indices = torch.topk(current_logits, top_k, dim=-1)
        
            filtered_logits = torch.full_like(current_logits, float('-inf'))
            filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_values)
            current_logits = filtered_logits
        
        probs = torch.softmax(
            current_logits,
            dim=-1
        )
        next_token = torch.multinomial(
            probs, num_samples=1
        ) 

        tokens = torch.cat(
            [tokens, next_token],
            dim=1
        )
        logits, kv_cache = model(
            next_token,
            kv_cache=kv_cache,
            use_cache=True
        )

    # Decode
    text = tokenizer.decode(
        tokens[0].tolist(),
        skip_special_tokens=True
    )

    print(text)


if __name__ == "__main__":

    args = parse_args()

    generate(args)
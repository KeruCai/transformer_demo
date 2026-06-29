import pytest
import torch

from config import ModelConfig
from model import ModernTransformer
from utils.tokenizer import build_tokenizer


def test_checkpoint(checkpoint_path: str) -> None:
    """Load the checkpoint and perform a complete verification (forward, KV-cache, parameter counting, etc.)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig()

    # 1. Load model
    model = ModernTransformer(config).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print("✓ Checkpoint loaded successfully.")

    # 2. Basic forward shape & NaN check
    x = torch.randint(0, config.vocab_size, (2, 64), device=device)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 64, config.vocab_size), "Output shape does not meet expectations"
    assert torch.isfinite(logits).all(), "logits include NaN or Inf"
    print("✓ Forward shape and NaN test passed.")

    # 3. Test KV‑cache generation
    tokenizer = build_tokenizer()
    prompt = "Once upon a time"
    encoded = tokenizer.encode(prompt)
    tokens = encoded.ids if hasattr(encoded, 'ids') else encoded # Compatible with different tokenizer
    input_ids = torch.tensor([tokens], device=device)
    generated = input_ids

    logits, kv_cache = model(input_ids, use_cache=True)
    for _ in range(20):
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        logits, kv_cache = model(next_token, kv_cache=kv_cache, use_cache=True)

    assert generated.shape[1] == len(tokens) + 20, "Incorrect generated sequence length"
    text = tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)
    print(f"✓ KV-cache generation succeeded. Sample output: \n  {text!r}")

    # 4. Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Total Parameters: {total_params:,}")

    print("\nAll tests passed.")
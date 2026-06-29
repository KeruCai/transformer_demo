import torch

from config import ModelConfig
from model import ModernTransformer


def test_kv_cache():

    torch.manual_seed(42)

    config = ModelConfig()

    model = ModernTransformer(config)
    model.eval()

    
    tokens = torch.randint(
        0,
        config.vocab_size,
        (1, 8)
    )

    with torch.no_grad():
    
        logits_full = model(tokens)

        logits, kv_cache = model(
            tokens[:, :-1],
            use_cache=True
        )

        logits_cache, kv_cache = model(
            tokens[:, -1:],
            kv_cache=kv_cache,
            use_cache=True
        )

    max_error = (
        logits_full[:, -1]
        - logits_cache[:, -1]
    ).abs().max().item()


    print(f"Max Error = {max_error:.6e}")

    assert torch.allclose(
        logits_full[:, -1],
        logits_cache[:, -1],
        atol=1e-4
    )

import torch

from config import ModelConfig
from model import ModernTransformer


def test_model_forward():

    config = ModelConfig()

    model = ModernTransformer(config)

    tokens = torch.randint(
        0,
        config.vocab_size,
        (2,16)
    )

    logits = model(tokens)

    print(logits.shape)

    assert logits.shape == (
        2,
        16,
        config.vocab_size
    )

    assert torch.isfinite(logits).all()
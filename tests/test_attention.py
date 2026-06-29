import torch

from config import ModelConfig
from model import GQAAttention


def test_attention_forward():

    config = ModelConfig()

    attn = GQAAttention(config)

    x = torch.randn(
        2,
        16,
        config.d_model
    )

    y = attn(x)

    print("Input :", x.shape)
    print("Output:", y.shape)

    assert y.shape == x.shape

    assert torch.isfinite(y).all()

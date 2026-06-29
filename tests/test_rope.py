import torch

from model import apply_rope

from model import precompute_freqs_cis


def test_rope():

    head_dim = 8

    seq_len = 16

    cos,sin = precompute_freqs_cis(
        head_dim,
        seq_len
    )

    # Input
    x = torch.randn(
        2,
        4,
        seq_len,
        head_dim
    )

    # Apply
    y = apply_rope(
        x,
        cos,
        sin
    )

    # Manual Calculation
    x1 = x[...,::2]

    x2 = x[...,1::2]

    manual1 = (
        x1*cos.unsqueeze(0).unsqueeze(0)

        -

        x2*sin.unsqueeze(0).unsqueeze(0)
    )

    manual2 = (

        x1*sin.unsqueeze(0).unsqueeze(0)

        +

        x2*cos.unsqueeze(0).unsqueeze(0)
    )

    manual = torch.stack(

        [manual1,manual2],

        dim=-1

    ).flatten(-2)

    # Compare
    error = (
        manual-y
    ).abs().max()

    print(error)

    # PASS
    assert error < 1e-6

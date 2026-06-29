from dataclasses import dataclass
import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    use_kv_cache: bool = True
    multiple_of: int = 256
    ffn_dim_multiplier: float = 1.3
    norm_eps: float = 1e-6
    max_seq_len: int = 512
    dropout: float = 0.1
    n_experts: int = 2
    num_experts_per_tok: int = 1


# def load_config(path):
#     with open(path, "r") as f:
#         cfg = yaml.safe_load(f)

#     return ModelConfig(**cfg)

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    cfg["norm_eps"] = float(cfg["norm_eps"])
    cfg["ffn_dim_multiplier"] = float(cfg["ffn_dim_multiplier"])

    return ModelConfig(**cfg)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig

from dataclasses import dataclass
from typing import List

@dataclass
class LayerKVCache:
    key: torch.Tensor
    value: torch.Tensor

@dataclass
class ModelKVCache:
    layers: List[LayerKVCache]

# =============== RMSNorm ===============
class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(dim))

        self.eps = eps

    def forward(self, x):

        rms = torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps
        )

        return x * rms * self.weight

# =============== RoPE ===============
def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 10000.0
):

    freqs = 1.0 / (
        theta ** (
            torch.arange(
                0,
                dim,
                2
            ).float() / dim
        )
    )

    t = torch.arange(end)

    freqs = torch.outer(
        t,
        freqs
    )

    cos = freqs.cos()
    sin = freqs.sin()

    return cos, sin

def apply_rope(
    x,
    cos,
    sin,
    offset=0
):

    seq_len = x.size(-2)

    cos = cos[offset:offset + seq_len]
    sin = sin[offset:offset + seq_len]

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    return torch.stack(
        [out1, out2],
        dim=-1
    ).flatten(-2)

# =============== FFN ===============
class SwiGLU(nn.Module):

    def __init__(
        self,
        dim,
        hidden_dim
    ):
        super().__init__()

        self.w1 = nn.Linear(
            dim,
            hidden_dim,
            bias=False
        )

        self.w2 = nn.Linear(
            hidden_dim,
            dim,
            bias=False
        )

        self.w3 = nn.Linear(
            dim,
            hidden_dim,
            bias=False
        )

    def forward(self, x):

        return self.w2(
            self.w1(x)
            *
            F.silu(self.w3(x))
        )

# =========================
class Expert(nn.Module):

    def __init__(
        self,
        dim,
        hidden_dim
    ):
        super().__init__()

        self.ffn = SwiGLU(
            dim,
            hidden_dim
        )

    def forward(self, x):
        return self.ffn(x)

class MoE(nn.Module):

    def __init__(
        self,
        dim,
        hidden_dim,
        n_experts=2
    ):
        super().__init__()

        self.n_experts = n_experts

        self.experts = nn.ModuleList(
            [
                Expert(
                    dim,
                    hidden_dim
                )
                for _ in range(n_experts)
            ]
        )

        self.gate = nn.Linear(
            dim,
            n_experts,
            bias=False
        )

    def forward(self, x):

        B, T, D = x.shape

        gate_logits = self.gate(x)

        if self.training:
            noise = (
                torch.randn_like(gate_logits)
                * 1e-2
            )
            gate_logits = gate_logits + noise

        probs = F.softmax(
            gate_logits,
            dim=-1
        )

        top1 = probs.argmax(
            dim=-1
        )

        output = torch.zeros_like(x)

        load = []

        for i in range(self.n_experts):

            mask = top1 == i

            load.append(
                mask.float().mean()
            )

            if mask.any():

                output[mask] = (
                    self.experts[i](
                        x[mask]
                    )
                )

        load = torch.stack(load)

        balance_loss = (
            (
                load -
                1.0 / self.n_experts
            ) ** 2
        ).mean()

        return output, balance_loss

# =============== GQA Attention ===============
class GQAAttention(nn.Module):

    def __init__(
        self,
        config: ModelConfig
    ):
        super().__init__()

        self.n_heads = config.n_heads

        self.n_kv_heads = config.n_kv_heads

        self.head_dim = (
            config.d_model //
            config.n_heads
        )

        self.scale = (
            self.head_dim ** -0.5
        )
    
        # Q Projection
        self.q_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False
        )

        # KV Projection
        self.k_proj = nn.Linear(
            config.d_model,
            self.n_kv_heads *
            self.head_dim,
            bias=False
        )

        # Output Projection
        self.v_proj = nn.Linear(
            config.d_model,
            self.n_kv_heads *
            self.head_dim,
            bias=False
        )

        self.o_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False
        )

        # RoPE Buffer
        cos, sin = (
            precompute_freqs_cis(
                self.head_dim,
                config.max_seq_len
            )
        )

        self.register_buffer(
            "cos",
            cos,
            persistent=False
        )
        self.register_buffer(
            "sin",
            sin,
            persistent=False
        )

    # QKV Projection
    def forward(
        self,
        x,
        kv_cache: LayerKVCache | None = None,
        use_cache=False
    ):

        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(
            B,
            T,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2) # Outcome: (B, n_heads, T, head_dim)

        k = k.view(
            B,
            T,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B,
            T,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        # Apply RoPE
        offset = 0

        if kv_cache is not None:
            offset = kv_cache.key.size(-2)
        
        q = apply_rope(
            q,
            self.cos,
            self.sin,
            offset
        )

        k = apply_rope(
            k,
            self.cos,
            self.sin,
            offset
        )

        # GQA Expension
        repeat_factor = (
            self.n_heads //
            self.n_kv_heads
        )

        # Save Cache
        if kv_cache is not None:

            k = torch.cat(
                [kv_cache.key, k],
                dim=2
            )

            v = torch.cat(
                [kv_cache.value, v],
                dim=2
            )
        
        new_cache = None

        if use_cache:

            new_cache = LayerKVCache(
                key=k.detach(),
                value=v.detach()
            )

        # Expend K and V
        k = k.repeat_interleave(
            repeat_factor,
            dim=1
        )
        v = v.repeat_interleave(
            repeat_factor,
            dim=1
        )
        # Outcome: k (B,8,T,head_dim)
        #          v (B,8,T,head_dim)
        
        
        # Attention Score
        attn = (
            q @ k.transpose(-2, -1)
        ) * self.scale # Outcome: (B,8,T,T)
        
        # Causal Mask
        kv_len = k.size(-2)

        causal_mask = torch.triu(
            torch.ones(
                T,
                kv_len,
                device=x.device
            ),
            diagonal=1 + kv_len - T
        ).bool()

        # Mask
        attn = attn.masked_fill(
            causal_mask,
            float("-inf")
        )

        # Softmax
        attn = F.softmax(
            attn,
            dim=-1
        )

        # Dropout
        attn = F.dropout(
            attn,
            p=0.1,
            training=self.training
        )

        # Attention Output
        y = attn @ v # Outcome: (B,8,T,head_dim)

        # Merge Heads
        y = y.transpose(1, 2)
        
        y = y.contiguous().view(
            B,
            T,
            C
        )

        # Output Projection
        y = self.o_proj(y)

        if use_cache:
            return y, new_cache
        
        return y

# =============== Transformer Block ===============
class TransformerBlock(nn.Module):

    def __init__(
        self,
        config: ModelConfig
    ):
        super().__init__()
    
        # Hidden Dimension
        hidden_dim = int(
        4
        * config.d_model
        * config.ffn_dim_multiplier
    )
        
        # Alignment
        hidden_dim = (
        (hidden_dim +
            config.multiple_of - 1)
        // config.multiple_of
    ) * config.multiple_of
        
        # Modules
        self.attn_norm = RMSNorm(
            config.d_model,
            config.norm_eps
        )
        self.ffn_norm = RMSNorm(
            config.d_model,
            config.norm_eps
        )
    
        self.attn = GQAAttention(
            config
        )
        self.ffn = MoE(
            config.d_model,
            hidden_dim,
            config.n_experts
        )

    # Forward
    def forward(
            self,
            x,
            kv_cache: LayerKVCache | None = None,
            use_cache=False
    ):

        # Attention
        if use_cache:

            attn_out, cache = self.attn(
                self.attn_norm(x),
                kv_cache=kv_cache,
                use_cache=True
            )

        else:

            attn_out = self.attn(
                self.attn_norm(x)
            )

            cache = None

        # Residual
        x = x + attn_out

        # MoE Feedforward
        moe_out, balance_loss = (
            self.ffn(
                self.ffn_norm(x)
            )
        )

        # Residual Connection
        x = x + moe_out

        # Return
        return x, balance_loss, cache

# =============== Transformer Block ===============
class ModernTransformer(nn.Module):

    def __init__(
        self,
        config: ModelConfig
    ):
        super().__init__()

        self.config = config

        # Token Embedding
        self.tok_embeddings = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        # Decoder Stack
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config
                )
                for _ in range(
                    config.n_layers
                )
            ]
        )

        # Final RMSNorm
        self.norm = RMSNorm(
            config.d_model,
            config.norm_eps
        )

        # LM Head
        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )
        self.lm_head.weight = (
            self.tok_embeddings.weight
        ) # Weight Tying

    # Forward
    def forward(
        self,
        input_ids,
        targets=None,
        kv_cache: ModelKVCache | None = None,
        use_cache=False
    ):
        # Embedding
        x = self.tok_embeddings(
            input_ids
        ) # Outcome: (B,T,d_model)

        # Accumulate MoE Loss
        total_balance_loss = 0.0

        new_cache = []

        for i, layer in enumerate(self.layers):

            layer_cache = None

            if kv_cache is not None:
                layer_cache = kv_cache.layers[i]

            x, balance_loss, cache = layer(
                x,
                kv_cache=layer_cache,
                use_cache=use_cache
            )

            total_balance_loss += balance_loss

            new_cache.append(cache)
        
        model_cache = ModelKVCache(
            layers=new_cache
        )
        
        # Final Norm
        x = self.norm(x)

        # Logits
        logits = self.lm_head(x) # Outcome: (B,T,vocab_size)

        # Inference Mode
        if targets is None:

            if use_cache:
                return logits, model_cache
            
            return logits
        
        # Training Loss
        loss = F.cross_entropy(
            logits.view(
                -1,
                logits.size(-1)
            ),
            targets.view(-1),
            ignore_index=0
        )

        # Add MoE Loss
        loss = (
            loss
            +
            0.01 *
            total_balance_loss
        ) # alpha = 0.01

        if use_cache:
            return logits, loss, model_cache

        return logits, loss
    
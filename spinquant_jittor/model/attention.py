"""纯 Jittor LLaMA-3.2 分组查询注意力（GQA + Causal Mask，无 Q/K Norm、无 KV Cache）。"""

import math

import jittor as jt
from jittor import nn

from .configuration import LlamaConfig
from .rotary_embedding import apply_rotary_pos_emb


def repeat_kv(hidden_states: jt.Var, n_rep: int) -> jt.Var:
    """将 KV 头沿组维度重复以匹配 Query 头数（[B, H_kv, T, D] -> [B, H_q, T, D]）。"""
    if n_rep == 1:
        return hidden_states
    bsz, n_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states.unsqueeze(2).expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)


def build_causal_mask(seq_len: int, dtype="float32", attention_mask: jt.Var = None) -> jt.Var:
    """构造严格因果上三角加性掩码 [B or 1, 1, T, T]，支持叠加 2D padding mask。"""
    idx = jt.arange(seq_len)
    future_mask = idx.unsqueeze(0) > idx.unsqueeze(1)
    causal = jt.where(future_mask, jt.array(-1e9, dtype="float32"), jt.array(0.0, dtype="float32"))
    causal = causal.unsqueeze(0).unsqueeze(0)

    if attention_mask is not None:
        pad_mask = (1.0 - attention_mask.float32()).unsqueeze(1).unsqueeze(2) * (-1e9)
        causal = causal + pad_mask

    return causal.cast(dtype)


class LlamaAttention(nn.Module):
    """实现 LLaMA-3.2 自注意力层（32 Query Heads / 8 KV Heads / head_dim=64）。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

    def execute(
        self,
        hidden_states: jt.Var,
        position_embeddings: tuple,
        causal_mask: jt.Var = None,
    ) -> jt.Var:
        """执行无 KV Cache 的全精度自注意力前向计算。"""
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(hidden_states).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(hidden_states).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        attn_weights = jt.matmul(q, k.transpose(0, 1, 3, 2)) * self.scaling
        if causal_mask is not None:
            attn_weights = attn_weights + causal_mask

        attn_probs = nn.softmax(attn_weights.float32(), dim=-1).cast(q.dtype)
        attn_out = jt.matmul(attn_probs, v)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)

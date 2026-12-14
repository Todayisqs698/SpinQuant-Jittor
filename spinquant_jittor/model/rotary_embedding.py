"""纯 Jittor LLaMA-3.2 旋转位置编码（精确支持 llama3 分段频率缩放）。"""

import math

import jittor as jt
import numpy as np
from jittor import nn


def rotate_half(x: jt.Var) -> jt.Var:
    """将张量最后一维前后两半交换并对前半取反。"""
    half = x.shape[-1] // 2
    return jt.concat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(q: jt.Var, k: jt.Var, cos: jt.Var, sin: jt.Var):
    """对 Q、K 张量 [B, H, T, D] 应用旋转位置编码。"""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def compute_llama3_inv_freq(head_dim: int, rope_theta: float, rope_scaling: dict = None) -> np.ndarray:
    """按 HuggingFace _compute_llama3_parameters 精确计算逆频率向量 inv_freq（FP32）。"""
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))

    if rope_scaling and rope_scaling.get("rope_type") == "llama3":
        factor = float(rope_scaling["factor"])
        low_freq_factor = float(rope_scaling["low_freq_factor"])
        high_freq_factor = float(rope_scaling["high_freq_factor"])
        old_ctx = float(rope_scaling["original_max_position_embeddings"])

        low_freq_wavelen = old_ctx / low_freq_factor
        high_freq_wavelen = old_ctx / high_freq_factor
        wavelen = 2.0 * math.pi / inv_freq

        # 低频分量除以 factor，中频分量做线性平滑插值，高频分量保持不变
        inv_freq_llama = np.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed_inv_freq = (1.0 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium_freq = (~(wavelen < high_freq_wavelen)) & (~(wavelen > low_freq_wavelen))
        inv_freq = np.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    return inv_freq.astype(np.float32)


class LlamaRotaryEmbedding(nn.Module):
    """实现 LLaMA-3.2 RoPE（使用非持久化 NumPy 常量避免污染 named_parameters）。"""

    def __init__(self, head_dim: int, rope_theta: float = 500000.0, rope_scaling: dict = None):
        super().__init__()
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self._inv_freq_np = compute_llama3_inv_freq(self.head_dim, self.rope_theta, rope_scaling)

    def execute(self, x: jt.Var, position_ids: jt.Var):
        """根据 position_ids [B, T] 生成 (cos, sin) [B, T, head_dim]。"""
        pos = position_ids.float32().unsqueeze(-1)
        inv_f = jt.array(self._inv_freq_np).unsqueeze(0).unsqueeze(0)
        freqs = pos * inv_f
        emb = jt.concat([freqs, freqs], dim=-1)
        return jt.cos(emb).cast(x.dtype), jt.sin(emb).cast(x.dtype)

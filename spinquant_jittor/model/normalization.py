"""纯 Jittor LLaMA RMSNorm 实现。"""

import jittor as jt
from jittor import nn


class LlamaRMSNorm(nn.Module):
    """在 FP32 下计算均方根归一化并乘以缩放权重，再转回输入精度。"""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = jt.ones((hidden_size,), dtype="float32")
        self.variance_epsilon = float(eps)

    def execute(self, hidden_states: jt.Var) -> jt.Var:
        """执行 RMSNorm 前向计算。"""
        input_dtype = hidden_states.dtype
        x = hidden_states.float32()
        variance = (x * x).mean(dim=-1, keepdims=True)
        x_norm = x * jt.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float32() * x_norm).cast(input_dtype)

"""纯 Jittor LLaMA-3.2 SwiGLU MLP 实现。"""

import jittor as jt
from jittor import nn

from .configuration import LlamaConfig


class LlamaMLP(nn.Module):
    """实现 SwiGLU 前馈网络：down_proj(silu(gate_proj(x)) * up_proj(x))。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def execute(self, x: jt.Var) -> jt.Var:
        """执行 SwiGLU 前向计算。"""
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

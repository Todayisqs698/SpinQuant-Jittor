"""纯 Jittor LLaMA-3.2 配置定义（含 llama3 rope_scaling 与 untie_word_embeddings 支持）。"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LlamaConfig:
    """保存 LLaMA-3.2 架构参数，严格从真实 config.json 读取。"""

    vocab_size: int = 128256
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 64
    hidden_act: str = "silu"
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: Optional[dict] = field(default=None)
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = True

    @classmethod
    def from_json_file(cls, json_path: str) -> "LlamaConfig":
        """从模型目录的 config.json 解析完整配置。"""
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        head_dim = raw.get("head_dim")
        if head_dim is None:
            head_dim = raw["hidden_size"] // raw["num_attention_heads"]
        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(head_dim),
            hidden_act=str(raw.get("hidden_act", "silu")),
            max_position_embeddings=int(raw.get("max_position_embeddings", 131072)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 500000.0)),
            rope_scaling=raw.get("rope_scaling"),
            attention_bias=bool(raw.get("attention_bias", False)),
            mlp_bias=bool(raw.get("mlp_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        )

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "LlamaConfig":
        """从模型目录读取 config.json 并构造配置对象。"""
        return cls.from_json_file(os.path.join(model_dir, "config.json"))

"""纯 Jittor LLaMA-3.2 整网模型实现（DecoderLayer + LlamaModel + LlamaForCausalLM）。"""

import jittor as jt
from jittor import nn

from .attention import LlamaAttention, build_causal_mask
from .configuration import LlamaConfig
from .mlp import LlamaMLP
from .normalization import LlamaRMSNorm
from .rotary_embedding import LlamaRotaryEmbedding


class LlamaDecoderLayer(nn.Module):
    """实现单个 LLaMA-3.2 Transformer 解码层。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = LlamaAttention(config)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def execute(
        self,
        hidden_states: jt.Var,
        position_embeddings: tuple,
        causal_mask: jt.Var = None,
    ) -> jt.Var:
        """执行 Attention 与 MLP 残差块前向计算。"""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings=position_embeddings, causal_mask=causal_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class LlamaModel(nn.Module):
    """实现 LLaMA-3.2 主干网络：Embedding -> 16 x DecoderLayer -> Final RMSNorm。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )

    def execute(
        self,
        input_ids: jt.Var,
        attention_mask: jt.Var = None,
        position_ids: jt.Var = None,
        output_hidden_states: bool = False,
    ) -> dict:
        """执行主干网络前向并可选返回全部隐藏状态。"""
        bsz, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids = jt.arange(seq_len).unsqueeze(0).expand(bsz, seq_len)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        causal_mask = build_causal_mask(seq_len, dtype=hidden_states.dtype, attention_mask=attention_mask)

        all_hidden_states = [hidden_states] if output_hidden_states else None
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                causal_mask=causal_mask,
            )
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states[-1] = hidden_states

        return {
            "last_hidden_state": hidden_states,
            "hidden_states": all_hidden_states,
        }


class LlamaForCausalLM(nn.Module):
    """实现带独立 LM Head 的纯 Jittor LLaMA-3.2 因果语言模型（遵循官方 untie 规范）。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def execute(
        self,
        input_ids: jt.Var,
        attention_mask: jt.Var = None,
        position_ids: jt.Var = None,
        output_hidden_states: bool = False,
    ) -> dict:
        """执行整网前向并输出词表 logits [B, T, vocab_size]。"""
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=output_hidden_states,
        )
        out["logits"] = self.lm_head(out["last_hidden_state"])
        return out

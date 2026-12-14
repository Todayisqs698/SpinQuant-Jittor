"""纯 Jittor 统一可旋转/可量化 LLaMA 模型（支持 W16A4KV4 STE、BF16/FP32 混合精度与梯度检查点）。"""

from typing import Dict, List, Optional, Tuple

import jittor as jt
import jittor.nn as nn

from spinquant_jittor.hadamard import matmul_hadU, random_hadamard_matrix
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise
from spinquant_jittor.rotation_utils import (
    apply_r1_to_linear_weight,
    apply_r2_to_linear_weight,
    fuse_layer_norms,
)


def cross_entropy_causal_lm(logits: jt.Var, labels: jt.Var) -> jt.Var:
    """在 FP32 下计算标准自回归移位交叉熵损失（logits[:, :-1] 预测 labels[:, 1:]）。"""
    shift_logits = logits[:, :-1, :].float32().reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    return nn.cross_entropy_loss(shift_logits, shift_labels)


class QuantizeLinear(nn.Module):
    """对照官方 train_utils/quant_linear.py 与 ActQuantWrapper 封装动态旋转与激活伪量化。"""

    def __init__(
        self,
        base_linear: nn.Linear,
        in_bits: int = 16,
        in_groupsize: int = -1,
        in_sym: bool = False,
        in_clip_ratio: float = 1.0,
        out_bits: int = 16,
        out_groupsize: int = -1,
        out_sym: bool = False,
        out_clip_ratio: float = 1.0,
        online_full_had: bool = False,
    ):
        super().__init__()
        self.weight = base_linear.weight.detach().stop_grad()
        self.bias = base_linear.bias.detach().stop_grad() if base_linear.bias is not None else None
        self.online_full_had = bool(online_full_had)

        self.in_quantizer = ActQuantizer()
        self.in_quantizer.configure(
            bits=in_bits,
            groupsize=in_groupsize,
            sym=in_sym,
            clip_ratio=in_clip_ratio,
        )
        self.out_quantizer = ActQuantizer()
        self.out_quantizer.configure(
            bits=out_bits,
            groupsize=out_groupsize,
            sym=out_sym,
            clip_ratio=out_clip_ratio,
        )

    def execute(
        self,
        x: jt.Var,
        R1: Optional[jt.Var] = None,
        R2: Optional[jt.Var] = None,
        transpose: bool = False,
        quant_enabled: bool = True,
    ) -> jt.Var:
        """依次执行在线 Hadamard、输入激活量化、动态 R1/R2 权重旋转、线性投影与输出量化。"""
        act = x
        if self.online_full_had:
            act = matmul_hadU(act.float32()).cast(x.dtype)

        if quant_enabled and self.in_quantizer.bits < 16:
            self.in_quantizer.find_params(act)
            act = self.in_quantizer.quantize(act)
            self.in_quantizer.free()

        w = self.weight
        if R1 is not None:
            # 动态权重旋转在 FP32 下计算以保证 R1/R2 梯度精度，再转回激活 dtype
            w = apply_r1_to_linear_weight(w, R1, transpose=transpose)
            if R2 is not None:
                w = apply_r2_to_linear_weight(w, R2, transpose=transpose)
            w = w.cast(act.dtype)

        out = nn.linear(act, w, self.bias)

        if quant_enabled and self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(out)
            out = self.out_quantizer.quantize(out)
            self.out_quantizer.free()

        return out


class SpinQuantDecoderLayer(nn.Module):
    """封装单层可旋转/可量化 LLaMA DecoderLayer，支持 W16A4KV4 与在线 R3/R4 Hadamard。"""

    def __init__(
        self,
        base_layer,
        a_bits: int = 4,
        k_bits: int = 4,
        v_bits: int = 4,
        a_clip_ratio: float = 1.0,
        k_clip_ratio: float = 1.0,
        v_clip_ratio: float = 1.0,
        enable_r3_had: bool = True,
        enable_r4_had: bool = True,
    ):
        super().__init__()
        self.input_layernorm = base_layer.input_layernorm
        self.post_attention_layernorm = base_layer.post_attention_layernorm
        self.input_layernorm.weight.stop_grad()
        self.post_attention_layernorm.weight.stop_grad()

        attn = base_layer.self_attn
        self.hidden_size = attn.hidden_size
        self.num_heads = attn.num_heads
        self.num_kv_heads = attn.num_kv_heads
        self.head_dim = attn.head_dim
        self.num_kv_groups = attn.num_kv_groups
        self.scaling = attn.scaling
        self.enable_r3_had = bool(enable_r3_had)
        self.enable_r4_had = bool(enable_r4_had)

        # 按官方 train_utils/main.py::prepare_model 精确配置各投影量化粒度
        self.q_proj = QuantizeLinear(attn.q_proj, in_bits=a_bits, in_groupsize=-1, in_sym=False, in_clip_ratio=a_clip_ratio)
        self.k_proj = QuantizeLinear(attn.k_proj, in_bits=a_bits, in_groupsize=-1, in_sym=False, in_clip_ratio=a_clip_ratio)
        self.v_proj = QuantizeLinear(
            attn.v_proj,
            in_bits=a_bits,
            in_groupsize=-1,
            in_sym=False,
            in_clip_ratio=a_clip_ratio,
            out_bits=v_bits,
            out_groupsize=self.head_dim,
            out_sym=False,
            out_clip_ratio=v_clip_ratio,
        )
        self.o_proj = QuantizeLinear(
            attn.o_proj,
            in_bits=a_bits,
            in_groupsize=self.head_dim,
            in_sym=False,
            in_clip_ratio=a_clip_ratio,
        )

        mlp = base_layer.mlp
        self.gate_proj = QuantizeLinear(mlp.gate_proj, in_bits=a_bits, in_groupsize=-1, in_sym=False, in_clip_ratio=a_clip_ratio)
        self.up_proj = QuantizeLinear(mlp.up_proj, in_bits=a_bits, in_groupsize=-1, in_sym=False, in_clip_ratio=a_clip_ratio)
        self.down_proj = QuantizeLinear(
            mlp.down_proj,
            in_bits=a_bits,
            in_groupsize=-1,
            in_sym=False,
            in_clip_ratio=a_clip_ratio,
            online_full_had=self.enable_r4_had,
        )

        # K-Cache 量化器（适配 head_dim=64，groupsize=-1 配合 quantize_kv_headwise）
        self.k_quantizer = ActQuantizer()
        self.k_quantizer.configure(bits=k_bits, groupsize=-1, sym=False, clip_ratio=k_clip_ratio)

    def execute(
        self,
        hidden_states: jt.Var,
        cos: jt.Var,
        sin: jt.Var,
        causal_mask: jt.Var,
        R1: jt.Var,
        R2: jt.Var,
        quant_enabled: bool = True,
    ) -> jt.Var:
        """执行单层 Attention + MLP 动态旋转与 W16A4KV4 伪量化前向。"""
        bsz, seq_len, _ = hidden_states.shape

        # 1. Self-Attention
        residual = hidden_states
        hn = self.input_layernorm(hidden_states)

        q = self.q_proj(hn, R1=R1, quant_enabled=quant_enabled)
        k = self.k_proj(hn, R1=R1, quant_enabled=quant_enabled)
        v = self.v_proj(hn, R1=R1, R2=R2, transpose=False, quant_enabled=quant_enabled)

        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.enable_r3_had:
            q = matmul_hadU(q.float32()).cast(q.dtype)
            k = matmul_hadU(k.float32()).cast(k.dtype)

        if quant_enabled and self.k_quantizer.bits < 16:
            k = quantize_kv_headwise(k, self.k_quantizer, head_dim=self.head_dim)

        k_rep = repeat_kv(k, self.num_kv_groups)
        v_rep = repeat_kv(v, self.num_kv_groups)

        scores = jt.matmul(q, k_rep.transpose(0, 1, 3, 2)) * self.scaling + causal_mask
        probs = nn.softmax(scores.float32(), dim=-1).cast(q.dtype)
        attn_out = jt.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
        hidden_states = residual + self.o_proj(attn_out, R1=R1, R2=R2, transpose=True, quant_enabled=quant_enabled)

        # 2. SwiGLU MLP
        residual = hidden_states
        hn = self.post_attention_layernorm(hidden_states)
        inter = nn.silu(self.gate_proj(hn, R1=R1, quant_enabled=quant_enabled)) * self.up_proj(
            hn, R1=R1, quant_enabled=quant_enabled
        )
        hidden_states = residual + self.down_proj(inter, R1=R1, transpose=True, quant_enabled=quant_enabled)
        return hidden_states


class SpinQuantLlamaForCausalLM(nn.Module):
    """统一纯 Jittor SpinQuant LLaMA 模型：支持 BF16 计算、FP32 可训练 R1/R2 与显式逐层梯度检查点。"""

    def __init__(
        self,
        base_model,
        compute_dtype: str = "bfloat16",
        a_bits: int = 4,
        k_bits: int = 4,
        v_bits: int = 4,
        enable_r3_had: bool = True,
        enable_r4_had: bool = True,
        gradient_checkpointing: bool = True,
        init_seed: int = 42,
        do_fuse_norms: bool = True,
    ):
        super().__init__()
        self.config = base_model.config
        self.compute_dtype = str(compute_dtype)
        self.enable_r3_had = bool(enable_r3_had)
        self.enable_r4_had = bool(enable_r4_had)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        # 1. 按官方流程先做 Norm 融合（含 embedding centering）与可选 down_proj R4 Hadamard 折叠
        if do_fuse_norms:
            fuse_layer_norms(base_model, do_center_embeddings=True)

        if self.enable_r4_had:
            for layer in base_model.model.layers:
                dw = layer.mlp.down_proj.weight
                dw.assign(matmul_hadU(dw.float32()).cast(dw.dtype))

        # 2. 将全部基座权重转换到 compute_dtype 并彻底冻结
        for p in base_model.parameters():
            p.assign(p.cast(self.compute_dtype))
            p.stop_grad()

        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb
        self.norm = base_model.model.norm
        self.lm_head = base_model.lm_head

        self.layers = nn.ModuleList(
            [
                SpinQuantDecoderLayer(
                    layer,
                    a_bits=a_bits,
                    k_bits=k_bits,
                    v_bits=v_bits,
                    enable_r3_had=self.enable_r3_had,
                    enable_r4_had=self.enable_r4_had,
                )
                for layer in base_model.model.layers
            ]
        )

        # 3. 初始化 17 个 FP32 可训练旋转矩阵（R1 + 16 层 R2），遵循官方 random_hadamard_matrix
        self.R1 = random_hadamard_matrix(self.config.hidden_size, seed=init_seed, dtype="float32")
        self.R1.requires_grad = True

        head_dim = self.config.hidden_size // self.config.num_attention_heads
        self.R2_list: List[jt.Var] = []
        for idx in range(self.config.num_hidden_layers):
            r2 = random_hadamard_matrix(head_dim, seed=init_seed + 1 + idx, dtype="float32")
            r2.requires_grad = True
            self.R2_list.append(r2)

    def trainable_rotation_params(self) -> List[jt.Var]:
        """返回全部 17 个 FP32 可训练旋转参数列表 [R1, R2_0, ..., R2_{L-1}]。"""
        return [self.R1] + self.R2_list

    def execute(
        self,
        input_ids: jt.Var,
        attention_mask: Optional[jt.Var] = None,
        quant_enabled: bool = True,
    ) -> jt.Var:
        """执行完整动态旋转与 W16A4KV4 伪量化前向，返回词表 logits [B, T, V]。"""
        bsz, seq_len = input_ids.shape
        h = self.embed_tokens(input_ids)
        # 官方 modeling_llama_quant.py L1092: inputs_embeds @ R1（FP32 旋转后转回 compute_dtype）
        h = jt.matmul(h.float32(), self.R1.float32()).cast(self.compute_dtype)

        position_ids = jt.arange(seq_len, dtype="int32").unsqueeze(0).expand(bsz, seq_len)
        cos, sin = self.rotary_emb(h, position_ids)
        cos = cos.cast(self.compute_dtype)
        sin = sin.cast(self.compute_dtype)
        causal_mask = build_causal_mask(seq_len, dtype=self.compute_dtype, attention_mask=attention_mask)

        for idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin, causal_mask, self.R1, self.R2_list[idx], quant_enabled=quant_enabled)

        h = self.norm(h)
        # 官方 modeling_llama_quant.py L1384: hidden_states @ R1.T 后送入未量化的 lm_head
        h = jt.matmul(h.float32(), self.R1.float32().transpose(0, 1)).cast(self.compute_dtype)
        return self.lm_head(h)

    def forward_and_backward_checkpointed(
        self,
        input_ids: jt.Var,
        labels: Optional[jt.Var] = None,
        attention_mask: Optional[jt.Var] = None,
        quant_enabled: bool = True,
    ) -> Tuple[float, List[jt.Var]]:
        """执行显式逐层同步梯度检查点前向与反向，每层即时释放计算图以严格控制 Jittor 峰值显存。"""
        if labels is None:
            labels = input_ids
        bsz, seq_len = input_ids.shape
        position_ids = jt.arange(seq_len, dtype="int32").unsqueeze(0).expand(bsz, seq_len)

        # 阶段 1：无梯度逐层前向，仅保存 17 个层边界隐藏状态 [h_0, ..., h_L]
        saved_h: List[jt.Var] = []
        with jt.no_grad():
            emb_raw = self.embed_tokens(input_ids).detach().stop_grad()
            emb_raw.sync()
            h = jt.matmul(emb_raw.float32(), self.R1.detach().float32()).cast(self.compute_dtype)
            h = h.detach().stop_grad()
            h.sync()
            saved_h.append(h)

            cos, sin = self.rotary_emb(h, position_ids)
            cos = cos.cast(self.compute_dtype).detach().stop_grad()
            sin = sin.cast(self.compute_dtype).detach().stop_grad()
            causal_mask = build_causal_mask(seq_len, dtype=self.compute_dtype, attention_mask=attention_mask).detach().stop_grad()
            jt.sync([cos, sin, causal_mask])

            for idx, layer in enumerate(self.layers):
                h = layer(
                    h,
                    cos,
                    sin,
                    causal_mask,
                    self.R1.detach(),
                    self.R2_list[idx].detach(),
                    quant_enabled=quant_enabled,
                )
                h = h.detach().stop_grad()
                h.sync()
                saved_h.append(h)

        # 阶段 2：仅对尾部 (norm -> R1^T -> lm_head -> CE loss) 反传
        h_last = saved_h[-1].copy()
        h_last.requires_grad = True
        r1_tail = self.R1.detach().copy()
        r1_tail.requires_grad = True

        h_norm = self.norm(h_last)
        h_unrot = jt.matmul(h_norm.float32(), r1_tail.transpose(0, 1)).cast(self.compute_dtype)
        logits = self.lm_head(h_unrot)
        loss = cross_entropy_causal_lm(logits, labels)
        dh, acc_dr1 = jt.grad(loss, [h_last, r1_tail])
        loss_val = float(loss.item())
        dh = dh.detach().stop_grad()
        acc_dr1 = acc_dr1.float32().detach().stop_grad()
        jt.sync([dh, acc_dr1])
        del h_last, r1_tail, h_norm, h_unrot, logits, loss

        # 阶段 3：逐层逆序重算单层并即时同步/释放，峰值显存恒定为单层图大小
        num_layers = len(self.layers)
        grads_r2: List[Optional[jt.Var]] = [None] * num_layers
        for idx in range(num_layers - 1, -1, -1):
            h_in = saved_h[idx].copy()
            h_in.requires_grad = True
            r1_i = self.R1.detach().copy()
            r1_i.requires_grad = True
            r2_i = self.R2_list[idx].detach().copy()
            r2_i.requires_grad = True

            out_i = self.layers[idx](h_in, cos, sin, causal_mask, r1_i, r2_i, quant_enabled=quant_enabled)
            vjp = (out_i.float32() * dh.float32()).sum()
            dh_prev, dr1_i, dr2_i = jt.grad(vjp, [h_in, r1_i, r2_i])

            dh = dh_prev.cast(self.compute_dtype).detach().stop_grad()
            acc_dr1 = (acc_dr1 + dr1_i.float32()).detach().stop_grad()
            gr2 = dr2_i.float32().detach().stop_grad()
            jt.sync([dh, acc_dr1, gr2])
            grads_r2[idx] = gr2
            del h_in, r1_i, r2_i, out_i, vjp, dh_prev, dr1_i, dr2_i

        # 阶段 4：对头部 (embed_tokens @ R1) 反传并汇总到 acc_dr1
        r1_head = self.R1.detach().copy()
        r1_head.requires_grad = True
        h_head = jt.matmul(emb_raw.float32(), r1_head)
        dr1_head = jt.grad((h_head * dh.float32()).sum(), r1_head)
        acc_dr1 = (acc_dr1 + dr1_head.float32()).detach().stop_grad()
        acc_dr1.sync()
        del emb_raw, saved_h, cos, sin, causal_mask, dh, r1_head, h_head, dr1_head

        return loss_val, [acc_dr1] + grads_r2

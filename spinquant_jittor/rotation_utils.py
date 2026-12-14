"""纯 Jittor Norm 融合、权重旋转折叠与动态旋转线性变换工具（严格对照官方 SpinQuant）。"""

from typing import Iterable, List, Optional

import jittor as jt
import jittor.nn as nn

from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb


def center_embeddings(model) -> None:
    """按官方 fuse_norm_utils.py 在 FP64 下对词嵌入权重按行去均值。"""
    emb_w = model.model.embed_tokens.weight
    orig_dtype = emb_w.dtype
    w64 = emb_w.cast("float64")
    w64 = w64 - w64.mean(dim=-1, keepdims=True)
    emb_w.assign(w64.cast(orig_dtype))


def fuse_ln_linear(layernorm, linear_layers: Iterable) -> None:
    """在 FP64 下将 RMSNorm 缩放权重吸收到相邻线性层输入维度，并置 Norm 权重为全 1。"""
    ln_w = layernorm.weight.cast("float64")
    for lin in linear_layers:
        orig_dtype = lin.weight.dtype
        w64 = lin.weight.cast("float64") * ln_w.unsqueeze(0)
        lin.weight.assign(w64.cast(orig_dtype))
    layernorm.weight.assign(jt.ones_like(layernorm.weight))


def fuse_layer_norms(model, do_center_embeddings: bool = True) -> None:
    """对纯 Jittor LLaMA 模型执行与官方 fuse_norm_utils.py 一致的完整 Norm 融合。"""
    if do_center_embeddings:
        center_embeddings(model)

    for layer in model.model.layers:
        fuse_ln_linear(
            layer.post_attention_layernorm,
            [layer.mlp.up_proj, layer.mlp.gate_proj],
        )
        fuse_ln_linear(
            layer.input_layernorm,
            [
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            ],
        )

    fuse_ln_linear(model.model.norm, [model.lm_head])


def apply_r1_to_linear_weight(
    weight: jt.Var,
    R1: jt.Var,
    transpose: bool = False,
) -> jt.Var:
    """在 FP32 GPU 精度下对线性层权重施加 R1 旋转：输入侧 W @ R1 或输出侧 R1^T @ W。"""
    orig_dtype = weight.dtype
    w32 = weight.cast("float32")
    r1_32 = R1.cast("float32")
    if not transpose:
        out = jt.matmul(w32, r1_32)
    else:
        out = jt.matmul(r1_32.transpose(0, 1), w32)
    return out.cast(orig_dtype)


def apply_r2_to_linear_weight(
    weight: jt.Var,
    R2: jt.Var,
    transpose: bool = False,
) -> jt.Var:
    """在 FP32 GPU 精度下对 v_proj(transpose=False) 或 o_proj(transpose=True) 施加逐头 R2 旋转。"""
    orig_dtype = weight.dtype
    had_dim = int(R2.shape[0])
    r2_32 = R2.cast("float32")
    if transpose:
        # o_proj 权重形状 (hidden, num_heads * head_dim)，对输入维逐头右乘 R2
        init_shape = tuple(weight.shape)
        temp = weight.cast("float32").reshape(-1, init_shape[-1] // had_dim, had_dim)
        temp = jt.matmul(temp, r2_32)
        out = temp.reshape(init_shape)
    else:
        # v_proj 权重形状 (num_kv_heads * head_dim, hidden)，转置后对输出维逐头右乘 R2 再转置回
        w_t = weight.transpose(0, 1)
        t_shape = tuple(w_t.shape)
        temp = w_t.cast("float32").reshape(-1, t_shape[-1] // had_dim, had_dim)
        temp = jt.matmul(temp, r2_32)
        out = temp.reshape(t_shape).transpose(0, 1)
    return out.cast(orig_dtype)


def rotate_model_weights(
    model,
    R1: jt.Var,
    R2_list: Optional[List[jt.Var]] = None,
) -> None:
    """将 R1 与逐层 R2 离线折叠进 LLaMA 模型权重（与官方 eval_utils/rotation_utils.py 一致）。"""
    # 1. 旋转词嵌入与 LM Head
    emb_w = model.model.embed_tokens.weight
    emb_w.assign(apply_r1_to_linear_weight(emb_w, R1, transpose=False))

    head_w = model.lm_head.weight
    head_w.assign(apply_r1_to_linear_weight(head_w, R1, transpose=False))

    # 2. 逐层旋转 Attention 与 MLP 权重
    for idx, layer in enumerate(model.model.layers):
        for proj in [
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.mlp.up_proj,
            layer.mlp.gate_proj,
        ]:
            proj.weight.assign(apply_r1_to_linear_weight(proj.weight, R1, transpose=False))

        for proj in [layer.self_attn.o_proj, layer.mlp.down_proj]:
            proj.weight.assign(apply_r1_to_linear_weight(proj.weight, R1, transpose=True))

        if R2_list is not None:
            r2 = R2_list[idx]
            layer.self_attn.v_proj.weight.assign(
                apply_r2_to_linear_weight(layer.self_attn.v_proj.weight, r2, transpose=False)
            )
            layer.self_attn.o_proj.weight.assign(
                apply_r2_to_linear_weight(layer.self_attn.o_proj.weight, r2, transpose=True)
            )


def forward_with_dynamic_rotations(
    model,
    input_ids: jt.Var,
    R1: jt.Var,
    R2_list: List[jt.Var],
    attention_mask: Optional[jt.Var] = None,
    enable_r3_had: bool = False,
    enable_r4_had: bool = False,
) -> jt.Var:
    """对照官方 train_utils/quant_linear.py 执行动态 R1/R2 权重旋转前向（不修改原权重）。"""
    bsz, seq_len = input_ids.shape
    h = model.model.embed_tokens(input_ids)
    orig_dtype = h.dtype
    # 官方 modeling_llama_quant.py L1092: inputs_embeds @ R1（使用 FP32 规避 sm_89 cublasGemmEx FP64 限制）
    h = jt.matmul(h.cast("float32"), R1.cast("float32")).cast(orig_dtype)

    position_ids = jt.arange(seq_len, dtype="int32").unsqueeze(0).expand(bsz, seq_len)
    cos, sin = model.model.rotary_emb(h, position_ids)
    causal_mask = build_causal_mask(seq_len, dtype=orig_dtype, attention_mask=attention_mask)

    for idx, layer in enumerate(model.model.layers):
        r2 = R2_list[idx]
        # Self-Attention
        residual = h
        hn = layer.input_layernorm(h)
        attn = layer.self_attn

        wq = apply_r1_to_linear_weight(attn.q_proj.weight, R1, transpose=False)
        wk = apply_r1_to_linear_weight(attn.k_proj.weight, R1, transpose=False)
        wv = apply_r1_to_linear_weight(attn.v_proj.weight, R1, transpose=False)
        wv = apply_r2_to_linear_weight(wv, r2, transpose=False)
        wo = apply_r1_to_linear_weight(attn.o_proj.weight, R1, transpose=True)
        wo = apply_r2_to_linear_weight(wo, r2, transpose=True)

        q = nn.linear(hn, wq).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
        k = nn.linear(hn, wk).reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        v = nn.linear(hn, wv).reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if enable_r3_had:
            q = matmul_hadU(q)
            k = matmul_hadU(k)

        k = repeat_kv(k, attn.num_kv_groups)
        v = repeat_kv(v, attn.num_kv_groups)

        scores = jt.matmul(q, k.transpose(0, 1, 3, 2)) * attn.scaling + causal_mask
        probs = nn.softmax(scores.float32(), dim=-1).cast(q.dtype)
        attn_out = jt.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, attn.hidden_size)
        h = residual + nn.linear(attn_out, wo)

        # MLP
        residual = h
        hn = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        w_gate = apply_r1_to_linear_weight(mlp.gate_proj.weight, R1, transpose=False)
        w_up = apply_r1_to_linear_weight(mlp.up_proj.weight, R1, transpose=False)
        w_down = apply_r1_to_linear_weight(mlp.down_proj.weight, R1, transpose=True)

        inter = nn.silu(nn.linear(hn, w_gate)) * nn.linear(hn, w_up)
        if enable_r4_had:
            inter = matmul_hadU(inter)
            w_down = matmul_hadU(w_down.cast("float32")).cast(w_down.dtype)
        h = residual + nn.linear(inter, w_down)

    h = model.model.norm(h)
    # 官方 modeling_llama_quant.py L1384: hidden_states @ R1.T 后再送入未旋转 lm_head
    h = jt.matmul(h.cast("float32"), R1.cast("float32").transpose(0, 1)).cast(orig_dtype)
    return model.lm_head(h)

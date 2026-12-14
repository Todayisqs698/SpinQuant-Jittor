"""纯 Jittor Zero-shot 多选推理评测引擎（零 PyTorch 依赖，对齐 lm-eval 0.4.8 协议）。"""

import math
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

import jittor as jt
import jittor.nn as jnn
import numpy as np

from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise


def query_nvidia_smi_vram_mib() -> Optional[float]:
    """查询当前 GPU 整卡显存占用（MiB），不可用时返回 None。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _update_peak_vram(current_peak: Optional[float]) -> Optional[float]:
    """采样当前显存并更新峰值记录。"""
    val = query_nvidia_smi_vram_mib()
    if val is None:
        return current_peak
    if current_peak is None:
        return round(val, 1)
    return round(max(current_peak, val), 1)


def encode_pair_lm_eval(
    tokenizer,
    context: str,
    continuation: str,
    add_bos_token: bool = False,
) -> Tuple[List[int], List[int]]:
    """复刻 lm-eval 0.4.8 HFLM._encode_pair 边界拼接与分词规则。"""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]

    whole_enc = tokenizer.encode(context + continuation, add_special_tokens=add_bos_token)
    context_enc = tokenizer.encode(context, add_special_tokens=add_bos_token)
    context_enc_len = len(context_enc)
    continuation_enc = whole_enc[context_enc_len:]
    return context_enc, continuation_enc


def _quant_act_jt(x: jt.Var, q: ActQuantizer) -> jt.Var:
    """执行单步激活或 KV 伪量化并释放临时缓存。"""
    if q.bits >= 16:
        return x
    q.find_params(x)
    out = q.quantize(x)
    q.free()
    return out


def _forward_logits_jittor(
    model: LlamaForCausalLM,
    input_ids_np: np.ndarray,
    a_bits: int = 16,
    kv_bits: int = 16,
    enable_r3_had: bool = False,
    enable_r4_had: bool = False,
) -> jt.Var:
    """执行纯 Jittor 批量因果前向并返回 FP32 logits（右 padding 在因果掩码下不影响有效前缀）。"""
    bsz, seq_len = input_ids_np.shape
    ids_jt = jt.array(input_ids_np.astype(np.int32))
    h = model.model.embed_tokens(ids_jt)
    pos_ids = jt.arange(seq_len, dtype="int32").unsqueeze(0).broadcast([bsz, seq_len])
    cos, sin = model.model.rotary_emb(h, pos_ids)
    causal_mask = build_causal_mask(seq_len, dtype="float32")

    quant_active = (a_bits < 16) or (kv_bits < 16)
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    if quant_active:
        q_act_token = ActQuantizer()
        q_act_token.configure(bits=a_bits, groupsize=-1, sym=False, clip_ratio=1.0)
        q_o_head = ActQuantizer()
        q_o_head.configure(bits=a_bits, groupsize=head_dim, sym=False, clip_ratio=1.0)
        q_v_head = ActQuantizer()
        q_v_head.configure(bits=kv_bits, groupsize=head_dim, sym=False, clip_ratio=1.0)
        q_k_head = ActQuantizer()
        q_k_head.configure(bits=kv_bits, groupsize=-1, sym=False, clip_ratio=1.0)
    else:
        q_act_token = q_o_head = q_v_head = q_k_head = None

    for layer in model.model.layers:
        residual = h
        hn = layer.input_layernorm(h)
        attn = layer.self_attn

        if quant_active:
            hn_q = _quant_act_jt(hn, q_act_token)
            q = attn.q_proj(hn_q).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
            k = attn.k_proj(hn_q).reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            v_raw = attn.v_proj(hn_q)
            v_q = _quant_act_jt(v_raw, q_v_head)
            v = v_q.reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        else:
            q = attn.q_proj(hn).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
            k = attn.k_proj(hn).reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            v = attn.v_proj(hn).reshape(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if enable_r3_had:
            q = matmul_hadU(q)
            k = matmul_hadU(k)
        if kv_bits < 16:
            k = quantize_kv_headwise(k, q_k_head, head_dim=head_dim)

        k_rep = repeat_kv(k, attn.num_kv_groups)
        v_rep = repeat_kv(v, attn.num_kv_groups)
        scores = jt.matmul(q, k_rep.transpose(0, 1, 3, 2)) * attn.scaling + causal_mask
        probs = jnn.softmax(scores.float32(), dim=-1)
        attn_out = jt.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(bsz, seq_len, attn.hidden_size)
        if quant_active:
            attn_out = _quant_act_jt(attn_out, q_o_head)
        h = residual + attn.o_proj(attn_out)

        residual = h
        hn2 = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        if quant_active:
            hn2_q = _quant_act_jt(hn2, q_act_token)
            inter = jnn.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q)
        else:
            inter = jnn.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2)
        if enable_r4_had:
            inter = matmul_hadU(inter)
        if quant_active:
            inter = _quant_act_jt(inter, q_act_token)
        h = residual + mlp.down_proj(inter)

    h = model.model.norm(h)
    return model.lm_head(h).float32()


def score_loglikelihood_requests_jittor(
    model: LlamaForCausalLM,
    encoded_requests: Sequence[Tuple[List[int], List[int]]],
    pad_token_id: int,
    max_length: int = 2048,
    batch_size: int = 16,
    a_bits: int = 16,
    kv_bits: int = 16,
    enable_r3_had: bool = False,
    enable_r4_had: bool = False,
) -> Tuple[List[Tuple[float, bool]], Dict[str, object]]:
    """按长度分桶批量计算纯 Jittor 条件对数似然与贪心命中标记，对齐 lm-eval _loglikelihood_tokens。"""
    n_req = len(encoded_requests)
    prepared = []
    for idx, (ctx_enc, cont_enc) in enumerate(encoded_requests):
        if len(cont_enc) == 0:
            raise ValueError(f"第 {idx} 条请求的 continuation_enc 为空，无法计算 log-likelihood。")
        # 对齐 lm-eval 0.4.8: inp = (ctx_enc + cont_enc)[-(max_length + 1):][:-1]
        full_seq = (ctx_enc + cont_enc)[-(max_length + 1) :]
        inp = full_seq[:-1]
        inplen = len(inp)
        contlen = len(cont_enc)
        prepared.append((idx, inp, cont_enc, inplen, contlen))

    # 按输入长度降序排列以最小化批内右 padding 浪费
    prepared.sort(key=lambda item: (-item[3], item[0]))

    results: List[Optional[Tuple[float, bool]]] = [None] * n_req
    peak_vram_mib: Optional[float] = None
    t0 = time.perf_counter()

    with jt.no_grad():
        num_batches = (n_req + batch_size - 1) // batch_size
        for b_idx in range(num_batches):
            chunk = prepared[b_idx * batch_size : (b_idx + 1) * batch_size]
            cur_bsz = len(chunk)
            max_inp_len = max(item[3] for item in chunk)
            batch_ids = np.full((cur_bsz, max_inp_len), pad_token_id, dtype=np.int32)
            for row_i, (_, inp, _, inplen, _) in enumerate(chunk):
                batch_ids[row_i, :inplen] = inp

            logits = _forward_logits_jittor(
                model,
                input_ids_np=batch_ids,
                a_bits=a_bits,
                kv_bits=kv_bits,
                enable_r3_had=enable_r3_had,
                enable_r4_had=enable_r4_had,
            )
            log_probs = jnn.log_softmax(logits, dim=-1)

            for row_i, (orig_idx, _, cont_enc, inplen, contlen) in enumerate(chunk):
                start_pos = inplen - contlen
                # 切片取出 continuation 对应的预测 log_probs: [contlen, vocab]
                slice_lp = log_probs[row_i, start_pos:inplen, :]
                target_jt = jt.array(np.asarray(cont_enc, dtype=np.int32))
                row_idx = jt.arange(contlen, dtype="int32")
                selected_lp = slice_lp[row_idx, target_jt]
                ll_val = float(jt.sum(selected_lp).item())
                argmax_ids = jt.argmax(slice_lp, dim=-1)[0].numpy()
                is_greedy = bool(np.array_equal(argmax_ids, np.asarray(cont_enc, dtype=argmax_ids.dtype)))
                results[orig_idx] = (ll_val, is_greedy)

            if b_idx == 0 or (b_idx + 1) % 20 == 0 or (b_idx + 1) == num_batches:
                peak_vram_mib = _update_peak_vram(peak_vram_mib)

    elapsed = time.perf_counter() - t0
    stats = {
        "num_requests": n_req,
        "batch_size": batch_size,
        "elapsed_sec": round(elapsed, 3),
        "req_per_sec": round(n_req / max(elapsed, 1e-6), 2),
        "peak_memory_mib": peak_vram_mib,
        "peak_memory_source": "nvidia-smi" if peak_vram_mib is not None else None,
    }
    return [r for r in results if r is not None], stats

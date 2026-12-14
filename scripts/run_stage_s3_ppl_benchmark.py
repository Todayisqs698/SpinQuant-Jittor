"""Stage S3-C 主评测脚本：在 Stage S0 锁定 WikiText-2 完整测试集（512/512）上完成六组 W4A4KV4 对照评测。"""

import argparse
import importlib.machinery
import json
import math
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import jittor as jt
import jittor.nn as jnn
import torch
import torch.nn as tnn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def _pt_fwht_butterfly(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """实现与 fast_hadamard_transform 等价的纯 PyTorch 蝶形 FWHT。"""
    orig_shape = x.shape
    n = orig_shape[-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, n)
        h *= 2
    return (y * scale).reshape(orig_shape)


def pt_matmul_hadU(x: torch.Tensor) -> torch.Tensor:
    """对 PyTorch 张量最后一维施加归一化 Hadamard 变换。"""
    return _pt_fwht_butterfly(x, 1.0 / math.sqrt(float(x.shape[-1])))


if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = _pt_fwht_butterfly
        sys.modules["fast_hadamard_transform"] = _shim

from eval_utils.gptq_utils import GPTQ as PtGPTQ
from utils.fuse_norm_utils import fuse_layer_norms as pt_fuse_layer_norms
from utils.quant_utils import ActQuantizer as PtActQuantizer
from utils.quant_utils import WeightQuantizer as PtWeightQuantizer

from spinquant_jittor.data_blocks import compute_file_sha256
from spinquant_jittor.gptq import gptq_quantize_model, rtn_quantize_model
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1

TEST_TOKENS_PATH = PROJECT_ROOT / "data" / "wikitext2_test_full_llama32_ids.npy"
CALIB_BLOCKS_PATH = PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"


def _quant_act_jt(x: jt.Var, q: ActQuantizer) -> jt.Var:
    """执行单步 Jittor 激活/KV 伪量化并释放临时缓存。"""
    if q.bits >= 16:
        return x
    q.find_params(x)
    out = q.quantize(x)
    q.free()
    return out


def query_nvidia_smi_vram_mib() -> Optional[float]:
    """通过 nvidia-smi 查询当前 GPU 显存占用（MiB），不可用时返回 None。"""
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


def eval_w4a4kv4_ppl_jittor(
    model: LlamaForCausalLM,
    token_ids: np.ndarray,
    enable_r3_had: bool,
    enable_r4_had: bool,
    seq_len: int = 512,
    stride: int = 512,
) -> Dict[str, object]:
    """按 Stage S0 严格一致的 512/512 协议评测纯 Jittor W4A4KV4 全量 WikiText-2 test PPL。"""
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    q_act_token = ActQuantizer()
    q_act_token.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_act_head = ActQuantizer()
    q_act_head.configure(bits=4, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = ActQuantizer()
    q_k_head.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)

    total_len = int(token_ids.shape[0])
    total_nll = 0.0
    total_tokens = 0
    num_chunks = 0
    peak_vram_mib: Optional[float] = None
    t0 = time.perf_counter()

    with jt.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue

            ids_jt = jt.array(chunk.reshape(1, cur_len).astype(np.int32))
            h = model.model.embed_tokens(ids_jt)
            pos_ids = jt.arange(cur_len, dtype="int32").unsqueeze(0)
            cos, sin = model.model.rotary_emb(h, pos_ids)
            causal_mask = build_causal_mask(cur_len, dtype="float32")

            for layer in model.model.layers:
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn

                hn_q = _quant_act_jt(hn, q_act_token)
                q = attn.q_proj(hn_q).reshape(1, cur_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
                k = attn.k_proj(hn_q).reshape(1, cur_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
                v_raw = attn.v_proj(hn_q)
                v_q = _quant_act_jt(v_raw, q_act_head)
                v = v_q.reshape(1, cur_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if enable_r3_had:
                    q = matmul_hadU(q)
                    k = matmul_hadU(k)
                k = quantize_kv_headwise(k, q_k_head, head_dim=head_dim)

                k_rep = repeat_kv(k, attn.num_kv_groups)
                v_rep = repeat_kv(v, attn.num_kv_groups)
                scores = jt.matmul(q, k_rep.transpose(0, 1, 3, 2)) * attn.scaling + causal_mask
                probs = jnn.softmax(scores.float32(), dim=-1)
                attn_out = jt.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(1, cur_len, attn.hidden_size)
                attn_out_q = _quant_act_jt(attn_out, q_act_head)
                h = residual + attn.o_proj(attn_out_q)

                residual = h
                hn2 = layer.post_attention_layernorm(h)
                hn2_q = _quant_act_jt(hn2, q_act_token)
                mlp = layer.mlp
                inter = jnn.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q)
                if enable_r4_had:
                    inter = matmul_hadU(inter)
                inter_q = _quant_act_jt(inter, q_act_token)
                h = residual + mlp.down_proj(inter_q)

            h = model.model.norm(h)
            logits = model.lm_head(h)  # lm_head 不量化
            shift_logits = logits[0, :-1, :].float32()
            shift_labels = ids_jt[0, 1:]
            chunk_nll = float(jnn.cross_entropy_loss(shift_logits, shift_labels).item()) * (cur_len - 1)
            total_nll += chunk_nll
            total_tokens += cur_len - 1
            num_chunks += 1
            if num_chunks == 1 or num_chunks % 50 == 0:
                peak_vram_mib = _update_peak_vram(peak_vram_mib)

    peak_vram_mib = _update_peak_vram(peak_vram_mib)
    elapsed = time.perf_counter() - t0
    avg_nll = total_nll / float(total_tokens)
    ppl = float(math.exp(avg_nll))
    return {
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 6),
        "valid_tokens": int(total_tokens),
        "num_chunks": int(num_chunks),
        "eval_sec": round(elapsed, 2),
        "eval_peak_vram_mib": peak_vram_mib,
    }


def run_jittor_variant(
    name: str,
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    quant_method: str,
    rotation_ckpt: Optional[Path] = None,
    enable_had: bool = False,
) -> Dict[str, object]:
    """构建指定配置的纯 Jittor 模型、完成权重量化并评测完整 WikiText-2 test PPL。"""
    print(f"\n==================== {name} ====================", flush=True)
    t_start = time.perf_counter()
    peak_vram_mib: Optional[float] = None
    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    peak_vram_mib = _update_peak_vram(peak_vram_mib)

    if rotation_ckpt is not None:
        fuse_layer_norms(model, do_center_embeddings=True)
        rot = np.load(rotation_ckpt)
        r1 = jt.array(rot["R1"], dtype="float32")
        r2_list = [jt.array(rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(16)]
        rotate_model_weights(model, r1, R2_list=r2_list)
        if enable_had:
            for layer in model.model.layers:
                dw = layer.mlp.down_proj.weight
                dw.assign(matmul_hadU(dw.float32()).cast(dw.dtype))
                dw.sync()

    t_q0 = time.perf_counter()
    if quant_method == "rtn":
        rtn_quantize_model(model, bits=4, sym=True, mse=True)
    elif quant_method == "gptq":
        gptq_quantize_model(
            model,
            calib_blocks=calib_blocks,
            enable_r3_had=enable_had,
            enable_r4_had=enable_had,
            bits=4,
            sym=True,
            mse=True,
            blocksize=128,
            percdamp=0.01,
            actorder=False,
        )
    else:
        raise ValueError(f"Unknown quant_method: {quant_method}")
    quant_sec = time.perf_counter() - t_q0
    peak_vram_mib = _update_peak_vram(peak_vram_mib)

    ppl_res = eval_w4a4kv4_ppl_jittor(
        model,
        token_ids=token_ids,
        enable_r3_had=enable_had,
        enable_r4_had=enable_had,
        seq_len=512,
        stride=512,
    )
    eval_peak = ppl_res.pop("eval_peak_vram_mib", None)
    if eval_peak is not None:
        peak_vram_mib = eval_peak if peak_vram_mib is None else round(max(peak_vram_mib, float(eval_peak)), 1)
    total_sec = time.perf_counter() - t_start
    rec = {
        "name": name,
        "framework": "jittor",
        "quant_method": quant_method,
        "rotation_ckpt": str(rotation_ckpt.name) if rotation_ckpt else None,
        "rotation_checkpoint_sha256": compute_file_sha256(rotation_ckpt) if rotation_ckpt else None,
        "enable_had": enable_had,
        "quant_sec": round(quant_sec, 2),
        "total_sec": round(total_sec, 2),
        "peak_memory_mib": peak_vram_mib,
        "peak_memory_source": "nvidia-smi" if peak_vram_mib is not None else None,
        "status": "completed",
        **ppl_res,
    }
    print(
        f"[RESULT {name}] PPL={rec['ppl']:.6f} | avg_NLL={rec['avg_nll']:.6f} | "
        f"valid_tokens={rec['valid_tokens']} | quant_sec={rec['quant_sec']}s | eval_sec={rec['eval_sec']}s",
        flush=True,
    )
    del model
    jt.gc()
    return rec


def _rotate_half_pt(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _apply_rope_pt(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half_pt(q) * sin), (k * cos) + (_rotate_half_pt(k) * sin)


def _quant_act_pt(x: torch.Tensor, q: PtActQuantizer) -> torch.Tensor:
    q.find_params(x)
    out = q(x)
    q.free()
    return out


def run_pytorch_spinquant_gptq(
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    rotation_ckpt: Path,
) -> Dict[str, object]:
    """运行官方 PyTorch SpinQuant + GPTQ 对照（使用相同 128×2048 校准集与 512/512 测试协议）。"""
    name = "PyTorch SpinQuant + GPTQ (W4A4KV4)"
    print(f"\n==================== {name} ====================", flush=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32)
    model.config.tie_word_embeddings = False
    model.lm_head.weight = tnn.Parameter(model.model.embed_tokens.weight.detach().clone())
    pt_fuse_layer_norms(model)

    rot = np.load(rotation_ckpt)
    R1 = torch.tensor(rot["R1"], device=device, dtype=torch.float64)
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    num_kv_groups = num_heads // num_kv_heads
    scaling = 1.0 / math.sqrt(float(head_dim))

    with torch.no_grad():
        for w_mod in [model.model.embed_tokens, model.lm_head]:
            w_mod.weight.data = (w_mod.weight.data.to(device=device, dtype=torch.float64) @ R1).float().cpu()
        for idx, layer in enumerate(model.model.layers):
            R2 = torch.tensor(rot[f"model.layers.{idx}.self_attn.R2"], device=device, dtype=torch.float64)
            for proj in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.mlp.up_proj, layer.mlp.gate_proj]:
                proj.weight.data = (proj.weight.data.to(device=device, dtype=torch.float64) @ R1).float().cpu()
            for proj in [layer.self_attn.o_proj, layer.mlp.down_proj]:
                proj.weight.data = (R1.t() @ proj.weight.data.to(device=device, dtype=torch.float64)).float().cpu()
            # R2 on v_proj (out) & o_proj (in)
            wv_t = layer.self_attn.v_proj.weight.data.to(device=device, dtype=torch.float64).t()
            layer.self_attn.v_proj.weight.data = (wv_t.reshape(-1, num_kv_heads, head_dim) @ R2).reshape(wv_t.shape).t().float().cpu()
            wo = layer.self_attn.o_proj.weight.data.to(device=device, dtype=torch.float64)
            layer.self_attn.o_proj.weight.data = (wo.reshape(-1, num_heads, head_dim) @ R2).reshape(wo.shape).float().cpu()
            # R4 on down_proj input
            dw = layer.mlp.down_proj.weight.data.to(device=device, dtype=torch.float32)
            layer.mlp.down_proj.weight.data = pt_matmul_hadU(dw).cpu()

    model = model.to(device).eval()

    # 官方 PyTorch 逐层 GPTQ（使用完全相同的 128×2048 校准块）
    t_q0 = time.perf_counter()
    nsamples, seq_len_cal = calib_blocks.shape
    inps_cpu = np.empty((nsamples, seq_len_cal, model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(nsamples):
            ids = torch.tensor(calib_blocks[i : i + 1], device=device, dtype=torch.long)
            inps_cpu[i] = model.model.embed_tokens(ids)[0].cpu().numpy()
        pos_ids = torch.arange(seq_len_cal, device=device).unsqueeze(0)
        cos_c, sin_c = model.model.rotary_emb(torch.zeros((1, seq_len_cal, model.config.hidden_size), device=device), pos_ids)
        m_idx = torch.arange(seq_len_cal, device=device)
        cmask_c = torch.where(m_idx.unsqueeze(0) > m_idx.unsqueeze(1), -1e9, 0.0).unsqueeze(0).unsqueeze(0)

        for layer_idx, layer in enumerate(model.model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            gq, gk, gv = PtGPTQ(attn.q_proj), PtGPTQ(attn.k_proj), PtGPTQ(attn.v_proj)
            for g in (gq, gk, gv):
                g.quantizer = PtWeightQuantizer()
                g.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
            for i in range(nsamples):
                hn = layer.input_layernorm(torch.tensor(inps_cpu[i : i + 1], device=device))
                gq.add_batch(hn, None)
            gk.H = gq.H.clone(); gk.nsamples = gq.nsamples
            gv.H = gq.H.clone(); gv.nsamples = gq.nsamples
            for g in (gq, gk, gv):
                g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
                g.free()

            go = PtGPTQ(attn.o_proj)
            go.quantizer = PtWeightQuantizer()
            go.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
            attn_out_cpu = np.empty_like(inps_cpu)
            for i in range(nsamples):
                hn = layer.input_layernorm(torch.tensor(inps_cpu[i : i + 1], device=device))
                q = attn.q_proj(hn).view(1, seq_len_cal, num_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(1, seq_len_cal, num_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(1, seq_len_cal, num_kv_heads, head_dim).transpose(1, 2)
                q, k = _apply_rope_pt(q, k, cos_c, sin_c)
                q = pt_matmul_hadU(q); k = pt_matmul_hadU(k)
                kr = k[:, :, None, :, :].expand(1, num_kv_heads, num_kv_groups, seq_len_cal, head_dim).reshape(1, num_heads, seq_len_cal, head_dim)
                vr = v[:, :, None, :, :].expand(1, num_kv_heads, num_kv_groups, seq_len_cal, head_dim).reshape(1, num_heads, seq_len_cal, head_dim)
                probs = F.softmax(torch.matmul(q, kr.transpose(2, 3)) * scaling + cmask_c, dim=-1)
                a_out = torch.matmul(probs, vr).transpose(1, 2).reshape(1, seq_len_cal, model.config.hidden_size)
                attn_out_cpu[i] = a_out[0].cpu().numpy()
                go.add_batch(a_out, None)
            go.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
            go.free()

            gg, gu = PtGPTQ(mlp.gate_proj), PtGPTQ(mlp.up_proj)
            for g in (gg, gu):
                g.quantizer = PtWeightQuantizer()
                g.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
            mid_cpu = np.empty_like(inps_cpu)
            for i in range(nsamples):
                h = torch.tensor(inps_cpu[i : i + 1], device=device)
                h_mid = h + attn.o_proj(torch.tensor(attn_out_cpu[i : i + 1], device=device))
                mid_cpu[i] = h_mid[0].cpu().numpy()
                gg.add_batch(layer.post_attention_layernorm(h_mid), None)
            gu.H = gg.H.clone(); gu.nsamples = gg.nsamples
            for g in (gg, gu):
                g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
                g.free()
            del attn_out_cpu

            gd = PtGPTQ(mlp.down_proj)
            gd.quantizer = PtWeightQuantizer()
            gd.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
            for i in range(nsamples):
                hn2 = layer.post_attention_layernorm(torch.tensor(mid_cpu[i : i + 1], device=device))
                inter = pt_matmul_hadU(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
                gd.add_batch(inter, None)
            gd.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
            gd.free()

            for i in range(nsamples):
                h_mid = torch.tensor(mid_cpu[i : i + 1], device=device)
                hn2 = layer.post_attention_layernorm(h_mid)
                inter = pt_matmul_hadU(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
                inps_cpu[i] = (h_mid + mlp.down_proj(inter))[0].cpu().numpy()
            print(f"[PT GPTQ Layer {layer_idx:02d}/15] done", flush=True)
    quant_sec = time.perf_counter() - t_q0

    # 统一 512/512 协议评测 W4A4KV4 PPL
    q_act_token = PtActQuantizer(); q_act_token.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_act_head = PtActQuantizer(); q_act_head.configure(bits=4, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = PtActQuantizer(); q_k_head.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)

    total_len = int(token_ids.shape[0])
    total_nll, total_tokens, num_chunks = 0.0, 0, 0
    t_e0 = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, total_len - 1, 512):
            end = min(begin + 512, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue
            ids = torch.tensor(chunk.reshape(1, cur_len), device=device, dtype=torch.long)
            h = model.model.embed_tokens(ids)
            pos_ids = torch.arange(cur_len, device=device).unsqueeze(0)
            cos, sin = model.model.rotary_emb(h, pos_ids)
            m_idx = torch.arange(cur_len, device=device)
            cmask = torch.where(m_idx.unsqueeze(0) > m_idx.unsqueeze(1), -1e9, 0.0).unsqueeze(0).unsqueeze(0)

            for layer in model.model.layers:
                residual = h
                hn_q = _quant_act_pt(layer.input_layernorm(h), q_act_token)
                attn = layer.self_attn
                q = attn.q_proj(hn_q).view(1, cur_len, num_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(hn_q).view(1, cur_len, num_kv_heads, head_dim).transpose(1, 2)
                v = _quant_act_pt(attn.v_proj(hn_q), q_act_head).view(1, cur_len, num_kv_heads, head_dim).transpose(1, 2)
                q, k = _apply_rope_pt(q, k, cos, sin)
                q = pt_matmul_hadU(q); k = pt_matmul_hadU(k)
                k = _quant_act_pt(k.reshape(-1, head_dim), q_k_head).view(1, num_kv_heads, cur_len, head_dim)
                kr = k[:, :, None, :, :].expand(1, num_kv_heads, num_kv_groups, cur_len, head_dim).reshape(1, num_heads, cur_len, head_dim)
                vr = v[:, :, None, :, :].expand(1, num_kv_heads, num_kv_groups, cur_len, head_dim).reshape(1, num_heads, cur_len, head_dim)
                probs = F.softmax(torch.matmul(q, kr.transpose(2, 3)) * scaling + cmask, dim=-1)
                a_out = torch.matmul(probs, vr).transpose(1, 2).reshape(1, cur_len, model.config.hidden_size)
                h = residual + attn.o_proj(_quant_act_pt(a_out, q_act_head))

                residual = h
                hn2_q = _quant_act_pt(layer.post_attention_layernorm(h), q_act_token)
                mlp = layer.mlp
                inter = pt_matmul_hadU(F.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q))
                h = residual + mlp.down_proj(_quant_act_pt(inter, q_act_token))

            logits = model.lm_head(model.model.norm(h))
            nll = float(F.cross_entropy(logits[0, :-1, :].float(), ids[0, 1:]).item()) * (cur_len - 1)
            total_nll += nll
            total_tokens += cur_len - 1
            num_chunks += 1

    eval_sec = time.perf_counter() - t_e0
    avg_nll = total_nll / float(total_tokens)
    ppl = float(math.exp(avg_nll))
    peak_mem_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
    rec = {
        "name": name,
        "framework": "pytorch_official_ref",
        "quant_method": "gptq",
        "rotation_ckpt": str(rotation_ckpt.name),
        "rotation_checkpoint_sha256": compute_file_sha256(rotation_ckpt),
        "enable_had": True,
        "quant_sec": round(quant_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "total_sec": round(time.perf_counter() - t_start, 2),
        "peak_memory_mib": peak_mem_mib,
        "peak_memory_source": "torch.cuda.max_memory_allocated",
        "status": "completed",
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 6),
        "valid_tokens": int(total_tokens),
        "num_chunks": int(num_chunks),
    }
    print(
        f"[RESULT {name}] PPL={rec['ppl']:.6f} | avg_NLL={rec['avg_nll']:.6f} | "
        f"valid_tokens={rec['valid_tokens']} | quant_sec={rec['quant_sec']}s | eval_sec={rec['eval_sec']}s",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return rec


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256_field(value: object, field_name: str) -> str:
    """校验 manifest 中的 SHA256 字段必须为完整 64 位小写十六进制字符串。"""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"data_manifest.json 缺少有效的 64 位 SHA256 字段: {field_name} (got={value!r})")
    return value


def _load_manifest(required: bool = True) -> Dict[str, object]:
    """读取仓库锁定的实验资产 SHA256 清单（默认 fail-closed，缺失即报错）。"""
    manifest_path = PROJECT_ROOT / "outputs" / "logs" / "data_manifest.json"
    if not manifest_path.exists():
        if required:
            raise FileNotFoundError(
                f"缺少资产锁定清单 {manifest_path}。如需跳过校验，请显式指定 --skip-hash-check。"
            )
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def main() -> None:
    """按统一 512/512 协议运行完整 6 组 WikiText-2 Test PPL 对照表并落盘 JSON 报告。"""
    global MODEL_DIR
    parser = argparse.ArgumentParser(description="Stage S3-C: Full WikiText-2 Test Split W4A4KV4 PPL Benchmark")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR), help="LLaMA-3.2-1B 本地权重目录")
    parser.add_argument("--skip-hash-check", action="store_true", help="显式跳过模型与数据集的完整 SHA256 强制校验")
    parser.add_argument("--strict-ckpt-hash", action="store_true", help="结果复现模式：严格比对 3 份旋转矩阵的锁定 SHA256")
    args = parser.parse_args()
    MODEL_DIR = Path(args.model_dir)

    print("=" * 78, flush=True)
    print("Stage S3-C: Full WikiText-2 Test Split PPL Benchmark (Unified 512/512 Protocol)", flush=True)
    print("=" * 78, flush=True)

    need_manifest = (not args.skip_hash_check) or args.strict_ckpt_hash
    manifest = _load_manifest(required=need_manifest)
    model_weights_path = MODEL_DIR / "model.safetensors"
    model_sha = compute_file_sha256(model_weights_path) if model_weights_path.exists() else None
    test_sha = compute_file_sha256(TEST_TOKENS_PATH)
    calib_sha = compute_file_sha256(CALIB_BLOCKS_PATH)
    token_ids = np.load(TEST_TOKENS_PATH)
    calib_blocks = np.load(CALIB_BLOCKS_PATH)
    print(f"[MODEL_DATA] path={MODEL_DIR}, sha256={model_sha}", flush=True)
    print(f"[TEST_DATA] tokens={len(token_ids)}, sha256={test_sha}", flush=True)
    print(f"[CALIB_DATA] shape={calib_blocks.shape}, sha256={calib_sha}", flush=True)

    if args.skip_hash_check:
        print("[WARN] --skip-hash-check enabled: skipping model/dataset SHA256 verification.", flush=True)
    else:
        exp_model = _require_sha256_field(manifest.get("model", {}).get("sha256"), "model.sha256")
        exp_test = _require_sha256_field(
            manifest.get("datasets", {}).get("wikitext2_test_full", {}).get("sha256"),
            "datasets.wikitext2_test_full.sha256",
        )
        exp_calib = _require_sha256_field(
            manifest.get("datasets", {}).get("wikitext2_gptq_calib_128x2048", {}).get("sha256"),
            "datasets.wikitext2_gptq_calib_128x2048.sha256",
        )
        if model_sha is None:
            raise FileNotFoundError(f"未找到模型权重文件 {model_weights_path}，无法完成 SHA256 校验。")
        if model_sha != exp_model:
            raise ValueError(f"模型权重 SHA256 不一致: got={model_sha}, expected={exp_model}")
        if test_sha != exp_test:
            raise ValueError(f"测试集 SHA256 不一致: got={test_sha}, expected={exp_test}")
        if calib_sha != exp_calib:
            raise ValueError(f"校准集 SHA256 不一致: got={calib_sha}, expected={exp_calib}")

    ckpt_init = CKPT_DIR / "stage_s2_init_spinq_had_R.npz"
    ckpt_jt = CKPT_DIR / "stage_s2_jittor_spinq_had_R.npz"
    ckpt_pt = CKPT_DIR / "stage_s2_pytorch_ref_spinq_had_R.npz"
    ckpt_shas = {
        "init_random_hadamard": compute_file_sha256(ckpt_init),
        "jittor_learned_100steps": compute_file_sha256(ckpt_jt),
        "pytorch_ref_learned_100steps": compute_file_sha256(ckpt_pt),
    }
    print(f"[CKPT_SHA256] {json.dumps(ckpt_shas)}", flush=True)
    if args.strict_ckpt_hash:
        exp_ckpts = manifest.get("rotation_checkpoints", {})
        for k, actual_sha in ckpt_shas.items():
            exp_sha = _require_sha256_field(
                exp_ckpts.get(k, {}).get("sha256"),
                f"rotation_checkpoints.{k}.sha256",
            )
            if actual_sha != exp_sha:
                raise ValueError(f"旋转矩阵 {k} SHA256 不一致: got={actual_sha}, expected={exp_sha}")

    results: List[Dict[str, object]] = [
        {
            "name": "FP32 Baseline (Stage S0 Locked)",
            "framework": "jittor / pytorch",
            "quant_method": "none",
            "rotation_ckpt": None,
            "rotation_checkpoint_sha256": None,
            "enable_had": False,
            "ppl": 12.959758,
            "pytorch_ref_ppl": 12.959851,
            "avg_nll": 2.561849,
            "valid_tokens": 288511,
            "num_chunks": 565,
            "peak_memory_mib": None,
            "peak_memory_source": None,
            "status": "locked_reference",
        }
    ]

    results.append(
        run_jittor_variant("RTN (W4A4KV4, No Rotation)", token_ids, calib_blocks, quant_method="rtn", rotation_ckpt=None, enable_had=False)
    )
    results.append(
        run_jittor_variant("GPTQ (W4A4KV4, No Rotation)", token_ids, calib_blocks, quant_method="gptq", rotation_ckpt=None, enable_had=False)
    )
    results.append(
        run_jittor_variant(
            "Random SpinQuant + GPTQ (W4A4KV4)",
            token_ids,
            calib_blocks,
            quant_method="gptq",
            rotation_ckpt=ckpt_init,
            enable_had=True,
        )
    )
    results.append(
        run_jittor_variant(
            "Jittor SpinQuant + GPTQ (W4A4KV4)",
            token_ids,
            calib_blocks,
            quant_method="gptq",
            rotation_ckpt=ckpt_jt,
            enable_had=True,
        )
    )
    results.append(
        run_pytorch_spinquant_gptq(
            token_ids,
            calib_blocks,
            rotation_ckpt=ckpt_pt,
        )
    )

    out_json = PROJECT_ROOT / "outputs" / "logs" / "stage_s3c_ppl_benchmark.json"
    payload = {
        "protocol": {
            "seq_len": 512,
            "stride": 512,
            "model_sha256": model_sha,
            "test_sha256": test_sha,
            "calib_sha256": calib_sha,
            "rotation_checkpoints_sha256": ckpt_shas,
        },
        "gptq_config": {"w_bits": 4, "w_sym": True, "w_clip_mse": True, "blocksize": 128, "percdamp": 0.01, "actorder": False, "nsamples": 128, "seqlen": 2048},
        "act_kv_config": {"a_bits": 4, "a_asym": True, "k_bits": 4, "k_asym": True, "v_bits": 4, "v_asym": True, "kv_groupsize": 64},
        "status": "completed",
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78, flush=True)
    print("STAGE_S3C_SUMMARY_TABLE", flush=True)
    for r in results:
        print(f"  {r['name']:<38s} | PPL={r['ppl']:10.4f} | NLL={r['avg_nll']:.6f} | tokens={r['valid_tokens']}", flush=True)
    print("ALL_STAGE_S3C_PPL_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()

"""Stage S5-D 主评测脚本：LLaMA-3.2-3B 五组 W4A4KV4 WikiText-2 Test PPL 对照评测（统一 512/512 协议）。"""

import argparse
import importlib.machinery
import json
import math
import os
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
MODEL_3B_DIR = Path(os.environ.get("SPINQUANT_3B_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-3B"))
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
from spinquant_jittor.gptq import gptq_quantize_model
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 0 if os.environ.get("S5D_PYTORCH_ONLY") == "1" else 1

TEST_TOKENS_PATH = PROJECT_ROOT / "data" / "wikitext2_test_full_llama32_ids.npy"
CALIB_BLOCKS_PATH = PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
S5D_ROOT = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_d" / "llama32_3b" / "ppl"

# 锁定 S5-C 审计后的 LLaMA-3.2-3B 资产 SHA256
LOCKED_SHA256 = {
    "shard_1": "584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002",
    "shard_2": "4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb",
    "test_tokens": "8db52ad394c9e7b73c4e43deb17e1411233a26ca758e15bbd895724784f5db81",
    "calib_blocks": "55e2152ea104808332cc3f35a3dd4bd0b06fe26587af7bcd9cbeef711df916d7",
    "ckpt_init": "8238a17414f920ba40828eb657a0bd7aa1cfc3679410abbdb4e19d623a44870b",
    "ckpt_jittor": "51ba4e5a2b7ae44c22177511c8d0cd3d8617071c0945597ea259453601b1af45",
    "ckpt_pytorch": "67de0d7d32242e5b322780ef58926ccb2a46d87500e6c663e9be2e896a6e214d",
}
EXPECTED_VALID_TOKENS = 288511
ALL_GROUPS = [
    "d1_fp32",
    "d2_gptq_no_rotation",
    "d3_random_spinq_gptq",
    "d4_jittor_spinq_gptq",
    "d5_pytorch_spinq_gptq",
]


def _utc_now_iso() -> str:
    """返回当前 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    """通过临时文件与原子替换安全写入 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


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


def _is_completed(group_dir: Path) -> bool:
    """检查指定组目录是否已原子落盘为 completed 状态。"""
    st_path = group_dir / "status.json"
    res_path = group_dir / "result.json"
    if not (st_path.exists() and res_path.exists()):
        return False
    try:
        return json.loads(st_path.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def _quant_act_jt(x: jt.Var, q: ActQuantizer) -> jt.Var:
    """执行单步 Jittor 激活/KV 伪量化并释放临时缓存。"""
    if q.bits >= 16:
        return x
    q.find_params(x)
    out = q.quantize(x)
    q.free()
    return out


def eval_ppl_jittor(
    model: LlamaForCausalLM,
    token_ids: np.ndarray,
    quant_enabled: bool,
    enable_r3_had: bool,
    enable_r4_had: bool,
    seq_len: int = 512,
    stride: int = 512,
) -> Dict[str, object]:
    """按统一 512/512 协议评测纯 Jittor 3B 模型在完整 WikiText-2 Test 上的 PPL。"""
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    q_act_token = ActQuantizer()
    q_act_token.configure(bits=4 if quant_enabled else 16, groupsize=-1, sym=False, clip_ratio=1.0)
    q_act_head = ActQuantizer()
    q_act_head.configure(bits=4 if quant_enabled else 16, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = ActQuantizer()
    q_k_head.configure(bits=4 if quant_enabled else 16, groupsize=-1, sym=False, clip_ratio=1.0)

    total_len = int(token_ids.shape[0])
    total_nll = 0.0
    total_tokens = 0
    num_chunks = 0
    peak_vram: Optional[float] = None
    t0 = time.perf_counter()

    with jt.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue

            ids_jt = jt.array(chunk.reshape(1, cur_len).astype(np.int32))
            if not quant_enabled:
                logits = model(ids_jt)["logits"]
            else:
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
                    v_q = _quant_act_jt(attn.v_proj(hn_q), q_act_head)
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
                    h = residual + attn.o_proj(_quant_act_jt(attn_out, q_act_head))

                    residual = h
                    hn2_q = _quant_act_jt(layer.post_attention_layernorm(h), q_act_token)
                    mlp = layer.mlp
                    inter = jnn.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q)
                    if enable_r4_had:
                        inter = matmul_hadU(inter)
                    h = residual + mlp.down_proj(_quant_act_jt(inter, q_act_token))

                logits = model.lm_head(model.model.norm(h))

            shift_logits = logits[0, :-1, :].float32()
            shift_labels = ids_jt[0, 1:]
            chunk_nll = float(jnn.cross_entropy_loss(shift_logits, shift_labels).item()) * (cur_len - 1)
            if not math.isfinite(chunk_nll):
                raise ValueError(f"Non-finite chunk NLL encountered at chunk {num_chunks}: {chunk_nll}")
            total_nll += chunk_nll
            total_tokens += cur_len - 1
            num_chunks += 1
            if num_chunks == 1 or num_chunks % 50 == 0:
                peak_vram = _update_peak_vram(peak_vram)

    if total_tokens != EXPECTED_VALID_TOKENS:
        raise ValueError(f"valid_tokens 不一致: got={total_tokens}, expected={EXPECTED_VALID_TOKENS}")

    peak_vram = _update_peak_vram(peak_vram)
    avg_nll = total_nll / float(total_tokens)
    ppl = float(math.exp(avg_nll))
    if not math.isfinite(ppl):
        raise ValueError(f"Non-finite PPL: {ppl}")
    return {
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 6),
        "valid_tokens": int(total_tokens),
        "num_chunks": int(num_chunks),
        "eval_sec": round(time.perf_counter() - t0, 2),
        "eval_peak_vram_mib": peak_vram,
    }


def run_jittor_group(
    group_id: str,
    name: str,
    model_dir: Path,
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    quant_enabled: bool,
    rotation_ckpt: Optional[Path],
    enable_had: bool,
    force: bool = False,
) -> Dict[str, object]:
    """串行运行单个纯 Jittor 3B 实验组并原子落盘 status.json 与 result.json。"""
    group_dir = S5D_ROOT / group_id
    if not force and _is_completed(group_dir):
        print(f"[SKIP {group_id}] 已存在 completed 结果: {group_dir / 'result.json'}", flush=True)
        return json.loads((group_dir / "result.json").read_text(encoding="utf-8"))

    group_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    _atomic_write_json(
        group_dir / "status.json",
        {"group_id": group_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    print(f"\n==================== [S5-D] {group_id}: {name} ====================", flush=True)
    t_total0 = time.perf_counter()
    peak_vram: Optional[float] = None
    model = None
    try:
        cfg = LlamaConfig.from_pretrained(str(model_dir))
        model = LlamaForCausalLM(cfg)
        load_llama_weights_into_model(model, str(model_dir))
        model.eval()
        peak_vram = _update_peak_vram(peak_vram)

        rot_sha = None
        if rotation_ckpt is not None:
            rot_sha = compute_file_sha256(rotation_ckpt)
            fuse_layer_norms(model, do_center_embeddings=True)
            rot = np.load(rotation_ckpt)
            r1 = jt.array(rot["R1"], dtype="float32")
            r2_list = [jt.array(rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(int(cfg.num_hidden_layers))]
            rotate_model_weights(model, r1, R2_list=r2_list)
            if enable_had:
                for layer in model.model.layers:
                    dw = layer.mlp.down_proj.weight
                    dw.assign(matmul_hadU(dw.float32()).cast(dw.dtype))
                    dw.sync()
            peak_vram = _update_peak_vram(peak_vram)

        quant_sec = 0.0
        if quant_enabled:
            t_q0 = time.perf_counter()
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
            quant_sec = time.perf_counter() - t_q0
            peak_vram = _update_peak_vram(peak_vram)

        ppl_res = eval_ppl_jittor(
            model,
            token_ids=token_ids,
            quant_enabled=quant_enabled,
            enable_r3_had=enable_had if quant_enabled else False,
            enable_r4_had=enable_had if quant_enabled else False,
            seq_len=512,
            stride=512,
        )
        eval_peak = ppl_res.pop("eval_peak_vram_mib", None)
        if eval_peak is not None:
            peak_vram = eval_peak if peak_vram is None else round(max(peak_vram, float(eval_peak)), 1)

        finished_at = _utc_now_iso()
        result = {
            "group_id": group_id,
            "name": name,
            "result_state": "measured",
            "status": "completed",
            "framework": "jittor",
            "quant_mode": "W4A4KV4 (GPTQ)" if quant_enabled else "FP32",
            "enable_had": enable_had if quant_enabled else False,
            "rotation_ckpt": str(rotation_ckpt.name) if rotation_ckpt else None,
            "rotation_ckpt_sha256": rot_sha,
            "quant_sec": round(quant_sec, 2),
            "total_sec": round(time.perf_counter() - t_total0, 2),
            "peak_memory_mib": peak_vram,
            "peak_memory_source": "nvidia-smi" if peak_vram is not None else None,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            **ppl_res,
        }
        _atomic_write_json(group_dir / "result.json", result)
        _atomic_write_json(
            group_dir / "status.json",
            {"group_id": group_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print(
            f"[RESULT {group_id}] PPL={result['ppl']:.6f} | avg_NLL={result['avg_nll']:.6f} | "
            f"tokens={result['valid_tokens']} | quant={result['quant_sec']}s | eval={result['eval_sec']}s | "
            f"peak_vram={result['peak_memory_mib']} MiB",
            flush=True,
        )
        return result
    except Exception as exc:
        finished_at = _utc_now_iso()
        _atomic_write_json(
            group_dir / "status.json",
            {
                "group_id": group_id,
                "status": "failed",
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        if model is not None:
            del model
        jt.gc()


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


def run_pytorch_d5(
    model_dir: Path,
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    rotation_ckpt: Path,
    force: bool = False,
) -> Dict[str, object]:
    """运行 D5 独立 PyTorch 参考 3B SpinQuant + GPTQ 评测并原子落盘。"""
    group_id = "d5_pytorch_spinq_gptq"
    name = "PyTorch SpinQuant + GPTQ (3B, W4A4KV4)"
    group_dir = S5D_ROOT / group_id
    if not force and _is_completed(group_dir):
        print(f"[SKIP {group_id}] 已存在 completed 结果: {group_dir / 'result.json'}", flush=True)
        return json.loads((group_dir / "result.json").read_text(encoding="utf-8"))

    group_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    _atomic_write_json(
        group_dir / "status.json",
        {"group_id": group_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    print(f"\n==================== [S5-D] {group_id}: {name} ====================", flush=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_total0 = time.perf_counter()
    model = None
    try:
        rot_sha = compute_file_sha256(rotation_ckpt)
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.float32)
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
                wv_t = layer.self_attn.v_proj.weight.data.to(device=device, dtype=torch.float64).t()
                layer.self_attn.v_proj.weight.data = (wv_t.reshape(-1, num_kv_heads, head_dim) @ R2).reshape(wv_t.shape).t().float().cpu()
                wo = layer.self_attn.o_proj.weight.data.to(device=device, dtype=torch.float64)
                layer.self_attn.o_proj.weight.data = (wo.reshape(-1, num_heads, head_dim) @ R2).reshape(wo.shape).float().cpu()
                dw = layer.mlp.down_proj.weight.data.to(device=device, dtype=torch.float32)
                layer.mlp.down_proj.weight.data = pt_matmul_hadU(dw).cpu()

        # 遵循官方 gptq_fwrd 逐层搬运至 GPU（保持全模型在 CPU，避免 3B FP32 权重 + 8192 Hessian 叠加超 24 GB）
        model = model.eval()
        t_q0 = time.perf_counter()
        nsamples, seq_len_cal = calib_blocks.shape
        inps_cpu = np.empty((nsamples, seq_len_cal, model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            model.model.embed_tokens.to(device)
            for i in range(nsamples):
                ids = torch.tensor(calib_blocks[i : i + 1], device=device, dtype=torch.long)
                inps_cpu[i] = model.model.embed_tokens(ids)[0].cpu().numpy()
            model.model.embed_tokens.cpu()

            model.model.rotary_emb.to(device)
            pos_ids = torch.arange(seq_len_cal, device=device).unsqueeze(0)
            cos_c, sin_c = model.model.rotary_emb(torch.zeros((1, seq_len_cal, model.config.hidden_size), device=device), pos_ids)
            model.model.rotary_emb.cpu()
            m_idx = torch.arange(seq_len_cal, device=device)
            cmask_c = torch.where(m_idx.unsqueeze(0) > m_idx.unsqueeze(1), -1e9, 0.0).unsqueeze(0).unsqueeze(0)
            torch.cuda.empty_cache()

            n_layers = len(model.model.layers)
            for layer_idx, layer in enumerate(model.model.layers):
                layer.to(device)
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
                    g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=False)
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
                go.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=False)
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
                    g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=False)
                    g.free()
                del attn_out_cpu

                gd = PtGPTQ(mlp.down_proj)
                gd.quantizer = PtWeightQuantizer()
                gd.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
                for i in range(nsamples):
                    hn2 = layer.post_attention_layernorm(torch.tensor(mid_cpu[i : i + 1], device=device))
                    inter = pt_matmul_hadU(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
                    gd.add_batch(inter, None)
                gd.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=False)
                gd.free()

                for i in range(nsamples):
                    h_mid = torch.tensor(mid_cpu[i : i + 1], device=device)
                    hn2 = layer.post_attention_layernorm(h_mid)
                    inter = pt_matmul_hadU(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
                    inps_cpu[i] = (h_mid + mlp.down_proj(inter))[0].cpu().numpy()
                del mid_cpu
                layer.cpu()
                torch.cuda.empty_cache()
                print(f"  [PT 3B GPTQ Layer {layer_idx:02d}/{n_layers - 1:02d}] done", flush=True)
        quant_sec = time.perf_counter() - t_q0
        del inps_cpu, cos_c, sin_c, cmask_c
        torch.cuda.empty_cache()
        model = model.to(device).eval()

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
                chunk_nll = float(F.cross_entropy(logits[0, :-1, :].float(), ids[0, 1:]).item()) * (cur_len - 1)
                if not math.isfinite(chunk_nll):
                    raise ValueError(f"Non-finite PT chunk NLL at chunk {num_chunks}: {chunk_nll}")
                total_nll += chunk_nll
                total_tokens += cur_len - 1
                num_chunks += 1

        if total_tokens != EXPECTED_VALID_TOKENS:
            raise ValueError(f"PT valid_tokens 不一致: got={total_tokens}, expected={EXPECTED_VALID_TOKENS}")

        eval_sec = time.perf_counter() - t_e0
        avg_nll = total_nll / float(total_tokens)
        ppl = float(math.exp(avg_nll))
        peak_mem_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
        finished_at = _utc_now_iso()
        result = {
            "group_id": group_id,
            "name": name,
            "result_state": "measured",
            "status": "completed",
            "framework": "pytorch_official_ref",
            "quant_mode": "W4A4KV4 (GPTQ)",
            "enable_had": True,
            "rotation_ckpt": str(rotation_ckpt.name),
            "rotation_ckpt_sha256": rot_sha,
            "quant_sec": round(quant_sec, 2),
            "eval_sec": round(eval_sec, 2),
            "total_sec": round(time.perf_counter() - t_total0, 2),
            "peak_memory_mib": peak_mem_mib,
            "peak_memory_source": "torch.cuda.max_memory_allocated",
            "avg_nll": round(avg_nll, 6),
            "ppl": round(ppl, 6),
            "valid_tokens": int(total_tokens),
            "num_chunks": int(num_chunks),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        }
        _atomic_write_json(group_dir / "result.json", result)
        _atomic_write_json(
            group_dir / "status.json",
            {"group_id": group_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print(
            f"[RESULT {group_id}] PPL={result['ppl']:.6f} | avg_NLL={result['avg_nll']:.6f} | "
            f"tokens={result['valid_tokens']} | quant={result['quant_sec']}s | eval={result['eval_sec']}s | "
            f"peak_alloc={result['peak_memory_mib']} MiB",
            flush=True,
        )
        return result
    except Exception as exc:
        finished_at = _utc_now_iso()
        _atomic_write_json(
            group_dir / "status.json",
            {
                "group_id": group_id,
                "status": "failed",
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def main() -> None:
    """校验 3B 全部锁定资产 SHA256 并串行运行 D1–D5 五组 W4A4KV4 PPL 对照评测。"""
    parser = argparse.ArgumentParser(description="Stage S5-D: LLaMA-3.2-3B 5-Group W4A4KV4 WikiText-2 PPL Benchmark")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_3B_DIR))
    parser.add_argument("--groups", type=str, default=",".join(ALL_GROUPS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    selected = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in selected if g not in ALL_GROUPS]
    if unknown:
        raise ValueError(f"不支持的组名: {unknown}")

    model_dir = Path(args.model_dir)
    started_at = _utc_now_iso()
    print("=" * 78, flush=True)
    print(f"Stage S5-D: LLaMA-3.2-3B 5-Group W4A4KV4 PPL Benchmark | groups={selected}", flush=True)
    print("=" * 78, flush=True)

    # 严格 fail-closed 资产哈希核验
    s1_sha = compute_file_sha256(model_dir / "model-00001-of-00002.safetensors")
    s2_sha = compute_file_sha256(model_dir / "model-00002-of-00002.safetensors")
    test_sha = compute_file_sha256(TEST_TOKENS_PATH)
    calib_sha = compute_file_sha256(CALIB_BLOCKS_PATH)
    ckpt_init = CKPT_DIR / "stage_s2_init_llama32_3b_spinq_had_R.npz"
    ckpt_jt = CKPT_DIR / "stage_s2_jittor_llama32_3b_spinq_had_R.npz"
    ckpt_pt = CKPT_DIR / "stage_s2_pytorch_ref_llama32_3b_spinq_had_R.npz"
    actual = {
        "shard_1": s1_sha,
        "shard_2": s2_sha,
        "test_tokens": test_sha,
        "calib_blocks": calib_sha,
        "ckpt_init": compute_file_sha256(ckpt_init),
        "ckpt_jittor": compute_file_sha256(ckpt_jt),
        "ckpt_pytorch": compute_file_sha256(ckpt_pt),
    }
    for k, exp in LOCKED_SHA256.items():
        if actual[k] != exp:
            raise ValueError(f"资产 {k} SHA256 不一致: got={actual[k]}, expected={exp}")
    print("[S5D_ASSETS_HASH_LOCKED_OK] All 7 SHA256 hashes verified.", flush=True)

    token_ids = np.load(TEST_TOKENS_PATH)
    calib_blocks = np.load(CALIB_BLOCKS_PATH)

    S5D_ROOT.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        S5D_ROOT / "manifest.json",
        {
            "stage": "S5-D",
            "model": "Llama-3.2-3B",
            "model_dir": str(model_dir),
            "verified_sha256": actual,
            "protocol": {"seq_len": 512, "stride": 512, "expected_valid_tokens": EXPECTED_VALID_TOKENS},
            "gptq_config": {
                "w_bits": 4, "w_sym": True, "w_clip_mse": True,
                "blocksize": 128, "percdamp": 0.01, "actorder": False,
                "nsamples": 128, "seqlen": 2048,
            },
            "act_kv_config": {"a_bits": 4, "a_asym": True, "kv_bits": 4, "kv_asym": True, "kv_groupsize": 128},
            "started_at_utc": started_at,
        },
    )

    results: Dict[str, object] = {}
    if "d1_fp32" in selected:
        r_d1 = run_jittor_group(
            "d1_fp32", "FP32 Baseline (3B, Jittor)", model_dir, token_ids, calib_blocks,
            quant_enabled=False, rotation_ckpt=None, enable_had=False, force=args.force,
        )
        if abs(float(r_d1["ppl"]) - 10.261372) > 1e-4:
            raise ValueError(f"D1 FP32 PPL 与 C1 基线不一致: got={r_d1['ppl']}, c1=10.261372")
        results["d1_fp32"] = r_d1

    if "d2_gptq_no_rotation" in selected:
        results["d2_gptq_no_rotation"] = run_jittor_group(
            "d2_gptq_no_rotation", "GPTQ (3B, W4A4KV4, No Rotation)", model_dir, token_ids, calib_blocks,
            quant_enabled=True, rotation_ckpt=None, enable_had=False, force=args.force,
        )

    if "d3_random_spinq_gptq" in selected:
        results["d3_random_spinq_gptq"] = run_jittor_group(
            "d3_random_spinq_gptq", "Random SpinQuant + GPTQ (3B, W4A4KV4)", model_dir, token_ids, calib_blocks,
            quant_enabled=True, rotation_ckpt=ckpt_init, enable_had=True, force=args.force,
        )

    if "d4_jittor_spinq_gptq" in selected:
        results["d4_jittor_spinq_gptq"] = run_jittor_group(
            "d4_jittor_spinq_gptq", "Jittor SpinQuant + GPTQ (3B, W4A4KV4)", model_dir, token_ids, calib_blocks,
            quant_enabled=True, rotation_ckpt=ckpt_jt, enable_had=True, force=args.force,
        )

    if "d5_pytorch_spinq_gptq" in selected:
        results["d5_pytorch_spinq_gptq"] = run_pytorch_d5(
            model_dir, token_ids, calib_blocks, rotation_ckpt=ckpt_pt, force=args.force,
        )

    for g in ALL_GROUPS:
        if g not in results:
            rp = S5D_ROOT / g / "result.json"
            results[g] = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"result_state": "not_run"}

    _atomic_write_json(
        S5D_ROOT / "summary.json",
        {
            "stage": "S5-D",
            "model": "Llama-3.2-3B",
            "updated_at_utc": _utc_now_iso(),
            "groups": results,
        },
    )
    print("\nALL_STAGE_S5D_3B_PPL_DONE", flush=True)


if __name__ == "__main__":
    main()

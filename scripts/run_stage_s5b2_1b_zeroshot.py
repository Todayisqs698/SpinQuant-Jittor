"""Stage S5-B2 主评测脚本：LLaMA-3.2-1B 五组模型 × 四项全量 Zero-shot 常识推理评测（lm-eval==0.4.8）。"""

import argparse
import importlib.machinery
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import jittor as jt
import torch
import torch.nn as tnn
import torch.nn.functional as F
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer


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
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model
from spinquant_jittor.zeroshot_eval import (
    encode_pair_lm_eval,
    query_nvidia_smi_vram_mib,
    score_loglikelihood_requests_jittor,
)

jt.flags.use_cuda = 1

CALIB_BLOCKS_PATH = PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
S5B_SNAPSHOT_PATH = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_b" / "protocol_snapshot.json"
S5B2_ROOT = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_b2"

TASKS = ["arc_easy", "arc_challenge", "piqa", "winogrande"]
PRIMARY_METRIC = {
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "piqa": "acc_norm",
    "winogrande": "acc",
}
ALL_GROUPS = [
    "fp32",
    "gptq_no_rotation",
    "random_spinq_gptq",
    "jittor_spinq_gptq",
    "pytorch_spinq_gptq",
]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _utc_now_iso() -> str:
    """返回当前 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    """通过临时文件与原子替换安全写入 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _require_sha256_field(value: object, field_name: str) -> str:
    """校验 manifest 中的 SHA256 字段为 64 位小写十六进制字符串。"""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"data_manifest.json 缺少有效的 64 位 SHA256 字段: {field_name} (got={value!r})")
    return value


def _load_manifest(required: bool = True) -> Dict[str, object]:
    """读取锁定的资产哈希清单（默认 fail-closed）。"""
    manifest_path = PROJECT_ROOT / "outputs" / "logs" / "data_manifest.json"
    if not manifest_path.exists():
        if required:
            raise FileNotFoundError(
                f"缺少资产锁定清单 {manifest_path}。如需跳过校验，请显式指定 --skip-hash-check。"
            )
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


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


def _extract_doc_requests(task, doc) -> List[Tuple[str, str]]:
    """调用锁定版本 lm-eval 任务接口生成标准 (context, continuation) 请求对。"""
    ctx = task.fewshot_context(doc, num_fewshot=0)
    reqs = task.construct_requests(doc, ctx)
    if not isinstance(reqs, list):
        reqs = [reqs]
    return [(str(r.args[0]), str(r.args[1])) for r in reqs]


def _prepare_all_tasks_encoded(tokenizer) -> Dict[str, object]:
    """统一编码 4 项全量任务请求并核验题目数与请求数与协议快照一致。"""
    tm = TaskManager()
    task_dict = get_task_dict(TASKS, task_manager=tm)

    bundle = {}
    total_docs = 0
    total_reqs = 0
    for tname in TASKS:
        task = task_dict[tname]
        docs = list(task.eval_docs)
        encoded_reqs: List[Tuple[List[int], List[int]]] = []
        doc_spans: List[Tuple[int, int]] = []
        for doc in docs:
            pairs = _extract_doc_requests(task, doc)
            st_i = len(encoded_reqs)
            for ctx_s, cont_s in pairs:
                encoded_reqs.append(encode_pair_lm_eval(tokenizer, ctx_s, cont_s, add_bos_token=False))
            doc_spans.append((st_i, len(encoded_reqs)))
        bundle[tname] = {
            "task": task,
            "docs": docs,
            "encoded_reqs": encoded_reqs,
            "doc_spans": doc_spans,
            "num_docs": len(docs),
            "num_requests": len(encoded_reqs),
        }
        total_docs += len(docs)
        total_reqs += len(encoded_reqs)

    if S5B_SNAPSHOT_PATH.exists():
        snap = json.loads(S5B_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        assert total_docs == int(snap["total_full_docs_4tasks"]), (
            f"全量题目数与协议快照不一致: got={total_docs}, snap={snap['total_full_docs_4tasks']}"
        )
        assert total_reqs == int(snap["total_full_requests_4tasks"]), (
            f"全量请求数与协议快照不一致: got={total_reqs}, snap={snap['total_full_requests_4tasks']}"
        )
        for tname in TASKS:
            assert bundle[tname]["num_docs"] == int(snap["tasks"][tname]["num_eval_docs"])
            assert bundle[tname]["num_requests"] == int(snap["tasks"][tname]["num_total_requests"])

    return {"tasks": bundle, "total_docs": total_docs, "total_requests": total_reqs}


def _aggregate_task_metrics(
    task,
    docs: list,
    doc_spans: List[Tuple[int, int]],
    encoded_reqs: Sequence[Tuple[List[int], List[int]]],
    ll_results: Sequence[Tuple[float, bool]],
) -> Dict[str, object]:
    """按锁定版本 lm-eval 官方 task.process_results 汇总单任务准确率与平均候选 NLL。"""
    per_doc_metrics = []
    gold_nll_sum = 0.0
    gold_tok_sum = 0
    all_nll_sum = 0.0
    all_tok_sum = 0

    for doc_i, (st_i, ed_i) in enumerate(doc_spans):
        sub_res = list(ll_results[st_i:ed_i])
        per_doc_metrics.append(task.process_results(docs[doc_i], sub_res))
        for j in range(st_i, ed_i):
            c_len = len(encoded_reqs[j][1])
            all_nll_sum += -float(ll_results[j][0])
            all_tok_sum += c_len
        # 记录最佳预测候选的 NLL 统计
        best_rel = int(np.argmax([x[0] for x in sub_res]))
        best_abs = st_i + best_rel
        gold_nll_sum += -float(ll_results[best_abs][0])
        gold_tok_sum += len(encoded_reqs[best_abs][1])

    metric_keys = sorted(per_doc_metrics[0].keys())
    metrics = {mk: round(float(np.mean([m[mk] for m in per_doc_metrics])), 6) for mk in metric_keys}
    return {
        "num_docs": len(docs),
        "num_requests": len(encoded_reqs),
        "metrics": metrics,
        "avg_candidate_nll": round(all_nll_sum / max(all_tok_sum, 1), 6),
        "avg_pred_nll": round(gold_nll_sum / max(gold_tok_sum, 1), 6),
    }


def _compute_macro_summary(per_task_out: Dict[str, Dict[str, object]]) -> Dict[str, float]:
    """计算四项任务的主指标宏平均（ARC/PIQA acc_norm + WinoGrande acc）与全 acc 宏平均。"""
    primary_vals = [float(per_task_out[t]["metrics"][PRIMARY_METRIC[t]]) for t in TASKS]
    acc_vals = [float(per_task_out[t]["metrics"]["acc"]) for t in TASKS]
    return {
        "macro_primary_acc": round(float(np.mean(primary_vals)), 6),
        "macro_acc": round(float(np.mean(acc_vals)), 6),
    }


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


def _score_loglikelihood_requests_pytorch_quant(
    model_pt,
    encoded_requests: Sequence[Tuple[List[int], List[int]]],
    pad_token_id: int,
    device: torch.device,
    max_length: int = 2048,
    batch_size: int = 16,
    enable_r3_had: bool = True,
    enable_r4_had: bool = True,
) -> Tuple[List[Tuple[float, bool]], Dict[str, object]]:
    """使用官方 PyTorch W4A4KV4 量化前向按长度分桶批量计算条件对数似然。"""
    head_dim = model_pt.config.hidden_size // model_pt.config.num_attention_heads
    num_heads = model_pt.config.num_attention_heads
    num_kv_heads = model_pt.config.num_key_value_heads
    num_kv_groups = num_heads // num_kv_heads
    scaling = 1.0 / math.sqrt(float(head_dim))

    q_act_token = PtActQuantizer()
    q_act_token.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_act_head = PtActQuantizer()
    q_act_head.configure(bits=4, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = PtActQuantizer()
    q_k_head.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)

    n_req = len(encoded_requests)
    prepared = []
    for idx, (ctx_enc, cont_enc) in enumerate(encoded_requests):
        full_seq = (ctx_enc + cont_enc)[-(max_length + 1) :]
        inp = full_seq[:-1]
        prepared.append((idx, inp, cont_enc, len(inp), len(cont_enc)))
    prepared.sort(key=lambda item: (-item[3], item[0]))

    results: List[Optional[Tuple[float, bool]]] = [None] * n_req
    t0 = time.perf_counter()

    with torch.no_grad():
        num_batches = (n_req + batch_size - 1) // batch_size
        for b_idx in range(num_batches):
            chunk = prepared[b_idx * batch_size : (b_idx + 1) * batch_size]
            cur_bsz = len(chunk)
            max_inp_len = max(item[3] for item in chunk)
            batch_ids = np.full((cur_bsz, max_inp_len), pad_token_id, dtype=np.int64)
            for row_i, (_, inp, _, inplen, _) in enumerate(chunk):
                batch_ids[row_i, :inplen] = inp

            ids = torch.tensor(batch_ids, device=device, dtype=torch.long)
            h = model_pt.model.embed_tokens(ids)
            pos_ids = torch.arange(max_inp_len, device=device).unsqueeze(0).expand(cur_bsz, max_inp_len)
            cos, sin = model_pt.model.rotary_emb(h, pos_ids)
            m_idx = torch.arange(max_inp_len, device=device)
            cmask = torch.where(m_idx.unsqueeze(0) > m_idx.unsqueeze(1), -1e9, 0.0).unsqueeze(0).unsqueeze(0)

            for layer in model_pt.model.layers:
                residual = h
                hn_q = _quant_act_pt(layer.input_layernorm(h), q_act_token)
                attn = layer.self_attn
                q = attn.q_proj(hn_q).view(cur_bsz, max_inp_len, num_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(hn_q).view(cur_bsz, max_inp_len, num_kv_heads, head_dim).transpose(1, 2)
                v = _quant_act_pt(attn.v_proj(hn_q), q_act_head).view(cur_bsz, max_inp_len, num_kv_heads, head_dim).transpose(1, 2)
                q, k = _apply_rope_pt(q, k, cos, sin)
                if enable_r3_had:
                    q = pt_matmul_hadU(q)
                    k = pt_matmul_hadU(k)
                k = _quant_act_pt(k.reshape(-1, head_dim), q_k_head).view(cur_bsz, num_kv_heads, max_inp_len, head_dim)
                kr = k[:, :, None, :, :].expand(cur_bsz, num_kv_heads, num_kv_groups, max_inp_len, head_dim).reshape(cur_bsz, num_heads, max_inp_len, head_dim)
                vr = v[:, :, None, :, :].expand(cur_bsz, num_kv_heads, num_kv_groups, max_inp_len, head_dim).reshape(cur_bsz, num_heads, max_inp_len, head_dim)
                probs = F.softmax(torch.matmul(q, kr.transpose(2, 3)) * scaling + cmask, dim=-1)
                a_out = torch.matmul(probs, vr).transpose(1, 2).reshape(cur_bsz, max_inp_len, model_pt.config.hidden_size)
                h = residual + attn.o_proj(_quant_act_pt(a_out, q_act_head))

                residual = h
                hn2_q = _quant_act_pt(layer.post_attention_layernorm(h), q_act_token)
                mlp = layer.mlp
                inter = F.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q)
                if enable_r4_had:
                    inter = pt_matmul_hadU(inter)
                h = residual + mlp.down_proj(_quant_act_pt(inter, q_act_token))

            logits = model_pt.lm_head(model_pt.model.norm(h)).float()
            log_probs = F.log_softmax(logits, dim=-1)

            for row_i, (orig_idx, _, cont_enc, inplen, contlen) in enumerate(chunk):
                start_pos = inplen - contlen
                slice_lp = log_probs[row_i, start_pos:inplen, :]
                target = torch.tensor(cont_enc, device=device, dtype=torch.long)
                ll_val = float(slice_lp[torch.arange(contlen, device=device), target].sum().item())
                argmax_ids = slice_lp.argmax(dim=-1).cpu().numpy()
                is_greedy = bool(np.array_equal(argmax_ids, np.asarray(cont_enc, dtype=argmax_ids.dtype)))
                results[orig_idx] = (ll_val, is_greedy)

    elapsed = time.perf_counter() - t0
    return [r for r in results if r is not None], {
        "num_requests": n_req,
        "batch_size": batch_size,
        "elapsed_sec": round(elapsed, 3),
        "req_per_sec": round(n_req / max(elapsed, 1e-6), 2),
    }


def run_jittor_group(
    group_id: str,
    name: str,
    model_dir: Path,
    calib_blocks: np.ndarray,
    tasks_bundle: Dict[str, object],
    pad_token_id: int,
    batch_size: int,
    quant_enabled: bool,
    rotation_ckpt: Optional[Path],
    enable_had: bool,
    force: bool = False,
) -> Dict[str, object]:
    """运行单个纯 Jittor 模型组的四项全量 Zero-shot 评测并原子落盘。"""
    group_dir = S5B2_ROOT / group_id
    if not force and _is_completed(group_dir):
        print(f"[SKIP {group_id}] 已存在 completed 结果: {group_dir / 'result.json'}", flush=True)
        return json.loads((group_dir / "result.json").read_text(encoding="utf-8"))

    group_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    _atomic_write_json(
        group_dir / "status.json",
        {"group_id": group_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    print(f"\n==================== [S5-B2] {group_id}: {name} ====================", flush=True)
    t_total0 = time.perf_counter()
    peak_vram: Optional[float] = None
    model = None
    try:
        cfg = LlamaConfig.from_pretrained(str(model_dir))
        model = LlamaForCausalLM(cfg)
        load_llama_weights_into_model(model, str(model_dir))
        model.eval()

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

        v = query_nvidia_smi_vram_mib()
        if v is not None:
            peak_vram = round(v, 1)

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
            v = query_nvidia_smi_vram_mib()
            if v is not None:
                peak_vram = round(v, 1) if peak_vram is None else round(max(peak_vram, v), 1)

        per_task_out = {}
        eval_total_sec = 0.0
        for tname in TASKS:
            tb = tasks_bundle["tasks"][tname]
            ll_res, stats = score_loglikelihood_requests_jittor(
                model,
                encoded_requests=tb["encoded_reqs"],
                pad_token_id=pad_token_id,
                max_length=2048,
                batch_size=batch_size,
                a_bits=4 if quant_enabled else 16,
                kv_bits=4 if quant_enabled else 16,
                enable_r3_had=enable_had if quant_enabled else False,
                enable_r4_had=enable_had if quant_enabled else False,
            )
            agg = _aggregate_task_metrics(tb["task"], tb["docs"], tb["doc_spans"], tb["encoded_reqs"], ll_res)
            agg["eval_sec"] = stats["elapsed_sec"]
            agg["req_per_sec"] = stats["req_per_sec"]
            per_task_out[tname] = agg
            eval_total_sec += float(stats["elapsed_sec"])
            if stats["peak_memory_mib"] is not None:
                pv = float(stats["peak_memory_mib"])
                peak_vram = pv if peak_vram is None else round(max(peak_vram, pv), 1)
            print(
                f"  [{group_id} | {tname}] docs={agg['num_docs']} reqs={agg['num_requests']} "
                f"metrics={agg['metrics']} nll={agg['avg_pred_nll']} ({stats['elapsed_sec']}s, {stats['req_per_sec']} req/s)",
                flush=True,
            )

        macro = _compute_macro_summary(per_task_out)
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
            "total_docs": tasks_bundle["total_docs"],
            "total_requests": tasks_bundle["total_requests"],
            "batch_size": batch_size,
            "quant_sec": round(quant_sec, 2),
            "eval_sec": round(eval_total_sec, 2),
            "total_sec": round(time.perf_counter() - t_total0, 2),
            "peak_memory_mib": peak_vram,
            "peak_memory_source": "nvidia-smi" if peak_vram is not None else None,
            "macro": macro,
            "tasks": per_task_out,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        }
        _atomic_write_json(group_dir / "result.json", result)
        _atomic_write_json(
            group_dir / "status.json",
            {"group_id": group_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print(f"[RESULT {group_id}] macro_primary_acc={macro['macro_primary_acc']:.6f} | macro_acc={macro['macro_acc']:.6f}", flush=True)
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


def run_pytorch_spinq_group(
    model_dir: Path,
    calib_blocks: np.ndarray,
    tasks_bundle: Dict[str, object],
    pad_token_id: int,
    batch_size: int,
    rotation_ckpt: Path,
    force: bool = False,
) -> Dict[str, object]:
    """运行独立 PyTorch SpinQuant + GPTQ 组（严格使用 PyTorch 自身旋转矩阵）并原子落盘。"""
    group_id = "pytorch_spinq_gptq"
    name = "PyTorch SpinQuant + GPTQ (W4A4KV4)"
    group_dir = S5B2_ROOT / group_id
    if not force and _is_completed(group_dir):
        print(f"[SKIP {group_id}] 已存在 completed 结果: {group_dir / 'result.json'}", flush=True)
        return json.loads((group_dir / "result.json").read_text(encoding="utf-8"))

    group_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    _atomic_write_json(
        group_dir / "status.json",
        {"group_id": group_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    print(f"\n==================== [S5-B2] {group_id}: {name} ====================", flush=True)
    t_total0 = time.perf_counter()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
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

        model = model.to(device).eval()

        # 官方 PyTorch 逐层 GPTQ（使用同一 128×2048 校准块）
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
                print(f"  [PT GPTQ Layer {layer_idx:02d}/{len(model.model.layers) - 1:02d}] done", flush=True)
        quant_sec = time.perf_counter() - t_q0

        per_task_out = {}
        eval_total_sec = 0.0
        for tname in TASKS:
            tb = tasks_bundle["tasks"][tname]
            ll_res, stats = _score_loglikelihood_requests_pytorch_quant(
                model,
                encoded_requests=tb["encoded_reqs"],
                pad_token_id=pad_token_id,
                device=device,
                max_length=2048,
                batch_size=batch_size,
                enable_r3_had=True,
                enable_r4_had=True,
            )
            agg = _aggregate_task_metrics(tb["task"], tb["docs"], tb["doc_spans"], tb["encoded_reqs"], ll_res)
            agg["eval_sec"] = stats["elapsed_sec"]
            agg["req_per_sec"] = stats["req_per_sec"]
            per_task_out[tname] = agg
            eval_total_sec += float(stats["elapsed_sec"])
            print(
                f"  [{group_id} | {tname}] docs={agg['num_docs']} reqs={agg['num_requests']} "
                f"metrics={agg['metrics']} nll={agg['avg_pred_nll']} ({stats['elapsed_sec']}s, {stats['req_per_sec']} req/s)",
                flush=True,
            )

        macro = _compute_macro_summary(per_task_out)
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
            "total_docs": tasks_bundle["total_docs"],
            "total_requests": tasks_bundle["total_requests"],
            "batch_size": batch_size,
            "quant_sec": round(quant_sec, 2),
            "eval_sec": round(eval_total_sec, 2),
            "total_sec": round(time.perf_counter() - t_total0, 2),
            "peak_memory_mib": peak_mem_mib,
            "peak_memory_source": "torch.cuda.max_memory_allocated",
            "macro": macro,
            "tasks": per_task_out,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        }
        _atomic_write_json(group_dir / "result.json", result)
        _atomic_write_json(
            group_dir / "status.json",
            {"group_id": group_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print(f"[RESULT {group_id}] macro_primary_acc={macro['macro_primary_acc']:.6f} | macro_acc={macro['macro_acc']:.6f}", flush=True)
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
    """校验锁定资产并运行 LLaMA-3.2-1B 五组 × 四项全量 Zero-shot 评测。"""
    parser = argparse.ArgumentParser(description="Stage S5-B2: LLaMA-3.2-1B 5-Group Full 4-Task Zero-shot Evaluation")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--groups", type=str, default=",".join(ALL_GROUPS))
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--strict-ckpt-hash", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    selected = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in selected if g not in ALL_GROUPS]
    if unknown:
        raise ValueError(f"不支持的组名: {unknown}，可选范围: {ALL_GROUPS}")

    model_dir = Path(args.model_dir)
    lm_eval_ver = importlib.metadata.version("lm-eval")
    started_at = _utc_now_iso()

    print("=" * 78, flush=True)
    print(f"Stage S5-B2: LLaMA-3.2-1B Full 4-Task Zero-shot (lm-eval=={lm_eval_ver}) | groups={selected}", flush=True)
    print("=" * 78, flush=True)

    need_manifest = (not args.skip_hash_check) or args.strict_ckpt_hash
    manifest = _load_manifest(required=need_manifest)
    model_weights_path = model_dir / "model.safetensors"
    model_sha = compute_file_sha256(model_weights_path) if model_weights_path.exists() else None
    calib_sha = compute_file_sha256(CALIB_BLOCKS_PATH)

    ckpt_init = CKPT_DIR / "stage_s2_init_spinq_had_R.npz"
    ckpt_jt = CKPT_DIR / "stage_s2_jittor_spinq_had_R.npz"
    ckpt_pt = CKPT_DIR / "stage_s2_pytorch_ref_spinq_had_R.npz"
    ckpt_shas = {
        "init_random_hadamard": compute_file_sha256(ckpt_init),
        "jittor_learned_100steps": compute_file_sha256(ckpt_jt),
        "pytorch_ref_learned_100steps": compute_file_sha256(ckpt_pt),
    }

    if not args.skip_hash_check:
        exp_model = _require_sha256_field(manifest.get("model", {}).get("sha256"), "model.sha256")
        exp_calib = _require_sha256_field(
            manifest.get("datasets", {}).get("wikitext2_gptq_calib_128x2048", {}).get("sha256"),
            "datasets.wikitext2_gptq_calib_128x2048.sha256",
        )
        if model_sha != exp_model:
            raise ValueError(f"模型权重 SHA256 不一致: got={model_sha}, expected={exp_model}")
        if calib_sha != exp_calib:
            raise ValueError(f"校准集 SHA256 不一致: got={calib_sha}, expected={exp_calib}")

    if args.strict_ckpt_hash:
        exp_ckpts = manifest.get("rotation_checkpoints", {})
        for k, actual_sha in ckpt_shas.items():
            exp_sha = _require_sha256_field(exp_ckpts.get(k, {}).get("sha256"), f"rotation_checkpoints.{k}.sha256")
            if actual_sha != exp_sha:
                raise ValueError(f"旋转矩阵 {k} SHA256 不一致: got={actual_sha}, expected={exp_sha}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    pad_token_id = int(tokenizer.eos_token_id)
    calib_blocks = np.load(CALIB_BLOCKS_PATH)
    tasks_bundle = _prepare_all_tasks_encoded(tokenizer)
    print(
        f"[ASSETS_AND_PROTOCOL_OK] docs={tasks_bundle['total_docs']} | reqs={tasks_bundle['total_requests']} | "
        f"calib={calib_blocks.shape} | ckpt_shas_verified={bool(args.strict_ckpt_hash)}",
        flush=True,
    )

    S5B2_ROOT.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        S5B2_ROOT / "manifest.json",
        {
            "stage": "S5-B2",
            "model_dir": str(model_dir),
            "model_sha256": model_sha,
            "calib_blocks_sha256": calib_sha,
            "rotation_checkpoints_sha256": ckpt_shas,
            "lm_eval_version": lm_eval_ver,
            "protocol_snapshot": str(S5B_SNAPSHOT_PATH.relative_to(PROJECT_ROOT)),
            "tasks": TASKS,
            "primary_metric_map": PRIMARY_METRIC,
            "total_docs": tasks_bundle["total_docs"],
            "total_requests": tasks_bundle["total_requests"],
            "batch_size": args.batch_size,
            "started_at_utc": started_at,
        },
    )

    summary_groups: Dict[str, object] = {}

    if "fp32" in selected:
        summary_groups["fp32"] = run_jittor_group(
            "fp32", "FP32 Baseline (Jittor)", model_dir, calib_blocks, tasks_bundle, pad_token_id,
            args.batch_size, quant_enabled=False, rotation_ckpt=None, enable_had=False, force=args.force,
        )
    if "gptq_no_rotation" in selected:
        summary_groups["gptq_no_rotation"] = run_jittor_group(
            "gptq_no_rotation", "GPTQ (W4A4KV4, No Rotation)", model_dir, calib_blocks, tasks_bundle, pad_token_id,
            args.batch_size, quant_enabled=True, rotation_ckpt=None, enable_had=False, force=args.force,
        )
    if "random_spinq_gptq" in selected:
        summary_groups["random_spinq_gptq"] = run_jittor_group(
            "random_spinq_gptq", "Random SpinQuant + GPTQ (W4A4KV4)", model_dir, calib_blocks, tasks_bundle, pad_token_id,
            args.batch_size, quant_enabled=True, rotation_ckpt=ckpt_init, enable_had=True, force=args.force,
        )
    if "jittor_spinq_gptq" in selected:
        summary_groups["jittor_spinq_gptq"] = run_jittor_group(
            "jittor_spinq_gptq", "Jittor SpinQuant + GPTQ (W4A4KV4)", model_dir, calib_blocks, tasks_bundle, pad_token_id,
            args.batch_size, quant_enabled=True, rotation_ckpt=ckpt_jt, enable_had=True, force=args.force,
        )
    if "pytorch_spinq_gptq" in selected:
        summary_groups["pytorch_spinq_gptq"] = run_pytorch_spinq_group(
            model_dir, calib_blocks, tasks_bundle, pad_token_id, args.batch_size, rotation_ckpt=ckpt_pt, force=args.force,
        )

    for g in ALL_GROUPS:
        if g not in summary_groups:
            g_res = S5B2_ROOT / g / "result.json"
            if g_res.exists():
                summary_groups[g] = json.loads(g_res.read_text(encoding="utf-8"))
            else:
                summary_groups[g] = {"result_state": "not_run"}

    _atomic_write_json(
        S5B2_ROOT / "summary.json",
        {
            "stage": "S5-B2",
            "updated_at_utc": _utc_now_iso(),
            "lm_eval_version": lm_eval_ver,
            "total_docs": tasks_bundle["total_docs"],
            "total_requests": tasks_bundle["total_requests"],
            "groups": summary_groups,
        },
    )
    print("\nALL_STAGE_S5B2_GROUPS_DONE", flush=True)


if __name__ == "__main__":
    main()

"""Stage S5-B1 脚本：锁定 lm-eval 0.4.8 四项常识任务协议快照、64 题分层逐候选 PT/JT 对齐与吞吐实测。"""

import argparse
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jittor as jt
import torch
import torch.nn as tnn
import torch.nn.functional as F
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from spinquant_jittor.data_blocks import compute_file_sha256
from spinquant_jittor.gptq import rtn_quantize_model
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model
from spinquant_jittor.zeroshot_eval import encode_pair_lm_eval, score_loglikelihood_requests_jittor

jt.flags.use_cuda = 1

MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
S5B_ROOT = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_b"
TASKS = ["arc_easy", "arc_challenge", "piqa", "winogrande"]


def _utc_now_iso() -> str:
    """返回当前 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    """通过临时文件与原子替换安全写入 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _extract_doc_requests(task, doc) -> List[Tuple[str, str]]:
    """调用锁定版本 lm-eval 任务接口生成标准 (context, continuation) 请求对。"""
    ctx = task.fewshot_context(doc, num_fewshot=0)
    reqs = task.construct_requests(doc, ctx)
    if not isinstance(reqs, list):
        reqs = [reqs]
    return [(str(r.args[0]), str(r.args[1])) for r in reqs]


def _select_stratified_16_indices(task, docs: list) -> List[int]:
    """每项任务分层抽取 16 题：前 8 题 + 最长上下文 4 题 + 选项长度极差最大 4 题。"""
    chosen: List[int] = []
    seen = set()

    def _add(idx: int) -> None:
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)

    for i in range(min(8, len(docs))):
        _add(i)

    ctx_lens = []
    span_lens = []
    for i, d in enumerate(docs):
        pairs = _extract_doc_requests(task, d)
        max_ctx = max(len(c) for c, _ in pairs)
        cont_lens = [len(k) for _, k in pairs]
        span = max(cont_lens) - min(cont_lens)
        ctx_lens.append((max_ctx, i))
        span_lens.append((span, i))

    ctx_lens.sort(key=lambda x: (-x[0], x[1]))
    for _, idx in ctx_lens:
        if len(chosen) >= 12:
            break
        _add(idx)

    span_lens.sort(key=lambda x: (-x[0], x[1]))
    for _, idx in span_lens:
        if len(chosen) >= 16:
            break
        _add(idx)

    return chosen


def _score_loglikelihood_pytorch_ref(
    model_pt,
    encoded_requests: List[Tuple[List[int], List[int]]],
    device: torch.device,
    max_length: int = 2048,
) -> List[Tuple[float, bool]]:
    """使用 PyTorch 参考模型以 batch_size=1（无 padding 真值）计算条件对数似然。"""
    results: List[Tuple[float, bool]] = []
    with torch.no_grad():
        for ctx_enc, cont_enc in encoded_requests:
            full_seq = (ctx_enc + cont_enc)[-(max_length + 1) :]
            inp = full_seq[:-1]
            inplen = len(inp)
            contlen = len(cont_enc)
            ids = torch.tensor([inp], device=device, dtype=torch.long)
            logits = model_pt(ids).logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            start_pos = inplen - contlen
            slice_lp = log_probs[start_pos:inplen, :]
            target = torch.tensor(cont_enc, device=device, dtype=torch.long)
            ll_val = float(slice_lp[torch.arange(contlen, device=device), target].sum().item())
            argmax_ids = slice_lp.argmax(dim=-1).cpu().numpy()
            is_greedy = bool(np.array_equal(argmax_ids, np.asarray(cont_enc, dtype=argmax_ids.dtype)))
            results.append((ll_val, is_greedy))
    return results


def main() -> None:
    """固化 lm-eval 协议快照、运行 64 题分层逐候选对齐并实测吞吐量。"""
    parser = argparse.ArgumentParser(description="Stage S5-B1: Zero-shot Protocol Snapshot & 64-Doc PT/JT Alignment")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    started_at = _utc_now_iso()
    align_dir = S5B_ROOT / "alignment"
    align_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        align_dir / "status.json",
        {"experiment_id": "s5b1_zeroshot_align", "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    lm_eval_ver = importlib.metadata.version("lm-eval")
    print("=" * 78, flush=True)
    print(f"Stage S5-B1: Zero-shot Protocol Lock & 64-Doc Alignment (lm-eval=={lm_eval_ver})", flush=True)
    print("=" * 78, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    pad_token_id = int(tokenizer.eos_token_id)

    tm = TaskManager()
    task_dict = get_task_dict(TASKS, task_manager=tm)

    # 1. 导出并固化协议快照 protocol_snapshot.json
    protocol_tasks = {}
    stratified_docs = {}
    all_encoded_reqs: List[Tuple[List[int], List[int]]] = []
    doc_slices: List[Tuple[str, int, int, int]] = []  # (task_name, doc_idx, start_req, end_req)
    total_full_requests = 0

    for tname in TASKS:
        task = task_dict[tname]
        cfg = task.config
        docs = list(task.eval_docs)
        indices = _select_stratified_16_indices(task, docs)
        stratified_docs[tname] = (task, docs, indices)

        # 统计全量验证集请求总数以供精确耗时估算
        sample_req_count = sum(len(_extract_doc_requests(task, d)) for d in docs)
        total_full_requests += sample_req_count

        sample_preview = []
        for idx in indices[:2]:
            sample_preview.append({"doc_index": idx, "requests": _extract_doc_requests(task, docs[idx])})

        protocol_tasks[tname] = {
            "dataset_path": cfg.dataset_path,
            "dataset_name": cfg.dataset_name,
            "validation_split": cfg.validation_split,
            "test_split": cfg.test_split,
            "num_fewshot": 0,
            "num_eval_docs": len(docs),
            "num_total_requests": sample_req_count,
            "metric_list": cfg.metric_list,
            "stratified_16_indices": indices,
            "sample_preview": sample_preview,
        }

        for doc_idx in indices:
            pairs = _extract_doc_requests(task, docs[doc_idx])
            start_i = len(all_encoded_reqs)
            for ctx_s, cont_s in pairs:
                ctx_enc, cont_enc = encode_pair_lm_eval(tokenizer, ctx_s, cont_s, add_bos_token=False)
                # 核验与 lm-eval HFLM._encode_pair 逐 token 一致性
                n_sp = len(ctx_s) - len(ctx_s.rstrip())
                c_ref = ctx_s[:-n_sp] if n_sp > 0 else ctx_s
                k_ref = (ctx_s[-n_sp:] + cont_s) if n_sp > 0 else cont_s
                whole_ref = tokenizer.encode(c_ref + k_ref, add_special_tokens=False)
                ctx_ref = tokenizer.encode(c_ref, add_special_tokens=False)
                cont_ref = whole_ref[len(ctx_ref) :]
                assert ctx_enc == ctx_ref and cont_enc == cont_ref, f"Tokenization mismatch on {tname}#{doc_idx}"
                all_encoded_reqs.append((ctx_enc, cont_enc))
            doc_slices.append((tname, doc_idx, start_i, len(all_encoded_reqs)))

    snapshot = {
        "lm_eval_version": lm_eval_ver,
        "add_bos_token": False,
        "pad_token_id": pad_token_id,
        "max_length": 2048,
        "encode_pair_source": inspect.getsource(HFLM._encode_pair),
        "total_full_docs_4tasks": sum(v["num_eval_docs"] for v in protocol_tasks.values()),
        "total_full_requests_4tasks": total_full_requests,
        "tasks": protocol_tasks,
        "created_at_utc": _utc_now_iso(),
    }
    _atomic_write_json(S5B_ROOT / "protocol_snapshot.json", snapshot)
    print(
        f"[SNAPSHOT_LOCKED] 4 tasks full_docs={snapshot['total_full_docs_4tasks']} "
        f"| full_requests={total_full_requests} | stratified_64_requests={len(all_encoded_reqs)}",
        flush=True,
    )

    # 2. PyTorch FP32 参考真值（batch_size=1，无 padding）
    print("\n--- [Step 1] PyTorch FP32 Reference (batch_size=1, no padding) ---", flush=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    model_pt = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.float32)
    model_pt.config.tie_word_embeddings = False
    model_pt.lm_head.weight = tnn.Parameter(model_pt.model.embed_tokens.weight.detach().clone())
    model_pt = model_pt.to(device).eval()

    t_pt0 = time.perf_counter()
    pt_res = _score_loglikelihood_pytorch_ref(model_pt, all_encoded_reqs, device=device)
    pt_sec = time.perf_counter() - t_pt0
    pt_peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
    del model_pt
    torch.cuda.empty_cache()
    print(f"[PT_FP32_DONE] {len(all_encoded_reqs)} reqs in {pt_sec:.2f}s | peak_alloc={pt_peak_mib} MiB", flush=True)

    # 3. 纯 Jittor FP32 对齐（batch_size=1 无 padding + batch_size=args.batch_size 右 padding 验证）
    print("\n--- [Step 2] Pure Jittor FP32 (batch_size=1 & batch_size=16) ---", flush=True)
    cfg = LlamaConfig.from_pretrained(str(model_dir))
    model_jt = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model_jt, str(model_dir))
    model_jt.eval()

    jt_res_b1, jt_stats_b1 = score_loglikelihood_requests_jittor(
        model_jt, all_encoded_reqs, pad_token_id=pad_token_id, batch_size=1, a_bits=16, kv_bits=16
    )
    jt_res_b16, jt_stats_b16 = score_loglikelihood_requests_jittor(
        model_jt, all_encoded_reqs, pad_token_id=pad_token_id, batch_size=args.batch_size, a_bits=16, kv_bits=16
    )

    pt_ll = np.array([r[0] for r in pt_res], dtype=np.float64)
    jt1_ll = np.array([r[0] for r in jt_res_b1], dtype=np.float64)
    jt16_ll = np.array([r[0] for r in jt_res_b16], dtype=np.float64)

    diff_pt_jt1 = np.abs(pt_ll - jt1_ll)
    diff_pt_jt16 = np.abs(pt_ll - jt16_ll)
    diff_pad = np.abs(jt1_ll - jt16_ll)

    # 按 lm-eval 官方 task.process_results 逐题核验预测选项、acc 与 acc_norm
    per_task_align = {}
    total_pred_match = 0
    total_docs_checked = 0
    for tname in TASKS:
        task, docs, indices = stratified_docs[tname]
        pt_metrics_list = []
        jt_metrics_list = []
        pred_matches = 0
        for s_tname, doc_idx, st_i, ed_i in doc_slices:
            if s_tname != tname:
                continue
            doc = docs[doc_idx]
            pt_sub = pt_res[st_i:ed_i]
            jt_sub = jt_res_b16[st_i:ed_i]
            pt_m = task.process_results(doc, pt_sub)
            jt_m = task.process_results(doc, jt_sub)
            pt_metrics_list.append(pt_m)
            jt_metrics_list.append(jt_m)
            pt_arg = int(np.argmax([x[0] for x in pt_sub]))
            jt_arg = int(np.argmax([x[0] for x in jt_sub]))
            if pt_arg == jt_arg:
                pred_matches += 1
        total_pred_match += pred_matches
        total_docs_checked += len(indices)

        metric_keys = sorted(pt_metrics_list[0].keys())
        agg = {}
        for mk in metric_keys:
            pt_v = float(np.mean([m[mk] for m in pt_metrics_list]))
            jt_v = float(np.mean([m[mk] for m in jt_metrics_list]))
            agg[mk] = {"pt": round(pt_v, 6), "jt": round(jt_v, 6), "exact_match": bool(abs(pt_v - jt_v) < 1e-12)}
        per_task_align[tname] = {
            "num_docs": len(indices),
            "pred_match_rate": round(pred_matches / len(indices), 6),
            "metrics": agg,
        }

    # 4. 实测 W4A4KV4 (SpinQuant + RTN) 在 64 题上的 batched 吞吐量，用于估算 S5-B2 真实耗时
    print("\n--- [Step 3] Pure Jittor W4A4KV4 Throughput Benchmark (64 stratified docs) ---", flush=True)
    ckpt_jt = CKPT_DIR / "stage_s2_jittor_spinq_had_R.npz"
    fuse_layer_norms(model_jt, do_center_embeddings=True)
    rot = np.load(ckpt_jt)
    r1 = jt.array(rot["R1"], dtype="float32")
    r2_list = [jt.array(rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(int(cfg.num_hidden_layers))]
    rotate_model_weights(model_jt, r1, R2_list=r2_list)
    for layer in model_jt.model.layers:
        dw = layer.mlp.down_proj.weight
        dw.assign(matmul_hadU(dw.float32()).cast(dw.dtype))
        dw.sync()
    rtn_quantize_model(model_jt, bits=4, sym=True, mse=True)

    _, jt_stats_w4_b16 = score_loglikelihood_requests_jittor(
        model_jt,
        all_encoded_reqs,
        pad_token_id=pad_token_id,
        batch_size=args.batch_size,
        a_bits=4,
        kv_bits=4,
        enable_r3_had=True,
        enable_r4_had=True,
    )
    del model_jt
    jt.gc()

    est_fp32_full_min = round((total_full_requests / max(jt_stats_b16["req_per_sec"], 1e-6)) / 60.0, 2)
    est_w4_full_min = round((total_full_requests / max(jt_stats_w4_b16["req_per_sec"], 1e-6)) / 60.0, 2)
    finished_at = _utc_now_iso()

    result = {
        "experiment_id": "s5b1_zeroshot_align",
        "result_state": "measured",
        "status": "completed",
        "lm_eval_version": lm_eval_ver,
        "num_stratified_docs": total_docs_checked,
        "num_stratified_requests": len(all_encoded_reqs),
        "token_count_match_rate": 1.0,
        "fp32_alignment": {
            "pt_vs_jt_b1_max_abs_diff": float(np.max(diff_pt_jt1)),
            "pt_vs_jt_b1_mean_abs_diff": float(np.mean(diff_pt_jt1)),
            "pt_vs_jt_b16_max_abs_diff": float(np.max(diff_pt_jt16)),
            "pt_vs_jt_b16_mean_abs_diff": float(np.mean(diff_pt_jt16)),
            "padding_jt_b1_vs_b16_max_abs_diff": float(np.max(diff_pad)),
            "overall_pred_match_rate": round(total_pred_match / total_docs_checked, 6),
            "per_task": per_task_align,
        },
        "throughput_measured": {
            "fp32_jt_b1": jt_stats_b1,
            "fp32_jt_b16": jt_stats_b16,
            "w4a4kv4_jt_b16": jt_stats_w4_b16,
            "pt_fp32_b1_sec": round(pt_sec, 3),
            "pt_fp32_peak_alloc_mib": pt_peak_mib,
        },
        "s5b2_full_4tasks_time_estimate": {
            "result_state": "estimated",
            "total_full_requests": total_full_requests,
            "est_single_fp32_run_min": est_fp32_full_min,
            "est_single_w4a4kv4_run_min": est_w4_full_min,
            "est_5groups_total_min": round(est_fp32_full_min + 4.0 * est_w4_full_min, 2),
        },
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
    }
    _atomic_write_json(align_dir / "result.json", result)
    _atomic_write_json(
        align_dir / "manifest.json",
        {
            "experiment_id": "s5b1_zeroshot_align",
            "model_dir": str(model_dir),
            "model_sha256": compute_file_sha256(model_dir / "model.safetensors") if (model_dir / "model.safetensors").exists() else None,
            "lm_eval_version": lm_eval_ver,
            "batch_size": args.batch_size,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        },
    )
    _atomic_write_json(
        align_dir / "status.json",
        {"experiment_id": "s5b1_zeroshot_align", "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
    )

    print("\n" + "=" * 78, flush=True)
    print("STAGE_S5B1_ALIGNMENT_SUMMARY", flush=True)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("ALL_STAGE_S5B1_DONE", flush=True)


if __name__ == "__main__":
    main()

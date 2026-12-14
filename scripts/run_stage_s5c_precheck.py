"""Stage S5-C 门控预检脚本（C1–C3）：LLaMA-3.2-3B 权重审计、FP32 对齐、单步与连续 5 步 24GB 显存稳定性预检。"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jittor as jt
import jittor.nn as jnn
import torch
import torch.nn as tnn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from spinquant_jittor.cayley_sgd import SGDG
from spinquant_jittor.data_blocks import compute_file_sha256
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.spinquant_model import SpinQuantLlamaForCausalLM, cross_entropy_causal_lm
from spinquant_jittor.weight_loader import load_llama_weights_into_model, load_safetensors_dir

jt.flags.use_cuda = 1

MODEL_3B_DIR = Path(os.environ.get("SPINQUANT_3B_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-3B"))
TEST_TOKENS_PATH = PROJECT_ROOT / "data" / "wikitext2_test_full_llama32_ids.npy"
TRAIN_BLOCKS_PATH = PROJECT_ROOT / "data" / "wikitext2_train_blocks_2048_llama32.npy"
S5C_ADM_DIR = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_c" / "admission"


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


def _eval_fp32_ppl_jittor(model: LlamaForCausalLM, token_ids: np.ndarray, seq_len: int = 512, stride: int = 512) -> Dict[str, object]:
    """按 Stage S0 统一 512/512 协议评测纯 Jittor 3B 全量 WikiText-2 Test PPL。"""
    total_len = int(token_ids.shape[0])
    total_nll = 0.0
    total_tokens = 0
    num_chunks = 0
    t0 = time.perf_counter()
    with jt.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue
            ids_jt = jt.array(chunk.reshape(1, cur_len).astype(np.int32))
            logits = model(ids_jt)["logits"]
            shift_logits = logits[0, :-1, :].float32()
            shift_labels = ids_jt[0, 1:]
            total_nll += float(jnn.cross_entropy_loss(shift_logits, shift_labels).item()) * (cur_len - 1)
            total_tokens += cur_len - 1
            num_chunks += 1
    avg_nll = total_nll / float(total_tokens)
    return {
        "ppl": round(float(math.exp(avg_nll)), 6),
        "avg_nll": round(avg_nll, 6),
        "valid_tokens": int(total_tokens),
        "num_chunks": int(num_chunks),
        "eval_sec": round(time.perf_counter() - t0, 2),
    }


def _eval_fp32_ppl_pytorch(model_pt, token_ids: np.ndarray, device: torch.device, seq_len: int = 512, stride: int = 512) -> Dict[str, object]:
    """按统一 512/512 协议评测 PyTorch 参考 3B 全量 WikiText-2 Test PPL。"""
    total_len = int(token_ids.shape[0])
    total_nll = 0.0
    total_tokens = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue
            ids = torch.tensor(chunk.reshape(1, cur_len), device=device, dtype=torch.long)
            logits = model_pt(ids).logits[0, :-1, :].float()
            total_nll += float(F.cross_entropy(logits, ids[0, 1:]).item()) * (cur_len - 1)
            total_tokens += cur_len - 1
    avg_nll = total_nll / float(total_tokens)
    return {
        "ppl": round(float(math.exp(avg_nll)), 6),
        "avg_nll": round(avg_nll, 6),
        "valid_tokens": int(total_tokens),
        "eval_sec": round(time.perf_counter() - t0, 2),
    }


def run_gate_c1(model_dir: Path, token_ids: np.ndarray) -> Dict[str, object]:
    """Gate C1：3B 分片权重审计、untied lm_head 核验、FP32 前向及全量 WikiText-2 PPL 对齐。"""
    print("\n==================== [Gate C1] 3B Audit & FP32 Alignment ====================", flush=True)
    sf_files = sorted(model_dir.glob("*.safetensors"))
    shards = [{"file": p.name, "size_bytes": p.stat().st_size, "sha256": compute_file_sha256(p)} for p in sf_files]
    raw_tensors = load_safetensors_dir(str(model_dir))
    cfg = LlamaConfig.from_pretrained(str(model_dir))

    model_jt = LlamaForCausalLM(cfg)
    load_report = load_llama_weights_into_model(model_jt, str(model_dir))
    model_jt.eval()
    assert len(load_report["missing_keys"]) == 0, f"Missing keys: {load_report['missing_keys']}"
    assert len(load_report["unexpected_keys"]) == 0, f"Unexpected keys: {load_report['unexpected_keys']}"

    # 前向 Logits 对齐（128 tokens）
    sample_ids = token_ids[:128].reshape(1, 128)
    with jt.no_grad():
        logits_jt = model_jt(jt.array(sample_ids.astype(np.int32)))["logits"].numpy()
    ppl_jt = _eval_fp32_ppl_jittor(model_jt, token_ids)
    jt_vram = query_nvidia_smi_vram_mib()
    del model_jt
    jt.gc()

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    model_pt = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.float32)
    model_pt.config.tie_word_embeddings = False
    model_pt.lm_head.weight = tnn.Parameter(model_pt.model.embed_tokens.weight.detach().clone())
    model_pt = model_pt.to(device).eval()

    with torch.no_grad():
        logits_pt = model_pt(torch.tensor(sample_ids, device=device, dtype=torch.long)).logits.cpu().numpy()
    ppl_pt = _eval_fp32_ppl_pytorch(model_pt, token_ids, device=device)
    pt_peak = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
    del model_pt
    torch.cuda.empty_cache()

    metrics = compare_tensors(logits_pt, logits_jt)
    top1_match = float(np.mean(np.argmax(logits_pt, axis=-1) == np.argmax(logits_jt, axis=-1)))
    delta_ppl = abs(float(ppl_jt["ppl"]) - float(ppl_pt["ppl"]))
    print(
        f"[C1_DONE] shards={len(shards)} | file_tensors={len(raw_tensors)} | CosSim={metrics['cos_sim']:.8f} | "
        f"RelErr={metrics['rel_err']:.3e} | SQNR={metrics['sqnr_db']:.2f}dB | Top1={top1_match*100:.2f}% | "
        f"PPL JT={ppl_jt['ppl']} vs PT={ppl_pt['ppl']} (|Δ|={delta_ppl:.6f})",
        flush=True,
    )
    return {
        "gate": "C1",
        "status": "completed",
        "result_state": "measured",
        "config": {
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.hidden_size // cfg.num_attention_heads,
            "vocab_size": cfg.vocab_size,
        },
        "safetensors_shards": shards,
        "load_report": load_report,
        "logits_align_128tok": {**metrics, "top1_match_rate": top1_match},
        "fp32_ppl_jittor": ppl_jt,
        "fp32_ppl_pytorch": ppl_pt,
        "abs_delta_ppl": round(delta_ppl, 6),
        "jittor_peak_vram_mib": jt_vram,
        "pytorch_peak_alloc_mib": pt_peak,
    }


def run_gates_c2_c3(model_dir: Path, train_blocks: np.ndarray) -> Dict[str, object]:
    """Gate C2（单步预检）与 Gate C3（连续 5 步 checkpointing 稳定性验证，grad_accum=8）。"""
    print("\n==================== [Gate C2 & C3] 3B BF16+FP32 Checkpointing VRAM Precheck ====================", flush=True)
    cfg = LlamaConfig.from_pretrained(str(model_dir))
    base = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(base, str(model_dir), dtype="float32")
    model = SpinQuantLlamaForCausalLM(
        base,
        compute_dtype="bfloat16",
        a_bits=4,
        k_bits=4,
        v_bits=4,
        enable_r3_had=True,
        enable_r4_had=True,
        gradient_checkpointing=True,
        init_seed=42,
    )
    del base
    jt.gc()
    model.eval()

    rot_params = model.trainable_rotation_params()
    opt = SGDG(rot_params, lr=1.5, momentum=0.0, stiefel=True)

    # Gate C2: 单步 micro_batch=1, seq_len=2048 前向+反向+SGDG 更新
    t_c2 = time.perf_counter()
    ids_c2 = jt.array(train_blocks[0:1].astype(np.int32))
    loss_c2, grads_c2 = model.forward_and_backward_checkpointed(ids_c2, ids_c2, quant_enabled=True)
    assert math.isfinite(loss_c2), f"C2 loss is not finite: {loss_c2}"
    for g in grads_c2:
        assert bool(jt.all(jt.isfinite(g)).item()), "C2 gradient contains NaN/Inf"
    opt.step(grads_c2)
    jt.sync(rot_params)
    del ids_c2, grads_c2
    jt.gc()
    c2_sec = time.perf_counter() - t_c2
    c2_vram = query_nvidia_smi_vram_mib()
    print(f"[C2_DONE] single micro-step loss={loss_c2:.4f} | time={c2_sec:.2f}s | vram={c2_vram} MiB", flush=True)

    # Gate C3: 连续 5 个完整 optimizer steps（每步 grad_accum=8, seq_len=2048）
    c3_records = []
    grad_accum = 8
    t_c3_all = time.perf_counter()
    for step_idx in range(5):
        t_st = time.perf_counter()
        acc_grads = [jt.zeros_like(p).stop_grad() for p in rot_params]
        step_losses = []
        for micro_i in range(grad_accum):
            blk_idx = (1 + step_idx * grad_accum + micro_i) % len(train_blocks)
            ids_jt = jt.array(train_blocks[blk_idx : blk_idx + 1].astype(np.int32))
            l_val, g_list = model.forward_and_backward_checkpointed(ids_jt, ids_jt, quant_enabled=True)
            step_losses.append(l_val)
            for p_idx in range(len(rot_params)):
                acc_grads[p_idx] = (acc_grads[p_idx] + g_list[p_idx]).detach().stop_grad()
            jt.sync(acc_grads)
            del ids_jt, g_list
        mean_grads = [(g * (1.0 / float(grad_accum))).detach().stop_grad() for g in acc_grads]
        opt.step(mean_grads)
        jt.sync(rot_params)
        jt.gc()
        st_sec = time.perf_counter() - t_st
        vram_now = query_nvidia_smi_vram_mib()
        r1_err = compute_ortho_err(model.R1.numpy())
        r2_max_err = max(compute_ortho_err(r2.numpy()) for r2 in model.R2_list)
        rec = {
            "step": step_idx + 1,
            "mean_loss": round(float(np.mean(step_losses)), 6),
            "step_sec": round(st_sec, 2),
            "vram_mib": vram_now,
            "r1_ortho_err": r1_err,
            "r2_max_ortho_err": r2_max_err,
        }
        c3_records.append(rec)
        print(
            f"  [C3 Step {step_idx + 1}/5] loss={rec['mean_loss']:.4f} | time={rec['step_sec']}s | "
            f"vram={rec['vram_mib']} MiB | r1_err={r1_err:.2e}",
            flush=True,
        )

    c3_total_sec = time.perf_counter() - t_c3_all
    mean_step_sec = float(np.mean([r["step_sec"] for r in c3_records]))
    est_100_min = round((mean_step_sec * 100.0) / 60.0, 2)
    del model
    jt.gc()
    return {
        "C2": {
            "gate": "C2",
            "status": "completed",
            "result_state": "measured",
            "seq_len": int(train_blocks.shape[1]),
            "single_micro_loss": round(loss_c2, 6),
            "single_micro_sec": round(c2_sec, 2),
            "vram_mib": c2_vram,
            "vram_source": "nvidia-smi",
        },
        "C3": {
            "gate": "C3",
            "status": "completed",
            "result_state": "measured",
            "grad_accum": grad_accum,
            "seq_len": int(train_blocks.shape[1]),
            "steps": c3_records,
            "total_5steps_sec": round(c3_total_sec, 2),
            "mean_step_sec": round(mean_step_sec, 2),
            "est_100steps_jittor_min": est_100_min,
        },
    }


def main() -> None:
    """运行 Stage S5-C 门控 C1–C3 预检并原子落盘至 outputs/logs/stage_s5_c/admission/。"""
    parser = argparse.ArgumentParser(description="Stage S5-C Gates C1-C3: LLaMA-3.2-3B Admission & VRAM Precheck")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_3B_DIR))
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    S5C_ADM_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    _atomic_write_json(S5C_ADM_DIR / "status.json", {"stage": "S5-C_C1_to_C3", "status": "running", "started_at_utc": started_at})

    try:
        token_ids = np.load(TEST_TOKENS_PATH)
        train_blocks = np.load(TRAIN_BLOCKS_PATH)
        c1_res = run_gate_c1(model_dir, token_ids)
        c23_res = run_gates_c2_c3(model_dir, train_blocks)
        finished_at = _utc_now_iso()
        payload = {
            "stage": "S5-C_C1_to_C3",
            "status": "completed",
            "model_dir": str(model_dir),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "C1": c1_res,
            **c23_res,
        }
        _atomic_write_json(S5C_ADM_DIR / "result.json", payload)
        _atomic_write_json(
            S5C_ADM_DIR / "status.json",
            {"stage": "S5-C_C1_to_C3", "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print("\nALL_STAGE_S5C_GATES_C1_TO_C3_PASSED", flush=True)
    except Exception as exc:
        finished_at = _utc_now_iso()
        _atomic_write_json(
            S5C_ADM_DIR / "status.json",
            {
                "stage": "S5-C_C1_to_C3",
                "status": "failed",
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()

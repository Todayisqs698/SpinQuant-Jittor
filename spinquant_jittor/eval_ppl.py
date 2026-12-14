"""纯 Jittor 独立完整 WikiText-2 test split PPL 评测模块（零 PyTorch 依赖）。"""

import math
import subprocess
import time

import jittor as jt
import numpy as np


def query_gpu_mem_mib():
    """通过 nvidia-smi 查询当前 GPU 显存占用（MiB）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def iter_eval_windows(token_ids: np.ndarray, seq_len: int = 512, stride: int = 512):
    """按固定 seq_len 与 stride 切分评测窗口，避免重叠区重复统计 NLL。"""
    total = len(token_ids)
    prev_end = 0
    for begin in range(0, total, stride):
        end = min(begin + seq_len, total)
        if end - begin < 2:
            break
        trg_len = end - prev_end
        eval_start = max(1, (end - begin) - trg_len)
        yield token_ids[begin:end], eval_start
        prev_end = end
        if end == total:
            break


def evaluate_wikitext2_ppl_jittor(
    jt_model,
    token_ids: np.ndarray,
    seq_len: int = 512,
    stride: int = 512,
    log_every: int = 200,
) -> dict:
    """按标准 causal shift 汇总所有有效预测 token 的总 NLL 并统一计算 PPL。"""
    total_nll = 0.0
    total_tokens = 0
    peak_vram = query_gpu_mem_mib()
    t0 = time.perf_counter()

    with jt.no_grad():
        for w_idx, (win, eval_start) in enumerate(iter_eval_windows(token_ids, seq_len=seq_len, stride=stride)):
            inp = jt.array(win[None, :].astype(np.int64))
            logits = jt_model(input_ids=inp)["logits"].float32()
            shift_logits = logits[0, eval_start - 1 : -1, :]
            shift_labels = jt.array(win[eval_start:].astype(np.int64))

            max_l = shift_logits.max(dim=-1, keepdims=True)
            shifted = shift_logits - max_l
            log_probs = shifted - jt.log(jt.exp(shifted).sum(dim=-1, keepdims=True))
            idx = jt.arange(shift_labels.shape[0])
            nll = float((-log_probs[idx, shift_labels]).sum().item())

            total_nll += nll
            total_tokens += int(shift_labels.shape[0])

            if (w_idx + 1) % log_every == 0:
                vram = query_gpu_mem_mib()
                if vram is not None and (peak_vram is None or vram > peak_vram):
                    peak_vram = vram

    vram_end = query_gpu_mem_mib()
    if vram_end is not None and (peak_vram is None or vram_end > peak_vram):
        peak_vram = vram_end

    elapsed = time.perf_counter() - t0
    avg_nll = total_nll / total_tokens
    return {
        "valid_tokens": total_tokens,
        "total_nll": total_nll,
        "avg_nll": avg_nll,
        "ppl": math.exp(avg_nll),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mib": peak_vram,
    }

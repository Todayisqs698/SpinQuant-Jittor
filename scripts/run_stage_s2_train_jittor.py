"""Stage S2-B 主训练脚本：纯 Jittor Llama-3.2-1B SpinQuant (W16A4KV4) 100 步旋转优化。"""

import argparse
import ast
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jittor as jt

from spinquant_jittor.cayley_sgd import SGDG
from spinquant_jittor.data_blocks import (
    build_or_load_wikitext2_train_blocks,
    build_step_block_schedule,
    compute_file_sha256,
)
from spinquant_jittor.metrics import compute_ortho_err
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.spinquant_model import SpinQuantLlamaForCausalLM
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1


def check_zero_pytorch_leak() -> None:
    """检查 spinquant_jittor/ 源码目录零 torch 导入。"""
    pkg_dir = PROJECT_ROOT / "spinquant_jittor"
    leaks = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        leaks.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "torch" or mod.startswith("torch."):
                    leaks.append(f"{py_file.name}: from {mod} import ...")
    assert len(leaks) == 0, f"检测到 PyTorch 偷渡: {leaks}"


def query_nvidia_smi_vram_mib() -> float:
    """通过 nvidia-smi 查询当前 GPU 显存占用（零 PyTorch 依赖）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return -1.0


def cosine_lr(step_idx: int, max_steps: int, base_lr: float) -> float:
    """按 HuggingFace Trainer cosine 调度计算第 step_idx 步（0-based）学习率。"""
    progress = float(step_idx) / float(max(max_steps, 1))
    return float(0.5 * base_lr * (1.0 + math.cos(math.pi * progress)))


def save_rotations_npz(path: Path, model: SpinQuantLlamaForCausalLM) -> str:
    """保存 FP32 R1 与全部 16 层 R2 到 npz 文件并返回 SHA256。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {"R1": model.R1.numpy().astype(np.float32)}
    for idx, r2 in enumerate(model.R2_list):
        payload[f"model.layers.{idx}.self_attn.R2"] = r2.numpy().astype(np.float32)
    np.savez(path, **payload)
    return compute_file_sha256(path)


def main() -> None:
    """执行纯 Jittor 100 optimizer steps（grad_accum=8, cosine LR, W16A4KV4）旋转优化并记录完整日志。"""
    parser = argparse.ArgumentParser(description="Pure Jittor SpinQuant Rotation Optimization")
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
    parser.add_argument(
        "--train-blocks-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "wikitext2_train_blocks_2048_llama32.npy"),
    )
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-had", action="store_true", default=True)
    parser.add_argument("--no-had", action="store_true", default=False)
    parser.add_argument("--tag", type=str, default="spinq_had")
    args = parser.parse_args()

    enable_had = not args.no_had
    check_zero_pytorch_leak()

    print("=" * 76, flush=True)
    print(f"Stage S2-B: Pure Jittor SpinQuant Rotation Optimization ({args.tag})", flush=True)
    print(
        f"Jittor={jt.__version__}, max_steps={args.max_steps}, grad_accum={args.grad_accum}, "
        f"lr={args.lr} (cosine), W16A4KV4, enable_had={enable_had}, seed={args.seed}",
        flush=True,
    )
    print("=" * 76, flush=True)

    # 1. 构建或加载 WikiText-2 train 2048-token 分块与确定性 block ID 调度
    blocks, data_meta = build_or_load_wikitext2_train_blocks(
        model_dir=args.model_dir,
        cache_npy_path=args.train_blocks_path,
        block_size=2048,
    )
    schedule = build_step_block_schedule(
        num_blocks=int(blocks.shape[0]),
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        seed=args.seed,
    )
    print(
        f"[DATA] num_blocks={data_meta['num_blocks']}, block_size={data_meta['block_size']}, "
        f"usable_tokens={data_meta['usable_tokens']}, sha256={data_meta['sha256'][:16]}...",
        flush=True,
    )

    # 2. 加载纯 Jittor Llama-3.2-1B 并封装为 BF16 计算 + FP32 旋转参数模型
    cfg = LlamaConfig.from_pretrained(args.model_dir)
    base_model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(base_model, args.model_dir)
    model = SpinQuantLlamaForCausalLM(
        base_model,
        compute_dtype="bfloat16",
        a_bits=4,
        k_bits=4,
        v_bits=4,
        enable_r3_had=enable_had,
        enable_r4_had=enable_had,
        gradient_checkpointing=True,
        init_seed=args.seed,
    )
    rot_params = model.trainable_rotation_params()

    # 保存初始旋转矩阵供 PyTorch 对照脚本加载完全一致的起点
    init_ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / f"stage_s2_init_{args.tag}_R.npz"
    init_sha = save_rotations_npz(init_ckpt_path, model)
    print(f"[INIT_CKPT] saved={init_ckpt_path.name}, sha256={init_sha[:16]}...", flush=True)

    # 3. 初始化官方 SGDG（固定 Python RNG 种子以对齐 random.randint(1, 101) == 1 触发序列）
    opt = SGDG(rot_params, lr=args.lr, momentum=0.0, stiefel=True)
    random.seed(args.seed)

    step_logs: List[Dict[str, object]] = []
    t_train_start = time.perf_counter()

    for step in range(args.max_steps):
        t_step0 = time.perf_counter()
        cur_lr = cosine_lr(step, args.max_steps, args.lr)
        opt.lr = cur_lr
        block_ids = schedule[step]

        # 梯度累积：micro_batch=1 × grad_accum=8
        acc_grads = [jt.zeros_like(p).stop_grad() for p in rot_params]
        loss_sum = 0.0
        for bid in block_ids:
            seq_np = blocks[bid : bid + 1]  # shape (1, 2048)
            ids_jt = jt.array(seq_np)
            micro_loss, micro_grads = model.forward_and_backward_checkpointed(
                ids_jt, ids_jt, quant_enabled=True
            )
            loss_sum += micro_loss
            for p_idx in range(len(rot_params)):
                acc_grads[p_idx] = (acc_grads[p_idx] + micro_grads[p_idx]).detach().stop_grad()
            jt.sync(acc_grads)
            del ids_jt, micro_grads

        mean_loss = loss_sum / float(args.grad_accum)
        inv_accum = 1.0 / float(args.grad_accum)
        mean_grads = [(g * inv_accum).detach().stop_grad() for g in acc_grads]
        r1_gnorm = float(np.linalg.norm(mean_grads[0].numpy()))

        qr_before = len(opt.qr_events)
        opt.step(mean_grads)
        jt.sync(rot_params)
        new_qr_events = opt.qr_events[qr_before:]
        qr_hits = [e["param_idx"] for e in new_qr_events if e["qr_triggered"]]

        r1_orth = compute_ortho_err(model.R1.numpy())
        r2_orth_max = max(compute_ortho_err(r2.numpy()) for r2 in model.R2_list)
        step_sec = time.perf_counter() - t_step0
        vram_mib = query_nvidia_smi_vram_mib()

        rec = {
            "step": step + 1,
            "lr": round(cur_lr, 6),
            "loss": round(mean_loss, 6),
            "r1_grad_norm": round(r1_gnorm, 6),
            "r1_ortho_err": float(f"{r1_orth:.4e}"),
            "r2_max_ortho_err": float(f"{r2_orth_max:.4e}"),
            "qr_hit_params": qr_hits,
            "block_ids": block_ids,
            "step_sec": round(step_sec, 3),
            "vram_mib": round(vram_mib, 1),
        }
        step_logs.append(rec)

        print(
            f"[STEP {step + 1:03d}/{args.max_steps:03d}] lr={cur_lr:.5f} | loss={mean_loss:.4f} | "
            f"||dR1||={r1_gnorm:.3e} | orth(R1={r1_orth:.2e}, R2max={r2_orth_max:.2e}) | "
            f"QR_hits={qr_hits} | sec={step_sec:.2f}s | VRAM={vram_mib:.0f} MiB | blocks={block_ids}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_train_start
    final_ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / f"stage_s2_jittor_{args.tag}_R.npz"
    final_sha = save_rotations_npz(final_ckpt_path, model)

    summary = {
        "framework": "jittor",
        "jittor_version": jt.__version__,
        "tag": args.tag,
        "enable_had": enable_had,
        "quant_config": "W16A4KV4 (a_asym, k_asym head_dim=64, v_asym head_dim=64)",
        "compute_dtype": "bfloat16",
        "rotation_dtype": "float32",
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "lr_init": args.lr,
        "lr_scheduler": "cosine",
        "seed": args.seed,
        "data_meta": data_meta,
        "init_ckpt": {"path": str(init_ckpt_path), "sha256": init_sha},
        "final_ckpt": {"path": str(final_ckpt_path), "sha256": final_sha},
        "loss_start": step_logs[0]["loss"],
        "loss_end": step_logs[-1]["loss"],
        "loss_min": min(r["loss"] for r in step_logs),
        "total_qr_hits": sum(len(r["qr_hit_params"]) for r in step_logs),
        "peak_vram_mib": max(r["vram_mib"] for r in step_logs),
        "total_sec": round(total_sec, 2),
        "steps": step_logs,
    }
    json_path = PROJECT_ROOT / "outputs" / "logs" / f"stage_s2_train_jittor_{args.tag}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 76, flush=True)
    print(
        f"STAGE_S2_JITTOR_DONE | loss: {summary['loss_start']:.4f} -> {summary['loss_end']:.4f} "
        f"(min={summary['loss_min']:.4f}) | total_qr_hits={summary['total_qr_hits']} | "
        f"peak_vram={summary['peak_vram_mib']:.0f} MiB | total_time={total_sec/60.0:.2f} min",
        flush=True,
    )
    print(f"FINAL_CKPT: {final_ckpt_path} (sha256={final_sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()

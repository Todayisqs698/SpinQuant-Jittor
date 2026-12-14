"""Stage S2-B 官方 PyTorch 对照脚本：使用相同初始 R1/R2、相同 2048-token block ID 与官方 SGDG 运行 100 步旋转优化。"""

import argparse
import importlib.machinery
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))


def _pt_fwht_butterfly(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """实现与 fast_hadamard_transform 数学等价的纯 PyTorch 蝶形 FWHT。"""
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


class _PtFWHTFn(torch.autograd.Function):
    """封装对称正交 FWHT 的自定义前向与反向，避免保存蝶形中间激活。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(float(x.shape[-1]))
        ctx.scale = scale
        return _pt_fwht_butterfly(x, scale)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return _pt_fwht_butterfly(grad_out, ctx.scale)


def pt_matmul_hadU(x: torch.Tensor) -> torch.Tensor:
    """对最后一维施加归一化正交 Hadamard 变换。"""
    return _PtFWHTFn.apply(x)


if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = _pt_fwht_butterfly
        sys.modules["fast_hadamard_transform"] = _shim

from spinquant_jittor.data_blocks import (
    build_or_load_wikitext2_train_blocks,
    build_step_block_schedule,
    compute_file_sha256,
)
from spinquant_jittor.metrics import compute_ortho_err
from train_utils.optimizer import SGDG as PtSGDG
from utils.fuse_norm_utils import fuse_layer_norms as pt_fuse_layer_norms
from utils.quant_utils import ActQuantizer as PtActQuantizer


def _apply_r1_pt(w: torch.Tensor, R1: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """在 FP32 下施加 R1 旋转并回转原权重 dtype。"""
    orig_dtype = w.dtype
    if not transpose:
        out = w.float() @ R1.float()
    else:
        out = R1.float().t() @ w.float()
    return out.to(orig_dtype)


def _apply_r2_pt(w: torch.Tensor, R2: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """在 FP32 下对 v_proj/o_proj 施加逐头 R2 旋转并回转原权重 dtype。"""
    orig_dtype = w.dtype
    had_dim = R2.shape[0]
    if transpose:
        init_shape = w.shape
        out = (w.float().reshape(-1, init_shape[-1] // had_dim, had_dim) @ R2.float()).reshape(init_shape)
    else:
        w_t = w.t()
        t_shape = w_t.shape
        out = (w_t.float().reshape(-1, t_shape[-1] // had_dim, had_dim) @ R2.float()).reshape(t_shape).t()
    return out.to(orig_dtype)


def _quant_act_pt(x: torch.Tensor, q: PtActQuantizer) -> torch.Tensor:
    """使用官方 PtActQuantizer 执行单步激活/KV 量化并释放缓存。"""
    if q.bits >= 16:
        return x
    q.find_params(x)
    out = q(x)
    q.free()
    return out


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def cosine_lr(step_idx: int, max_steps: int, base_lr: float) -> float:
    """计算与 Jittor 主脚本一致的 cosine 学习率。"""
    progress = float(step_idx) / float(max(max_steps, 1))
    return float(0.5 * base_lr * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    """运行官方 PyTorch SGDG + W16A4KV4 100 步旋转优化对照并保存完整日志与权重。"""
    parser = argparse.ArgumentParser(description="Official PyTorch Reference SpinQuant Rotation Training")
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
    parser.add_argument(
        "--train-blocks-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "wikitext2_train_blocks_2048_llama32.npy"),
    )
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-had", action="store_true", default=False)
    parser.add_argument("--tag", type=str, default="spinq_had")
    args = parser.parse_args()

    enable_had = not args.no_had
    device = torch.device("cuda")

    print("=" * 76, flush=True)
    print(f"Stage S2-B: Official PyTorch Reference Rotation Optimization ({args.tag})", flush=True)
    print(
        f"PyTorch={torch.__version__}, max_steps={args.max_steps}, grad_accum={args.grad_accum}, "
        f"lr={args.lr} (cosine), W16A4KV4, enable_had={enable_had}, seed={args.seed}",
        flush=True,
    )
    print("=" * 76, flush=True)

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

    # 加载 FP32 模型执行官方 fuse_layer_norms 与 R4 折叠，再转 BF16 冻结（与 Jittor 流程严格一致）
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32)
    model.config.tie_word_embeddings = False
    model.lm_head.weight = nn.Parameter(model.model.embed_tokens.weight.detach().clone())
    pt_fuse_layer_norms(model)
    if enable_had:
        with torch.no_grad():
            for layer in model.model.layers:
                dw = layer.mlp.down_proj.weight.data.cuda()
                layer.mlp.down_proj.weight.data = pt_matmul_hadU(dw.float()).to(dw.dtype).cpu()

    model = model.to(device=device, dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad = False

    # 加载与 Jittor 完全相同的初始 FP32 R1 和 16 层 R2
    init_data = np.load(args.init_ckpt)
    R1 = nn.Parameter(torch.tensor(init_data["R1"], device=device, dtype=torch.float32))
    R2_list = [
        nn.Parameter(torch.tensor(init_data[f"model.layers.{i}.self_attn.R2"], device=device, dtype=torch.float32))
        for i in range(model.config.num_hidden_layers)
    ]
    rot_params = [R1] + R2_list

    head_dim = model.config.hidden_size // model.config.num_attention_heads
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    num_kv_groups = num_heads // num_kv_heads
    scaling = 1.0 / math.sqrt(float(head_dim))

    q_act_token = PtActQuantizer()
    q_act_token.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_act_head = PtActQuantizer()
    q_act_head.configure(bits=4, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = PtActQuantizer()
    q_k_head.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)

    def layer_forward(layer_idx: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, causal_mask: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
        layer = model.model.layers[layer_idx]
        bsz, seq_len, _ = h.shape
        residual = h
        hn = layer.input_layernorm(h)
        attn = layer.self_attn

        q_in = _quant_act_pt(hn, q_act_token)
        k_in = _quant_act_pt(hn, q_act_token)
        v_in = _quant_act_pt(hn, q_act_token)

        q = F.linear(q_in, _apply_r1_pt(attn.q_proj.weight, r1, False))
        k = F.linear(k_in, _apply_r1_pt(attn.k_proj.weight, r1, False))
        wv = _apply_r2_pt(_apply_r1_pt(attn.v_proj.weight, r1, False), r2, False)
        v = _quant_act_pt(F.linear(v_in, wv), q_act_head)

        q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)
        if enable_had:
            q = pt_matmul_hadU(q.float()).to(q.dtype)
            k = pt_matmul_hadU(k.float()).to(k.dtype)

        k_flat = k.reshape(-1, head_dim)
        k = _quant_act_pt(k_flat, q_k_head).reshape(bsz, num_kv_heads, seq_len, head_dim)

        k_rep = k[:, :, None, :, :].expand(bsz, num_kv_heads, num_kv_groups, seq_len, head_dim).reshape(bsz, num_heads, seq_len, head_dim)
        v_rep = v[:, :, None, :, :].expand(bsz, num_kv_heads, num_kv_groups, seq_len, head_dim).reshape(bsz, num_heads, seq_len, head_dim)

        scores = torch.matmul(q, k_rep.transpose(2, 3)) * scaling + causal_mask
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, seq_len, model.config.hidden_size)
        o_in = _quant_act_pt(attn_out, q_act_head)
        wo = _apply_r2_pt(_apply_r1_pt(attn.o_proj.weight, r1, True), r2, True)
        h = residual + F.linear(o_in, wo)

        residual = h
        hn = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        g_in = _quant_act_pt(hn, q_act_token)
        u_in = _quant_act_pt(hn, q_act_token)
        inter = F.silu(F.linear(g_in, _apply_r1_pt(mlp.gate_proj.weight, r1, False))) * F.linear(u_in, _apply_r1_pt(mlp.up_proj.weight, r1, False))
        if enable_had:
            inter = pt_matmul_hadU(inter.float()).to(inter.dtype)
        d_in = _quant_act_pt(inter, q_act_token)
        h = residual + F.linear(d_in, _apply_r1_pt(mlp.down_proj.weight, r1, True))
        return h

    opt = PtSGDG(rot_params, lr=args.lr, momentum=0.0, stiefel=True)
    random.seed(args.seed)

    seq_len = 2048
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    mask_idx = torch.arange(seq_len, device=device)
    causal_mask = torch.where(mask_idx.unsqueeze(0) > mask_idx.unsqueeze(1), -1e9, 0.0).to(torch.bfloat16).unsqueeze(0).unsqueeze(0)

    step_logs: List[Dict[str, object]] = []
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    for step in range(args.max_steps):
        t_step0 = time.perf_counter()
        cur_lr = cosine_lr(step, args.max_steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad()

        block_ids = schedule[step]
        loss_sum = 0.0
        for bid in block_ids:
            ids = torch.tensor(blocks[bid : bid + 1], device=device, dtype=torch.long)
            h = model.model.embed_tokens(ids)
            h = (h.float() @ R1.float()).to(torch.bfloat16)
            cos, sin = model.model.rotary_emb(h, pos_ids)
            cos = cos.to(torch.bfloat16)
            sin = sin.to(torch.bfloat16)
            for idx in range(model.config.num_hidden_layers):
                h = checkpoint(layer_forward, idx, h, cos, sin, causal_mask, R1, R2_list[idx], use_reentrant=False)
            h = model.model.norm(h)
            h = (h.float() @ R1.float().t()).to(torch.bfloat16)
            logits = model.lm_head(h)
            shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
            shift_labels = ids[:, 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits, shift_labels)
            loss_sum += float(loss.item())
            (loss / float(args.grad_accum)).backward()

        mean_loss = loss_sum / float(args.grad_accum)
        r1_gnorm = float(torch.linalg.norm(R1.grad.detach().float()).item())
        opt.step()
        torch.cuda.synchronize()

        r1_orth = compute_ortho_err(R1.detach().cpu().numpy())
        r2_orth_max = max(compute_ortho_err(r2.detach().cpu().numpy()) for r2 in R2_list)
        step_sec = time.perf_counter() - t_step0
        vram_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

        rec = {
            "step": step + 1,
            "lr": round(cur_lr, 6),
            "loss": round(mean_loss, 6),
            "r1_grad_norm": round(r1_gnorm, 6),
            "r1_ortho_err": float(f"{r1_orth:.4e}"),
            "r2_max_ortho_err": float(f"{r2_orth_max:.4e}"),
            "block_ids": block_ids,
            "step_sec": round(step_sec, 3),
            "vram_mib": round(vram_mib, 1),
        }
        step_logs.append(rec)
        print(
            f"[PT STEP {step + 1:03d}/{args.max_steps:03d}] lr={cur_lr:.5f} | loss={mean_loss:.4f} | "
            f"||dR1||={r1_gnorm:.3e} | orth(R1={r1_orth:.2e}, R2max={r2_orth_max:.2e}) | "
            f"sec={step_sec:.2f}s | VRAM={vram_mib:.0f} MiB",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    final_ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / f"stage_s2_pytorch_ref_{args.tag}_R.npz"
    final_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"R1": R1.detach().cpu().numpy().astype(np.float32)}
    for idx, r2 in enumerate(R2_list):
        payload[f"model.layers.{idx}.self_attn.R2"] = r2.detach().cpu().numpy().astype(np.float32)
    np.savez(final_ckpt_path, **payload)
    final_sha = compute_file_sha256(final_ckpt_path)

    summary = {
        "framework": "pytorch_official_ref",
        "torch_version": torch.__version__,
        "tag": args.tag,
        "enable_had": enable_had,
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "lr_init": args.lr,
        "lr_scheduler": "cosine",
        "seed": args.seed,
        "data_meta": data_meta,
        "final_ckpt": {"path": str(final_ckpt_path), "sha256": final_sha},
        "loss_start": step_logs[0]["loss"],
        "loss_end": step_logs[-1]["loss"],
        "loss_min": min(r["loss"] for r in step_logs),
        "peak_vram_mib": max(r["vram_mib"] for r in step_logs),
        "total_sec": round(total_sec, 2),
        "steps": step_logs,
    }
    json_path = PROJECT_ROOT / "outputs" / "logs" / f"stage_s2_train_pytorch_ref_{args.tag}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 76, flush=True)
    print(
        f"STAGE_S2_PYTORCH_DONE | loss: {summary['loss_start']:.4f} -> {summary['loss_end']:.4f} "
        f"(min={summary['loss_min']:.4f}) | peak_vram={summary['peak_vram_mib']:.0f} MiB | "
        f"total_time={total_sec/60.0:.2f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()

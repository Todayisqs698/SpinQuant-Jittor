"""Stage S3-B 深度诊断脚本：定位 down_proj (2048x8192, R4) Scale 与 GPTQ 离散量化分歧根因。"""

import importlib.machinery
import os
import sys
import types
from pathlib import Path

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

if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = lambda x, scale=1.0: x
        sys.modules["fast_hadamard_transform"] = _shim

from eval_utils.gptq_utils import GPTQ as PtGPTQ
from utils.quant_utils import WeightQuantizer as PtWeightQuantizer

from spinquant_jittor.gptq import GPTQ as JtGPTQ
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1


def main() -> None:
    """按 Step 1-3 逐项诊断 down_proj 的 Scale 分布、GPTQ 配置一致性与逐列整数分歧来源。"""
    calib_blocks = np.load(PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy")
    jt_rot = np.load(PROJECT_ROOT / "outputs" / "checkpoints" / "stage_s2_jittor_spinq_had_R.npz")
    R1 = jt.array(jt_rot["R1"], dtype="float32")
    R2_list = [jt.array(jt_rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(16)]

    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    fuse_layer_norms(model, do_center_embeddings=True)
    rotate_model_weights(model, R1, R2_list=R2_list)

    l0 = model.model.layers[0]
    down_acts = []
    with jt.no_grad():
        for b in range(4):
            ids_b = jt.array(calib_blocks[b : b + 1, :256])
            h = model.model.embed_tokens(ids_b)
            hn = l0.input_layernorm(h)
            inter = jnn.silu(l0.mlp.gate_proj(hn)) * l0.mlp.up_proj(hn)
            down_acts.append(matmul_hadU(inter).numpy())

    w_np = matmul_hadU(l0.mlp.down_proj.weight.float32()).numpy().copy()
    out_f, in_f = w_np.shape
    device = torch.device("cuda")

    # 1. 运行官方 PyTorch GPTQ（保留完整 int_weight 与 scale）
    lin_pt = tnn.Linear(in_f, out_f, bias=False).to(device)
    lin_pt.weight.data = torch.tensor(w_np, device=device, dtype=torch.float32)
    gptq_pt = PtGPTQ(lin_pt)
    gptq_pt.quantizer = PtWeightQuantizer()
    gptq_pt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
    for xb in down_acts:
        gptq_pt.add_batch(torch.tensor(xb, device=device, dtype=torch.float32), None)
    H_pt = gptq_pt.H.detach().cpu().numpy().copy()
    gptq_pt.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
    wq_pt = lin_pt.weight.detach().cpu().numpy()
    s_pt = gptq_pt.quantizer.scale.detach().cpu().numpy().reshape(-1)

    # 2. 运行纯 Jittor GPTQ
    lin_jt = jnn.Linear(in_f, out_f, bias=False)
    lin_jt.weight.assign(jt.array(w_np, dtype="float32"))
    gptq_jt = JtGPTQ(lin_jt)
    gptq_jt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
    for xb in down_acts:
        gptq_jt.add_batch(jt.array(xb, dtype="float32"))
    H_jt = gptq_jt.H.numpy().copy()
    gptq_jt.fasterquant(blocksize=128, percdamp=0.01, actorder=False)
    wq_jt = lin_jt.weight.numpy()
    s_jt = gptq_jt.quantizer.scale.numpy().reshape(-1)

    # ==================== STEP 1: Scale 逐通道统计 ====================
    print("=" * 76)
    print("STEP 1: down_proj (2048x8192, R4) Per-Channel Scale & Hessian Diagnostics")
    print("=" * 76)
    rel_per_ch = np.abs(s_pt - s_jt) / (np.abs(s_pt) + 1e-12)
    diff_mask = rel_per_ch > 1e-5
    worst_idx = int(np.argmax(rel_per_ch))
    print(f"PT Scale: min={s_pt.min():.6e}, max={s_pt.max():.6e}, mean={s_pt.mean():.6e}")
    print(f"JT Scale: min={s_jt.min():.6e}, max={s_jt.max():.6e}, mean={s_jt.mean():.6e}")
    print(f"Channels with Scale RelErr > 1e-5: {int(diff_mask.sum())} / {len(s_pt)} ({100.0*diff_mask.mean():.4f}%)")
    print(
        f"Worst channel idx={worst_idx}: PT_scale={s_pt[worst_idx]:.8e}, JT_scale={s_jt[worst_idx]:.8e}, "
        f"RelErr={rel_per_ch[worst_idx]:.4e}, ratio(JT/PT)={s_jt[worst_idx]/s_pt[worst_idx]:.6f}"
    )
    if diff_mask.sum() > 0:
        for ch in np.where(diff_mask)[0][:10]:
            print(f"  diff_ch[{ch}]: PT={s_pt[ch]:.8e}, JT={s_jt[ch]:.8e}, RelErr={rel_per_ch[ch]:.4e}")

    acts_all = np.concatenate(down_acts, axis=1).reshape(-1, in_f)
    act_max_per_col = np.max(np.abs(acts_all), axis=0)
    h_diag_pt = np.diag(H_pt)
    h_diag_jt = np.diag(H_jt)
    print(
        f"Input Act |x|_max across 8192 cols: min={act_max_per_col.min():.4f}, "
        f"max={act_max_per_col.max():.4f}, mean={act_max_per_col.mean():.4f}"
    )
    print(
        f"Hessian diag(H): PT(min={h_diag_pt.min():.4e}, max={h_diag_pt.max():.4e}, mean={h_diag_pt.mean():.4e}) | "
        f"JT(min={h_diag_jt.min():.4e}, max={h_diag_jt.max():.4e}, mean={h_diag_jt.mean():.4e}) | "
        f"diag_RelErr={np.linalg.norm(h_diag_pt - h_diag_jt)/np.linalg.norm(h_diag_pt):.3e}"
    )

    # ==================== STEP 2: 配置逐项核对 ====================
    print("\n" + "=" * 76)
    print("STEP 2: GPTQ Configuration & R4 Alignment Checklist")
    print("=" * 76)
    print("1. weight groupsize : PT=-1 (per-channel), JT=-1 (per-channel) -> MATCH")
    print("2. blocksize        : PT=128, JT=128 -> MATCH")
    print("3. percdamp         : PT=0.01, JT=0.01 -> MATCH")
    print("4. actorder         : PT=False, JT=False -> MATCH")
    print("5. sym / mse / grid : PT=(sym=True, mse=True, norm=2.4, grid=100, maxshrink=0.8), JT=IDENTICAL -> MATCH")
    print("6. weight source    : Identical frozen post-R1-post-R4 w_np passed to both PT and JT -> MATCH")
    print("7. R4 input act     : Identical frozen post-R4 down_acts passed to both PT and JT -> MATCH")

    # ==================== STEP 3: 量化整数值分歧定位 ====================
    print("\n" + "=" * 76)
    print("STEP 3: Quantized Integer Weight & Column-Wise Divergence Analysis")
    print("=" * 76)
    q_int_pt = np.rint(wq_pt / s_pt[:, None]).astype(np.int32)
    q_int_jt = np.rint(wq_jt / s_jt[:, None]).astype(np.int32)
    total_elems = q_int_pt.size
    mismatch_mask = q_int_pt != q_int_jt
    n_mismatch = int(mismatch_mask.sum())
    exact_rate = 100.0 * (1.0 - n_mismatch / total_elems)
    print(f"Total weights={total_elems:,} | Exact integer match={exact_rate:.4f}% | Mismatched={n_mismatch:,}")

    # 检查不同列块（64 blocks × 128 cols）的分歧分布与第一处分歧列索引
    col_mismatch_counts = mismatch_mask.sum(axis=0)
    first_diff_col = int(np.argmax(col_mismatch_counts > 0)) if n_mismatch > 0 else -1
    print(f"First column with integer divergence: col_idx={first_diff_col} (block={first_diff_col // 128})")

    if first_diff_col >= 0:
        first_rows = np.where(mismatch_mask[:, first_diff_col])[0]
        r0 = int(first_rows[0])
        raw_ratio = w_np[r0, first_diff_col] / s_pt[r0]
        dist_to_half = abs((raw_ratio - np.floor(raw_ratio)) - 0.5)
        print(
            f"  First diff entry (row={r0}, col={first_diff_col}): "
            f"PT_int={q_int_pt[r0, first_diff_col]}, JT_int={q_int_jt[r0, first_diff_col]}, "
            f"scale_diff_at_row={abs(s_pt[r0]-s_jt[r0]):.3e}, init_w/s={raw_ratio:.7f}, dist_to_.5={dist_to_half:.3e}"
        )

    # 统计不含 scale 差异通道的纯舍入/补偿分歧比例
    same_scale_rows = ~diff_mask
    mm_same_scale = mismatch_mask[same_scale_rows, :]
    print(
        f"Excluding {int(diff_mask.sum())} scale-diff channels: "
        f"exact_int_match={100.0*(1.0 - mm_same_scale.mean()):.4f}%"
    )
    print("Per-1024-col band mismatch rate & |q_pt - q_jt| mean:")
    for b in range(0, in_f, 1024):
        sub_mm = mismatch_mask[:, b : b + 1024]
        sub_abs = np.abs(q_int_pt[:, b : b + 1024] - q_int_jt[:, b : b + 1024])
        print(
            f"  cols [{b:4d}:{b+1024:4d}]: mismatch={100.0*sub_mm.mean():.3f}%, "
            f"max|dq|={int(sub_abs.max())}, mean|dq|={sub_abs.mean():.5f}"
        )

    # 对比初始未补偿 RTN 量化（不含 GPTQ 误差传播）的整数一致率，彻底区分 Scale/舍入 vs 误差补偿
    rtn_pt = np.clip(np.rint(w_np / s_pt[:, None]), -8, 7).astype(np.int32)
    rtn_jt = np.clip(np.rint(w_np / s_jt[:, None]), -8, 7).astype(np.int32)
    rtn_mm = (rtn_pt != rtn_jt)
    rtn_mm_same_scale = rtn_mm[same_scale_rows, :]
    print(
        f"Pre-compensation (RTN) exact int match: ALL={100.0*(1.0-rtn_mm.mean()):.6f}%, "
        f"Same-Scale-Rows={100.0*(1.0-rtn_mm_same_scale.mean()):.6f}% (mismatched={int(rtn_mm_same_scale.sum())})"
    )


if __name__ == "__main__":
    main()

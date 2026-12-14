"""Stage S2-A 预检测试：统一模型等价性、梯度检查点精确性、BF16/FP32 混合精度与 seq_len=2048 显存/耗时基线。"""

import ast
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jittor as jt
import torch

from spinquant_jittor.cayley_sgd import SGDG
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import fuse_layer_norms
from spinquant_jittor.spinquant_model import SpinQuantLlamaForCausalLM, cross_entropy_causal_lm
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1


def check_zero_pytorch_leak() -> None:
    """检查 spinquant_jittor/ 源码目录是否存在任何 torch 导入。"""
    pkg_dir = PROJECT_ROOT / "spinquant_jittor"
    leaks = []
    checked = 0
    for py_file in sorted(pkg_dir.rglob("*.py")):
        checked += 1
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
    print(f"[AST_CHECK] checked_files={checked}, leaks={leaks}")
    assert len(leaks) == 0, f"检测到 PyTorch 偷渡: {leaks}"


def load_base_llama() -> LlamaForCausalLM:
    """从官方 Safetensors 直接加载纯 Jittor FP32 Llama-3.2-1B 模型。"""
    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    return model


def get_gpu_used_mib() -> float:
    """通过 CUDA mem_get_info 查询当前显存实际占用（MiB）。"""
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 ** 2)


def main() -> None:
    """依次执行零泄露检查、关闭量化等价性、梯度检查点梯度一致性、BF16/FP32 混合精度与 2048 长度单步压测。"""
    print("=" * 72)
    print("Stage S2-A Pre-Check: Unified SpinQuant Model, Mixed Precision & 2048 VRAM")
    print(f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, PyTorch={torch.__version__}")
    print("=" * 72)

    check_zero_pytorch_leak()

    rng = np.random.default_rng(20250414)
    ids_short = jt.array(rng.integers(10, 50000, size=(1, 64), dtype=np.int32))

    # 1. 关闭量化时验证统一 SpinQuantLlamaForCausalLM (R1+R2+R3+R4) 与 Fused 基准严格等价
    print("\n--- Step 1: Unified Model Equivalence (FP32, Quantization OFF) ---")
    base_ref = load_base_llama()
    fuse_layer_norms(base_ref, do_center_embeddings=True)
    with jt.no_grad():
        logits_fused = base_ref(ids_short)["logits"].numpy()
    del base_ref
    jt.gc()

    sq_fp32 = SpinQuantLlamaForCausalLM(
        load_base_llama(),
        compute_dtype="float32",
        a_bits=4,
        k_bits=4,
        v_bits=4,
        enable_r3_had=True,
        enable_r4_had=True,
        gradient_checkpointing=False,
        init_seed=42,
    )
    with jt.no_grad():
        logits_sq_off = sq_fp32(ids_short, quant_enabled=False).numpy()
    m_equiv = compare_tensors(logits_fused, logits_sq_off)
    print(
        f"[UNIFIED_EQUIV QUANT_OFF] RelErr={m_equiv['rel_err']:.3e}, "
        f"CosSim={m_equiv['cos_sim']:.8f}, SQNR={m_equiv['sqnr_db']:.2f} dB"
    )
    assert m_equiv["rel_err"] < 1e-5, f"统一模型关闭量化等价性失败: {m_equiv}"

    # 2a. 验证显式逐层梯度检查点 vs 非检查点端到端反传（关闭量化，排除 4-bit 离散 round 1-ULP 跳变）
    print("\n--- Step 2a: Gradient Checkpointing Exactness (FP32, Quantization OFF, seq=32) ---")
    ids_32 = ids_short[:, :32]
    rot_params = sq_fp32.trainable_rotation_params()

    loss_nockpt = cross_entropy_causal_lm(sq_fp32(ids_32, quant_enabled=False), ids_32)
    grads_nockpt = jt.grad(loss_nockpt, rot_params)
    loss_nc_val = float(loss_nockpt.item())
    g_nc_r1 = grads_nockpt[0].numpy().copy()
    g_nc_r2_0 = grads_nockpt[1].numpy().copy()
    g_nc_r2_last = grads_nockpt[-1].numpy().copy()
    del loss_nockpt, grads_nockpt
    jt.gc()

    loss_c_val, grads_ckpt = sq_fp32.forward_and_backward_checkpointed(ids_32, ids_32, quant_enabled=False)
    g_c_r1 = grads_ckpt[0].numpy().copy()
    g_c_r2_0 = grads_ckpt[1].numpy().copy()
    g_c_r2_last = grads_ckpt[-1].numpy().copy()

    m_r1 = compare_tensors(g_nc_r1, g_c_r1)
    m_r2_0 = compare_tensors(g_nc_r2_0, g_c_r2_0)
    m_r2_l = compare_tensors(g_nc_r2_last, g_c_r2_last)
    print(
        f"[CKPT_EXACT QUANT_OFF] Loss_no_ckpt={loss_nc_val:.6f}, Loss_ckpt={loss_c_val:.6f}, "
        f"|dLoss|={abs(loss_nc_val - loss_c_val):.3e}"
    )
    print(
        f"[CKPT_GRADS QUANT_OFF] dR1_RelErr={m_r1['rel_err']:.3e} (SQNR={m_r1['sqnr_db']:.2f} dB) | "
        f"dR2_0_RelErr={m_r2_0['rel_err']:.3e} | dR2_15_RelErr={m_r2_l['rel_err']:.3e}"
    )
    assert abs(loss_nc_val - loss_c_val) < 1e-4
    assert m_r1["rel_err"] < 1e-4 and m_r2_0["rel_err"] < 1e-4 and m_r2_l["rel_err"] < 1e-4
    del grads_ckpt
    jt.gc()

    # 2b. 验证 W16A4KV4 下检查点前向与反向梯度（同时记录 FP32 W16A4KV4 基准 loss 供 Step 3 BF16 对照）
    print("\n--- Step 2b: Checkpointed W16A4KV4 Sanity (FP32, seq=32) ---")
    loss_c_val, grads_ckpt_q = sq_fp32.forward_and_backward_checkpointed(ids_32, ids_32, quant_enabled=True)
    r1_q_norm = float(np.linalg.norm(grads_ckpt_q[0].numpy()))
    r2_q_norm = float(np.linalg.norm(grads_ckpt_q[1].numpy()))
    print(
        f"[CKPT_W16A4KV4_FP32] Loss={loss_c_val:.6f}, ||dR1||_F={r1_q_norm:.4e}, ||dR2_0||_F={r2_q_norm:.4e}"
    )
    assert np.isfinite(loss_c_val) and np.isfinite(r1_q_norm) and r1_q_norm > 0.0

    del sq_fp32, grads_ckpt_q
    jt.gc()

    # 3. BF16 模型计算 + FP32 旋转参数混合精度核验 + seq_len=2048 单步前向/反向/SGDG 压测
    print("\n--- Step 3: BF16 Compute + FP32 R1/R2 Mixed-Precision & seq_len=2048 Benchmark ---")
    sq_bf16 = SpinQuantLlamaForCausalLM(
        load_base_llama(),
        compute_dtype="bfloat16",
        a_bits=4,
        k_bits=4,
        v_bits=4,
        enable_r3_had=True,
        enable_r4_had=True,
        gradient_checkpointing=True,
        init_seed=42,
    )

    # 核查 dtype 与冻结状态
    rot_params_bf16 = sq_bf16.trainable_rotation_params()
    assert len(rot_params_bf16) == 17, f"期望 17 个旋转矩阵，收到 {len(rot_params_bf16)}"
    for idx, rp in enumerate(rot_params_bf16):
        assert str(rp.dtype) == "float32", f"旋转参数 {idx} 应为 float32，实际 {rp.dtype}"
        assert rp.requires_grad, f"旋转参数 {idx} 应可训练"
    assert str(sq_bf16.embed_tokens.weight.dtype) == "bfloat16"
    assert str(sq_bf16.layers[0].q_proj.weight.dtype) == "bfloat16"
    assert not sq_bf16.layers[0].q_proj.weight.requires_grad
    print(
        f"[MIXED_PREC_CHECK] base_weights=bfloat16 (frozen), "
        f"trainable_rotations={len(rot_params_bf16)} x float32 (R1=2048x2048 + 16x R2=64x64)"
    )

    # 先用 seq=32 预热编译并核对 BF16 loss 与 FP32 loss 接近
    loss_bf16_32_val, g_bf16_32 = sq_bf16.forward_and_backward_checkpointed(ids_32, ids_32, quant_enabled=True)
    r1_grad_norm = float(np.linalg.norm(g_bf16_32[0].numpy()))
    r2_grad_norm = float(np.linalg.norm(g_bf16_32[1].numpy()))
    print(
        f"[BF16_SANITY seq=32] Loss_BF16={loss_bf16_32_val:.6f} (vs FP32={loss_c_val:.6f}), "
        f"||dR1||_F={r1_grad_norm:.4e}, ||dR2_0||_F={r2_grad_norm:.4e}"
    )
    assert np.isfinite(loss_bf16_32_val) and np.isfinite(r1_grad_norm) and r1_grad_norm > 0.0
    del g_bf16_32
    jt.gc()

    # 正式测量 seq_len=2048, micro_batch=1 单步显式检查点前向+反向+SGDG 更新耗时与峰值显存
    ids_2048 = jt.array(rng.integers(10, 50000, size=(1, 2048), dtype=np.int32))
    opt = SGDG(rot_params_bf16, lr=1.5, momentum=0.0, stiefel=True)

    vram_before = get_gpu_used_mib()
    jt.sync_all(True)
    t0 = time.perf_counter()
    loss_2048_val, grads_2048 = sq_bf16.forward_and_backward_checkpointed(ids_2048, ids_2048, quant_enabled=True)
    jt.sync_all(True)
    t_fwd_bwd = time.perf_counter() - t0
    vram_after_fb = get_gpu_used_mib()

    t2 = time.perf_counter()
    opt.step(grads_2048)
    jt.sync_all(True)
    t_opt = time.perf_counter() - t2
    vram_after_opt = get_gpu_used_mib()

    r1_orth_after = compute_ortho_err(sq_bf16.R1.numpy())
    r2_orth_after = max(compute_ortho_err(r2.numpy()) for r2 in sq_bf16.R2_list)
    est_100_steps_min = (8 * t_fwd_bwd + t_opt) * 100.0 / 60.0

    print(
        f"[BENCH seq=2048 micro_batch=1] Loss={loss_2048_val:.4f} | "
        f"fwd+bwd={t_fwd_bwd:.3f}s, sgdg={t_opt:.3f}s"
    )
    print(
        f"[VRAM MiB] before={vram_before:.1f}, after_fwd_bwd={vram_after_fb:.1f}, "
        f"after_opt={vram_after_opt:.1f} / 24564.0"
    )
    print(
        f"[POST_STEP_ORTHO] R1_err={r1_orth_after:.3e}, R2_max_err={r2_orth_after:.3e} | "
        f"Est_100steps(accum=8)={est_100_steps_min:.2f} min"
    )
    assert max(vram_after_fb, vram_after_opt) < 23500.0
    assert r1_orth_after < 1e-3 and r2_orth_after < 1e-3

    print("\nALL_STAGE_S2A_PRECHECK_PASSED")


if __name__ == "__main__":
    main()

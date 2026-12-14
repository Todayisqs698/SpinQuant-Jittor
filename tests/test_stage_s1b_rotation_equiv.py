"""Stage S1-B 验收测试：Norm 融合（含 embedding centering）与全模型 R1/R2/R3/R4 旋转等价性。"""

import ast
import os
import sys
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
import torch
from transformers import AutoModelForCausalLM

from spinquant_jittor.hadamard import random_orthogonal_matrix
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import (
    apply_r1_to_linear_weight,
    apply_r2_to_linear_weight,
    forward_with_dynamic_rotations,
    fuse_layer_norms,
    rotate_model_weights,
)
from spinquant_jittor.weight_loader import load_llama_weights_into_model
from utils.fuse_norm_utils import fuse_layer_norms as pt_fuse_layer_norms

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


def build_jittor_llama() -> LlamaForCausalLM:
    """从官方 Safetensors 直接加载纯 Jittor FP32 Llama-3.2-1B 模型。"""
    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    return model


def main() -> None:
    """在真实 Llama-3.2-1B 上依次验证官方 Norm 融合对齐、离线 R1/R2 折叠与动态 R1/R2/R3/R4 旋转等价性。"""
    print("=" * 72)
    print("Stage S1-B: Norm Fusion & Full-Model Rotation Equivalence (Llama-3.2-1B)")
    print(f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, PyTorch={torch.__version__}")
    print("=" * 72)

    check_zero_pytorch_leak()

    # 固定一组来自真实词表的测试输入（复用确定性种子）
    rng = np.random.default_rng(202504)
    input_ids_np = rng.integers(10, 50000, size=(2, 32), dtype=np.int32)
    input_ids_jt = jt.array(input_ids_np)
    input_ids_pt = torch.tensor(input_ids_np, dtype=torch.long, device="cuda")

    # 1. 加载原始纯 Jittor 模型并获取未融合基准 Logits
    print("\n--- Step 1: Unfused Baseline vs Pure RMSNorm Fusion (no centering) ---")
    model_jt = build_jittor_llama()
    with jt.no_grad():
        logits_orig = model_jt(input_ids_jt)["logits"].numpy()
    jt.sync_all(True)

    # 先验证不启用 embedding centering 时 RMSNorm 融合的严格数学等价性
    fuse_layer_norms(model_jt, do_center_embeddings=False)
    with jt.no_grad():
        logits_fused_nocenter = model_jt(input_ids_jt)["logits"].numpy()
    jt.sync_all(True)
    m_nocenter = compare_tensors(logits_orig, logits_fused_nocenter)
    print(
        f"[RMSNORM_FUSE_ONLY vs ORIG] RelErr={m_nocenter['rel_err']:.3e}, "
        f"MaxAbs={m_nocenter['max_abs_err']:.3e}, CosSim={m_nocenter['cos_sim']:.8f}, "
        f"SQNR={m_nocenter['sqnr_db']:.2f} dB"
    )
    assert m_nocenter["rel_err"] < 1e-5, f"纯 RMSNorm 融合不等价: {m_nocenter}"

    # 2. 重新加载并执行官方完整 fuse_layer_norms（含 embedding centering），与官方 PyTorch 对齐
    print("\n--- Step 2: Official fuse_layer_norms (with embedding centering) PT vs JT ---")
    del model_jt
    jt.gc()
    model_jt = build_jittor_llama()
    fuse_layer_norms(model_jt, do_center_embeddings=True)
    with jt.no_grad():
        logits_jt_fused = model_jt(input_ids_jt)["logits"].numpy()
    jt.sync_all(True)

    # 官方 PyTorch 对照（按 S0 规范解绑 tied embeddings 后调用官方 fuse_layer_norms）
    model_pt = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32)
    model_pt.config.tie_word_embeddings = False
    model_pt.lm_head.weight = torch.nn.Parameter(model_pt.model.embed_tokens.weight.detach().clone())
    pt_fuse_layer_norms(model_pt)
    model_pt = model_pt.cuda().eval()
    with torch.no_grad():
        logits_pt_fused = model_pt(input_ids_pt).logits.detach().cpu().numpy()
    del model_pt
    torch.cuda.empty_cache()

    m_pt_jt_fused = compare_tensors(logits_pt_fused, logits_jt_fused)
    m_center_delta = compare_tensors(logits_orig, logits_jt_fused)
    print(
        f"[OFFICIAL_FUSE PT vs JT] RelErr={m_pt_jt_fused['rel_err']:.3e}, "
        f"MaxAbs={m_pt_jt_fused['max_abs_err']:.3e}, CosSim={m_pt_jt_fused['cos_sim']:.8f}, "
        f"SQNR={m_pt_jt_fused['sqnr_db']:.2f} dB"
    )
    print(
        f"[INFO: embedding_centering effect vs orig] RelErr={m_center_delta['rel_err']:.3e}, "
        f"MaxAbs={m_center_delta['max_abs_err']:.3e}"
    )
    assert m_pt_jt_fused["rel_err"] < 1e-5, f"官方 fuse_layer_norms 跨框架对齐失败: {m_pt_jt_fused}"

    # 3. 构造 R1 (2048x2048) 与 16 层 R2 (64x64)，验证动态旋转前向与 Fused 基准等价性
    print("\n--- Step 3: Dynamic R1/R2 & R1/R2/R3/R4 Equivalence (Quantization OFF) ---")
    hidden_size = model_jt.config.hidden_size
    head_dim = hidden_size // model_jt.config.num_attention_heads
    num_layers = model_jt.config.num_hidden_layers

    R1 = random_orthogonal_matrix(hidden_size, seed=101, dtype="float32")
    R2_list = [random_orthogonal_matrix(head_dim, seed=200 + i, dtype="float32") for i in range(num_layers)]
    r1_orth = compute_ortho_err(R1.numpy())
    r2_orth_max = max(compute_ortho_err(r2.numpy()) for r2 in R2_list)
    print(f"[ROT_ORTHO] R1_err={r1_orth:.3e}, R2_max_err={r2_orth_max:.3e} (n_layers={num_layers}, head_dim={head_dim})")

    with jt.no_grad():
        logits_dyn_r12 = forward_with_dynamic_rotations(
            model_jt, input_ids_jt, R1, R2_list, enable_r3_had=False, enable_r4_had=False
        ).numpy()
        logits_dyn_r1234 = forward_with_dynamic_rotations(
            model_jt, input_ids_jt, R1, R2_list, enable_r3_had=True, enable_r4_had=True
        ).numpy()
    jt.sync_all(True)

    m_dyn_r12 = compare_tensors(logits_jt_fused, logits_dyn_r12)
    m_dyn_r1234 = compare_tensors(logits_jt_fused, logits_dyn_r1234)
    print(
        f"[DYNAMIC R1+R2 vs FUSED] RelErr={m_dyn_r12['rel_err']:.3e}, "
        f"MaxAbs={m_dyn_r12['max_abs_err']:.3e}, CosSim={m_dyn_r12['cos_sim']:.8f}, "
        f"SQNR={m_dyn_r12['sqnr_db']:.2f} dB"
    )
    print(
        f"[DYNAMIC R1+R2+R3+R4 vs FUSED] RelErr={m_dyn_r1234['rel_err']:.3e}, "
        f"MaxAbs={m_dyn_r1234['max_abs_err']:.3e}, CosSim={m_dyn_r1234['cos_sim']:.8f}, "
        f"SQNR={m_dyn_r1234['sqnr_db']:.2f} dB"
    )
    assert m_dyn_r12["rel_err"] < 1e-5, f"动态 R1+R2 旋转不等价: {m_dyn_r12}"
    assert m_dyn_r1234["rel_err"] < 1e-5, f"动态 R1+R2+R3+R4 旋转不等价: {m_dyn_r1234}"

    # 3b. 逐张量核对 Layer 0 的 q_proj/v_proj/o_proj/down_proj 旋转权重与官方 train_utils/quant_linear.py 转置方向一致
    print("\n--- Step 3b: Transpose Direction Tensor Alignment vs Official quant_linear.py ---")
    l0 = model_jt.model.layers[0]
    r1_pt = torch.tensor(R1.numpy(), dtype=torch.float64, device="cuda")
    r2_pt = torch.tensor(R2_list[0].numpy(), dtype=torch.float64, device="cuda")

    def _check_w(name: str, w_jt_rot: jt.Var, w_pt_rot: torch.Tensor) -> None:
        m = compare_tensors(w_pt_rot.float().cpu().numpy(), w_jt_rot.numpy())
        print(f"[TENSOR_ALIGN L0.{name}] RelErr={m['rel_err']:.3e}, MaxAbs={m['max_abs_err']:.3e}")
        assert m["rel_err"] < 1e-6, f"Layer 0 {name} 旋转转置方向与官方不一致: {m}"

    wq_pt = torch.tensor(l0.self_attn.q_proj.weight.numpy(), dtype=torch.float64, device="cuda") @ r1_pt
    _check_w("q_proj", apply_r1_to_linear_weight(l0.self_attn.q_proj.weight, R1, transpose=False), wq_pt)

    wv_base = torch.tensor(l0.self_attn.v_proj.weight.numpy(), dtype=torch.float64, device="cuda") @ r1_pt
    wv_t = wv_base.t()
    wv_pt = (wv_t.reshape(-1, wv_t.shape[-1] // head_dim, head_dim) @ r2_pt).reshape(wv_t.shape).t()
    wv_jt = apply_r2_to_linear_weight(
        apply_r1_to_linear_weight(l0.self_attn.v_proj.weight, R1, transpose=False), R2_list[0], transpose=False
    )
    _check_w("v_proj", wv_jt, wv_pt)

    wo_base = r1_pt.t() @ torch.tensor(l0.self_attn.o_proj.weight.numpy(), dtype=torch.float64, device="cuda")
    wo_pt = (wo_base.reshape(-1, wo_base.shape[-1] // head_dim, head_dim) @ r2_pt).reshape(wo_base.shape)
    wo_jt = apply_r2_to_linear_weight(
        apply_r1_to_linear_weight(l0.self_attn.o_proj.weight, R1, transpose=True), R2_list[0], transpose=True
    )
    _check_w("o_proj", wo_jt, wo_pt)

    wd_pt = r1_pt.t() @ torch.tensor(l0.mlp.down_proj.weight.numpy(), dtype=torch.float64, device="cuda")
    _check_w("down_proj", apply_r1_to_linear_weight(l0.mlp.down_proj.weight, R1, transpose=True), wd_pt)

    # 4. 执行离线权重折叠 rotate_model_weights，验证与 Fused 基准及动态旋转三方等价
    print("\n--- Step 4: Offline Weight Folding (R1+R2) vs Fused & Dynamic ---")
    rotate_model_weights(model_jt, R1, R2_list=R2_list)
    with jt.no_grad():
        logits_offline_r12 = model_jt(input_ids_jt)["logits"].numpy()
    jt.sync_all(True)

    m_off_vs_fused = compare_tensors(logits_jt_fused, logits_offline_r12)
    m_off_vs_dyn = compare_tensors(logits_dyn_r12, logits_offline_r12)
    top1_match = float(
        np.mean(np.argmax(logits_jt_fused, axis=-1) == np.argmax(logits_offline_r12, axis=-1))
    ) * 100.0
    print(
        f"[OFFLINE R1+R2 vs FUSED] RelErr={m_off_vs_fused['rel_err']:.3e}, "
        f"MaxAbs={m_off_vs_fused['max_abs_err']:.3e}, CosSim={m_off_vs_fused['cos_sim']:.8f}, "
        f"SQNR={m_off_vs_fused['sqnr_db']:.2f} dB, Top1Match={top1_match:.2f}%"
    )
    print(
        f"[OFFLINE vs DYNAMIC R1+R2] RelErr={m_off_vs_dyn['rel_err']:.3e}, "
        f"MaxAbs={m_off_vs_dyn['max_abs_err']:.3e}, SQNR={m_off_vs_dyn['sqnr_db']:.2f} dB"
    )
    assert m_off_vs_fused["rel_err"] < 1e-5, f"离线 R1+R2 折叠不等价: {m_off_vs_fused}"
    assert m_off_vs_dyn["rel_err"] < 1e-5, f"离线折叠与动态旋转不一致: {m_off_vs_dyn}"

    print("\nALL_STAGE_S1B_ROTATION_EQUIV_TESTS_PASSED")


if __name__ == "__main__":
    main()

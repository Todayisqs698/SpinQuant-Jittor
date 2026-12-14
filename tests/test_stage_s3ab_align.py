"""Stage S3-A & S3-B 联合验收测试：旋转权重离线/动态等价性、128×2048 校准集锁定、及 GPTQ/RTN 三层对齐。"""

import ast
import importlib.machinery
import json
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

from spinquant_jittor.data_blocks import compute_file_sha256
from spinquant_jittor.gptq import GPTQ as JtGPTQ
from spinquant_jittor.gptq import WeightQuantizer as JtWeightQuantizer
from spinquant_jittor.gptq import rtn_quantize_model
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import (
    forward_with_dynamic_rotations,
    fuse_layer_norms,
    rotate_model_weights,
)
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1


def check_zero_pytorch_leak() -> None:
    """检查 spinquant_jittor/ 源码目录零 torch 导入。"""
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
    """从官方 Safetensors 直接加载纯 Jittor FP32 Llama-3.2-1B。"""
    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    return model


def lock_gptq_calib_cache() -> np.ndarray:
    """从已锁定的 WikiText-2 train 2048-token 分块中固定抽取前 128 块并保存 SHA256。"""
    src_path = PROJECT_ROOT / "data" / "wikitext2_train_blocks_2048_llama32.npy"
    dst_path = PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy"
    meta_path = dst_path.with_suffix(".json")

    blocks = np.load(src_path)
    block_ids = list(range(128))
    calib = blocks[block_ids].astype(np.int32)
    np.save(dst_path, calib)
    sha = compute_file_sha256(dst_path)
    meta = {
        "source_file": str(src_path),
        "source_sha256": compute_file_sha256(src_path),
        "num_samples": 128,
        "seq_len": 2048,
        "block_ids": block_ids,
        "dtype": "int32",
        "sha256": sha,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CALIB_LOCK] shape={calib.shape}, block_ids=0..127, sha256={sha}")
    return calib


def compare_gptq_layer(name: str, w_np: np.ndarray, x_batches: list, strict_wq: bool = False) -> None:
    """使用完全相同的冻结权重与激活批次对比官方 PyTorch GPTQ 与纯 Jittor GPTQ。"""
    out_f, in_f = w_np.shape
    device = torch.device("cuda")

    # 1. 官方 PyTorch GPTQ
    lin_pt = tnn.Linear(in_f, out_f, bias=False).to(device)
    lin_pt.weight.data = torch.tensor(w_np, device=device, dtype=torch.float32)
    gptq_pt = PtGPTQ(lin_pt)
    gptq_pt.quantizer = PtWeightQuantizer()
    gptq_pt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
    for xb in x_batches:
        gptq_pt.add_batch(torch.tensor(xb, device=device, dtype=torch.float32), None)
    H_pt = gptq_pt.H.detach().cpu().numpy().copy()
    # 注意官方 fasterquant 需要 export_to_et=True 才会把 Q 写回 self.layer.weight.data
    gptq_pt.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
    wq_pt = lin_pt.weight.detach().cpu().numpy()
    s_pt = gptq_pt.quantizer.scale.detach().cpu().numpy()

    # 2. 纯 Jittor GPTQ
    lin_jt = jnn.Linear(in_f, out_f, bias=False)
    lin_jt.weight.assign(jt.array(w_np, dtype="float32"))
    gptq_jt = JtGPTQ(lin_jt)
    gptq_jt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)
    for xb in x_batches:
        gptq_jt.add_batch(jt.array(xb, dtype="float32"))
    H_jt = gptq_jt.H.numpy().copy()
    gptq_jt.fasterquant(blocksize=128, percdamp=0.01, actorder=False)
    wq_jt = lin_jt.weight.numpy()
    s_jt = gptq_jt.quantizer.scale.numpy()

    m_h = compare_tensors(H_pt, H_jt)
    m_s = compare_tensors(s_pt, s_jt)
    m_w = compare_tensors(wq_pt, wq_jt)

    # 3. 验证量化后线性层输出对齐及 GPTQ 目标函数（相对输出重构误差）一致性
    x_eval = x_batches[0].astype(np.float32)
    y_fp = x_eval @ w_np.T
    y_pt = x_eval @ wq_pt.T
    y_jt = x_eval @ wq_jt.T
    m_y = compare_tensors(y_pt, y_jt)
    obj_pt = compare_tensors(y_fp, y_pt)["rel_err"]
    obj_jt = compare_tensors(y_fp, y_jt)["rel_err"]

    print(
        f"[{name} ({out_f}x{in_f})] H_RelErr={m_h['rel_err']:.3e} | Scale_RelErr={m_s['rel_err']:.3e} | "
        f"Wq_CosSim={m_w['cos_sim']:.6f} (RelErr={m_w['rel_err']:.3e}) | "
        f"Out_RelErr={m_y['rel_err']:.3e} (SQNR={m_y['sqnr_db']:.2f} dB) | "
        f"QuantObj(PT={obj_pt:.5f}, JT={obj_jt:.5f}, |d|={abs(obj_pt - obj_jt):.2e})"
    )
    assert m_h["rel_err"] < 1e-5, f"{name} Hessian 对齐失败: {m_h}"
    assert m_s["rel_err"] < 1e-3 and m_s["cos_sim"] > 0.999999, f"{name} WeightQuantizer scale 对齐失败: {m_s}"
    if strict_wq:
        assert m_w["rel_err"] < 1e-5, f"{name} 满秩数学层权重对齐失败: {m_w}"
        assert m_y["rel_err"] < 1e-5, f"{name} 满秩数学层输出对齐失败: {m_y}"
    else:
        assert m_w["cos_sim"] > 0.995, f"{name} 真实层量化权重余弦相似度过低: {m_w}"
        assert m_y["cos_sim"] > 0.999, f"{name} 真实层量化输出余弦相似度过低: {m_y}"
    assert abs(obj_pt - obj_jt) < 1e-4, f"{name} GPTQ 重构目标函数差异过大: PT={obj_pt}, JT={obj_jt}"


def main() -> None:
    """依次执行 Stage S3-A（旋转校验与校准锁定）和 Stage S3-B（GPTQ/RTN 三层对齐）。"""
    print("=" * 76)
    print("Stage S3-A & S3-B: Rotation Folding, Calib Lock & 3-Level GPTQ/RTN Alignment")
    print(f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, PyTorch={torch.__version__}")
    print("=" * 76)

    check_zero_pytorch_leak()

    # ==================== STAGE S3-A ====================
    print("\n--- Stage S3-A: Checkpoint Audit, Calib Lock & Dynamic vs Offline Folding ---")
    calib_blocks = lock_gptq_calib_cache()

    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    for ckpt_name in [
        "stage_s2_init_spinq_had_R.npz",
        "stage_s2_jittor_spinq_had_R.npz",
        "stage_s2_pytorch_ref_spinq_had_R.npz",
    ]:
        p = ckpt_dir / ckpt_name
        sha = compute_file_sha256(p)
        d = np.load(p)
        r1_o = compute_ortho_err(d["R1"])
        r2_o = max(compute_ortho_err(d[f"model.layers.{i}.self_attn.R2"]) for i in range(16))
        print(f"[CKPT_AUDIT] {ckpt_name} | sha256={sha[:16]}... | R1_orth={r1_o:.3e} | R2_max_orth={r2_o:.3e}")
        assert r1_o < 1e-4 and r2_o < 1e-4

    # 验证学习后的 stage_s2_jittor_spinq_had_R.npz 动态旋转 vs 离线折叠（关闭量化 RelErr < 1e-5）
    jt_rot = np.load(ckpt_dir / "stage_s2_jittor_spinq_had_R.npz")
    R1_jt = jt.array(jt_rot["R1"], dtype="float32")
    R2_jt_list = [jt.array(jt_rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(16)]

    test_ids = jt.array(calib_blocks[:2, :32])
    model_dyn = load_base_llama()
    fuse_layer_norms(model_dyn, do_center_embeddings=True)
    with jt.no_grad():
        logits_fused = model_dyn(test_ids)["logits"].numpy()
        logits_dyn = forward_with_dynamic_rotations(
            model_dyn, test_ids, R1_jt, R2_jt_list, enable_r3_had=False, enable_r4_had=False
        ).numpy()

    rotate_model_weights(model_dyn, R1_jt, R2_list=R2_jt_list)
    with jt.no_grad():
        logits_off = model_dyn(test_ids)["logits"].numpy()

    m_dyn_off = compare_tensors(logits_dyn, logits_off)
    m_fused_off = compare_tensors(logits_fused, logits_off)
    print(
        f"[S3A_FOLD_EQUIV (Learned R1/R2, Quant OFF)] "
        f"Dyn_vs_Off RelErr={m_dyn_off['rel_err']:.3e} (SQNR={m_dyn_off['sqnr_db']:.2f} dB) | "
        f"Fused_vs_Off RelErr={m_fused_off['rel_err']:.3e} (SQNR={m_fused_off['sqnr_db']:.2f} dB)"
    )
    assert m_dyn_off["rel_err"] < 1e-5 and m_fused_off["rel_err"] < 1e-5

    # ==================== STAGE S3-B ====================
    print("\n--- Stage S3-B Level 1: GPTQ Math Layer (Synthetic 512x256) ---")
    rng = np.random.default_rng(20250414)
    w_syn = (rng.standard_normal((512, 256)) * 0.05).astype(np.float32)
    x_syn_batches = [rng.standard_normal((4, 64, 256)).astype(np.float32) for _ in range(4)]
    compare_gptq_layer("GPTQ_L1_SYNTHETIC", w_syn, x_syn_batches, strict_wq=True)

    print("\n--- Stage S3-B Level 2: Real Llama-3.2-1B Layer 0 q_proj & down_proj Alignment ---")
    l0 = model_dyn.model.layers[0]
    # 冻结真实校准激活（4 条 256-token 序列）
    q_acts, down_acts = [], []
    with jt.no_grad():
        for b in range(4):
            ids_b = jt.array(calib_blocks[b : b + 1, :256])
            h = model_dyn.model.embed_tokens(ids_b)
            hn = l0.input_layernorm(h)
            q_acts.append(hn.numpy())
            # 构造 down_proj 真实输入（带 R4 Hadamard）
            inter = jnn.silu(l0.mlp.gate_proj(hn)) * l0.mlp.up_proj(hn)
            down_acts.append(matmul_hadU(inter).numpy())

    compare_gptq_layer("GPTQ_L2_REAL_L0_QPROJ", l0.self_attn.q_proj.weight.numpy().copy(), q_acts)
    w_down_r4 = matmul_hadU(l0.mlp.down_proj.weight.float32()).numpy().copy()
    compare_gptq_layer("GPTQ_L2_REAL_L0_DOWNPROJ_R4", w_down_r4, down_acts)

    print("\n--- Stage S3-B Level 3: Full-Model RTN W4 Sanity Check ---")
    del model_dyn
    jt.gc()
    model_rtn = load_base_llama()
    rtn_info = rtn_quantize_model(model_rtn, bits=4, sym=True, mse=True)
    with jt.no_grad():
        logits_rtn = model_rtn(test_ids)["logits"].numpy()
    assert np.all(np.isfinite(logits_rtn)), "RTN W4 输出包含 NaN/Inf"
    print(
        f"[RTN_W4_SANITY] quantized_linears={rtn_info['quantized_linear_count']}, "
        f"logits_finite=True, logits_std={float(np.std(logits_rtn)):.4f}"
    )

    print("\nALL_STAGE_S3AB_TESTS_PASSED")


if __name__ == "__main__":
    main()

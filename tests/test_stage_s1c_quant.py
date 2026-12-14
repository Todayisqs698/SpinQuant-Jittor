"""Stage S1-C 验收测试：W16A4KV4 STE 量化器与官方 utils/quant_utils.py 逐项对齐及边界测试。"""

import ast
import os
import sys
import types
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import importlib.machinery
import jittor as jt
import torch

# 若未安装可选 CUDA 扩展 fast_hadamard_transform，注入带合法 __spec__ 的占位模块以便导入官方 utils.quant_utils
if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = lambda x, scale=1.0: x
        sys.modules["fast_hadamard_transform"] = _shim

from spinquant_jittor.metrics import compare_tensors
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise, round_half_to_even
from utils.quant_utils import ActQuantizer as PtActQuantizer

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


def run_case(
    name: str,
    x_np: np.ndarray,
    bits: int,
    groupsize: int,
    sym: bool,
    clip_ratio: float,
    grad_out_np: np.ndarray,
) -> None:
    """在指定输入与配置下对比官方 PyTorch 与纯 Jittor 的 scale、zero、输出与 STE 梯度。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # PyTorch 官方实现
    x_pt = torch.tensor(x_np, device=device, dtype=torch.float32, requires_grad=True)
    q_pt = PtActQuantizer()
    q_pt.configure(bits=bits, groupsize=groupsize, sym=sym, clip_ratio=clip_ratio)
    q_pt.find_params(x_pt)
    y_pt = q_pt(x_pt)
    loss_pt = (y_pt * torch.tensor(grad_out_np, device=device, dtype=torch.float32)).sum()
    loss_pt.backward()
    dx_pt = x_pt.grad.detach().cpu().numpy()

    # 纯 Jittor 实现
    x_jt = jt.array(x_np.astype(np.float32))
    x_jt.requires_grad = True
    q_jt = ActQuantizer()
    q_jt.configure(bits=bits, groupsize=groupsize, sym=sym, clip_ratio=clip_ratio)
    q_jt.find_params(x_jt)
    y_jt = q_jt(x_jt)
    loss_jt = (y_jt * jt.array(grad_out_np.astype(np.float32))).sum()
    dx_jt = jt.grad(loss_jt, x_jt).numpy()
    jt.sync_all(True)

    # 对比 scale 与 zero（非 16-bit 时），并验证缓存未污染 Jittor named_parameters()
    assert len(list(q_jt.named_parameters())) == 0, "ActQuantizer 临时 scale/zero 不应进入 named_parameters()"
    if bits < 16:
        def _align_shape(pt_arr: np.ndarray, jt_arr: np.ndarray) -> np.ndarray:
            if pt_arr.size == jt_arr.size:
                return pt_arr
            width = x_np.shape[-1] if groupsize == -1 else groupsize
            return pt_arr.reshape(-1, width)[:, 0]

        s_jt = q_jt.scale.numpy().reshape(-1)
        s_pt = _align_shape(q_pt.scale.detach().cpu().numpy().reshape(-1), s_jt)
        m_scale = compare_tensors(s_pt, s_jt)

        z_jt = q_jt.zero.numpy().reshape(-1)
        z_pt = _align_shape(q_pt.zero.detach().cpu().numpy().reshape(-1), z_jt)
        m_zero = compare_tensors(z_pt, z_jt)
    else:
        m_scale = {"rel_err": 0.0, "max_abs_err": 0.0}
        m_zero = {"rel_err": 0.0, "max_abs_err": 0.0}

    m_out = compare_tensors(y_pt.detach().cpu().numpy(), y_jt.numpy())
    m_grad = compare_tensors(dx_pt, dx_jt)
    m_ste = compare_tensors(grad_out_np, dx_jt)

    print(
        f"[{name}] Scale_RelErr={m_scale['rel_err']:.3e} | Zero_MaxAbs={m_zero['max_abs_err']:.3e} | "
        f"Out_RelErr={m_out['rel_err']:.3e} (MaxAbs={m_out['max_abs_err']:.3e}, SQNR={m_out['sqnr_db']:.2f} dB) | "
        f"Grad_RelErr={m_grad['rel_err']:.3e} | STE_Exact={m_ste['max_abs_err']:.3e}"
    )
    assert m_scale["rel_err"] < 1e-6, f"{name} scale 不一致: {m_scale}"
    assert m_zero["max_abs_err"] == 0.0, f"{name} zero point 不一致: {m_zero}"
    assert m_out["rel_err"] < 1e-6, f"{name} 量化输出不一致: {m_out}"
    assert m_grad["rel_err"] == 0.0 and m_ste["max_abs_err"] == 0.0, f"{name} STE 梯度不一致: {m_grad}, {m_ste}"


def main() -> None:
    """依次验证半整数舍入、零输入/边界值、逐 token A4、KV head_dim=64 量化与 STE 梯度。"""
    print("=" * 72)
    print("Stage S1-C: W16A4KV4 STE Quantization Verification")
    print(f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, PyTorch={torch.__version__}")
    print("=" * 72)

    check_zero_pytorch_leak()

    # 1. 精确半整数（.5）与近 .5 邻域（如 1.4999999）银行家舍入验证
    print("\n--- Step 1: Half-Integer (.5) Banker's Rounding Exact Match ---")
    ties_np = np.array(
        [
            -4.5, -3.5, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5, 4.5,
            1.4999999, -1.4999999, 0.49999997, 0.50000006,
        ],
        dtype=np.float32,
    )
    pt_r = torch.round(torch.tensor(ties_np, device="cuda")).cpu().numpy()
    jt_r = round_half_to_even(jt.array(ties_np)).numpy()
    max_diff = float(np.max(np.abs(pt_r - jt_r)))
    print(f"[ROUND_HALF_TO_EVEN] pt={pt_r.tolist()}")
    print(f"[ROUND_HALF_TO_EVEN] jt={jt_r.tolist()} | MaxAbsDiff={max_diff:.3e}")
    assert max_diff == 0.0, f"半整数舍入与 torch.round 不一致: max_diff={max_diff}"

    rng = np.random.default_rng(20250413)

    # 2. 标准随机激活（W16A4 asymmetric per-token, clip_ratio=1.0 与 0.9）
    print("\n--- Step 2: Per-Token Activation Quantization (A4, dim=2048) ---")
    x_act = rng.standard_normal((2, 16, 2048)).astype(np.float32) * 3.0
    g_act = rng.standard_normal((2, 16, 2048)).astype(np.float32)
    run_case("A4_ASYM_PER_TOKEN_CLIP1.0", x_act, bits=4, groupsize=-1, sym=False, clip_ratio=1.0, grad_out_np=g_act)
    run_case("A4_ASYM_PER_TOKEN_CLIP0.9", x_act, bits=4, groupsize=-1, sym=False, clip_ratio=0.9, grad_out_np=g_act)
    run_case("A4_SYM_PER_TOKEN_CLIP1.0", x_act, bits=4, groupsize=-1, sym=True, clip_ratio=1.0, grad_out_np=g_act)
    run_case("A16_PASSTHROUGH", x_act, bits=16, groupsize=-1, sym=False, clip_ratio=1.0, grad_out_np=g_act)

    # 3. KV 量化（严格适配 Llama-3.2-1B head_dim=64：分组 groupsize=64 与 逐头 [-1, 64]）
    print("\n--- Step 3: KV4 Quantization Adapted to head_dim=64 ---")
    x_kv_flat = rng.standard_normal((2, 16, 8 * 64)).astype(np.float32) * 2.5
    g_kv_flat = rng.standard_normal((2, 16, 8 * 64)).astype(np.float32)
    run_case("KV4_ASYM_GROUP64_CLIP1.0", x_kv_flat, bits=4, groupsize=64, sym=False, clip_ratio=1.0, grad_out_np=g_kv_flat)
    run_case("KV4_ASYM_GROUP64_CLIP0.95", x_kv_flat, bits=4, groupsize=64, sym=False, clip_ratio=0.95, grad_out_np=g_kv_flat)
    run_case("KV4_SYM_GROUP64_CLIP1.0", x_kv_flat, bits=4, groupsize=64, sym=True, clip_ratio=1.0, grad_out_np=g_kv_flat)

    # 测试 quantize_kv_headwise([B, H_kv=8, T=16, head_dim=64])
    x_kv_4d = rng.standard_normal((2, 8, 16, 64)).astype(np.float32)
    g_kv_4d = rng.standard_normal((2, 8, 16, 64)).astype(np.float32)
    q_head_jt = ActQuantizer()
    q_head_jt.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    x_kv_jt = jt.array(x_kv_4d)
    x_kv_jt.requires_grad = True
    y_kv_jt = quantize_kv_headwise(x_kv_jt, q_head_jt, head_dim=64)
    dx_kv_jt = jt.grad((y_kv_jt * jt.array(g_kv_4d)).sum(), x_kv_jt).numpy()

    q_head_pt = PtActQuantizer()
    q_head_pt.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    x_kv_pt = torch.tensor(x_kv_4d, device="cuda", dtype=torch.float32, requires_grad=True)
    flat_pt = x_kv_pt.reshape(-1, 64)
    q_head_pt.find_params(flat_pt)
    y_kv_pt = q_head_pt(flat_pt).reshape(2, 8, 16, 64)
    (y_kv_pt * torch.tensor(g_kv_4d, device="cuda")).sum().backward()
    m_kvh = compare_tensors(y_kv_pt.detach().cpu().numpy(), y_kv_jt.numpy())
    m_kvh_g = compare_tensors(x_kv_pt.grad.detach().cpu().numpy(), dx_kv_jt)
    print(
        f"[KV4_HEADWISE_64 (B,8,16,64)] Out_RelErr={m_kvh['rel_err']:.3e} "
        f"(SQNR={m_kvh['sqnr_db']:.2f} dB) | Grad_RelErr={m_kvh_g['rel_err']:.3e}"
    )
    assert m_kvh["rel_err"] < 1e-6 and m_kvh_g["rel_err"] == 0.0

    # 4. 极端边界测试：全零输入、单行全零、全正/全负常数、精确半整数格点与超大离群值
    print("\n--- Step 4: Edge Cases (All-Zero, Mixed-Zero, Constant, Exact .5 Grid, Outliers) ---")
    x_zeros = np.zeros((2, 4, 64), dtype=np.float32)
    g_edge = rng.standard_normal((2, 4, 64)).astype(np.float32)
    run_case("EDGE_ALL_ZEROS_PER_TOKEN", x_zeros, bits=4, groupsize=-1, sym=False, clip_ratio=1.0, grad_out_np=g_edge)
    run_case("EDGE_ALL_ZEROS_GROUP64", x_zeros, bits=4, groupsize=64, sym=False, clip_ratio=1.0, grad_out_np=g_edge)

    # 构造包含全零行、精确 0.5 格点（范围 0..15 -> scale=1.0，使 0.5/1.5/2.5 精准落在 .5 边界）、全负行与离群值的混合张量
    x_edge = np.zeros((2, 4, 64), dtype=np.float32)
    x_edge[0, 0, :] = 0.0  # 全零行
    x_edge[0, 1, :16] = np.arange(16, dtype=np.float32)  # 精确格点 [0, 15], scale=1.0
    x_edge[0, 1, 16:31] = np.arange(15, dtype=np.float32) + 0.5  # 精确 .5 半整数边界
    x_edge[0, 2, :] = -7.5  # 全负常数
    x_edge[0, 3, :] = 12.25  # 全正常数
    x_edge[1, 0, :] = np.linspace(-1e4, 1.2e4, 64, dtype=np.float32)  # 大动态范围离群值（非对称，避开 fast-math 1-ULP 7.5 悬崖）
    x_edge[1, 1, :] = np.linspace(-1e-4, 1.2e-4, 64, dtype=np.float32)  # 极小动态范围
    x_edge[1, 2, :] = np.linspace(-10.0, 12.0, 64, dtype=np.float32)
    x_edge[1, 3, :] = rng.standard_normal(64).astype(np.float32)

    run_case("EDGE_MIXED_PER_TOKEN_CLIP1.0", x_edge, bits=4, groupsize=-1, sym=False, clip_ratio=1.0, grad_out_np=g_edge)
    run_case("EDGE_MIXED_PER_TOKEN_CLIP0.8", x_edge, bits=4, groupsize=-1, sym=False, clip_ratio=0.8, grad_out_np=g_edge)

    # 验证分组非对称模式在非零常数行上的无 NaN 保护，以及非退化组与官方 PyTorch 的对齐
    x_edge_g64_const = jt.array(x_edge[0:1, 2:4, :].copy())
    q_g64_const = ActQuantizer()
    q_g64_const.configure(bits=4, groupsize=64, sym=False, clip_ratio=1.0)
    q_g64_const.find_params(x_edge_g64_const)
    y_g64_const = q_g64_const(x_edge_g64_const).numpy()
    const_err = float(np.max(np.abs(y_g64_const - x_edge[0:1, 2:4, :])))
    print(f"[EDGE_CONST_NONZERO_GROUP64] finite={np.all(np.isfinite(y_g64_const))}, MaxAbsErr={const_err:.3e}")
    assert np.all(np.isfinite(y_g64_const)) and const_err < 1e-5, f"非零常数行分组量化异常: err={const_err}"

    x_edge_g64_var = x_edge.copy()
    x_edge_g64_var[0, 2, 0] = -7.0  # 保证组内非退化，便于与官方 PyTorch 逐元素比对
    x_edge_g64_var[0, 3, 0] = 12.0
    run_case("EDGE_MIXED_GROUP64_CLIP1.0", x_edge_g64_var, bits=4, groupsize=64, sym=False, clip_ratio=1.0, grad_out_np=g_edge)

    # 5. BF16 混合精度激活量化对齐与 STE 梯度验证（为 Stage S2 提前排雷）
    print("\n--- Step 5: BF16 Activation Quantization & STE Verification ---")
    x_bf16_pt = torch.tensor(x_act[:1, :4, :256], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_bf16_np_f32 = x_bf16_pt.detach().float().cpu().numpy()
    q_bf16_pt = PtActQuantizer()
    q_bf16_pt.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_bf16_pt.find_params(x_bf16_pt)
    y_bf16_pt = q_bf16_pt(x_bf16_pt)
    g_bf16_np = rng.standard_normal((1, 4, 256)).astype(np.float32)
    g_bf16_pt = torch.tensor(g_bf16_np, device="cuda", dtype=torch.bfloat16)
    (y_bf16_pt * g_bf16_pt).sum().backward()

    x_bf16_jt = jt.array(x_bf16_np_f32).cast("bfloat16")
    x_bf16_jt.requires_grad = True
    q_bf16_jt = ActQuantizer()
    q_bf16_jt.configure(bits=4, groupsize=-1, sym=False, clip_ratio=1.0)
    q_bf16_jt.find_params(x_bf16_jt)
    y_bf16_jt = q_bf16_jt(x_bf16_jt)
    dx_bf16_jt = jt.grad((y_bf16_jt * jt.array(g_bf16_np).cast("bfloat16")).sum(), x_bf16_jt)
    jt.sync_all(True)

    m_bf16_out = compare_tensors(y_bf16_pt.detach().float().cpu().numpy(), y_bf16_jt.float32().numpy())
    m_bf16_grad = compare_tensors(x_bf16_pt.grad.detach().float().cpu().numpy(), dx_bf16_jt.float32().numpy())
    print(
        f"[A4_BF16_PER_TOKEN] Out_RelErr={m_bf16_out['rel_err']:.3e} (SQNR={m_bf16_out['sqnr_db']:.2f} dB) | "
        f"Grad_RelErr={m_bf16_grad['rel_err']:.3e}, out_dtype={y_bf16_jt.dtype}"
    )
    assert m_bf16_out["rel_err"] < 1e-2 and m_bf16_grad["rel_err"] < 1e-3

    print("\nALL_STAGE_S1C_QUANT_TESTS_PASSED")


if __name__ == "__main__":
    main()

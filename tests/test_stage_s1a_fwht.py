"""Stage S1-A 验收测试：纯 Jittor GPU FWHT 正确性、正交性、自动求导与官方 PyTorch 对齐。"""

import ast
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import jittor as jt
import torch

from spinquant_jittor.hadamard import (
    _fwht_butterfly,
    hadamard_matrix,
    matmul_hadU,
    random_hadamard_matrix,
    random_orthogonal_matrix,
)
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err


def _sync_pt(device: torch.device) -> None:
    """仅在 CUDA 环境下同步 PyTorch 流。"""
    if device.type == "cuda":
        torch.cuda.synchronize()


def _walsh_exact_entries(x_vec: np.ndarray, out_indices: np.ndarray) -> np.ndarray:
    """按定义 (-1)^popcount(i & j) / sqrt(n) 直接计算指定输出分量的精确真值。"""
    n = x_vec.shape[-1]
    x64 = x_vec.astype(np.float64)
    js = np.arange(n, dtype=np.uint32)
    scale = 1.0 / np.sqrt(float(n))
    out = np.empty(len(out_indices), dtype=np.float64)
    for k, idx in enumerate(out_indices):
        bits = np.bitwise_and(np.uint32(idx), js)
        # 计算每个元素二进制 1 的个数奇偶性
        parity = np.zeros(n, dtype=np.uint32)
        tmp = bits.copy()
        while np.any(tmp):
            parity ^= (tmp & np.uint32(1))
            tmp >>= np.uint32(1)
        signs = np.where(parity == 0, 1.0, -1.0)
        out[k] = float(np.dot(x64, signs)) * scale
    return out


def _pt_sylvester_hadamard(n: int, device: torch.device, dtype=torch.float64) -> torch.Tensor:
    """按 Sylvester 递归定义构造精确归一化 Hadamard 矩阵，作为数学真值基准。"""
    H = torch.ones((1, 1), device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / np.sqrt(n)


def _pt_fwht_butterfly(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """使用纯 PyTorch 蝶形实现 fast_hadamard_transform.hadamard_transform 等价函数。"""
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


# 若未安装可选 CUDA 扩展 fast_hadamard_transform，则注入数学等价纯 PyTorch shim 以加载官方 hadamard_utils
try:
    import fast_hadamard_transform  # noqa: F401
    FHT_BACKEND = "native_cuda_ext"
except ModuleNotFoundError:
    _shim = types.ModuleType("fast_hadamard_transform")
    _shim.hadamard_transform = _pt_fwht_butterfly
    sys.modules["fast_hadamard_transform"] = _shim
    FHT_BACKEND = "pure_pytorch_butterfly_shim"

from utils.hadamard_utils import matmul_hadU as pt_matmul_hadU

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


def main() -> None:
    """依次执行 64/2048/8192 维度的正交性、正逆变换、自动求导与官方对齐验收。"""
    print("=" * 72)
    print("Stage S1-A: Pure Jittor GPU FWHT Verification")
    print(
        f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, "
        f"PyTorch={torch.__version__}, FHT_BACKEND={FHT_BACKEND}"
    )
    print("=" * 72)

    check_zero_pytorch_leak()

    rng = np.random.default_rng(2025)
    dims = [64, 2048, 8192]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for d in dims:
        print(f"\n--- Testing dim={d} ---")
        # 1. 构造随机输入并与官方 PyTorch matmul_hadU 对比前向数值
        batch_shape = (2, 16, d) if d <= 2048 else (2, 8, d)
        x_np = rng.standard_normal(batch_shape).astype(np.float32)

        x_pt = torch.tensor(x_np, device=device, dtype=torch.float32, requires_grad=True)
        # 预热一次以排除首次 kernel 编译/分配开销
        _ = pt_matmul_hadU(x_pt.detach())
        _sync_pt(device)
        t0 = time.perf_counter()
        y_pt = pt_matmul_hadU(x_pt)
        _sync_pt(device)
        pt_ms = (time.perf_counter() - t0) * 1000.0

        x_jt = jt.array(x_np)
        x_jt.requires_grad = True
        _ = matmul_hadU(jt.array(x_np))
        jt.sync_all(True)
        t0 = time.perf_counter()
        y_jt = matmul_hadU(x_jt)
        jt.sync_all(True)
        jt_ms = (time.perf_counter() - t0) * 1000.0

        fwd_metrics = compare_tensors(y_pt.detach().cpu().numpy(), y_jt.numpy())
        print(
            f"[FWD_ALIGN d={d}] RelErr={fwd_metrics['rel_err']:.3e}, "
            f"MaxAbs={fwd_metrics['max_abs_err']:.3e}, CosSim={fwd_metrics['cos_sim']:.8f}, "
            f"SQNR={fwd_metrics['sqnr_db']:.2f} dB, pt_ms={pt_ms:.2f}, jt_ms={jt_ms:.2f}"
        )
        assert fwd_metrics["rel_err"] < 1e-5, f"前向对齐失败 d={d}: {fwd_metrics}"

        # 2. 验证正逆变换一致性 H(H(x)) == x 与范数守恒 ||H(x)||_2 == ||x||_2
        x_rec = matmul_hadU(y_jt)
        jt.sync_all(True)
        rec_metrics = compare_tensors(x_np, x_rec.numpy())
        norm_in = float(np.linalg.norm(x_np))
        norm_out = float(np.linalg.norm(y_jt.numpy()))
        norm_rel_diff = abs(norm_in - norm_out) / (norm_in + 1e-12)
        print(
            f"[INVERSE_NORM d={d}] Roundtrip_RelErr={rec_metrics['rel_err']:.3e}, "
            f"Roundtrip_MaxAbs={rec_metrics['max_abs_err']:.3e}, Norm_RelDiff={norm_rel_diff:.3e}"
        )
        assert rec_metrics["rel_err"] < 1e-5, f"正逆变换误差过大 d={d}: {rec_metrics}"
        assert norm_rel_diff < 1e-5, f"能量归一化守恒失败 d={d}: {norm_rel_diff}"

        # 3. 验证自动求导梯度：对比官方 PyTorch autograd、自定义 _FWHTFunction 与朴素蝶形 autograd
        grad_out_np = rng.standard_normal(batch_shape).astype(np.float32)
        loss_pt = (y_pt * torch.tensor(grad_out_np, device=device)).sum()
        loss_pt.backward()
        dx_pt = x_pt.grad.detach().cpu().numpy()

        loss_jt = (y_jt * jt.array(grad_out_np)).sum()
        dx_jt = jt.grad(loss_jt, x_jt).numpy()
        grad_metrics = compare_tensors(dx_pt, dx_jt)

        # 同时核对朴素蝶形原版 autograd 梯度一致性
        x_naive = jt.array(x_np)
        x_naive.requires_grad = True
        y_naive = _fwht_butterfly(x_naive, 1.0 / np.sqrt(d))
        dx_naive = jt.grad((y_naive * jt.array(grad_out_np)).sum(), x_naive).numpy()
        naive_metrics = compare_tensors(dx_pt, dx_naive)

        print(
            f"[AUTOGRAD d={d}] CustomFunc_RelErr={grad_metrics['rel_err']:.3e}, "
            f"CustomFunc_SQNR={grad_metrics['sqnr_db']:.2f} dB | "
            f"NaiveAutograd_RelErr={naive_metrics['rel_err']:.3e}"
        )
        assert grad_metrics["rel_err"] < 1e-5, f"自定义反向梯度对齐失败 d={d}: {grad_metrics}"
        assert naive_metrics["rel_err"] < 1e-5, f"朴素蝶形反向梯度对齐失败 d={d}: {naive_metrics}"

        # 4. 验证矩阵显式正交性 ||H^T H - I||_F 及 Sylvester 精确矩阵真值对齐
        if d <= 2048:
            H = hadamard_matrix(d, dtype="float32")
            H_exact = _pt_sylvester_hadamard(d, device=device, dtype=torch.float64).float().cpu().numpy()
            sylv_metrics = compare_tensors(H_exact, H.numpy())
            orth_err = compute_ortho_err(H.numpy())
            print(
                f"[ORTHOGONALITY d={d}] ||H^T H - I||_F={orth_err:.3e}, "
                f"vs_Sylvester_RelErr={sylv_metrics['rel_err']:.3e}"
            )
            assert orth_err < 1e-3, f"正交性误差超标 d={d}: {orth_err}"
            assert sylv_metrics["rel_err"] < 1e-5, f"Sylvester 矩阵真值对齐失败 d={d}: {sylv_metrics}"

            # 验证 random_hadamard_matrix 与 random_orthogonal_matrix 正交性
            Q = random_hadamard_matrix(d, seed=42, dtype="float32")
            q_orth_err = compute_ortho_err(Q.numpy())
            print(f"[RANDOM_HAD d={d}] ||Q^T Q - I||_F={q_orth_err:.3e}")
            assert q_orth_err < 1e-3, f"随机 Hadamard 正交性超标 d={d}: {q_orth_err}"

            R = random_orthogonal_matrix(d, seed=42, dtype="float32")
            r_orth_err = compute_ortho_err(R.numpy())
            print(f"[RANDOM_ORTHO d={d}] ||R^T R - I||_F={r_orth_err:.3e}")
            assert r_orth_err < 1e-3, f"随机正交矩阵正交性超标 d={d}: {r_orth_err}"
        else:
            # 1) 独立数学真值：对 8 个随机输出分量按 (-1)^popcount(i & j)/sqrt(8192) 直接求内积核对
            sample_indices = rng.choice(d, size=8, replace=False)
            exact_vals = _walsh_exact_entries(x_np[0, 0], sample_indices)
            jt_vals = y_jt.numpy()[0, 0, sample_indices]
            walsh_metrics = compare_tensors(exact_vals, jt_vals)
            print(
                f"[WALSH_EXACT_8 d={d}] RelErr={walsh_metrics['rel_err']:.3e}, "
                f"MaxAbs={walsh_metrics['max_abs_err']:.3e}, SQNR={walsh_metrics['sqnr_db']:.2f} dB"
            )
            assert walsh_metrics["rel_err"] < 1e-5, f"8192 维独立真值校验失败: {walsh_metrics}"

            # 2) 对 8192 维抽取 64 个标准基向量验证正交性与归一化
            idx = rng.choice(d, size=64, replace=False)
            e_np = np.zeros((64, d), dtype=np.float32)
            for i, col in enumerate(idx):
                e_np[i, col] = 1.0
            H_sub = matmul_hadU(jt.array(e_np))
            gram = (H_sub @ H_sub.transpose(0, 1)).numpy().astype(np.float64)
            orth_err = float(np.linalg.norm(gram - np.eye(64, dtype=np.float64)))
            print(f"[ORTHOGONALITY_SUB64 d={d}] ||H_sub H_sub^T - I_64||_F={orth_err:.3e}")
            assert orth_err < 1e-4, f"8192 维抽样正交性超标: {orth_err}"

            # 3) 真实 Stage S2 训练负载压测：(1, 2048, 8192) 前向 + 反向耗时与显存
            x_real = jt.randn((1, 2048, d), dtype="float32")
            x_real.requires_grad = True
            g_real = jt.randn((1, 2048, d), dtype="float32")
            # 预热一次
            _y_warm = matmul_hadU(x_real)
            _dx_warm = jt.grad((_y_warm * g_real).sum(), x_real)
            jt.sync_all(True)
            del _y_warm, _dx_warm
            jt.gc()

            t0 = time.perf_counter()
            y_real = matmul_hadU(x_real)
            dx_real = jt.grad((y_real * g_real).sum(), x_real)
            jt.sync_all(True)
            s2_ms = (time.perf_counter() - t0) * 1000.0
            free_b, total_b = torch.cuda.mem_get_info() if device.type == "cuda" else (0, 0)
            used_mib = (total_b - free_b) / (1024.0 ** 2) if total_b > 0 else 0.0
            print(
                f"[S2_WORKLOAD shape=(1,2048,8192)] fwd+bwd_ms={s2_ms:.2f}, "
                f"gpu_used_MiB={used_mib:.1f}, out_norm={float(y_real.norm().mean().item()):.4f}"
            )
            assert s2_ms < 5000.0, f"8192 维真实负载耗时超预算: {s2_ms:.2f} ms"
            del x_real, g_real, y_real, dx_real
            jt.gc()

    print("\nALL_STAGE_S1A_FWHT_TESTS_PASSED")


if __name__ == "__main__":
    main()

"""Stage S5-C 单元测试：验证 3072=12×256 Hadamard 正交性、官方逐元素一致性与结构化变换一致性。"""

import importlib.machinery
import math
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

import jittor as jt
import torch

if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = lambda x, scale=1.0: x * scale
        sys.modules["fast_hadamard_transform"] = _shim

from utils.hadamard_utils import matmul_hadU as pt_matmul_hadU
from utils.hadamard_utils import random_hadamard_matrix as pt_random_hadamard_matrix

from spinquant_jittor.hadamard import hadamard_matrix, matmul_hadU, random_hadamard_matrix

jt.flags.use_cuda = 1


def main() -> None:
    """执行 Hadamard-3072 三层一致性测试：正交性、官方逐元素一致、结构化前向/反传一致。"""
    dim = 3072
    print(f"=== Stage S5-C Hadamard-{dim} 3-Layer Verification ===", flush=True)

    # Layer 1: 正交性 ||H^T H - I||_F
    h3072 = hadamard_matrix(dim, dtype="float64")
    h_np = h3072.numpy()
    ortho_err = float(np.linalg.norm(h_np.T @ h_np - np.eye(dim, dtype=np.float64), ord="fro"))
    print(f"[Layer 1] ||H^T H - I||_F = {ortho_err:.3e}", flush=True)
    assert ortho_err < 1e-10, f"Orthogonality failed: {ortho_err}"

    # Layer 2: 相同随机符号下与官方 random_hadamard_matrix(3072) 逐元素一致性
    torch.manual_seed(42)
    pt_q = pt_random_hadamard_matrix(dim, device="cpu")
    # 重新生成与上面完全相同的 signs 以传给 Jittor
    torch.manual_seed(42)
    signs = (torch.randint(low=0, high=2, size=(dim,)).to(torch.float64) * 2 - 1).numpy()
    jt_q = random_hadamard_matrix(dim, signs=signs, dtype="float64").numpy()
    pt_q_np = pt_q.cpu().numpy()
    elem_max_abs = float(np.max(np.abs(pt_q_np - jt_q)))
    elem_rel = float(np.linalg.norm(pt_q_np - jt_q) / np.linalg.norm(pt_q_np))
    print(f"[Layer 2] random_hadamard_matrix(3072) MaxAbs={elem_max_abs:.3e}, RelErr={elem_rel:.3e}", flush=True)
    # 官方 utils/hadamard_utils.py 中 torch.tensor(n).sqrt() 为 FP32 精度（~1.8e-8），故 RelErr 界设为 1e-6
    assert elem_rel < 1e-6, f"Official elementwise alignment failed: {elem_rel}"

    # Layer 3: 结构化 matmul_hadU 前向与反向梯度一致性（不显式构造 3072×3072）
    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((2, 16, dim), dtype=np.float32)
    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt = pt_matmul_hadU(x_pt)
    y_pt.sum().backward()

    x_jt = jt.array(x_np)
    x_jt.start_grad()
    y_jt = matmul_hadU(x_jt)
    loss_jt = jt.sum(y_jt)
    grad_jt = jt.grad(loss_jt, x_jt)

    fwd_rel = float(np.linalg.norm(y_pt.detach().numpy() - y_jt.numpy()) / np.linalg.norm(y_pt.detach().numpy()))
    bwd_rel = float(np.linalg.norm(x_pt.grad.numpy() - grad_jt.numpy()) / np.linalg.norm(x_pt.grad.numpy()))
    print(f"[Layer 3] matmul_hadU(3072) fwd_RelErr={fwd_rel:.3e}, bwd_RelErr={bwd_rel:.3e}", flush=True)
    assert fwd_rel < 1e-6 and bwd_rel < 1e-6, f"Forward/backward mismatch: fwd={fwd_rel}, bwd={bwd_rel}"

    print("ALL_HADAMARD_3072_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()

"""Stage S1-D 验收测试：纯 Jittor SGDG 与 Meta 官方 train_utils/optimizer.py 逐项对齐。"""

import ast
import random
import os
import sys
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

from spinquant_jittor.cayley_sgd import SGDG, qr_retraction
from spinquant_jittor.hadamard import random_orthogonal_matrix
from spinquant_jittor.metrics import compare_tensors, compute_ortho_err
from train_utils.optimizer import SGDG as PtSGDG
from train_utils.optimizer import qr_retraction as pt_qr_retraction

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


def find_seed_with_qr_trigger(num_steps: int, num_params: int = 1) -> int:
    """搜索在前 num_steps 步内必然命中 random.randint(1, 101) == 1 的确定性 Python RNG 种子。"""
    for seed in range(1, 10000):
        random.seed(seed)
        draws = [random.randint(1, 101) for _ in range(num_steps * num_params)]
        if 1 in draws:
            return seed
    raise RuntimeError("未找到命中 QR 退缩的随机种子")


def run_sgdg_scenario(
    name: str,
    dim: int,
    num_steps: int,
    lr: float,
    py_rng_seed: int,
    grad_scale: float = 1.0,
) -> None:
    """使用相同初始正交矩阵、相同梯度序列与相同 Python RNG 种子对比官方 PyTorch 与 Jittor SGDG。"""
    r_init_np = random_orthogonal_matrix(dim, seed=1000 + dim, dtype="float32").numpy()
    grad_rng = np.random.default_rng(20250414 + dim + num_steps)
    grads_np = [
        (grad_rng.standard_normal((dim, dim)) * grad_scale).astype(np.float32)
        for _ in range(num_steps)
    ]

    # 1. 运行官方 PyTorch SGDG（固定 Python RNG 种子以对齐 random.randint(1, 101)）
    p_pt = torch.nn.Parameter(torch.tensor(r_init_np, device="cuda", dtype=torch.float32))
    opt_pt = PtSGDG([p_pt], lr=lr, momentum=0.0, stiefel=True)
    random.seed(py_rng_seed)
    for g_np in grads_np:
        p_pt.grad = torch.tensor(g_np, device="cuda", dtype=torch.float32)
        opt_pt.step()
    torch.cuda.synchronize()
    pt_final = p_pt.detach().cpu().numpy()

    # 2. 运行纯 Jittor SGDG（使用完全相同的 Python RNG 种子）
    p_jt = jt.array(r_init_np.copy())
    opt_jt = SGDG([p_jt], lr=lr, momentum=0.0, stiefel=True)
    random.seed(py_rng_seed)
    for g_np in grads_np:
        opt_jt.step([jt.array(g_np)])
    jt.sync_all(True)
    jt_final = p_jt.numpy()

    m = compare_tensors(pt_final, jt_final)
    orth_pt = compute_ortho_err(pt_final)
    orth_jt = compute_ortho_err(jt_final)
    draws = [e["rng_draw"] for e in opt_jt.qr_events]
    triggers = [e["step"] for e in opt_jt.qr_events if e["qr_triggered"]]

    print(
        f"[{name} dim={dim} steps={num_steps} lr={lr}] "
        f"RelErr={m['rel_err']:.3e}, MaxAbs={m['max_abs_err']:.3e}, SQNR={m['sqnr_db']:.2f} dB | "
        f"OrthoErr(PT={orth_pt:.3e}, JT={orth_jt:.3e}) | "
        f"RNG_seed={py_rng_seed}, draws={draws}, QR_steps={triggers}"
    )
    assert m["rel_err"] < 1e-5, f"{name} 参数对齐失败: {m}"
    assert orth_jt < 1e-3, f"{name} 正交性保持失败: {orth_jt}"


def main() -> None:
    """依次验证 QR 退缩符号对齐、单步、五步、步长范数截断及真实 RNG 命中 QR 退缩场景。"""
    print("=" * 72)
    print("Stage S1-D: Official Stiefel SGDG Verification")
    print(f"Jittor={jt.__version__}, use_cuda={jt.flags.use_cuda}, PyTorch={torch.__version__}")
    print("=" * 72)

    check_zero_pytorch_leak()

    # 1. 直接验证 qr_retraction（含 diag(R) 符号对齐）在 64 与 2048 维与官方一致
    print("\n--- Step 1: QR Retraction Sign-Aligned Verification ---")
    rng = np.random.default_rng(777)
    for d in [64, 2048]:
        mat_np = (
            random_orthogonal_matrix(d, seed=d, dtype="float32").numpy()
            + 0.05 * rng.standard_normal((d, d)).astype(np.float32)
        )
        q_pt = pt_qr_retraction(torch.tensor(mat_np, device="cuda", dtype=torch.float32)).cpu().numpy()
        q_jt = qr_retraction(jt.array(mat_np)).numpy()
        m_qr = compare_tensors(q_pt, q_jt)
        orth_qr = compute_ortho_err(q_jt)
        print(
            f"[QR_RETRACTION d={d}] RelErr={m_qr['rel_err']:.3e}, "
            f"MaxAbs={m_qr['max_abs_err']:.3e}, SQNR={m_qr['sqnr_db']:.2f} dB, "
            f"||Q^T Q - I||_F={orth_qr:.3e}"
        )
        assert m_qr["rel_err"] < 1e-5, f"QR retraction 对齐失败 d={d}: {m_qr}"
        assert orth_qr < 1e-4, f"QR retraction 正交性失败 d={d}: {orth_qr}"

    # 2. 单步更新（64 维 R2 与 2048 维 R1，固定未触发 QR 的 RNG 种子）
    print("\n--- Step 2: Single-Step SGDG Alignment (dim=64 & dim=2048) ---")
    run_sgdg_scenario("STEP1_R2", dim=64, num_steps=1, lr=1.5, py_rng_seed=42, grad_scale=0.1)
    run_sgdg_scenario("STEP1_R1", dim=2048, num_steps=1, lr=1.5, py_rng_seed=42, grad_scale=0.01)

    # 3. 五步连续更新（含大梯度触发步长 1-范数截断 alpha = min(t, lr)）
    print("\n--- Step 3: Five-Step SGDG Alignment & Step-Norm Clipping ---")
    run_sgdg_scenario("STEP5_R2_NORMAL", dim=64, num_steps=5, lr=1.5, py_rng_seed=42, grad_scale=0.05)
    run_sgdg_scenario("STEP5_R2_NORMCLIP", dim=64, num_steps=5, lr=1.5, py_rng_seed=42, grad_scale=2.0)
    run_sgdg_scenario("STEP5_R1_NORMAL", dim=2048, num_steps=5, lr=1.5, py_rng_seed=42, grad_scale=0.005)

    # 4. 强制命中官方 random.randint(1, 101) == 1 的 QR 退缩场景（PyTorch 与 Jittor 使用同一命中种子）
    print("\n--- Step 4: Guaranteed QR Retraction Trigger via Fixed Python RNG Seed ---")
    qr_seed_1 = find_seed_with_qr_trigger(num_steps=1)
    qr_seed_5 = find_seed_with_qr_trigger(num_steps=5)
    run_sgdg_scenario("QR_HIT_STEP1_R2", dim=64, num_steps=1, lr=1.5, py_rng_seed=qr_seed_1, grad_scale=0.1)
    run_sgdg_scenario("QR_HIT_STEP5_R2", dim=64, num_steps=5, lr=1.5, py_rng_seed=qr_seed_5, grad_scale=0.1)
    run_sgdg_scenario("QR_HIT_STEP1_R1", dim=2048, num_steps=1, lr=1.5, py_rng_seed=qr_seed_1, grad_scale=0.01)

    print("\nALL_STAGE_S1D_SGDG_TESTS_PASSED")


if __name__ == "__main__":
    main()

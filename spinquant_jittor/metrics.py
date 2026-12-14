"""SpinQuant 纯 Jittor 指标模块（零 PyTorch 依赖）。"""

import numpy as np


def _to_f64(arr) -> np.ndarray:
    """将 Jittor Var 或 NumPy 数组统一转为 FP64 以精确统计跨框架误差。"""
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float64, copy=False)
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def compute_rel_err(ref, cand, eps: float = 1e-12) -> float:
    """计算相对 L2 / Frobenius 误差。"""
    a = _to_f64(ref)
    b = _to_f64(cand)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + eps))


def compute_cos_sim(ref, cand, eps: float = 1e-12) -> float:
    """计算全局余弦相似度。"""
    a = _to_f64(ref).reshape(-1)
    b = _to_f64(cand).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def compute_max_abs_err(ref, cand) -> float:
    """计算逐元素最大绝对误差。"""
    a = _to_f64(ref)
    b = _to_f64(cand)
    return float(np.max(np.abs(a - b)))


def compute_sqnr_db(ref, cand, eps: float = 1e-12) -> float:
    """计算信噪比 SQNR（dB）。"""
    a = _to_f64(ref)
    b = _to_f64(cand)
    sig = float(np.linalg.norm(a))
    err = float(np.linalg.norm(b - a))
    if sig == 0.0 and err == 0.0:
        return float("inf")
    return float(20.0 * np.log10(max(sig, eps) / max(err, eps)))


def compute_ortho_err(r_mat) -> float:
    """计算旋转矩阵的正交性误差 ||R^T R - I||_F。"""
    r = _to_f64(r_mat)
    eye = np.eye(r.shape[1], dtype=np.float64)
    return float(np.linalg.norm(r.T @ r - eye))


def compare_tensors(ref, cand) -> dict:
    """返回 RelErr、CosSim、MaxAbs 与 SQNR 四项对比指标。"""
    return {
        "rel_err": compute_rel_err(ref, cand),
        "cos_sim": compute_cos_sim(ref, cand),
        "max_abs_err": compute_max_abs_err(ref, cand),
        "sqnr_db": round(compute_sqnr_db(ref, cand), 4),
    }

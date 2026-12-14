"""纯 Jittor GPU 快速 Walsh-Hadamard 变换与正交矩阵工具。"""

import math
from typing import Optional

import jittor as jt
import numpy as np


def is_pow2(n: int) -> bool:
    """判断正整数是否为 2 的幂次。"""
    return n > 0 and (n & (n - 1)) == 0


def _fwht_butterfly(x: jt.Var, scale: float) -> jt.Var:
    """对最后一维执行纯 Jittor 迭代蝶形 FWHT 计算。"""
    orig_shape = tuple(x.shape)
    n = orig_shape[-1]
    if not is_pow2(n):
        raise ValueError(f"当前纯蝶形 FWHT 仅支持 2 的幂次维度，收到 n={n}")

    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = jt.stack([a + b, a - b], dim=2).reshape(-1, n)
        h *= 2

    if scale != 1.0:
        y = y * scale
    return y.reshape(orig_shape)


class _FWHTFunction(jt.Function):
    """封装对称正交 FWHT 的自定义前向与反向传播，避免保存蝶形中间激活。"""

    def execute(self, x: jt.Var, scale: float) -> jt.Var:
        """执行归一化 FWHT 前向计算并记录缩放系数。"""
        self.scale = float(scale)
        return _fwht_butterfly(x, self.scale)

    def grad(self, grad_output: jt.Var):
        """利用 Hadamard 矩阵对称性直接通过 FWHT 计算输入梯度。"""
        return _fwht_butterfly(grad_output, self.scale), None


def matmul_hadU(x: jt.Var, scale: Optional[float] = None) -> jt.Var:
    """对输入张量最后一维施加归一化正交 Hadamard 变换 x @ H_n。"""
    n = int(x.shape[-1])
    eff_scale = (1.0 / math.sqrt(n)) if scale is None else float(scale)
    return _FWHTFunction.apply(x, eff_scale)


def hadamard_matrix(n: int, dtype: str = "float32") -> jt.Var:
    """构造 n×n 归一化正交 Hadamard 矩阵。"""
    eye = jt.init.eye(n, dtype=dtype)
    return matmul_hadU(eye)


def random_hadamard_matrix(
    size: int,
    seed: Optional[int] = None,
    signs: Optional[np.ndarray] = None,
    dtype: str = "float32",
) -> jt.Var:
    """构造随机符号翻转后的归一化 Hadamard 正交矩阵 diag(s) @ H_n。"""
    if signs is None:
        rng = np.random.default_rng(seed)
        signs_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(size,))
    else:
        signs_np = np.asarray(signs, dtype=np.float64).reshape(size)
    q = hadamard_matrix(size, dtype="float64") * jt.array(signs_np).reshape(size, 1)
    return q.cast(dtype)


def random_orthogonal_matrix(
    size: int,
    seed: Optional[int] = None,
    dtype: str = "float32",
) -> jt.Var:
    """通过 QR 分解生成满足 det/符号规范的随机正交矩阵。"""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((size, size), dtype=np.float64)
    q, r = np.linalg.qr(mat)
    ph = np.sign(np.diag(r))
    ph[ph == 0.0] = 1.0
    q = q * ph[None, :]
    return jt.array(q).cast(dtype)

"""纯 Jittor GPU 快速 Walsh-Hadamard 变换与正交矩阵工具。"""

import math
from typing import Optional

import jittor as jt
import numpy as np


_HADAMARD_12 = np.array(
    [
        [+1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [+1, +1, -1, +1, -1, -1, -1, +1, +1, +1, -1, +1],
        [+1, +1, +1, -1, +1, -1, -1, -1, +1, +1, +1, -1],
        [+1, -1, +1, +1, -1, +1, -1, -1, -1, +1, +1, +1],
        [+1, +1, -1, +1, +1, -1, +1, -1, -1, -1, +1, +1],
        [+1, +1, +1, -1, +1, +1, -1, +1, -1, -1, -1, +1],
        [+1, +1, +1, +1, -1, +1, +1, -1, +1, -1, -1, -1],
        [+1, -1, +1, +1, +1, -1, +1, +1, -1, +1, -1, -1],
        [+1, -1, -1, +1, +1, +1, -1, +1, +1, -1, +1, -1],
        [+1, -1, -1, -1, +1, +1, +1, -1, +1, +1, -1, +1],
        [+1, +1, -1, -1, -1, +1, +1, +1, -1, +1, +1, -1],
        [+1, -1, +1, -1, -1, -1, +1, +1, +1, -1, +1, +1],
    ],
    dtype=np.float64,
)


def is_pow2(n: int) -> bool:
    """判断正整数是否为 2 的幂次。"""
    return n > 0 and (n & (n - 1)) == 0


def _get_had_k(n: int) -> int:
    """返回与官方 SpinQuant hadamard_utils.get_hadK 一致的基础核维度 K。"""
    if is_pow2(n):
        return 1
    if n % 12 == 0 and is_pow2(n // 12):
        return 12
    raise ValueError(f"当前 FWHT 仅支持 2^m 或 12*2^m 维度，收到 n={n}")


def _fwht_butterfly(x: jt.Var, scale: float, k: int = 1, transpose: bool = False) -> jt.Var:
    """对最后一维执行纯 Jittor 结构化 FWHT（对齐官方 matmul_hadU，支持 K=1 或 K=12）。"""
    orig_shape = tuple(x.shape)
    n = orig_shape[-1]
    batch = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
    y = x.reshape(batch, n, 1)
    cur_n = n
    cur_trail = 1
    while cur_n > k:
        half = cur_n // 2
        y = y.reshape(batch, half, 2, cur_trail)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        cur_trail *= 2
        y = jt.stack([a + b, a - b], dim=2).reshape(batch, half, cur_trail)
        cur_n = half

    if k == 12:
        hk_np = _HADAMARD_12.T if transpose else _HADAMARD_12
        hk = jt.array(hk_np, dtype=y.dtype)
        if str(y.dtype) == "float64":
            # 规避 sm_89 上 cublas FP64 GEMM 限制：对 12 维核做精确逐行累加
            y = jt.stack([jt.sum(hk[r].reshape(1, 12, 1) * y, dim=1) for r in range(12)], dim=1)
        else:
            y_2d = y.transpose(1, 0, 2).reshape(12, batch * cur_trail)
            y = jt.matmul(hk, y_2d).reshape(12, batch, cur_trail).transpose(1, 0, 2)
    elif k != 1:
        raise ValueError(f"不支持的核维度 k={k}")

    if scale != 1.0:
        y = y * jt.array(scale, dtype=y.dtype)
    return y.reshape(orig_shape)


class _FWHTFunction(jt.Function):
    """封装正交 FWHT 的自定义前向与反向传播，支持非对称 K=12 核的精确转置反传。"""

    def execute(self, x: jt.Var, scale: float, k: int, transpose: bool) -> jt.Var:
        """执行归一化结构化 FWHT 前向计算并记录核参数。"""
        self.scale = float(scale)
        self.k = int(k)
        self.transpose = bool(transpose)
        return _fwht_butterfly(x, self.scale, k=self.k, transpose=self.transpose)

    def grad(self, grad_output: jt.Var):
        """利用正交矩阵转置关系计算精确输入梯度。"""
        return _fwht_butterfly(grad_output, self.scale, k=self.k, transpose=not self.transpose), None, None, None


def matmul_hadU(x: jt.Var, scale: Optional[float] = None, transpose: bool = False) -> jt.Var:
    """对输入张量最后一维施加归一化正交 Hadamard 变换（对齐官方 matmul_hadU）。"""
    n = int(x.shape[-1])
    k = _get_had_k(n)
    eff_scale = (1.0 / math.sqrt(n)) if scale is None else float(scale)
    return _FWHTFunction.apply(x, eff_scale, k, transpose)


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

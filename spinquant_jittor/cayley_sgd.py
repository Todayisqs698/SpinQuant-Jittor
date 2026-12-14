"""纯 Jittor Stiefel 流形 Cayley SGDG 优化器（严格对照官方 train_utils/optimizer.py）。"""

import random
from typing import Dict, List, Optional, Tuple

import jittor as jt
import numpy as np


def _l2_norm(v: jt.Var, dim: int = 1) -> jt.Var:
    """沿指定维度计算 L2 范数并保持维度。"""
    return jt.sqrt(jt.sum(v * v, dim=dim, keepdims=True))


def unit(v: jt.Var, dim: int = 1, eps: float = 1e-8) -> Tuple[jt.Var, jt.Var]:
    """将张量按行归一化为单位向量并返回归一化结果与原范数。"""
    vnorm = _l2_norm(v, dim=dim)
    return v / (vnorm + eps), vnorm


def matrix_norm_one(w: jt.Var) -> float:
    """计算矩阵 1-范数 max_j sum_i |W_{ij}|。"""
    return float(jt.abs(w).sum(dim=0).max().item())


def qr_retraction(tan_vec: jt.Var) -> jt.Var:
    """执行与官方一致的 QR 退缩并按 diag(R) 符号统一列方向。"""
    orig_dtype = tan_vec.dtype
    mat = tan_vec.transpose(0, 1).numpy().astype(np.float64)
    q, r = np.linalg.qr(mat)
    ph = np.sign(np.diag(r))
    q = q * ph[None, :]
    return jt.array(q.T).cast(orig_dtype)


def cayley_loop(x: jt.Var, w: jt.Var, tan_vec: jt.Var, t: float, num_iters: int = 5) -> jt.Var:
    """执行五轮 Cayley 固定点迭代近似 (I - t/2 W)^(-1)(I + t/2 W) X。"""
    y = x + t * tan_vec
    for _ in range(num_iters):
        y = x + t * jt.matmul(w, 0.5 * (x + y))
    return y.transpose(0, 1)


class SGDG:
    """对照官方 facebookresearch/SpinQuant train_utils/optimizer.py 实现的 Stiefel 流形 SGDG。"""

    def __init__(
        self,
        params: List[jt.Var],
        lr: float = 1.5,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        stiefel: bool = True,
        eps: float = 1e-8,
        qr_retraction_denom: int = 101,
    ):
        """初始化优化器超参、动量缓存与 QR 退缩事件日志。"""
        if lr < 0.0:
            raise ValueError(f"无效学习率 lr={lr}")
        if momentum < 0.0:
            raise ValueError(f"无效动量 momentum={momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"无效权重衰减 weight_decay={weight_decay}")

        self.params: List[jt.Var] = list(params)
        self.lr: float = float(lr)
        self.momentum: float = float(momentum)
        self.weight_decay: float = float(weight_decay)
        self.stiefel: bool = bool(stiefel)
        self.eps: float = float(eps)
        self.qr_retraction_denom: int = int(qr_retraction_denom)

        self.state: Dict[int, Dict[str, jt.Var]] = {}
        self.step_count: int = 0
        self.qr_events: List[Dict[str, object]] = []

    def step(
        self,
        grads: List[Optional[jt.Var]],
        force_qr: bool = False,
    ) -> None:
        """按官方 SGDG 规则使用给定梯度列表执行一步流形更新并记录随机 QR 退缩事件。"""
        if len(grads) != len(self.params):
            raise ValueError(f"梯度数量 ({len(grads)}) 与参数数量 ({len(self.params)}) 不匹配")

        self.step_count += 1
        for idx, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue

            if not self.stiefel or p.ndim < 2:
                # 非 Stiefel 参数退化为标准 SGD
                d_p = g
                if self.weight_decay != 0.0:
                    d_p = d_p + self.weight_decay * p
                p.assign(p - self.lr * d_p)
                continue

            orig_shape = tuple(p.shape)
            p_2d = p.reshape(orig_shape[0], -1)
            g_2d = g.reshape(orig_shape[0], -1)

            # 1. 行归一化与随机 QR 退缩（与官方 random.randint(1, 101) == 1 一致）
            unity, _ = unit(p_2d, dim=1, eps=self.eps)
            rng_draw = random.randint(1, self.qr_retraction_denom)
            qr_triggered = force_qr or (rng_draw == 1)
            if qr_triggered:
                unity = qr_retraction(unity)
            self.qr_events.append(
                {
                    "step": self.step_count,
                    "param_idx": idx,
                    "rng_draw": rng_draw,
                    "qr_triggered": qr_triggered,
                }
            )

            # 2. 梯度投影到切空间并构造反对称矩阵 W
            state = self.state.setdefault(idx, {})
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = jt.zeros_like(unity.transpose(0, 1))
            v = state["momentum_buffer"]

            v = self.momentum * v - g_2d.transpose(0, 1)
            mx = jt.matmul(v, unity)
            xmx = jt.matmul(unity, mx)
            xxmx = jt.matmul(unity.transpose(0, 1), xmx)
            w_hat = mx - 0.5 * xxmx
            w = w_hat - w_hat.transpose(0, 1)

            # 3. 步长 1-范数限制与五轮 Cayley 固定点迭代
            t = 0.5 * 2.0 / (matrix_norm_one(w) + self.eps)
            alpha = min(t, self.lr)
            tan_vec = jt.matmul(w, unity.transpose(0, 1))
            p_new = cayley_loop(unity.transpose(0, 1), w, tan_vec, alpha, num_iters=5)

            state["momentum_buffer"] = v.detach()
            p.assign(p_new.reshape(orig_shape))

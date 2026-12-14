"""纯 Jittor W16A4KV4 STE 量化器（严格对照官方 SpinQuant utils/quant_utils.py）。"""

from typing import Dict, Optional

import jittor as jt
import jittor.nn as nn


def round_half_to_even(x: jt.Var) -> jt.Var:
    """实现与 PyTorch torch.round 一致的银行家舍入（round-half-to-even，IEEE 754 下 0.5 精确可表示）。"""
    x32 = x.float32()
    floored = jt.floor(x32)
    diff = x32 - floored
    is_half = diff == 0.5
    is_even = jt.abs(floored - jt.floor(floored * 0.5) * 2.0) < 0.5
    half_res = jt.where(is_even, floored, floored + 1.0)
    normal_res = jt.where(diff > 0.5, floored + 1.0, floored)
    return jt.where(is_half, half_res, normal_res).cast(x.dtype)


class AsymSTEQuantize(jt.Function):
    """实现非对称量化前向与直通估计（STE）反向传播。"""

    def execute(self, x: jt.Var, scale: jt.Var, zero: jt.Var, maxq: float) -> jt.Var:
        """执行非对称伪量化 scale * (clamp(round(x/scale) + zero, 0, maxq) - zero)。"""
        orig_dtype = x.dtype
        q = jt.clamp(round_half_to_even(x.float32() / scale.float32()) + zero.float32(), 0.0, float(maxq))
        return (scale.float32() * (q - zero.float32())).cast(orig_dtype)

    def grad(self, grad_output: jt.Var):
        """按 STE 规则将输出梯度无损直通回输入 x。"""
        return grad_output, None, None, None


class SymSTEQuantize(jt.Function):
    """实现对称量化前向与直通估计（STE）反向传播。"""

    def execute(self, x: jt.Var, scale: jt.Var, maxq: float) -> jt.Var:
        """执行对称伪量化 scale * clamp(round(x/scale), -maxq - 1, maxq)。"""
        orig_dtype = x.dtype
        q = jt.clamp(round_half_to_even(x.float32() / scale.float32()), -float(maxq) - 1.0, float(maxq))
        return (scale.float32() * q).cast(orig_dtype)

    def grad(self, grad_output: jt.Var):
        """按 STE 规则将输出梯度无损直通回输入 x。"""
        return grad_output, None, None


class ActQuantizer(nn.Module):
    """对照官方 utils/quant_utils.py 实现逐 token 与分组（适配 head_dim=64）激活/KV 量化器。"""

    def __init__(self):
        super().__init__()
        self.bits: int = 16
        self.maxq: float = 0.0
        self.sym: bool = False
        self.groupsize: int = -1
        self.clip_ratio: float = 1.0
        self.enable: bool = True
        # 使用普通字典缓存临时量化参数，避免 Jittor 将其混入 named_parameters()/state_dict()
        self._cache: Dict[str, Optional[jt.Var]] = {"scale": None, "zero": None}

    @property
    def scale(self) -> Optional[jt.Var]:
        """返回最近一次 find_params 统计的 scale 张量。"""
        return self._cache["scale"]

    @property
    def zero(self) -> Optional[jt.Var]:
        """返回最近一次 find_params 统计的 zero point 张量。"""
        return self._cache["zero"]

    def configure(
        self,
        bits: int,
        groupsize: int = -1,
        sym: bool = False,
        clip_ratio: float = 1.0,
    ) -> None:
        """配置位宽、分组大小、对称模式与截断比例。"""
        self.bits = int(bits)
        self.groupsize = int(groupsize)
        self.sym = bool(sym)
        self.clip_ratio = float(clip_ratio)
        if self.bits >= 16:
            self.maxq = 0.0
        elif self.sym:
            self.maxq = float(2 ** (self.bits - 1) - 1)
        else:
            self.maxq = float(2 ** self.bits - 1)

    def free(self) -> None:
        """释放单步缓存的 scale 与 zero 张量引用。"""
        self._cache["scale"] = None
        self._cache["zero"] = None

    def _compute_scale_zero(self, x_2d_or_3d: jt.Var, reduce_dim: int, include_zero: bool):
        """统一计算对称/非对称量化 scale 与 zero（保持 FP32 以匹配 PyTorch BF16 自动提升行为）。"""
        x32 = x_2d_or_3d.float32()
        clip_t = jt.array(self.clip_ratio, dtype="float32")
        if self.sym:
            xmax = jt.abs(x32).max(dim=reduce_dim) * clip_t
            xmax = jt.where(xmax == 0, jt.ones_like(xmax), xmax)
            # 通过 FP64 除法再截断至 FP32，规避 Jittor CUDA fast-math 除法 1-ULP 偏差
            scale = (xmax.cast("float64") / float(self.maxq)).cast("float32")
            zero = jt.zeros_like(scale)
            return scale, zero

        xmin = x32.min(dim=reduce_dim)
        xmax = x32.max(dim=reduce_dim)
        if include_zero:
            zeros_ref = jt.zeros_like(xmin)
            xmin = jt.minimum(xmin, zeros_ref)
            xmax = jt.maximum(xmax, zeros_ref)
        else:
            # 对分组非对称量化下的非零常数行扩展包含 0，避免 xmax == xmin 导致 scale == 0 产生 NaN
            const_nonzero = jt.logical_and(xmin == xmax, xmin != 0)
            zeros_ref = jt.zeros_like(xmin)
            xmin = jt.where(const_nonzero, jt.minimum(xmin, zeros_ref), xmin)
            xmax = jt.where(const_nonzero, jt.maximum(xmax, zeros_ref), xmax)

        xmin = xmin * clip_t
        xmax = xmax * clip_t
        all_zero = jt.logical_and(xmin == 0, xmax == 0)
        xmin = jt.where(all_zero, jt.full_like(xmin, -1.0), xmin)
        xmax = jt.where(all_zero, jt.full_like(xmax, 1.0), xmax)
        # 通过 FP64 精确除法模拟 IEEE-754 除法，与 PyTorch eager 模式下 scale/zero 逐比特一致
        scale = ((xmax.cast("float64") - xmin.cast("float64")) / float(self.maxq)).cast("float32")
        zero_ratio = (-xmin.cast("float64") / scale.cast("float64")).cast("float32")
        zero = round_half_to_even(zero_ratio).cast("float32")
        return scale, zero

    def find_params(self, x: jt.Var) -> None:
        """在不追踪梯度的前提下按官方规则统计 scale 与 zero point。"""
        if self.bits >= 16 or not self.enable:
            return

        x_det = x.detach()
        init_shape = tuple(x_det.shape)

        if self.groupsize > 0:
            last_dim = init_shape[-1]
            if last_dim % self.groupsize != 0:
                raise ValueError(f"last_dim={last_dim} 不能被 groupsize={self.groupsize} 整除")
            reshaped = x_det.reshape(-1, last_dim // self.groupsize, self.groupsize)
            scale, zero = self._compute_scale_zero(reshaped, reduce_dim=2, include_zero=False)
            self._cache["scale"] = scale.unsqueeze(-1).stop_grad()
            self._cache["zero"] = zero.unsqueeze(-1).stop_grad()
        else:
            reshaped = x_det.reshape(-1, init_shape[-1])
            scale, zero = self._compute_scale_zero(reshaped, reduce_dim=1, include_zero=True)
            self._cache["scale"] = scale.reshape(init_shape[:-1] + (1,)).stop_grad()
            self._cache["zero"] = zero.reshape(init_shape[:-1] + (1,)).stop_grad()

    def quantize(self, x: jt.Var) -> jt.Var:
        """使用已统计的 scale/zero 对输入执行 STE 伪量化。"""
        if self.bits >= 16 or not self.enable:
            return x
        scale = self._cache["scale"]
        zero = self._cache["zero"]
        if scale is None:
            raise RuntimeError("请先调用 find_params(x) 再调用 quantize(x)")

        init_shape = tuple(x.shape)
        if self.groupsize > 0:
            reshaped = x.reshape(-1, init_shape[-1] // self.groupsize, self.groupsize)
            if self.sym:
                out = SymSTEQuantize.apply(reshaped, scale, self.maxq)
            else:
                out = AsymSTEQuantize.apply(reshaped, scale, zero, self.maxq)
            return out.reshape(init_shape)

        if self.sym:
            return SymSTEQuantize.apply(x, scale, self.maxq)
        return AsymSTEQuantize.apply(x, scale, zero, self.maxq)

    def execute(self, x: jt.Var) -> jt.Var:
        """支持直接前向调用 quantize(x)（需预先 find_params，与官方 ActQuantizer.forward 一致）。"""
        return self.quantize(x)


def quantize_kv_headwise(
    kv: jt.Var,
    quantizer: ActQuantizer,
    head_dim: int = 64,
) -> jt.Var:
    """按官方 QKRotationWrapper 规则对 [B, H_kv, T, head_dim] 执行逐头 KV 量化。"""
    if quantizer.groupsize != -1:
        raise ValueError(
            f"quantize_kv_headwise 要求 quantizer.groupsize == -1（与官方 QKRotationWrapper 一致），收到 {quantizer.groupsize}"
        )
    if quantizer.bits >= 16 or not quantizer.enable:
        return kv
    orig_shape = tuple(kv.shape)
    if orig_shape[-1] != head_dim:
        raise ValueError(f"期望 head_dim={head_dim}，实际收到 {orig_shape[-1]}")
    flat = kv.reshape(-1, head_dim)
    quantizer.find_params(flat)
    out = quantizer.quantize(flat).reshape(orig_shape)
    quantizer.free()
    return out

"""纯 Jittor GPTQ 与 RTN 权重量化模块（严格对照官方 SpinQuant eval_utils/gptq_utils.py 与 WeightQuantizer）。"""

import math
from typing import Dict, List, Optional, Tuple

import jittor as jt
import jittor.nn as nn
import numpy as np

from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import round_half_to_even


class WeightQuantizer:
    """对照官方 utils/quant_utils.py::WeightQuantizer 实现逐通道对称/非对称权重量化与 MSE 剪裁搜索。"""

    def __init__(self):
        self.bits: int = 4
        self.perchannel: bool = True
        self.sym: bool = True
        self.mse: bool = True
        self.norm: float = 2.4
        self.grid: int = 100
        self.maxshrink: float = 0.8
        self.maxq: float = 7.0
        self.scale: Optional[jt.Var] = None
        self.zero: Optional[jt.Var] = None

    def configure(
        self,
        bits: int = 4,
        perchannel: bool = True,
        sym: bool = True,
        mse: bool = True,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
    ) -> None:
        """配置权重量化位宽、对称性及官方 MSE 剪裁网格参数。"""
        self.bits = int(bits)
        self.perchannel = bool(perchannel)
        self.sym = bool(sym)
        self.mse = bool(mse)
        self.norm = float(norm)
        self.grid = int(grid)
        self.maxshrink = float(maxshrink)
        self.maxq = float(2 ** (self.bits - 1) - 1) if self.sym else float(2 ** self.bits - 1)

    def ready(self) -> bool:
        """判断是否已完成 scale 统计。"""
        return self.scale is not None

    def _quant_dequant(self, x: jt.Var, scale: jt.Var, zero: jt.Var) -> jt.Var:
        """按对称或非对称规则执行量化与反量化。"""
        if self.sym:
            q = jt.clamp(round_half_to_even(x / scale), -self.maxq - 1.0, self.maxq)
            return scale * q
        q = jt.clamp(round_half_to_even(x / scale) + zero, 0.0, self.maxq)
        return scale * (q - zero)

    def find_params(self, x: jt.Var) -> None:
        """统计逐输出通道权重 scale 与 zero，并在 mse=True 时执行官方 80 格 L^2.4 剪裁搜索。"""
        w = x.float32().detach()
        if not self.perchannel:
            w = w.reshape(1, -1)

        zeros_ref = jt.zeros((w.shape[0],), dtype="float32")
        xmin = jt.minimum(w.min(dim=1), zeros_ref)
        xmax = jt.maximum(w.max(dim=1), zeros_ref)

        if self.sym:
            xmax = jt.maximum(jt.abs(xmin), xmax)
            tmp = xmin < 0
            xmin = jt.where(tmp, -xmax, xmin)

        tmp = jt.logical_and(xmin == 0, xmax == 0)
        xmin = jt.where(tmp, jt.full_like(xmin, -1.0), xmin)
        xmax = jt.where(tmp, jt.full_like(xmax, 1.0), xmax)

        if self.sym:
            scale = (xmax.cast("float64") / self.maxq).cast("float32")
            zero = jt.zeros_like(scale)
        else:
            scale = ((xmax.cast("float64") - xmin.cast("float64")) / self.maxq).cast("float32")
            zero = round_half_to_even((-xmin.cast("float64") / scale.cast("float64")).cast("float32"))

        if self.mse:
            best = jt.full((w.shape[0],), 1e30, dtype="float32")
            best_scale = scale.copy()
            best_zero = zero.copy()
            n_steps = int(self.maxshrink * self.grid)
            for i in range(n_steps):
                p = 1.0 - float(i) / float(self.grid)
                xmin1 = p * xmin
                xmax1 = p * xmax
                if self.sym:
                    scale1 = (xmax1.cast("float64") / self.maxq).cast("float32")
                    zero1 = jt.zeros_like(scale1)
                else:
                    scale1 = ((xmax1.cast("float64") - xmin1.cast("float64")) / self.maxq).cast("float32")
                    zero1 = round_half_to_even((-xmin1.cast("float64") / scale1.cast("float64")).cast("float32"))
                q = self._quant_dequant(w, scale1.unsqueeze(1), zero1.unsqueeze(1))
                err = jt.sum(jt.pow(jt.abs(q - w), self.norm), dim=1)
                better = err < best
                best = jt.where(better, err, best)
                best_scale = jt.where(better, scale1, best_scale)
                best_zero = jt.where(better, zero1, best_zero)
                # 每 16 步同步一次释放前批延迟图，避免 8192x2048 矩阵产生数 GB 瞬时显存尖峰
                if (i + 1) % 16 == 0:
                    jt.sync([best, best_scale, best_zero])
            scale = best_scale
            zero = best_zero

        self.scale = scale.unsqueeze(1).detach().stop_grad()
        self.zero = zero.unsqueeze(1).detach().stop_grad()
        jt.sync([self.scale, self.zero])

    def fake_quantize(self, x: jt.Var) -> jt.Var:
        """使用已统计的 scale 与 zero 对权重张量或单列权重执行伪量化。"""
        if self.scale is None:
            raise RuntimeError("请先调用 find_params(W)")
        return self._quant_dequant(x.float32(), self.scale, self.zero)


class GPTQ:
    """对照官方 eval_utils/gptq_utils.py::GPTQ 实现二阶 Hessian 统计、Cholesky 求逆与分块逐列补偿。"""

    def __init__(self, linear_layer: nn.Linear):
        self.layer = linear_layer
        w = linear_layer.weight.detach()
        self.rows: int = int(w.shape[0])
        self.columns: int = int(w.shape[1])
        self.H: jt.Var = jt.zeros((self.columns, self.columns), dtype="float32").stop_grad()
        self.nsamples: int = 0
        self.quantizer: WeightQuantizer = WeightQuantizer()

    def add_batch(self, inp: jt.Var) -> None:
        """在线累加二阶激活统计矩阵 H = (2/N) sum X^T X（与官方 add_batch 数学一致）。"""
        x = inp.detach()
        if x.ndim == 2:
            x = x.unsqueeze(0)
        tmp = int(x.shape[0])
        if x.ndim == 3:
            x = x.reshape(-1, int(x.shape[-1]))
        x_t = x.float32().transpose(0, 1)
        scale_old = float(self.nsamples) / float(self.nsamples + tmp)
        self.nsamples += tmp
        x_scaled = math.sqrt(2.0 / float(self.nsamples)) * x_t
        self.H = (self.H * scale_old + jt.matmul(x_scaled, x_scaled.transpose(0, 1))).detach().stop_grad()
        self.H.sync()

    def fasterquant(
        self,
        blocksize: int = 128,
        percdamp: float = 0.01,
        actorder: bool = False,
    ) -> Dict[str, float]:
        """执行官方 GPTQ 分块逐列误差补偿量化并写回层权重。"""
        orig_dtype = self.layer.weight.dtype
        W = self.layer.weight.detach().float32().copy()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        # 1. 处理死通道（对角线为 0）与阻尼正则化，并在 FP64 下稳定求解 Cholesky 逆上三角因子 Hinv
        H_np = self.H.numpy().astype(np.float64)
        self.H = None
        dead = np.diag(H_np) == 0.0
        if np.any(dead):
            H_np[dead, dead] = 1.0
            W_np = W.numpy()
            W_np[:, dead] = 0.0
            W = jt.array(W_np, dtype="float32")

        perm_np = None
        invperm_np = None
        if actorder:
            perm_np = np.argsort(-np.diag(H_np))
            invperm_np = np.argsort(perm_np)
            H_np = H_np[np.ix_(perm_np, perm_np)]
            W = jt.array(W.numpy()[:, perm_np], dtype="float32")

        damp = float(percdamp) * float(np.mean(np.diag(H_np)))
        diag_idx = np.arange(self.columns)
        H_np[diag_idx, diag_idx] += damp

        # L @ L^T = H -> H_inv = (L^-1)^T @ L^-1 -> U @ U^T = H_inv (upper=True，严格对齐 torch.linalg.cholesky(..., upper=True))
        L = np.linalg.cholesky(H_np)
        L_inv = np.linalg.inv(L)
        H_inv_full = L_inv.T @ L_inv
        # 上三角 Cholesky 因子满足 U^T U = H_inv（等价于 torch.linalg.cholesky(H_inv, upper=True)）
        Hinv_upper = np.linalg.cholesky(H_inv_full).T.astype(np.float32)
        Hinv = jt.array(Hinv_upper, dtype="float32").stop_grad()

        # 2. 在 Jittor GPU 上执行 blocksize=128 的 Lazy Batch-Updates 逐列量化与误差回传
        Q = jt.zeros_like(W)
        block_losses: List[jt.Var] = []

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].copy()
            Q1_cols: List[jt.Var] = []
            Err1_cols: List[jt.Var] = []
            Hinv1 = Hinv[i1:i2, i1:i2]
            Hinv1_np = Hinv_upper[i1:i2, i1:i2]

            for i in range(count):
                w_col = W1[:, i]
                d = float(Hinv1_np[i, i])
                q_col = self.quantizer.fake_quantize(w_col.unsqueeze(1)).reshape(-1)
                Q1_cols.append(q_col)

                err1 = (w_col - q_col) / d
                Err1_cols.append(err1)
                if i + 1 < count:
                    W1[:, i:] = W1[:, i:] - jt.matmul(err1.unsqueeze(1), Hinv1[i : i + 1, i:])

            Q1 = jt.stack(Q1_cols, dim=1)
            Err1 = jt.stack(Err1_cols, dim=1)
            block_losses.append(jt.sum(Err1 * Err1))
            Q[:, i1:i2] = Q1
            if i2 < self.columns:
                W[:, i2:] = W[:, i2:] - jt.matmul(Err1, Hinv[i1:i2, i2:])
            jt.sync([Q, W, block_losses[-1]])

        total_loss = 0.5 * float(jt.sum(jt.stack(block_losses)).item())

        if actorder and invperm_np is not None:
            Q = jt.array(Q.numpy()[:, invperm_np], dtype="float32")

        Q_np = Q.numpy()
        if not np.all(np.isfinite(Q_np)):
            raise ValueError("GPTQ 量化结果包含 NaN/Inf")

        self.layer.weight.assign(Q.cast(orig_dtype))
        self.layer.weight.sync()
        return {
            "gptq_loss": float(total_loss),
            "damp": float(damp),
            "dead_cols": int(np.sum(dead)),
        }


def rtn_quantize_model(
    model,
    bits: int = 4,
    sym: bool = True,
    mse: bool = True,
) -> Dict[str, int]:
    """对纯 Jittor LLaMA 全部 16 层 7 类投影执行 RTN W4 量化（跳过 embed_tokens 与 lm_head）。"""
    quantized_layers = 0
    for layer in model.model.layers:
        projs = [
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ]
        for proj in projs:
            wq = WeightQuantizer()
            wq.configure(bits=bits, perchannel=True, sym=sym, mse=mse)
            orig_dtype = proj.weight.dtype
            wq.find_params(proj.weight)
            q_w = wq.fake_quantize(proj.weight)
            proj.weight.assign(q_w.cast(orig_dtype))
            proj.weight.sync()
            quantized_layers += 1
    return {"quantized_linear_count": quantized_layers}


def gptq_quantize_model(
    model,
    calib_blocks: np.ndarray,
    enable_r3_had: bool = False,
    enable_r4_had: bool = False,
    bits: int = 4,
    sym: bool = True,
    mse: bool = True,
    blocksize: int = 128,
    percdamp: float = 0.01,
    actorder: bool = False,
) -> Dict[str, object]:
    """按官方 gptq_fwrd 逐层顺序校准并对 16 层 7 类投影执行纯 Jittor GPTQ W4 量化。"""
    nsamples, seq_len = calib_blocks.shape
    hidden_size = model.config.hidden_size

    # 1. 计算词嵌入输出作为第 0 层校准输入（保存在 CPU NumPy 以避免 128×2048×2048 占满显存）
    inps_cpu = np.empty((nsamples, seq_len, hidden_size), dtype=np.float32)
    with jt.no_grad():
        for i in range(nsamples):
            ids_jt = jt.array(calib_blocks[i : i + 1])
            emb = model.model.embed_tokens(ids_jt).float32()
            inps_cpu[i] = emb.numpy()[0]

        pos_ids = jt.arange(seq_len, dtype="int32").unsqueeze(0)
        dummy_h = jt.zeros((1, seq_len, hidden_size), dtype="float32")
        cos, sin = model.model.rotary_emb(dummy_h, pos_ids)
        causal_mask = build_causal_mask(seq_len, dtype="float32")
        jt.sync([cos, sin, causal_mask])

    layer_summaries: List[Dict[str, object]] = []

    # 2. 逐层依次收集 Hessian -> GPTQ 量化 -> 用量化后权重前向传播得到下一层输入
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        mlp = layer.mlp

        # 子阶段 A：量化 q_proj, k_proj, v_proj（共享 input_layernorm 输出的 Hessian）
        g_q = GPTQ(attn.q_proj)
        g_k = GPTQ(attn.k_proj)
        g_v = GPTQ(attn.v_proj)
        for g in (g_q, g_k, g_v):
            g.quantizer.configure(bits=bits, perchannel=True, sym=sym, mse=mse)

        with jt.no_grad():
            for i in range(nsamples):
                h = jt.array(inps_cpu[i : i + 1])
                hn = layer.input_layernorm(h)
                g_q.add_batch(hn)
            # q/k/v 输入完全一致，直接复用同一份 Hessian 避免重复 3 倍矩阵乘
            g_k.H = g_q.H.copy().stop_grad()
            g_k.nsamples = g_q.nsamples
            g_v.H = g_q.H.copy().stop_grad()
            g_v.nsamples = g_q.nsamples

        info_q = g_q.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        info_k = g_k.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        info_v = g_v.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        del g_q, g_k, g_v

        # 子阶段 B：使用已量化的 q/k/v 收集 o_proj 输入并缓存 attn_out_cpu 避免子阶段 C 重复算 Attention
        g_o = GPTQ(attn.o_proj)
        g_o.quantizer.configure(bits=bits, perchannel=True, sym=sym, mse=mse)
        attn_out_cpu = np.empty_like(inps_cpu)
        with jt.no_grad():
            for i in range(nsamples):
                h = jt.array(inps_cpu[i : i + 1])
                hn = layer.input_layernorm(h)
                q = attn.q_proj(hn).reshape(1, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
                k = attn.k_proj(hn).reshape(1, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
                v = attn.v_proj(hn).reshape(1, seq_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if enable_r3_had:
                    q = matmul_hadU(q)
                    k = matmul_hadU(k)
                k_rep = repeat_kv(k, attn.num_kv_groups)
                v_rep = repeat_kv(v, attn.num_kv_groups)
                scores = jt.matmul(q, k_rep.transpose(0, 1, 3, 2)) * attn.scaling + causal_mask
                probs = nn.softmax(scores.float32(), dim=-1)
                attn_out = jt.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(1, seq_len, hidden_size)
                attn_out_cpu[i] = attn_out.numpy()[0]
                g_o.add_batch(attn_out)

        info_o = g_o.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        del g_o

        # 子阶段 C：直接复用 attn_out_cpu 计算 h_mid = h + o_proj(attn_out)，收集 gate/up_proj Hessian
        g_gate = GPTQ(mlp.gate_proj)
        g_up = GPTQ(mlp.up_proj)
        for g in (g_gate, g_up):
            g.quantizer.configure(bits=bits, perchannel=True, sym=sym, mse=mse)

        mid_cpu = np.empty_like(inps_cpu)
        with jt.no_grad():
            for i in range(nsamples):
                h = jt.array(inps_cpu[i : i + 1])
                a_out = jt.array(attn_out_cpu[i : i + 1])
                h_mid = h + attn.o_proj(a_out)
                mid_cpu[i] = h_mid.numpy()[0]
                hn2 = layer.post_attention_layernorm(h_mid)
                g_gate.add_batch(hn2)

            g_up.H = g_gate.H.copy().stop_grad()
            g_up.nsamples = g_gate.nsamples
        del attn_out_cpu

        info_gate = g_gate.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        info_up = g_up.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        del g_gate, g_up

        # 子阶段 D：量化 down_proj（若启用 R4，输入先施加在线 matmul_hadU 再统计 Hessian）
        g_down = GPTQ(mlp.down_proj)
        g_down.quantizer.configure(bits=bits, perchannel=True, sym=sym, mse=mse)
        with jt.no_grad():
            for i in range(nsamples):
                h_mid = jt.array(mid_cpu[i : i + 1])
                hn2 = layer.post_attention_layernorm(h_mid)
                inter = nn.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2)
                if enable_r4_had:
                    inter = matmul_hadU(inter)
                g_down.add_batch(inter)

        info_down = g_down.fasterquant(blocksize=blocksize, percdamp=percdamp, actorder=actorder)
        del g_down

        # 用整层量化后的权重前向传播更新 inps_cpu 供下一层校准使用
        with jt.no_grad():
            for i in range(nsamples):
                h_mid = jt.array(mid_cpu[i : i + 1])
                hn2 = layer.post_attention_layernorm(h_mid)
                inter = nn.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2)
                if enable_r4_had:
                    inter = matmul_hadU(inter)
                h_out = h_mid + mlp.down_proj(inter)
                inps_cpu[i] = h_out.numpy()[0]

        layer_rec = {
            "layer": layer_idx,
            "q_loss": round(info_q["gptq_loss"], 4),
            "k_loss": round(info_k["gptq_loss"], 4),
            "v_loss": round(info_v["gptq_loss"], 4),
            "o_loss": round(info_o["gptq_loss"], 4),
            "gate_loss": round(info_gate["gptq_loss"], 4),
            "up_loss": round(info_up["gptq_loss"], 4),
            "down_loss": round(info_down["gptq_loss"], 4),
        }
        layer_summaries.append(layer_rec)
        print(
            f"[GPTQ Layer {layer_idx:02d}/15] q={layer_rec['q_loss']:.2f}, o={layer_rec['o_loss']:.2f}, "
            f"gate={layer_rec['gate_loss']:.2f}, down={layer_rec['down_loss']:.2f}",
            flush=True,
        )
        jt.gc()

    return {
        "nsamples": nsamples,
        "seq_len": seq_len,
        "bits": bits,
        "sym": sym,
        "mse": mse,
        "blocksize": blocksize,
        "percdamp": percdamp,
        "actorder": actorder,
        "layers": layer_summaries,
    }

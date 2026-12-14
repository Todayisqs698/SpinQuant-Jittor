"""Stage S3-B3 验收脚本：使用完整 128×2048=262,144 校准集对真实 Layer 0 down_proj (2048x8192, R4) 做 Hessian/Cholesky/目标函数全量验证。"""

import importlib.machinery
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import jittor as jt
import jittor.nn as jnn
import torch
import torch.nn as tnn

if "fast_hadamard_transform" not in sys.modules:
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        _shim = types.ModuleType("fast_hadamard_transform")
        _shim.__spec__ = importlib.machinery.ModuleSpec("fast_hadamard_transform", loader=None)
        _shim.hadamard_transform = lambda x, scale=1.0: x
        sys.modules["fast_hadamard_transform"] = _shim

from eval_utils.gptq_utils import GPTQ as PtGPTQ
from utils.quant_utils import WeightQuantizer as PtWeightQuantizer

from spinquant_jittor.gptq import GPTQ as JtGPTQ
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.metrics import compare_tensors
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1


def main() -> None:
    """在完整 128×2048 锁定校准集上逐项核验 down_proj 的完整 Hessian、阻尼条件数、Cholesky 逆因子、逐列分歧与重构目标。"""
    t0 = time.perf_counter()
    print("=" * 78, flush=True)
    print("Stage S3-B3: Full 128x2048 (262,144 tokens) Calibration Verification on L0.down_proj (R4)", flush=True)
    print("=" * 78, flush=True)

    calib_blocks = np.load(PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy")
    test_tokens = np.load(PROJECT_ROOT / "data" / "wikitext2_test_full_llama32_ids.npy")
    jt_rot = np.load(PROJECT_ROOT / "outputs" / "checkpoints" / "stage_s2_jittor_spinq_had_R.npz")
    R1 = jt.array(jt_rot["R1"], dtype="float32")
    R2_list = [jt.array(jt_rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(16)]

    cfg = LlamaConfig.from_pretrained(str(MODEL_DIR))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(MODEL_DIR))
    model.eval()
    fuse_layer_norms(model, do_center_embeddings=True)
    rotate_model_weights(model, R1, R2_list=R2_list)

    l0 = model.model.layers[0]
    w_np = matmul_hadU(l0.mlp.down_proj.weight.float32()).numpy().copy()
    out_f, in_f = w_np.shape
    device = torch.device("cuda")

    # 1. 初始化两端 GPTQ，流式输入完全相同的 128×2048 冻结后 R4 激活
    lin_pt = tnn.Linear(in_f, out_f, bias=False).to(device)
    lin_pt.weight.data = torch.tensor(w_np, device=device, dtype=torch.float32)
    gptq_pt = PtGPTQ(lin_pt)
    gptq_pt.quantizer = PtWeightQuantizer()
    gptq_pt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)

    lin_jt = jnn.Linear(in_f, out_f, bias=False)
    lin_jt.weight.assign(jt.array(w_np, dtype="float32"))
    gptq_jt = JtGPTQ(lin_jt)
    gptq_jt.quantizer.configure(bits=4, perchannel=True, sym=True, mse=True)

    eval_calib_acts = []
    with jt.no_grad():
        for b in range(calib_blocks.shape[0]):
            ids_b = jt.array(calib_blocks[b : b + 1])
            h = model.model.embed_tokens(ids_b)
            hn = l0.input_layernorm(h)
            inter = jnn.silu(l0.mlp.gate_proj(hn)) * l0.mlp.up_proj(hn)
            act_r4_jt = matmul_hadU(inter)
            act_np = act_r4_jt.numpy()
            if b < 2:
                eval_calib_acts.append(act_np.copy())

            gptq_jt.add_batch(act_r4_jt)
            gptq_pt.add_batch(torch.tensor(act_np, device=device, dtype=torch.float32), None)
            if (b + 1) % 32 == 0:
                print(f"[CALIB_STREAM] processed {b + 1}/128 blocks ({(b + 1) * 2048:,} tokens)", flush=True)

        # 同时提取 4×512=2048 held-out WikiText-2 test 激活用于独立输出重构评测
        eval_test_acts = []
        for k in range(4):
            ids_t = jt.array(test_tokens[k * 512 : (k + 1) * 512].reshape(1, 512).astype(np.int32))
            h = model.model.embed_tokens(ids_t)
            hn = l0.input_layernorm(h)
            inter = jnn.silu(l0.mlp.gate_proj(hn)) * l0.mlp.up_proj(hn)
            eval_test_acts.append(matmul_hadU(inter).numpy())

    # 2. 对比完整 8192x8192 Hessian
    H_pt = gptq_pt.H.detach().cpu().numpy().copy()
    H_jt = gptq_jt.H.numpy().copy()
    m_h = compare_tensors(H_pt, H_jt)
    print("\n--- [1] Full 8192x8192 Hessian Alignment (262,144 tokens) ---", flush=True)
    print(
        f"[FULL_H] RelErr={m_h['rel_err']:.3e}, CosSim={m_h['cos_sim']:.10f}, "
        f"MaxAbs={m_h['max_abs_err']:.3e}, SQNR={m_h['sqnr_db']:.2f} dB",
        flush=True,
    )

    # 3. 检查完整 Hessian 特征值谱、阻尼条件数及 Cholesky 逆上三角因子 Hinv 对齐
    print("\n--- [2] Damped Hessian Conditioning & Cholesky Hinv Alignment ---", flush=True)
    eigvals_raw = np.linalg.eigvalsh(H_jt.astype(np.float64))
    damp_pt = 0.01 * float(np.mean(np.diag(H_pt)))
    damp_jt = 0.01 * float(np.mean(np.diag(H_jt)))
    H_damp_jt = H_jt.astype(np.float64) + np.eye(in_f, dtype=np.float64) * damp_jt
    eig_min_raw, eig_max_raw = float(eigvals_raw[0]), float(eigvals_raw[-1])
    eig_min_damp, eig_max_damp = eig_min_raw + damp_jt, eig_max_raw + damp_jt
    cond_raw = eig_max_raw / max(eig_min_raw, 1e-12)
    cond_damp = eig_max_damp / max(eig_min_damp, 1e-12)
    rank_raw = int(np.sum(eigvals_raw > 1e-6 * eig_max_raw))
    print(
        f"[SPECTRUM] raw_eig(min={eig_min_raw:.4e}, max={eig_max_raw:.4e}, rank(>1e-6*max)={rank_raw}/{in_f}, cond_raw={cond_raw:.2f})"
    )
    print(
        f"[DAMPED_H] damp(PT={damp_pt:.6e}, JT={damp_jt:.6e}) | "
        f"damped_eig(min={eig_min_damp:.4e}, max={eig_max_damp:.4e}, cond_damp={cond_damp:.2f})",
        flush=True,
    )

    # 计算两端 Cholesky 逆上三角因子 Hinv 并对比
    H_pt_t = torch.tensor(H_pt, device=device, dtype=torch.float32)
    diag_t = torch.arange(in_f, device=device)
    H_pt_t[diag_t, diag_t] += 0.01 * torch.mean(torch.diag(H_pt_t))
    L_pt = torch.linalg.cholesky(H_pt_t)
    Hinv_pt = torch.linalg.cholesky(torch.cholesky_inverse(L_pt), upper=True).cpu().numpy()

    L_jt = np.linalg.cholesky(H_damp_jt)
    L_jt_inv = np.linalg.inv(L_jt)
    Hinv_jt = np.linalg.cholesky(L_jt_inv.T @ L_jt_inv).T.astype(np.float32)
    m_hinv = compare_tensors(Hinv_pt, Hinv_jt)
    print(
        f"[CHOLESKY_HINV] RelErr={m_hinv['rel_err']:.3e}, CosSim={m_hinv['cos_sim']:.10f}, "
        f"MaxAbs={m_hinv['max_abs_err']:.3e}, SQNR={m_hinv['sqnr_db']:.2f} dB",
        flush=True,
    )

    # 4. 运行两端 GPTQ 并统计整数权重匹配率、第 144 列及尾部 1024 列分布
    print("\n--- [3] Full-Calib GPTQ Execution & Integer Divergence Profile ---", flush=True)
    t_q0 = time.perf_counter()
    gptq_pt.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False, export_to_et=True)
    t_pt_q = time.perf_counter() - t_q0

    t_q1 = time.perf_counter()
    gptq_jt.fasterquant(blocksize=128, percdamp=0.01, actorder=False)
    t_jt_q = time.perf_counter() - t_q1

    wq_pt = lin_pt.weight.detach().cpu().numpy()
    wq_jt = lin_jt.weight.numpy()
    s_pt = gptq_pt.quantizer.scale.detach().cpu().numpy().reshape(-1)
    s_jt = gptq_jt.quantizer.scale.numpy().reshape(-1)
    m_s = compare_tensors(s_pt, s_jt)
    m_w = compare_tensors(wq_pt, wq_jt)

    q_int_pt = np.rint(wq_pt / s_pt[:, None]).astype(np.int32)
    q_int_jt = np.rint(wq_jt / s_jt[:, None]).astype(np.int32)
    mm = q_int_pt != q_int_jt
    first_col = int(np.argmax(mm.sum(axis=0) > 0)) if mm.any() else -1
    col144_mm = int(mm[:, 144].sum())
    print(
        f"[GPTQ_TIME] PT={t_pt_q:.2f}s, JT={t_jt_q:.2f}s | Scale_RelErr={m_s['rel_err']:.3e} | "
        f"Wq_CosSim={m_w['cos_sim']:.6f} (RelErr={m_w['rel_err']:.3e})"
    )
    print(
        f"[INT_MATCH] Exact={100.0*(1.0-mm.mean()):.4f}% (Mismatched={int(mm.sum()):,}/{mm.size:,}) | "
        f"first_diff_col={first_col}, col_144_mismatches={col144_mm}/2048",
        flush=True,
    )
    for b in range(0, in_f, 1024):
        sub_mm = mm[:, b : b + 1024]
        sub_abs = np.abs(q_int_pt[:, b : b + 1024] - q_int_jt[:, b : b + 1024])
        print(
            f"  cols [{b:4d}:{b+1024:4d}]: mismatch={100.0*sub_mm.mean():.4f}%, "
            f"max|dq|={int(sub_abs.max())}, mean|dq|={sub_abs.mean():.5f}",
            flush=True,
        )

    # 5 & 6. 在校准集与独立测试集激活上评估重构目标 E 与 PT/JT 输出误差
    print("\n--- [4] Reconstruction Objective E & Output Alignment (Calib + Held-Out Test) ---", flush=True)
    for split_name, acts_list in [("CALIB_4096tok", eval_calib_acts), ("HELD_OUT_TEST_2048tok", eval_test_acts)]:
        X = np.concatenate(acts_list, axis=1).reshape(-1, in_f).astype(np.float32)
        Y_fp = X @ w_np.T
        Y_pt = X @ wq_pt.T
        Y_jt = X @ wq_jt.T
        E_pt = compare_tensors(Y_fp, Y_pt)["rel_err"]
        E_jt = compare_tensors(Y_fp, Y_jt)["rel_err"]
        m_out = compare_tensors(Y_pt, Y_jt)
        print(
            f"[{split_name}] E_PT={E_pt:.6f}, E_JT={E_jt:.6f}, |dE|={abs(E_pt - E_jt):.3e} | "
            f"PT_vs_JT Out_RelErr={m_out['rel_err']:.3e}, Out_CosSim={m_out['cos_sim']:.8f}, SQNR={m_out['sqnr_db']:.2f} dB",
            flush=True,
        )

    print(f"\nSTAGE_S3B3_FULL_CALIB_VERIFICATION_DONE (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

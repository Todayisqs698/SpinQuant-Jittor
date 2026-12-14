"""Stage S5-A 主实验脚本：纯 Jittor LLaMA-3.2-1B 核心消融矩阵（零 PyTorch 依赖）。

覆盖四项独立归档、支持断点续跑的消融实验：
1. rtn            : Jittor SpinQuant + RTN (W4A4KV4)，拆分旋转与 GPTQ 贡献；
2. no_had_fixed   : 固定同一份已训练 R1/R2，关闭 R3/R4（enable_had=False），隔离在线 Hadamard 独立增益；
3. multi_bit      : 复用 W16A4KV4 学习旋转与同一份 W4 GPTQ 权重，评测 W4A8KV8 与 W4A4KV16 跨位宽迁移；
4. no_had_retrain : 可选对照，关闭 R3/R4 重训 100 步 R1/R2 后再做 GPTQ 与 W4A4KV4 评测。
"""

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jittor as jt
import jittor.nn as jnn

from spinquant_jittor.data_blocks import compute_file_sha256
from spinquant_jittor.gptq import gptq_quantize_model, rtn_quantize_model
from spinquant_jittor.hadamard import matmul_hadU
from spinquant_jittor.model.attention import build_causal_mask, repeat_kv
from spinquant_jittor.model.configuration import LlamaConfig
from spinquant_jittor.model.modeling_llama import LlamaForCausalLM
from spinquant_jittor.model.rotary_embedding import apply_rotary_pos_emb
from spinquant_jittor.quantizer import ActQuantizer, quantize_kv_headwise
from spinquant_jittor.rotation_utils import fuse_layer_norms, rotate_model_weights
from spinquant_jittor.weight_loader import load_llama_weights_into_model

jt.flags.use_cuda = 1

MODEL_DIR = Path(os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
TEST_TOKENS_PATH = PROJECT_ROOT / "data" / "wikitext2_test_full_llama32_ids.npy"
CALIB_BLOCKS_PATH = PROJECT_ROOT / "data" / "wikitext2_gptq_calib_128x2048_llama32.npy"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
S5A_ROOT = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_a"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_TASKS = ["rtn", "no_had_fixed", "multi_bit"]
ALL_TASKS = ["rtn", "no_had_fixed", "multi_bit", "no_had_retrain"]


def _utc_now_iso() -> str:
    """返回当前 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    """通过临时文件与原子替换安全写入 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _get_git_commit() -> str:
    """获取当前仓库 Git 短提交号。"""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _check_zero_pytorch_leak() -> None:
    """审计 spinquant_jittor/ 源码目录零 torch 导入。"""
    pkg_dir = PROJECT_ROOT / "spinquant_jittor"
    leaks = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        leaks.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "torch" or mod.startswith("torch."):
                    leaks.append(f"{py_file.name}: from {mod}")
    assert not leaks, f"检测到 PyTorch 偷渡: {leaks}"


def query_nvidia_smi_vram_mib() -> Optional[float]:
    """查询当前 GPU 整卡显存占用（MiB），不可用时返回 None。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _update_peak_vram(current_peak: Optional[float]) -> Optional[float]:
    """采样当前显存并更新峰值记录。"""
    val = query_nvidia_smi_vram_mib()
    if val is None:
        return current_peak
    if current_peak is None:
        return round(val, 1)
    return round(max(current_peak, val), 1)


def _require_sha256_field(value: object, field_name: str) -> str:
    """校验 manifest 中的 SHA256 字段为 64 位小写十六进制字符串。"""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"data_manifest.json 缺少有效的 64 位 SHA256 字段: {field_name} (got={value!r})")
    return value


def _load_manifest(required: bool = True) -> Dict[str, object]:
    """读取锁定的资产哈希清单（默认 fail-closed）。"""
    manifest_path = PROJECT_ROOT / "outputs" / "logs" / "data_manifest.json"
    if not manifest_path.exists():
        if required:
            raise FileNotFoundError(
                f"缺少资产锁定清单 {manifest_path}。如需跳过校验，请显式指定 --skip-hash-check。"
            )
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _is_completed(task_dir: Path) -> bool:
    """检查指定子实验目录是否已原子落盘为 completed 状态。"""
    status_path = task_dir / "status.json"
    result_path = task_dir / "result.json"
    if not (status_path.exists() and result_path.exists()):
        return False
    try:
        st = json.loads(status_path.read_text(encoding="utf-8"))
        return st.get("status") == "completed"
    except Exception:
        return False


def _quant_act_jt(x: jt.Var, q: ActQuantizer) -> jt.Var:
    """执行单步 Jittor 激活/KV 伪量化并释放临时缓存。"""
    if q.bits >= 16:
        return x
    q.find_params(x)
    out = q.quantize(x)
    q.free()
    return out


def eval_quantized_ppl_jittor(
    model: LlamaForCausalLM,
    token_ids: np.ndarray,
    a_bits: int,
    kv_bits: int,
    enable_r3_had: bool,
    enable_r4_had: bool,
    seq_len: int = 512,
    stride: int = 512,
) -> Dict[str, object]:
    """按 Stage S0/S3-C 统一的 512/512 协议评测指定激活与 KV 位宽下的 WikiText-2 Test PPL。"""
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    q_act_token = ActQuantizer()
    q_act_token.configure(bits=a_bits, groupsize=-1, sym=False, clip_ratio=1.0)
    q_o_head = ActQuantizer()
    q_o_head.configure(bits=a_bits, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_v_head = ActQuantizer()
    q_v_head.configure(bits=kv_bits, groupsize=head_dim, sym=False, clip_ratio=1.0)
    q_k_head = ActQuantizer()
    q_k_head.configure(bits=kv_bits, groupsize=-1, sym=False, clip_ratio=1.0)

    total_len = int(token_ids.shape[0])
    total_nll = 0.0
    total_tokens = 0
    num_chunks = 0
    peak_vram_mib: Optional[float] = None
    t0 = time.perf_counter()

    with jt.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = token_ids[begin:end]
            cur_len = int(chunk.shape[0])
            if cur_len < 2:
                continue

            ids_jt = jt.array(chunk.reshape(1, cur_len).astype(np.int32))
            h = model.model.embed_tokens(ids_jt)
            pos_ids = jt.arange(cur_len, dtype="int32").unsqueeze(0)
            cos, sin = model.model.rotary_emb(h, pos_ids)
            causal_mask = build_causal_mask(cur_len, dtype="float32")

            for layer in model.model.layers:
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn

                hn_q = _quant_act_jt(hn, q_act_token)
                q = attn.q_proj(hn_q).reshape(1, cur_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
                k = attn.k_proj(hn_q).reshape(1, cur_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
                v_raw = attn.v_proj(hn_q)
                v_q = _quant_act_jt(v_raw, q_v_head)
                v = v_q.reshape(1, cur_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if enable_r3_had:
                    q = matmul_hadU(q)
                    k = matmul_hadU(k)
                if kv_bits < 16:
                    k = quantize_kv_headwise(k, q_k_head, head_dim=head_dim)

                k_rep = repeat_kv(k, attn.num_kv_groups)
                v_rep = repeat_kv(v, attn.num_kv_groups)
                scores = jt.matmul(q, k_rep.transpose(0, 1, 3, 2)) * attn.scaling + causal_mask
                probs = jnn.softmax(scores.float32(), dim=-1)
                attn_out = jt.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(1, cur_len, attn.hidden_size)
                attn_out_q = _quant_act_jt(attn_out, q_o_head)
                h = residual + attn.o_proj(attn_out_q)

                residual = h
                hn2 = layer.post_attention_layernorm(h)
                hn2_q = _quant_act_jt(hn2, q_act_token)
                mlp = layer.mlp
                inter = jnn.silu(mlp.gate_proj(hn2_q)) * mlp.up_proj(hn2_q)
                if enable_r4_had:
                    inter = matmul_hadU(inter)
                inter_q = _quant_act_jt(inter, q_act_token)
                h = residual + mlp.down_proj(inter_q)

            h = model.model.norm(h)
            logits = model.lm_head(h)
            shift_logits = logits[0, :-1, :].float32()
            shift_labels = ids_jt[0, 1:]
            chunk_nll = float(jnn.cross_entropy_loss(shift_logits, shift_labels).item()) * (cur_len - 1)
            total_nll += chunk_nll
            total_tokens += cur_len - 1
            num_chunks += 1
            if num_chunks == 1 or num_chunks % 50 == 0:
                peak_vram_mib = _update_peak_vram(peak_vram_mib)

    peak_vram_mib = _update_peak_vram(peak_vram_mib)
    elapsed = time.perf_counter() - t0
    avg_nll = total_nll / float(total_tokens)
    ppl = float(math.exp(avg_nll))
    return {
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 6),
        "valid_tokens": int(total_tokens),
        "num_chunks": int(num_chunks),
        "eval_sec": round(elapsed, 2),
        "eval_peak_vram_mib": peak_vram_mib,
    }


def _build_rotated_jittor_model(
    model_dir: Path,
    rotation_ckpt: Path,
    enable_had: bool,
) -> LlamaForCausalLM:
    """加载纯 Jittor LLaMA 模型并执行 Norm 融合、R1/R2 离线折叠与可选 R4 权重变换。"""
    cfg = LlamaConfig.from_pretrained(str(model_dir))
    model = LlamaForCausalLM(cfg)
    load_llama_weights_into_model(model, str(model_dir))
    model.eval()

    fuse_layer_norms(model, do_center_embeddings=True)
    rot = np.load(rotation_ckpt)
    r1 = jt.array(rot["R1"], dtype="float32")
    num_layers = int(cfg.num_hidden_layers)
    r2_list = [jt.array(rot[f"model.layers.{i}.self_attn.R2"], dtype="float32") for i in range(num_layers)]
    rotate_model_weights(model, r1, R2_list=r2_list)

    if enable_had:
        for layer in model.model.layers:
            dw = layer.mlp.down_proj.weight
            dw.assign(matmul_hadU(dw.float32()).cast(dw.dtype))
            dw.sync()
    return model


def _build_base_manifest(
    exp_id: str,
    description: str,
    model_dir: Path,
    model_sha: Optional[str],
    tokenizer_sha: Optional[str],
    test_sha: str,
    calib_sha: str,
    rotation_ckpt: Path,
    rotation_sha: str,
    quant_method: str,
    w_bits: int,
    a_bits: int,
    kv_bits: int,
    enable_had: bool,
    git_commit: str,
    seed: int = 42,
) -> Dict[str, object]:
    """构造单组消融实验的独立资产与配置 manifest。"""
    return {
        "experiment_id": exp_id,
        "description": description,
        "git_commit": git_commit,
        "framework": "jittor",
        "jittor_version": str(jt.__version__),
        "seed": seed,
        "model_dir": str(model_dir),
        "model_sha256": model_sha,
        "tokenizer_json_sha256": tokenizer_sha,
        "rotation_ckpt": str(rotation_ckpt.name),
        "rotation_ckpt_sha256": rotation_sha,
        "test_tokens_path": str(TEST_TOKENS_PATH.name),
        "test_tokens_sha256": test_sha,
        "calib_blocks_path": str(CALIB_BLOCKS_PATH.name),
        "calib_blocks_sha256": calib_sha,
        "eval_protocol": {"seq_len": 512, "stride": 512},
        "quant_config": {
            "quant_method": quant_method,
            "w_bits": w_bits,
            "w_sym": True,
            "w_clip_mse": True,
            "a_bits": a_bits,
            "a_asym": True,
            "kv_bits": kv_bits,
            "kv_asym": True,
            "enable_r3_had": enable_had,
            "enable_r4_had": enable_had,
            "gptq_blocksize": 128 if quant_method == "gptq" else None,
            "gptq_percdamp": 0.01 if quant_method == "gptq" else None,
            "gptq_actorder": False if quant_method == "gptq" else None,
            "gptq_nsamples": 128 if quant_method == "gptq" else None,
            "gptq_seqlen": 2048 if quant_method == "gptq" else None,
        },
        "peak_memory_source": "nvidia-smi --query-gpu=memory.used (sampled GPU total memory)",
    }


def _run_single_experiment(
    task_dir: Path,
    exp_id: str,
    name: str,
    description: str,
    model_dir: Path,
    model_sha: Optional[str],
    tokenizer_sha: Optional[str],
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    test_sha: str,
    calib_sha: str,
    rotation_ckpt: Path,
    quant_method: str,
    a_bits: int,
    kv_bits: int,
    enable_had: bool,
    git_commit: str,
    force: bool = False,
) -> Dict[str, object]:
    """运行单组独立消融实验并原子落盘 status.json、manifest.json 与 result.json。"""
    if not force and _is_completed(task_dir):
        print(f"[SKIP {exp_id}] 已存在 completed 结果: {task_dir / 'result.json'}", flush=True)
        return json.loads((task_dir / "result.json").read_text(encoding="utf-8"))

    task_dir.mkdir(parents=True, exist_ok=True)
    rotation_sha = compute_file_sha256(rotation_ckpt)
    started_at = _utc_now_iso()
    manifest = _build_base_manifest(
        exp_id=exp_id,
        description=description,
        model_dir=model_dir,
        model_sha=model_sha,
        tokenizer_sha=tokenizer_sha,
        test_sha=test_sha,
        calib_sha=calib_sha,
        rotation_ckpt=rotation_ckpt,
        rotation_sha=rotation_sha,
        quant_method=quant_method,
        w_bits=4,
        a_bits=a_bits,
        kv_bits=kv_bits,
        enable_had=enable_had,
        git_commit=git_commit,
    )
    manifest["started_at_utc"] = started_at
    _atomic_write_json(task_dir / "manifest.json", manifest)
    _atomic_write_json(
        task_dir / "status.json",
        {"experiment_id": exp_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
    )

    print(f"\n==================== [{exp_id}] {name} ====================", flush=True)
    t_start = time.perf_counter()
    peak_vram_mib: Optional[float] = None
    model = None
    try:
        model = _build_rotated_jittor_model(model_dir, rotation_ckpt, enable_had=enable_had)
        peak_vram_mib = _update_peak_vram(peak_vram_mib)

        t_q0 = time.perf_counter()
        if quant_method == "rtn":
            rtn_quantize_model(model, bits=4, sym=True, mse=True)
        elif quant_method == "gptq":
            gptq_quantize_model(
                model,
                calib_blocks=calib_blocks,
                enable_r3_had=enable_had,
                enable_r4_had=enable_had,
                bits=4,
                sym=True,
                mse=True,
                blocksize=128,
                percdamp=0.01,
                actorder=False,
            )
        else:
            raise ValueError(f"Unknown quant_method: {quant_method}")
        quant_sec = time.perf_counter() - t_q0
        peak_vram_mib = _update_peak_vram(peak_vram_mib)

        ppl_res = eval_quantized_ppl_jittor(
            model,
            token_ids=token_ids,
            a_bits=a_bits,
            kv_bits=kv_bits,
            enable_r3_had=enable_had,
            enable_r4_had=enable_had,
            seq_len=512,
            stride=512,
        )
        eval_peak = ppl_res.pop("eval_peak_vram_mib", None)
        if eval_peak is not None:
            peak_vram_mib = eval_peak if peak_vram_mib is None else round(max(peak_vram_mib, float(eval_peak)), 1)

        total_sec = time.perf_counter() - t_start
        finished_at = _utc_now_iso()
        result = {
            "experiment_id": exp_id,
            "name": name,
            "result_state": "measured",
            "status": "completed",
            "framework": "jittor",
            "quant_method": quant_method,
            "w_bits": 4,
            "a_bits": a_bits,
            "kv_bits": kv_bits,
            "enable_had": enable_had,
            "rotation_ckpt": str(rotation_ckpt.name),
            "rotation_ckpt_sha256": rotation_sha,
            "quant_sec": round(quant_sec, 2),
            "total_sec": round(total_sec, 2),
            "peak_memory_mib": peak_vram_mib,
            "peak_memory_source": "nvidia-smi" if peak_vram_mib is not None else None,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            **ppl_res,
        }
        manifest["finished_at_utc"] = finished_at
        _atomic_write_json(task_dir / "manifest.json", manifest)
        _atomic_write_json(task_dir / "result.json", result)
        _atomic_write_json(
            task_dir / "status.json",
            {"experiment_id": exp_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
        )
        print(
            f"[RESULT {exp_id}] PPL={result['ppl']:.6f} | avg_NLL={result['avg_nll']:.6f} | "
            f"tokens={result['valid_tokens']} | quant={result['quant_sec']}s | eval={result['eval_sec']}s | "
            f"peak_vram={result['peak_memory_mib']} MiB",
            flush=True,
        )
        return result
    except Exception as exc:
        finished_at = _utc_now_iso()
        _atomic_write_json(
            task_dir / "status.json",
            {
                "experiment_id": exp_id,
                "status": "failed",
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        if model is not None:
            del model
        jt.gc()


def _run_multi_bit_shared_gptq(
    root_dir: Path,
    model_dir: Path,
    model_sha: Optional[str],
    tokenizer_sha: Optional[str],
    token_ids: np.ndarray,
    calib_blocks: np.ndarray,
    test_sha: str,
    calib_sha: str,
    rotation_ckpt: Path,
    git_commit: str,
    force: bool = False,
) -> Dict[str, Dict[str, object]]:
    """复用一次 W4 GPTQ 校准权重，连续评测 W4A8KV8 与 W4A4KV16 跨位宽迁移表现。"""
    configs = [
        ("s5a_w4a8kv8", "w4a8kv8", "Jittor SpinQuant + GPTQ (W4A8KV8, reused W16A4KV4 R)", 8, 8),
        ("s5a_w4a4kv16", "w4a4kv16", "Jittor SpinQuant + GPTQ (W4A4KV16, reused W16A4KV4 R)", 4, 16),
    ]
    out: Dict[str, Dict[str, object]] = {}
    pending = []
    for exp_id, subdir, name, a_bits, kv_bits in configs:
        tdir = root_dir / subdir
        if not force and _is_completed(tdir):
            print(f"[SKIP {exp_id}] 已存在 completed 结果: {tdir / 'result.json'}", flush=True)
            out[exp_id] = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
        else:
            pending.append((exp_id, tdir, name, a_bits, kv_bits))

    if not pending:
        return out

    print("\n==================== [S5-A3] Shared GPTQ for Multi-Bit Transfer ====================", flush=True)
    rotation_sha = compute_file_sha256(rotation_ckpt)
    t_shared_start = time.perf_counter()
    peak_vram_mib: Optional[float] = None
    model = None
    try:
        model = _build_rotated_jittor_model(model_dir, rotation_ckpt, enable_had=True)
        peak_vram_mib = _update_peak_vram(peak_vram_mib)

        t_q0 = time.perf_counter()
        gptq_quantize_model(
            model,
            calib_blocks=calib_blocks,
            enable_r3_had=True,
            enable_r4_had=True,
            bits=4,
            sym=True,
            mse=True,
            blocksize=128,
            percdamp=0.01,
            actorder=False,
        )
        shared_quant_sec = time.perf_counter() - t_q0
        peak_vram_mib = _update_peak_vram(peak_vram_mib)

        for exp_id, tdir, name, a_bits, kv_bits in pending:
            tdir.mkdir(parents=True, exist_ok=True)
            started_at = _utc_now_iso()
            desc = (
                f"复用 W16A4KV4 训练旋转矩阵与同一份 W4 GPTQ 权重，在 W4A{a_bits}KV{kv_bits} 下评测迁移 PPL（不预设单调排序）。"
            )
            manifest = _build_base_manifest(
                exp_id=exp_id,
                description=desc,
                model_dir=model_dir,
                model_sha=model_sha,
                tokenizer_sha=tokenizer_sha,
                test_sha=test_sha,
                calib_sha=calib_sha,
                rotation_ckpt=rotation_ckpt,
                rotation_sha=rotation_sha,
                quant_method="gptq",
                w_bits=4,
                a_bits=a_bits,
                kv_bits=kv_bits,
                enable_had=True,
                git_commit=git_commit,
            )
            manifest["started_at_utc"] = started_at
            manifest["shared_gptq_quant_sec"] = round(shared_quant_sec, 2)
            _atomic_write_json(tdir / "manifest.json", manifest)
            _atomic_write_json(
                tdir / "status.json",
                {"experiment_id": exp_id, "status": "running", "started_at_utc": started_at, "finished_at_utc": None},
            )
            try:
                ppl_res = eval_quantized_ppl_jittor(
                    model,
                    token_ids=token_ids,
                    a_bits=a_bits,
                    kv_bits=kv_bits,
                    enable_r3_had=True,
                    enable_r4_had=True,
                    seq_len=512,
                    stride=512,
                )
                eval_peak = ppl_res.pop("eval_peak_vram_mib", None)
                cur_peak = peak_vram_mib
                if eval_peak is not None:
                    cur_peak = eval_peak if cur_peak is None else round(max(cur_peak, float(eval_peak)), 1)
                finished_at = _utc_now_iso()
                result = {
                    "experiment_id": exp_id,
                    "name": name,
                    "result_state": "measured",
                    "status": "completed",
                    "framework": "jittor",
                    "quant_method": "gptq",
                    "w_bits": 4,
                    "a_bits": a_bits,
                    "kv_bits": kv_bits,
                    "enable_had": True,
                    "rotation_ckpt": str(rotation_ckpt.name),
                    "rotation_ckpt_sha256": rotation_sha,
                    "quant_sec": round(shared_quant_sec, 2),
                    "total_sec": round(time.perf_counter() - t_shared_start, 2),
                    "peak_memory_mib": cur_peak,
                    "peak_memory_source": "nvidia-smi" if cur_peak is not None else None,
                    "started_at_utc": started_at,
                    "finished_at_utc": finished_at,
                    **ppl_res,
                }
                manifest["finished_at_utc"] = finished_at
                _atomic_write_json(tdir / "manifest.json", manifest)
                _atomic_write_json(tdir / "result.json", result)
                _atomic_write_json(
                    tdir / "status.json",
                    {"experiment_id": exp_id, "status": "completed", "started_at_utc": started_at, "finished_at_utc": finished_at},
                )
                print(
                    f"[RESULT {exp_id}] PPL={result['ppl']:.6f} | avg_NLL={result['avg_nll']:.6f} | "
                    f"tokens={result['valid_tokens']} | eval={result['eval_sec']}s | peak_vram={result['peak_memory_mib']} MiB",
                    flush=True,
                )
                out[exp_id] = result
            except Exception as exc:
                finished_at = _utc_now_iso()
                _atomic_write_json(
                    tdir / "status.json",
                    {
                        "experiment_id": exp_id,
                        "status": "failed",
                        "started_at_utc": started_at,
                        "finished_at_utc": finished_at,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
                raise
        return out
    finally:
        if model is not None:
            del model
        jt.gc()


def main() -> None:
    """解析参数、执行 fail-closed 资产校验并按选定任务运行 Stage S5-A 1B 消融实验。"""
    parser = argparse.ArgumentParser(description="Stage S5-A: Pure Jittor LLaMA-3.2-1B Core Ablations")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR), help="LLaMA-3.2-1B 本地权重目录")
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(DEFAULT_TASKS),
        help="逗号分隔的任务列表，可选: rtn,no_had_fixed,multi_bit,no_had_retrain",
    )
    parser.add_argument("--skip-hash-check", action="store_true", help="显式跳过模型与数据集的 SHA256 强制校验")
    parser.add_argument("--strict-ckpt-hash", action="store_true", help="严格比对 Jittor 旋转矩阵的锁定 SHA256")
    parser.add_argument("--force", action="store_true", help="忽略已有 completed 状态并强制重跑")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in ALL_TASKS]
    if unknown:
        raise ValueError(f"不支持的任务名: {unknown}，可选范围: {ALL_TASKS}")

    _check_zero_pytorch_leak()
    model_dir = Path(args.model_dir)
    git_commit = _get_git_commit()

    print("=" * 78, flush=True)
    print(f"Stage S5-A: Pure Jittor LLaMA-3.2-1B Core Ablations | tasks={selected}", flush=True)
    print("=" * 78, flush=True)

    need_manifest = (not args.skip_hash_check) or args.strict_ckpt_hash
    manifest = _load_manifest(required=need_manifest)
    model_weights_path = model_dir / "model.safetensors"
    tokenizer_path = model_dir / "tokenizer.json"
    model_sha = compute_file_sha256(model_weights_path) if model_weights_path.exists() else None
    tokenizer_sha = compute_file_sha256(tokenizer_path) if tokenizer_path.exists() else None
    test_sha = compute_file_sha256(TEST_TOKENS_PATH)
    calib_sha = compute_file_sha256(CALIB_BLOCKS_PATH)
    ckpt_jt = CKPT_DIR / "stage_s2_jittor_spinq_had_R.npz"
    if not ckpt_jt.exists():
        raise FileNotFoundError(f"缺少已训练的 Jittor 旋转矩阵: {ckpt_jt}")
    ckpt_jt_sha = compute_file_sha256(ckpt_jt)

    if args.skip_hash_check:
        print("[WARN] --skip-hash-check enabled: skipping model/dataset SHA256 verification.", flush=True)
    else:
        exp_model = _require_sha256_field(manifest.get("model", {}).get("sha256"), "model.sha256")
        exp_test = _require_sha256_field(
            manifest.get("datasets", {}).get("wikitext2_test_full", {}).get("sha256"),
            "datasets.wikitext2_test_full.sha256",
        )
        exp_calib = _require_sha256_field(
            manifest.get("datasets", {}).get("wikitext2_gptq_calib_128x2048", {}).get("sha256"),
            "datasets.wikitext2_gptq_calib_128x2048.sha256",
        )
        if model_sha is None:
            raise FileNotFoundError(f"未找到模型权重文件 {model_weights_path}，无法完成 SHA256 校验。")
        if model_sha != exp_model:
            raise ValueError(f"模型权重 SHA256 不一致: got={model_sha}, expected={exp_model}")
        if test_sha != exp_test:
            raise ValueError(f"测试集 SHA256 不一致: got={test_sha}, expected={exp_test}")
        if calib_sha != exp_calib:
            raise ValueError(f"校准集 SHA256 不一致: got={calib_sha}, expected={exp_calib}")

    if args.strict_ckpt_hash:
        exp_jt = _require_sha256_field(
            manifest.get("rotation_checkpoints", {}).get("jittor_learned_100steps", {}).get("sha256"),
            "rotation_checkpoints.jittor_learned_100steps.sha256",
        )
        if ckpt_jt_sha != exp_jt:
            raise ValueError(f"Jittor 旋转矩阵 SHA256 不一致: got={ckpt_jt_sha}, expected={exp_jt}")

    token_ids = np.load(TEST_TOKENS_PATH)
    calib_blocks = np.load(CALIB_BLOCKS_PATH)
    print(f"[ASSETS_OK] model_sha={model_sha} | test_tokens={len(token_ids)} | calib={calib_blocks.shape}", flush=True)

    summary_entries: Dict[str, object] = {}

    if "rtn" in selected:
        summary_entries["s5a_spinquant_rtn"] = _run_single_experiment(
            task_dir=S5A_ROOT / "rtn",
            exp_id="s5a_spinquant_rtn",
            name="Jittor SpinQuant + RTN (W4A4KV4)",
            description="复用已训练 Jittor R1/R2 + R3/R4，仅将权重量化改为 RTN，构成 2x2 旋转×权重量化对照。",
            model_dir=model_dir,
            model_sha=model_sha,
            tokenizer_sha=tokenizer_sha,
            token_ids=token_ids,
            calib_blocks=calib_blocks,
            test_sha=test_sha,
            calib_sha=calib_sha,
            rotation_ckpt=ckpt_jt,
            quant_method="rtn",
            a_bits=4,
            kv_bits=4,
            enable_had=True,
            git_commit=git_commit,
            force=args.force,
        )
    else:
        summary_entries["s5a_spinquant_rtn"] = {"result_state": "not_run"}

    if "no_had_fixed" in selected:
        summary_entries["s5a_no_had_fixed"] = _run_single_experiment(
            task_dir=S5A_ROOT / "no_had_fixed",
            exp_id="s5a_no_had_fixed",
            name="Jittor SpinQuant (Fixed R1/R2, No R3/R4 Hadamard) + GPTQ (W4A4KV4)",
            description="固定同一份已训练 R1/R2，仅关闭在线 R3/R4 Hadamard 开关，隔离 R3/R4 的独立推理增益。",
            model_dir=model_dir,
            model_sha=model_sha,
            tokenizer_sha=tokenizer_sha,
            token_ids=token_ids,
            calib_blocks=calib_blocks,
            test_sha=test_sha,
            calib_sha=calib_sha,
            rotation_ckpt=ckpt_jt,
            quant_method="gptq",
            a_bits=4,
            kv_bits=4,
            enable_had=False,
            git_commit=git_commit,
            force=args.force,
        )
    else:
        summary_entries["s5a_no_had_fixed"] = {"result_state": "not_run"}

    if "multi_bit" in selected:
        mb_res = _run_multi_bit_shared_gptq(
            root_dir=S5A_ROOT / "multi_bit",
            model_dir=model_dir,
            model_sha=model_sha,
            tokenizer_sha=tokenizer_sha,
            token_ids=token_ids,
            calib_blocks=calib_blocks,
            test_sha=test_sha,
            calib_sha=calib_sha,
            rotation_ckpt=ckpt_jt,
            git_commit=git_commit,
            force=args.force,
        )
        summary_entries.update(mb_res)
    else:
        summary_entries["s5a_w4a8kv8"] = {"result_state": "not_run"}
        summary_entries["s5a_w4a4kv16"] = {"result_state": "not_run"}

    if "no_had_retrain" in selected:
        retrain_ckpt = CKPT_DIR / "stage_s2_jittor_spinq_no_had_R.npz"
        if args.force or not retrain_ckpt.exists():
            print("\n==================== [S5-A4] Retrain SpinQuant_no_had (100 steps) ====================", flush=True)
            train_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_stage_s2_train_jittor.py"),
                "--model-dir",
                str(model_dir),
                "--no-had",
                "--tag",
                "spinq_no_had",
            ]
            subprocess.run(train_cmd, check=True)
        summary_entries["s5a_no_had_retrain"] = _run_single_experiment(
            task_dir=S5A_ROOT / "no_had_retrain",
            exp_id="s5a_no_had_retrain",
            name="Jittor SpinQuant_no_had (Retrained 100 steps) + GPTQ (W4A4KV4)",
            description="关闭 R3/R4 从头训练 100 步 R1/R2 后的端到端 GPTQ W4A4KV4 结果，考察训练期 Hadamard 对旋转优化的影响。",
            model_dir=model_dir,
            model_sha=model_sha,
            tokenizer_sha=tokenizer_sha,
            token_ids=token_ids,
            calib_blocks=calib_blocks,
            test_sha=test_sha,
            calib_sha=calib_sha,
            rotation_ckpt=retrain_ckpt,
            quant_method="gptq",
            a_bits=4,
            kv_bits=4,
            enable_had=False,
            git_commit=git_commit,
            force=args.force,
        )
    else:
        summary_entries["s5a_no_had_retrain"] = {"result_state": "not_run"}

    _atomic_write_json(
        S5A_ROOT / "summary.json",
        {
            "stage": "S5-A",
            "updated_at_utc": _utc_now_iso(),
            "git_commit": git_commit,
            "selected_tasks": selected,
            "entries": summary_entries,
        },
    )
    print("\nALL_STAGE_S5A_SELECTED_TASKS_DONE", flush=True)


if __name__ == "__main__":
    main()

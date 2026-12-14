"""Stage S0：LLaMA-3.2-1B 模型与官方 SpinQuant 准入（零 PyTorch 偷渡、untied lm_head、逐层与完整 WikiText-2 FP32 PPL 对齐）。"""

import argparse
import ast
import glob
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from datetime import datetime

import jittor as jt
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from spinquant_jittor.eval_ppl import evaluate_wikitext2_ppl_jittor, iter_eval_windows, query_gpu_mem_mib  # noqa: E402
from spinquant_jittor.metrics import compare_tensors  # noqa: E402
from spinquant_jittor.model import LlamaConfig, LlamaForCausalLM  # noqa: E402
from spinquant_jittor.weight_loader import load_llama_weights_into_model  # noqa: E402


def _sha256_file(path: str) -> str:
    """计算本地文件 SHA256 哈希。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_zero_torch_import(pkg_dir: str) -> int:
    """静态检查纯 Jittor 包下全部 Python 文件，确保零 PyTorch 导入。"""
    py_files = sorted(glob.glob(os.path.join(pkg_dir, "**", "*.py"), recursive=True))
    assert len(py_files) >= 8, f"spinquant_jittor 源文件数量异常: {len(py_files)}"
    for path in py_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"发现 PyTorch 偷渡: {path}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("torch"), f"发现 PyTorch 偷渡: {path}"
    return len(py_files)


def _get_git_rev(repo_dir: str) -> str:
    """读取官方参考仓库 Git Commit SHA。"""
    try:
        return subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True, timeout=5).strip()
    except Exception:
        return "N/A"


def _inspect_manifest(model_dir: str, official_repo: str) -> dict:
    """审计 config.json、tokenizer_config.json 与 safetensors 权重分片完整性。"""
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    with open(os.path.join(model_dir, "tokenizer_config.json"), "r", encoding="utf-8") as f:
        tok_cfg = json.load(f)

    sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    shards, tensors, dtypes = [], {}, {}
    for sf in sf_files:
        with open(sf, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        keys = sorted(k for k in hdr if k != "__metadata__")
        shards.append(
            {
                "filename": os.path.basename(sf),
                "size_bytes": os.path.getsize(sf),
                "sha256": _sha256_file(sf),
                "tensor_count": len(keys),
            }
        )
        for k in keys:
            dt = hdr[k].get("dtype", "UNKNOWN")
            dtypes[dt] = dtypes.get(dt, 0) + 1
            tensors[k] = {"file": os.path.basename(sf), "shape": list(hdr[k]["shape"]), "dtype": dt}

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_dir": model_dir,
        "official_spinquant_repo": official_repo,
        "official_spinquant_commit": _get_git_rev(official_repo),
        "config_json": raw_cfg,
        "tokenizer_summary": {
            "tokenizer_class": tok_cfg.get("tokenizer_class"),
            "bos_token": tok_cfg.get("bos_token"),
            "eos_token": tok_cfg.get("eos_token"),
            "model_max_length": tok_cfg.get("model_max_length"),
            "tokenizer_json_sha256": _sha256_file(os.path.join(model_dir, "tokenizer.json")),
        },
        "safetensors_files": shards,
        "total_file_tensors": len(tensors),
        "dtype_counts": dtypes,
        "has_lm_head_in_file": "lm_head.weight" in tensors,
        "tensors": tensors,
    }


def prepare_wikitext2_test_llama32(tokenizer, cache_npy: str) -> np.ndarray:
    """使用 Llama-3.2 Tokenizer 编码完整独立 WikiText-2 test split 并缓存。"""
    if os.path.exists(cache_npy):
        return np.load(cache_npy).astype(np.int64)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = np.asarray(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(cache_npy)), exist_ok=True)
    np.save(cache_npy, ids)
    return ids


@torch.no_grad()
def eval_ppl_pytorch_fp32(pt_model, token_ids: np.ndarray, seq_len: int, stride: int, device) -> dict:
    """在 PyTorch FP32 模型上汇总所有有效预测 token 的总 NLL 并计算完整测试集 PPL。"""
    total_nll = 0.0
    total_tokens = 0
    peak_vram = query_gpu_mem_mib()
    t0 = time.perf_counter()

    for idx, (win, eval_start) in enumerate(iter_eval_windows(token_ids, seq_len=seq_len, stride=stride)):
        inp = torch.from_numpy(win[None, :]).to(device)
        logits = pt_model(input_ids=inp, use_cache=False).logits.float()
        shift_logits = logits[0, eval_start - 1 : -1, :]
        shift_labels = inp[0, eval_start:]
        total_nll += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
        total_tokens += int(shift_labels.numel())
        if (idx + 1) % 200 == 0:
            vram = query_gpu_mem_mib()
            if vram is not None and (peak_vram is None or vram > peak_vram):
                peak_vram = vram

    elapsed = time.perf_counter() - t0
    avg_nll = total_nll / total_tokens
    return {
        "valid_tokens": total_tokens,
        "total_nll": total_nll,
        "avg_nll": avg_nll,
        "ppl": math.exp(avg_nll),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mib": peak_vram,
    }


def main():
    """执行 Stage S0 全部准入检查并输出真实日志、清单与对齐报告。"""
    parser = argparse.ArgumentParser(description="Stage S0: LLaMA-3.2-1B 纯 Jittor 准入与全精度 PPL 对齐")
    parser.add_argument("--model-dir", default=os.environ.get("SPINQUANT_MODEL_DIR", "/root/autodl-tmp/models/Llama-3.2-1B"))
    parser.add_argument("--official-repo", default=os.environ.get("SPINQUANT_OFFICIAL_ROOT", "/root/autodl-tmp/official_SpinQuant"))
    parser.add_argument("--test-cache", default="data/wikitext2_test_full_llama32_ids.npy")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--manifest-out", default="outputs/logs/stage_s0_llama32_manifest.json")
    parser.add_argument("--log-out", default="outputs/logs/stage_s0_admission.log")
    parser.add_argument("--json-out", default="outputs/logs/stage_s0_admission.json")
    args = parser.parse_args()

    # 1. 静态检查零 PyTorch 偷渡
    checked_files = _check_zero_torch_import(os.path.join(ROOT_DIR, "spinquant_jittor"))

    # 2. 审计模型配置、Tokenizer、权重分片与官方仓库 commit
    manifest = _inspect_manifest(args.model_dir, args.official_repo)
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    jt.flags.use_cuda = 1 if getattr(jt, "has_cuda", False) else 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    test_ids = prepare_wikitext2_test_llama32(tokenizer, args.test_cache)
    test_sha = _sha256_file(args.test_cache)

    probe_prompts = [
        "SpinQuant optimizes orthogonal rotation matrices on the Stiefel manifold to reduce quantization error.",
        "大语言模型低比特量化通过学习正交旋转矩阵平滑激活异常值分布。",
    ]
    enc = tokenizer(probe_prompts, return_tensors="pt", padding=True)
    input_ids_np = enc["input_ids"].numpy().astype(np.int64)
    attn_mask_np = enc["attention_mask"].numpy().astype(np.int64)
    valid_mask = attn_mask_np.astype(bool)

    # 3. PyTorch 参考路径（按官方 untie_word_embeddings 独立复制 lm_head.weight）
    t0_pt = time.perf_counter()
    pt_model = (
        AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32, attn_implementation="eager")
        .to(device)
        .eval()
    )
    if pt_model.config.tie_word_embeddings:
        pt_model.config.tie_word_embeddings = False
        pt_model.lm_head.weight = torch.nn.Parameter(pt_model.model.embed_tokens.weight.detach().clone())
    pt_load_s = time.perf_counter() - t0_pt

    with torch.no_grad():
        pt_out = pt_model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            use_cache=False,
            output_hidden_states=True,
        )
        pt_hiddens = [h.cpu().numpy()[valid_mask] for h in pt_out.hidden_states]
        pt_logits = pt_out.logits.cpu().numpy()[valid_mask]

    pt_ppl = eval_ppl_pytorch_fp32(pt_model, test_ids, seq_len=args.seq_len, stride=args.stride, device=device)
    del pt_model, pt_out
    torch.cuda.empty_cache()

    # 4. 纯 Jittor 路径加载与 untie 独立性验证
    cfg = LlamaConfig.from_pretrained(args.model_dir)
    t0_jt = time.perf_counter()
    jt_model = LlamaForCausalLM(cfg)
    load_rep = load_llama_weights_into_model(jt_model, args.model_dir, dtype="float32", untie_word_embeddings=True)
    jt_model.eval()
    jt.sync_all(True)
    jt_load_s = time.perf_counter() - t0_jt

    assert load_rep["missing_keys"] == [] and load_rep["unexpected_keys"] == []
    assert load_rep["config_tie_word_embeddings_after_load"] is False
    # 校验 lm_head.weight 与 embed_tokens.weight 数值相等且对象独立
    assert id(jt_model.lm_head.weight) != id(jt_model.model.embed_tokens.weight)
    untie_diff = compare_tensors(jt_model.model.embed_tokens.weight.numpy(), jt_model.lm_head.weight.numpy())
    assert untie_diff["max_abs_err"] == 0.0

    pos_ids_np = np.maximum(np.cumsum(attn_mask_np, axis=-1) - 1, 0).astype(np.int64)
    with jt.no_grad():
        jt_out = jt_model(
            input_ids=jt.array(input_ids_np),
            attention_mask=jt.array(attn_mask_np),
            position_ids=jt.array(pos_ids_np),
            output_hidden_states=True,
        )
        jt_hiddens = [h.numpy()[valid_mask] for h in jt_out["hidden_states"]]
        jt_logits = jt_out["logits"].numpy()[valid_mask]

    layer_cmp = {}
    for idx in range(len(pt_hiddens)):
        tag = "Embed" if idx == 0 else (f"Layer{idx - 1:02d}+Norm" if idx == cfg.num_hidden_layers else f"Layer{idx - 1:02d}")
        layer_cmp[tag] = compare_tensors(pt_hiddens[idx], jt_hiddens[idx])

    m_logits = compare_tensors(pt_logits, jt_logits)
    top1_match = float(np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(jt_logits, axis=-1)))

    jt_ppl = evaluate_wikitext2_ppl_jittor(jt_model, test_ids, seq_len=args.seq_len, stride=args.stride)
    peak_rss = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)

    assert pt_ppl["valid_tokens"] == jt_ppl["valid_tokens"]
    diff_nll = abs(pt_ppl["avg_nll"] - jt_ppl["avg_nll"])
    diff_ppl = abs(pt_ppl["ppl"] - jt_ppl["ppl"])

    report = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "zero_torch_files_checked": checked_files,
            "official_spinquant_commit": manifest["official_spinquant_commit"],
            "test_cache": args.test_cache,
            "test_sha256": test_sha,
            "test_total_tokens": int(len(test_ids)),
            "seq_len": args.seq_len,
            "stride": args.stride,
        },
        "architecture": cfg.__dict__,
        "load_report": load_rep,
        "layer_alignment": layer_cmp,
        "logits_alignment": {**m_logits, "top1_match_rate": top1_match},
        "ppl_alignment": {
            "pytorch_fp32": pt_ppl,
            "jittor_fp32": jt_ppl,
            "abs_diff_avg_nll": diff_nll,
            "abs_diff_ppl": diff_ppl,
        },
        "resources": {
            "pt_load_s": round(pt_load_s, 2),
            "jt_load_s": round(jt_load_s, 2),
            "peak_rss_mib": round(peak_rss, 1),
        },
    }

    lines = [
        "=" * 96,
        f"[Stage S0] SpinQuant-Jittor LLaMA-3.2-1B 模型准入与全精度双框架对齐报告 ({report['meta']['timestamp']})",
        f"OfficialSpinQuant={manifest['official_spinquant_commit'][:12]} | ZeroTorchChecked={checked_files} files (PASS)",
        f"Arch: Layers={cfg.num_hidden_layers}, Hidden={cfg.hidden_size}, Inter={cfg.intermediate_size}, "
        f"Heads={cfg.num_attention_heads}/{cfg.num_key_value_heads}, head_dim={cfg.head_dim}, rope_type={cfg.rope_scaling.get('rope_type') if cfg.rope_scaling else 'default'}",
        "=" * 96,
        "\n--- 1. Safetensors 权重清单与 Untied LM Head 验证 ---",
        f"  FileTensors={load_rep['total_file_tensors']} (BF16, HAS_LM_HEAD={manifest['has_lm_head_in_file']}) -> "
        f"ModelTensors={load_rep['total_model_tensors']} | tied_copied={load_rep['tied_copied']}",
        f"  tie_word_embeddings_after_load={load_rep['config_tie_word_embeddings_after_load']} | missing={load_rep['missing_keys']} | unexpected={load_rep['unexpected_keys']}",
        "\n--- 2. 逐层 Hidden States 与最终 Logits 对齐 (FP32) ---",
    ]
    for tag in ("Embed", "Layer00", "Layer04", "Layer08", "Layer12", "Layer14", "Layer15+Norm"):
        m = layer_cmp[tag]
        lines.append(
            f"  [{tag:<12}] RelErr={m['rel_err']:.2e} | CosSim={m['cos_sim']:.8f} | MaxAbs={m['max_abs_err']:.2e} | SQNR={m['sqnr_db']:.2f} dB"
        )
    lines.append(
        f"  [Logits      ] RelErr={m_logits['rel_err']:.2e} | CosSim={m_logits['cos_sim']:.8f} | "
        f"MaxAbs={m_logits['max_abs_err']:.2e} | SQNR={m_logits['sqnr_db']:.2f} dB | Top1Match={top1_match * 100:.2f}%"
    )
    lines.extend(
        [
            "\n--- 3. 完整独立 WikiText-2 test split 全精度 FP32 PPL 对齐 ---",
            f"  TestFile={args.test_cache} (tokens={len(test_ids)}, sha256={test_sha[:16]}...) | seq_len={args.seq_len} | stride={args.stride}",
            f"  [PyTorch FP32] valid_tokens={pt_ppl['valid_tokens']} | avg_NLL={pt_ppl['avg_nll']:.6f} | PPL={pt_ppl['ppl']:.6f} | time={pt_ppl['elapsed_s']:.2f}s | peak_VRAM={pt_ppl['peak_vram_mib']:.0f}MiB",
            f"  [Jittor  FP32] valid_tokens={jt_ppl['valid_tokens']} | avg_NLL={jt_ppl['avg_nll']:.6f} | PPL={jt_ppl['ppl']:.6f} | time={jt_ppl['elapsed_s']:.2f}s | peak_VRAM={jt_ppl['peak_vram_mib']:.0f}MiB",
            f"  [Diff        ] |Δavg_NLL|={diff_nll:.2e} | |ΔPPL|={diff_ppl:.2e}",
            f"\n--- 4. 加载与资源消耗 ---",
            f"  pt_load={pt_load_s:.2f}s | jt_load={jt_load_s:.2f}s | peak_RSS={peak_rss:.0f}MiB",
            "=" * 96,
        ]
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.log_out)), exist_ok=True)
    with open(args.log_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""纯 Python/NumPy WikiText-2 train 2048-token 分块构建与确定性 block ID 调度（零 PyTorch）。"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def compute_file_sha256(path: Path) -> str:
    """计算文件 SHA256 哈希用于跨框架与跨阶段数据完整性锁定。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_or_load_wikitext2_train_blocks(
    model_dir: str,
    cache_npy_path: str,
    block_size: int = 2048,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """按官方 CustomJsonDataset 规则拼接 WikiText-2 train 文档并按 block_size 分块缓存。"""
    npy_path = Path(cache_npy_path)
    meta_path = npy_path.with_suffix(".json")

    if npy_path.exists() and meta_path.exists():
        blocks = np.load(npy_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sha = compute_file_sha256(npy_path)
        if meta.get("sha256") != sha:
            raise RuntimeError(f"缓存文件 SHA256 校验失败: {npy_path}")
        return blocks, meta

    import datasets
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    raw_train = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")

    # 严格复刻官方 CustomJsonDataset：逐行分词（不加 BOS/EOS）后全量拼接再按 block_size 切块
    concat_ids: List[int] = []
    for row in raw_train:
        text = row["text"]
        if text:
            concat_ids.extend(tokenizer.encode(text, add_special_tokens=False))

    total_raw_tokens = len(concat_ids)
    num_blocks = total_raw_tokens // block_size
    usable_tokens = num_blocks * block_size
    blocks = np.asarray(concat_ids[:usable_tokens], dtype=np.int32).reshape(num_blocks, block_size)

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, blocks)
    sha = compute_file_sha256(npy_path)
    meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "train",
        "model_dir": str(model_dir),
        "block_size": int(block_size),
        "total_raw_tokens": int(total_raw_tokens),
        "usable_tokens": int(usable_tokens),
        "num_blocks": int(num_blocks),
        "dtype": "int32",
        "sha256": sha,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return blocks, meta


def build_step_block_schedule(
    num_blocks: int,
    max_steps: int = 100,
    grad_accum: int = 8,
    seed: int = 42,
) -> List[List[int]]:
    """生成并固定每步优化器所需的 block ID 列表（单卡 micro_batch=1 × grad_accum=8）。"""
    total_needed = max_steps * grad_accum
    rng = np.random.default_rng(seed)
    order: List[int] = []
    while len(order) < total_needed:
        perm = rng.permutation(num_blocks).tolist()
        order.extend(perm)
    order = order[:total_needed]
    return [order[s * grad_accum : (s + 1) * grad_accum] for s in range(max_steps)]

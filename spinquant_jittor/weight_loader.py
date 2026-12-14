"""纯 Python+NumPy Safetensors 权重加载器（零 PyTorch 中转，支持官方 untie_word_embeddings）。"""

import glob
import json
import os
import struct

import jittor as jt
import numpy as np
from safetensors import safe_open


def _bf16_bytes_to_fp32(raw_bytes: bytes, shape) -> np.ndarray:
    """将 BF16 小端字节流左移 16 位无损解码为 FP32 NumPy 数组。"""
    u16 = np.frombuffer(raw_bytes, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def _read_safetensors_file_numpy(path: str) -> dict:
    """直接读取单个 safetensors 文件为 NumPy 数组字典（无损支持 BF16/FP16/FP32）。"""
    tensors = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len

        bf16_keys, std_keys = [], []
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            if meta.get("dtype") == "BF16":
                bf16_keys.append((k, meta))
            else:
                std_keys.append(k)

        for k, meta in bf16_keys:
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            tensors[k] = _bf16_bytes_to_fp32(f.read(end - start), tuple(meta["shape"]))

    if std_keys:
        with safe_open(path, framework="numpy") as sf:
            for k in std_keys:
                tensors[k] = sf.get_tensor(k)

    return tensors


def load_safetensors_dir(model_dir: str) -> dict:
    """加载模型目录下全部 safetensors 权重为 NumPy 数组字典。"""
    sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    all_tensors = {}
    for sf_path in sf_files:
        all_tensors.update(_read_safetensors_file_numpy(sf_path))
    return all_tensors


def load_llama_weights_into_model(
    model,
    model_dir: str,
    dtype: str = "float32",
    untie_word_embeddings: bool = True,
) -> dict:
    """将 Safetensors 权重加载进纯 Jittor LLaMA 模型，并按 SpinQuant 官方做法解绑并独立复制 lm_head.weight。"""
    raw_tensors = load_safetensors_dir(model_dir)
    model_tensors = dict(model.named_parameters())

    loaded_from_file = []
    tied_copied = []
    missing_keys = []
    unexpected_keys = []

    for name, param in model_tensors.items():
        if name in raw_tensors:
            var = jt.array(raw_tensors[name]).cast(dtype)
            if list(var.shape) != list(param.shape):
                raise ValueError(f"Shape mismatch for {name}: file {list(var.shape)} vs model {list(param.shape)}")
            param.assign(var)
            loaded_from_file.append(name)
        elif name == "lm_head.weight" and "model.embed_tokens.weight" in raw_tensors:
            # 遵循 Meta 官方 SpinQuant 处理：独立深拷贝 embed_tokens.weight 至 lm_head.weight 并置 tie_word_embeddings=False
            arr_copy = raw_tensors["model.embed_tokens.weight"].copy()
            param.assign(jt.array(arr_copy).cast(dtype))
            tied_copied.append("lm_head.weight <- copy(model.embed_tokens.weight)")
            if untie_word_embeddings:
                model.config.tie_word_embeddings = False
        else:
            missing_keys.append(name)

    for k in raw_tensors.keys():
        if k not in model_tensors:
            unexpected_keys.append(k)

    return {
        "total_file_tensors": len(raw_tensors),
        "total_model_tensors": len(model_tensors),
        "loaded_from_file": len(loaded_from_file),
        "tied_copied": tied_copied,
        "config_tie_word_embeddings_after_load": bool(model.config.tie_word_embeddings),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }

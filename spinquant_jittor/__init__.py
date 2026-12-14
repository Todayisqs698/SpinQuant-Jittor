"""SpinQuant-Jittor 核心包（Stage S0：纯 Jittor LLaMA-3.2-1B 全精度模型、权重加载与评测）。"""

from .eval_ppl import evaluate_wikitext2_ppl_jittor, iter_eval_windows, query_gpu_mem_mib
from .metrics import compare_tensors, compute_cos_sim, compute_max_abs_err, compute_ortho_err, compute_rel_err, compute_sqnr_db
from .model import LlamaConfig, LlamaForCausalLM, LlamaModel
from .weight_loader import load_llama_weights_into_model, load_safetensors_dir

__all__ = [
    "LlamaConfig",
    "LlamaModel",
    "LlamaForCausalLM",
    "load_safetensors_dir",
    "load_llama_weights_into_model",
    "evaluate_wikitext2_ppl_jittor",
    "iter_eval_windows",
    "query_gpu_mem_mib",
    "compute_rel_err",
    "compute_cos_sim",
    "compute_max_abs_err",
    "compute_sqnr_db",
    "compute_ortho_err",
    "compare_tensors",
]

"""绘制 Stage S5-C/D（LLaMA-3.2-3B 五组 PPL 与 1B/3B 双模型扩展对比）结果图表。"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
S5D_SUMMARY = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_d" / "llama32_3b" / "ppl" / "summary.json"
S3C_JSON = PROJECT_ROOT / "outputs" / "logs" / "stage_s3c_ppl_benchmark.json"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def plot_s5_3b_ppl() -> Path:
    """绘制 LLaMA-3.2-3B 五组 W4A4KV4 PPL 及 1B/3B 双模型扩展双联对比图。"""
    s5d = json.loads(S5D_SUMMARY.read_text(encoding="utf-8"))["groups"]
    s3c = {r["name"]: r["ppl"] for r in json.loads(S3C_JSON.read_text(encoding="utf-8"))["results"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)

    # 左图：LLaMA-3.2-3B 五组 W4A4KV4 PPL（对数坐标）
    labels_3b = ["FP32\nBaseline", "GPTQ\n(No Rot)", "Random\nSpinQuant", "Jittor\nSpinQuant", "PyTorch\nSpinQuant"]
    vals_3b = [
        s5d["d1_fp32"]["ppl"],
        s5d["d2_gptq_no_rotation"]["ppl"],
        s5d["d3_random_spinq_gptq"]["ppl"],
        s5d["d4_jittor_spinq_gptq"]["ppl"],
        s5d["d5_pytorch_spinq_gptq"]["ppl"],
    ]
    colors_3b = ["#475569", "#9ca3af", "#60a5fa", "#1d4ed8", "#ea580c"]
    bars1 = ax1.bar(np.arange(len(labels_3b)), vals_3b, color=colors_3b, width=0.56, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(7, 280)
    ax1.set_xticks(np.arange(len(labels_3b)))
    ax1.set_xticklabels(labels_3b, fontsize=9.8)
    ax1.set_ylabel("WikiText-2 Test PPL (log scale, lower is better)", fontsize=10.5)
    ax1.set_title("LLaMA-3.2-3B W4A4KV4 PPL (5-Group Controlled Benchmark)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars1, vals_3b):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.07, f"{v:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    # 右图：1B vs 3B 双模型核心四组线性对比（聚焦 FP32 / Random / Jittor / PyTorch）
    cats = ["FP32\nBaseline", "Random\nSpinQuant", "Jittor\nSpinQuant", "PyTorch\nSpinQuant"]
    v1b = [
        s3c["FP32 Baseline (Stage S0 Locked)"],
        s3c["Random SpinQuant + GPTQ (W4A4KV4)"],
        s3c["Jittor SpinQuant + GPTQ (W4A4KV4)"],
        s3c["PyTorch SpinQuant + GPTQ (W4A4KV4)"],
    ]
    v3b = [
        s5d["d1_fp32"]["ppl"],
        s5d["d3_random_spinq_gptq"]["ppl"],
        s5d["d4_jittor_spinq_gptq"]["ppl"],
        s5d["d5_pytorch_spinq_gptq"]["ppl"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, v1b, width=w, label="LLaMA-3.2-1B (-9.09% vs Random)", color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, v3b, width=w, label="LLaMA-3.2-3B (-12.27% vs Random)", color="#ea580c", edgecolor="#1e293b", linewidth=0.6)
    ax2.set_ylim(0, 23.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.8)
    ax2.set_ylabel("WikiText-2 Test PPL (linear scale, lower is better)", fontsize=10.5)
    ax2.set_title("1B vs 3B Scaling: Learned Gain & Cross-Framework Alignment", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    fig.suptitle("Stage S5-D: LLaMA-3.2-3B W4A4KV4 PPL & Dual-Model Scaling (WikiText-2 Test, 288,511 tokens)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "stage_s5_3b_ppl_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_s5_3b_ppl()
    print(f"GENERATED: {p}")

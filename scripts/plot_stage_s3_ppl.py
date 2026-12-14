"""绘制 Stage S3-C 全量 WikiText-2 Test PPL 六组对照学术柱状图。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = PROJECT_ROOT / "outputs" / "logs" / "stage_s3c_ppl_benchmark.json"
OUT_PNG = PROJECT_ROOT / "outputs" / "figures" / "stage_s3_w4a4kv4_ppl_comparison.png"


def main() -> None:
    """读取 Stage S3-C 评测 JSON 并绘制全局对数图 + 局部放大线性对比图。"""
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    results = data["results"]

    short_labels = [
        "FP32\nBaseline",
        "RTN\n(No Rot)",
        "GPTQ\n(No Rot)",
        "Random\nSpinQuant",
        "Jittor\nSpinQuant",
        "PyTorch\nSpinQuant",
    ]
    ppls = [r["ppl"] for r in results]
    colors = ["#4A6572", "#9AA5B1", "#7B8794", "#5B8FB9", "#1F4E79", "#D96B27"]

    plt.rcParams.update({"font.size": 12, "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=180)

    # Panel A: 全部 6 组对数纵轴，展示旋转消除 W4A4KV4 崩溃的量级差异
    ax = axes[0]
    x = np.arange(len(short_labels))
    bars = ax.bar(x, ppls, color=colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    ax.set_yscale("log")
    ax.set_ylim(8, 950)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10.5)
    ax.set_ylabel("WikiText-2 Test PPL (log scale, lower is better)")
    ax.set_title("Full 6-Method W4A4KV4 Progression (Log Scale)", fontweight="bold")
    for bar, val in zip(bars, ppls):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.10,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    # Panel B: 局部放大有效区间（FP32 / Random SpinQuant / Jittor SpinQuant / PyTorch SpinQuant）
    ax = axes[1]
    sub_idx = [0, 3, 4, 5]
    sub_labels = [short_labels[i] for i in sub_idx]
    sub_ppls = [ppls[i] for i in sub_idx]
    sub_colors = [colors[i] for i in sub_idx]
    x2 = np.arange(len(sub_idx))
    bars2 = ax.bar(x2, sub_ppls, color=sub_colors, width=0.52, edgecolor="#222222", linewidth=0.7)
    ax.axhline(ppls[0], color="#4A6572", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_ylim(0, 24.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(sub_labels, fontsize=11)
    ax.set_ylabel("WikiText-2 Test PPL (linear scale, lower is better)")
    ax.set_title("Learned Rotation Gain & Cross-Framework Alignment", fontweight="bold")
    for bar, val in zip(bars2, sub_ppls):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.35,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    # 标注学习旋转相对随机旋转的净收益 (-1.80 PPL, -9.1%)
    ax.annotate(
        "-1.80 PPL (-9.1%)\nLearned R1/R2 Gain",
        xy=(2, sub_ppls[2] + 1.1),
        xytext=(1.35, 22.0),
        arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.6),
        fontsize=10,
        fontweight="bold",
        color="#1F4E79",
        ha="center",
    )

    fig.suptitle(
        "SpinQuant-Jittor Stage S3-C: Llama-3.2-1B Full WikiText-2 Test PPL (W4A4KV4, 288,511 Tokens, 512/512 Protocol)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    print(f"SAVED_PLOT: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

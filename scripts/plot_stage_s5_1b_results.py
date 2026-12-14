"""绘制 Stage S5-A（1B 核心消融）与 Stage S5-B2（1B 四项全量 Zero-shot）结果对比图。"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
S5A_SUMMARY = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_a" / "summary.json"
S5B2_SUMMARY = PROJECT_ROOT / "outputs" / "logs" / "stage_s5_b2" / "summary.json"
S3C_JSON = PROJECT_ROOT / "outputs" / "logs" / "stage_s3c_ppl_benchmark.json"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def plot_s5a_ablations() -> Path:
    """绘制 Stage S5-A 2×2 消融、R3/R4 开关对照与跨位宽迁移双联图。"""
    s5a = json.loads(S5A_SUMMARY.read_text(encoding="utf-8"))["entries"]
    s3c = {r["name"]: r["ppl"] for r in json.loads(S3C_JSON.read_text(encoding="utf-8"))["results"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # 左图：W4A4KV4 方法与组件拆解（对数坐标更清晰呈现 506 -> 17.99）
    labels_l = [
        "RTN\n(No Rot)",
        "GPTQ\n(No Rot)",
        "Fixed R1/R2\n(No R3/R4)",
        "Learned\n+ RTN",
        "Random\n+ GPTQ",
        "Jittor\n+ GPTQ",
    ]
    vals_l = [
        s3c["RTN (W4A4KV4, No Rotation)"],
        s3c["GPTQ (W4A4KV4, No Rotation)"],
        s5a["s5a_no_had_fixed"]["ppl"],
        s5a["s5a_spinquant_rtn"]["ppl"],
        s3c["Random SpinQuant + GPTQ (W4A4KV4)"],
        s3c["Jittor SpinQuant + GPTQ (W4A4KV4)"],
    ]
    colors_l = ["#9ca3af", "#6b7280", "#d97706", "#3b82f6", "#60a5fa", "#1d4ed8"]
    bars1 = ax1.bar(np.arange(len(labels_l)), vals_l, color=colors_l, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(10, 900)
    ax1.set_xticks(np.arange(len(labels_l)))
    ax1.set_xticklabels(labels_l, fontsize=9.5)
    ax1.set_ylabel("WikiText-2 Test PPL (log scale, lower is better)", fontsize=10.5)
    ax1.set_title("W4A4KV4 Ablation: Rotation, Hadamard (R3/R4) & GPTQ", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars1, vals_l):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # 右图：跨位宽迁移梯度（复用 W16A4KV4 旋转）
    labels_r = ["FP32\n(S0)", "W4A8KV8\n(Reused R)", "W4A4KV16\n(Reused R)", "W4A4KV4\n(Jittor)", "W4A4KV4\n(PyTorch)"]
    vals_r = [
        s3c["FP32 Baseline (Stage S0 Locked)"],
        s5a["s5a_w4a8kv8"]["ppl"],
        s5a["s5a_w4a4kv16"]["ppl"],
        s3c["Jittor SpinQuant + GPTQ (W4A4KV4)"],
        s3c["PyTorch SpinQuant + GPTQ (W4A4KV4)"],
    ]
    colors_r = ["#475569", "#059669", "#0284c7", "#1d4ed8", "#ea580c"]
    bars2 = ax2.bar(np.arange(len(labels_r)), vals_r, color=colors_r, width=0.55, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_ylim(0, 22.0)
    ax2.set_xticks(np.arange(len(labels_r)))
    ax2.set_xticklabels(labels_r, fontsize=9.5)
    ax2.set_ylabel("WikiText-2 Test PPL (lower is better)", fontsize=10.5)
    ax2.set_title("Multi-Bit Transfer (Reusing W16A4KV4 Learned Rotation)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars2, vals_r):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle("LLaMA-3.2-1B Stage S5-A Core Ablations (Pure Jittor, WikiText-2 Test, 288,511 tokens)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "stage_s5_1b_ablations.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_s5b2_zeroshot() -> Path:
    """绘制 Stage S5-B2 五组 × 四项全量 Zero-shot 任务准确率对比图。"""
    s5b2 = json.loads(S5B2_SUMMARY.read_text(encoding="utf-8"))["groups"]

    groups = [
        ("fp32", "FP32 Baseline", "#475569"),
        ("gptq_no_rotation", "GPTQ (No Rot)", "#9ca3af"),
        ("random_spinq_gptq", "Random SpinQuant", "#60a5fa"),
        ("jittor_spinq_gptq", "Jittor SpinQuant", "#1d4ed8"),
        ("pytorch_spinq_gptq", "PyTorch SpinQuant", "#ea580c"),
    ]
    task_keys = [
        ("arc_easy", "acc_norm", "ARC-Easy\n(acc_norm)"),
        ("arc_challenge", "acc_norm", "ARC-Challenge\n(acc_norm)"),
        ("piqa", "acc_norm", "PIQA\n(acc_norm)"),
        ("winogrande", "acc", "WinoGrande\n(acc)"),
        ("macro", "macro_primary_acc", "Macro Avg\n(Primary)"),
    ]

    fig, ax = plt.subplots(figsize=(13.0, 5.6), dpi=200)
    x = np.arange(len(task_keys))
    width = 0.155
    offsets = (np.arange(len(groups)) - (len(groups) - 1) / 2.0) * width

    for g_idx, (gid, g_label, color) in enumerate(groups):
        g_data = s5b2[gid]
        vals = []
        for tkey, mkey, _ in task_keys:
            if tkey == "macro":
                vals.append(float(g_data["macro"][mkey]) * 100.0)
            else:
                vals.append(float(g_data["tasks"][tkey]["metrics"][mkey]) * 100.0)
        bars = ax.bar(x + offsets[g_idx], vals, width=width, label=g_label, color=color, edgecolor="#1e293b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t[2] for t in task_keys], fontsize=10.5)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Accuracy (%, higher is better)", fontsize=11)
    ax.set_title("LLaMA-3.2-1B Full 4-Task Zero-shot Evaluation (6,653 Docs / 20,398 Requests, lm-eval==0.4.8)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=3, frameon=True, fontsize=9.5)
    plt.tight_layout()

    out_path = FIG_DIR / "stage_s5_1b_zeroshot.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    """生成并输出 Stage S5-A 与 S5-B2 两张结果图表路径。"""
    p1 = plot_s5a_ablations()
    p2 = plot_s5b2_zeroshot()
    print(f"GENERATED: {p1}")
    print(f"GENERATED: {p2}")


if __name__ == "__main__":
    main()

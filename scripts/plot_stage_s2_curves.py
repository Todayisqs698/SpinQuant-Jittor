"""绘制 Stage S2 100 步旋转优化双框架对齐曲线（Loss、Cosine LR、Stiefel 正交性误差）。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "outputs" / "logs" / "stage_s2_100steps_align.csv"
OUT_PNG = PROJECT_ROOT / "outputs" / "figures" / "stage_s2_rotation_opt_curves.png"


def moving_avg(arr: np.ndarray, window: int = 10) -> np.ndarray:
    """计算用于趋势观察的居中/滑动平均曲线。"""
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def main() -> None:
    """读取 100 步对齐 CSV 并生成三联学术折线图。"""
    steps, lrs, jt_loss, pt_loss, jt_orth, pt_orth = [], [], [], [], [], []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            lrs.append(float(row["lr"]))
            jt_loss.append(float(row["jt_loss"]))
            pt_loss.append(float(row["pt_loss"]))
            jt_orth.append(float(row["jt_r1_orth"]))
            pt_orth.append(float(row["pt_r1_orth"]))

    steps_arr = np.array(steps)
    jt_loss_arr = np.array(jt_loss)
    pt_loss_arr = np.array(pt_loss)
    corr = float(np.corrcoef(jt_loss_arr, pt_loss_arr)[0, 1])

    plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=180)

    # Panel 1: Loss 曲线与 10 步滑动均值
    ax = axes[0]
    ax.plot(steps_arr, jt_loss_arr, color="#1F4E79", alpha=0.35, lw=1.2, label="Jittor (raw)")
    ax.plot(steps_arr, pt_loss_arr, color="#D96B27", alpha=0.35, lw=1.2, linestyle="--", label="PyTorch Official (raw)")
    ma_x = steps_arr[9:]
    ax.plot(ma_x, moving_avg(jt_loss_arr, 10), color="#1F4E79", lw=2.4, label="Jittor (10-step MA)")
    ax.plot(ma_x, moving_avg(pt_loss_arr, 10), color="#D96B27", lw=2.2, linestyle="--", label="PyTorch Official (10-step MA)")
    ax.set_title(f"W16A4KV4 Rotation Loss (r = {corr:.4f})", fontweight="bold")
    ax.set_xlabel("Optimizer Step (grad_accum = 8)")
    ax.set_ylabel("Causal LM Cross-Entropy Loss")
    ax.legend(fontsize=9.5, loc="upper right")

    # Panel 2: Cosine LR Schedule
    ax = axes[1]
    ax.plot(steps_arr, lrs, color="#1F4E79", lw=2.4, label="Cosine LR (1.5 -> 0)")
    ax.fill_between(steps_arr, 0, lrs, color="#1F4E79", alpha=0.10)
    ax.set_title("Cayley SGDG Learning Rate Schedule", fontweight="bold")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Learning Rate")
    ax.legend(fontsize=10, loc="upper right")

    # Panel 3: R1 Orthogonality Error (log scale)
    ax = axes[2]
    ax.semilogy(steps_arr, jt_orth, color="#1F4E79", lw=2.2, label="Jittor ||R1^T R1 - I||_F")
    ax.semilogy(steps_arr, pt_orth, color="#D96B27", lw=2.0, linestyle="--", label="PyTorch ||R1^T R1 - I||_F")
    ax.axvline(65, color="#555555", linestyle=":", lw=1.4, label="Step 65 QR Retraction")
    ax.set_title("Stiefel Manifold Orthogonality Error", fontweight="bold")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Frobenius Error (log scale)")
    ax.legend(fontsize=9.5, loc="upper left")

    fig.suptitle(
        "SpinQuant-Jittor Stage S2: Llama-3.2-1B (100 Steps, WikiText-2 2048-token Blocks, RTX 4090 D)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    print(f"SAVED_PLOT: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

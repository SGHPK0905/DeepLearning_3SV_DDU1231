"""
Sinh biểu đồ thực nghiệm chuẩn 300 DPI cho Báo cáo Giữa kỳ / Cuối kỳ từ log thật:
  1. figures/learning_curves_all_models.png (Hình 4.1)
  2. figures/ablation_rq_comparison.png     (Hình 4.2)
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import Config  # noqa: E402


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
    })


def plot_learning_curves(out_path: str) -> None:
    """Hình 4.1: Đường cong Train Loss và Validation CE Loss của Baseline, Attention và ViT."""
    exp_dir = Config.EXPERIMENTS_DIR
    logs_dir = Config.LOGS_DIR

    base_s42 = pd.read_csv(os.path.join(exp_dir, "history_baseline_s42.csv"))
    base_s123 = pd.read_csv(os.path.join(exp_dir, "history_baseline_s123.csv"))
    base_s2026 = pd.read_csv(os.path.join(exp_dir, "history_baseline_s2026.csv"))

    att_s42 = pd.read_csv(os.path.join(exp_dir, "history_attention_s42.csv"))
    att_s123 = pd.read_csv(os.path.join(exp_dir, "history_attention_s123.csv"))
    att_s2026 = pd.read_csv(os.path.join(exp_dir, "history_attention_s2026.csv"))

    vit_s42 = pd.read_csv(os.path.join(logs_dir, "history_vit_s42.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Validation CE Loss (so sánh công bằng cùng thang đo Cross-Entropy)
    ax = axes[0]
    ax.plot(base_s42["epoch"], base_s42["val_loss"], color="#1f77b4", lw=2.2,
            label=f"Baseline CNN-LSTM (s42, 25 ep | best={base_s42['val_loss'].min():.3f})")
    ax.plot(base_s123["epoch"], base_s123["val_loss"], color="#1f77b4", lw=1.0, ls=":", alpha=0.55)
    ax.plot(base_s2026["epoch"], base_s2026["val_loss"], color="#1f77b4", lw=1.0, ls="--", alpha=0.55)

    ax.plot(att_s42["epoch"], att_s42["val_ce_loss"], color="#d62728", lw=2.2,
            label=f"Bahdanau Attention (s42 | best CE={att_s42['val_ce_loss'].min():.3f})")
    ax.plot(att_s123["epoch"], att_s123["val_ce_loss"], color="#d62728", lw=1.1, ls=":", alpha=0.65,
            label=f"Attention s123 / s2026 (best CE={att_s123['val_ce_loss'].min():.3f} / {att_s2026['val_ce_loss'].min():.3f})")
    ax.plot(att_s2026["epoch"], att_s2026["val_ce_loss"], color="#d62728", lw=1.1, ls="--", alpha=0.65)

    ax.plot(vit_s42["epoch"], vit_s42["val_loss"], color="#2ca02c", lw=2.2, marker="o", ms=3.8,
            label=f"ViT-B/16 + Transformer (s42, 15 ep | best={vit_s42['val_loss'].min():.3f})")

    # Đánh dấu best epoch cho Seed 42 của 3 model
    for df_m, col_y, clr, dx, dy in [
        (base_s42, "val_loss", "#1f77b4", -2.8, -0.09),
        (att_s42, "val_ce_loss", "#d62728", -2.2, 0.08),
        (vit_s42, "val_loss", "#2ca02c", -3.0, 0.09),
    ]:
        idx = int(df_m[col_y].idxmin())
        ep_b, val_b = int(df_m.loc[idx, "epoch"]), float(df_m.loc[idx, col_y])
        ax.scatter([ep_b], [val_b], color=clr, s=55, zorder=5, edgecolor="black", linewidth=0.8)
        ax.annotate(f"ep{ep_b}: {val_b:.3f}", xy=(ep_b, val_b), xytext=(ep_b + dx, val_b + dy),
                    fontsize=8, fontweight="bold", color=clr)

    ax.set_title("A. Validation Cross-Entropy Loss theo Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CE Loss")
    ax.set_xlim(0.5, 26)
    ax.set_ylim(2.60, 3.80)
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Train CE vs Val CE cho đại diện Seed 42 (kiểm tra hội tụ & overfitting gap)
    ax2 = axes[1]
    ax2.plot(base_s42["epoch"], base_s42["train_loss"], color="#1f77b4", lw=1.8, ls="--",
             label="Baseline Train Loss (s42)")
    ax2.plot(base_s42["epoch"], base_s42["val_loss"], color="#1f77b4", lw=2.0,
             label="Baseline Val Loss (s42)")

    ax2.plot(att_s42["epoch"], att_s42["train_ce_loss"], color="#d62728", lw=1.8, ls="--",
             label="Attention Train CE (s42)")
    ax2.plot(att_s42["epoch"], att_s42["val_ce_loss"], color="#d62728", lw=2.0,
             label="Attention Val CE (s42, patience=4)")

    ax2.plot(vit_s42["epoch"], vit_s42["train_loss"], color="#2ca02c", lw=1.8, ls="--",
             label="ViT-B/16 Train Loss (s42)")
    ax2.plot(vit_s42["epoch"], vit_s42["val_loss"], color="#2ca02c", lw=2.0,
             label="ViT-B/16 Val Loss (s42)")

    ax2.set_title("B. Đường cong Train vs Validation Loss (Seed 42)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_xlim(0.5, 26)
    ax2.legend(loc="upper right", frameon=True, ncol=1)

    fig.suptitle("Hình 4.1: Quá trình hội tụ huấn luyện trên Flickr8k (6.000 Train / 1.000 Val)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ablation_rq(out_path: str) -> None:
    """Hình 4.2: Đối chứng RQ1/RQ2 (3 model) và RQ3 (Beam Width k=1,3,5,7 vs Latency)."""
    csv_path = os.path.join(Config.LOGS_DIR, "ablation_results.csv")
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=300)

    # Panel A: So sánh 3 kiến trúc trên Test 1k tại k=3 (cấu hình mặc định) & k=5
    ax = axes[0]
    base_k3 = df[(df["run_name"] == "EXP-01_baseline") & (df["beam_size"] == 3)].iloc[0]
    vit_k3 = df[(df["run_name"] == "EXP-03_vit") & (df["beam_size"] == 3)].iloc[0]
    att_k3 = df[df["run_name"].str.startswith("EXP-02") & (df["beam_size"] == 3)]

    base_k5 = df[(df["run_name"] == "EXP-01_baseline") & (df["beam_size"] == 5)].iloc[0]
    vit_k5 = df[(df["run_name"] == "EXP-03_vit") & (df["beam_size"] == 5)].iloc[0]
    att_k5 = df[df["run_name"].str.startswith("EXP-02") & (df["beam_size"] == 5)]

    labels = ["Baseline\n(CNN-LSTM, 5.75M)", "Attention 3-seed\n(Bahdanau, 8.38M)", "ViT-B/16\n(Transformer, 106.4M)"]
    x = np.arange(len(labels))
    w = 0.20

    cider_k3 = [base_k3["CIDEr"] * 100, att_k3["CIDEr"].mean() * 100, vit_k3["CIDEr"] * 100]
    cider_k3_err = [0.0, att_k3["CIDEr"].std(ddof=1) * 100, 0.0]

    cider_k5 = [base_k5["CIDEr"] * 100, att_k5["CIDEr"].mean() * 100, vit_k5["CIDEr"] * 100]
    cider_k5_err = [0.0, att_k5["CIDEr"].std(ddof=1) * 100, 0.0]

    bleu4_k3 = [base_k3["BLEU-4"] * 100, att_k3["BLEU-4"].mean() * 100, vit_k3["BLEU-4"] * 100]
    bleu4_k3_err = [0.0, att_k3["BLEU-4"].std(ddof=1) * 100, 0.0]

    b1 = ax.bar(x - w, cider_k3, width=w, yerr=cider_k3_err, capsize=4, color="#2b6cb0", label="CIDEr (k=3)")
    b2 = ax.bar(x, cider_k5, width=w, yerr=cider_k5_err, capsize=4, color="#d62728", label="CIDEr (k=5)")
    b3 = ax.bar(x + w, bleu4_k3, width=w, yerr=bleu4_k3_err, capsize=4, color="#2f855a", label="BLEU-4 (k=3)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_title("A. So sánh RQ1 & RQ2 trên Flickr8k Test (1.000 ảnh)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Điểm đánh giá (×100)")
    ax.set_ylim(0, 74)
    ax.legend(loc="upper center", ncol=3, frameon=True)

    # Panel B: RQ3 / Ablation A3 — Beam width k=1,3,5,7 (CIDEr & Latency trên EXP-02a)
    ax2 = axes[1]
    ks = [1, 3, 5, 7]
    att42 = df[df["run_name"] == "EXP-02a_attention_s42"].sort_values("beam_size")
    base42 = df[df["run_name"] == "EXP-01_baseline"].sort_values("beam_size")
    vit42 = df[df["run_name"] == "EXP-03_vit"].sort_values("beam_size")

    l1, = ax2.plot(ks, att42["CIDEr"] * 100, color="#d62728", marker="o", lw=2.3, label="Attention s42 — CIDEr")
    l2, = ax2.plot(ks, base42["CIDEr"] * 100, color="#1f77b4", marker="s", lw=1.8, ls="--", label="Baseline s42 — CIDEr")
    l3, = ax2.plot(ks, vit42["CIDEr"] * 100, color="#2ca02c", marker="^", lw=1.8, ls="-.", label="ViT-B/16 s42 — CIDEr")

    for k_val, c_val in zip(ks, att42["CIDEr"] * 100):
        dy = -2 if k_val == 1 else 8
        dx = 22 if k_val == 1 else 0
        ax2.annotate(f"{c_val:.2f}", xy=(k_val, c_val), xytext=(dx, dy),
                     textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#d62728")

    ax2_r = ax2.twinx()
    l4, = ax2_r.plot(ks, att42["latency_ms_mean"], color="#7b3294", marker="D", lw=2.0, ls=":",
                     label="Attention s42 — Latency (ms)")
    ax2_r.set_ylabel("Latency decode_only (ms/ảnh)", color="#7b3294")
    ax2_r.tick_params(axis="y", labelcolor="#7b3294")
    ax2_r.set_ylim(8, 20.5)
    ax2_r.grid(False)

    for k_val, lat_val in zip(ks, att42["latency_ms_mean"]):
        dy_l = 8 if k_val in (1, 7) else -14
        dx_l = 12 if k_val == 1 else (-10 if k_val == 7 else 0)
        ax2_r.annotate(f"{lat_val:.2f}ms", xy=(k_val, lat_val), xytext=(dx_l, dy_l),
                       textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color="#7b3294")

    ax2.set_title("B. RQ3 / A3: Ảnh hưởng Beam Search k ∈ {1, 3, 5, 7}")
    ax2.set_xlabel("Độ rộng Beam Search (k)")
    ax2.set_ylabel("CIDEr (×100)")
    ax2.set_xticks(ks)
    ax2.set_ylim(50, 64)

    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower right", frameon=True)

    fig.suptitle("Hình 4.2: Đối chứng RQ1–RQ2 & Đánh đổi Beam Size vs Latency (RQ3)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    _setup_style()
    os.makedirs(Config.FIGURES_DIR, exist_ok=True)
    p1 = os.path.join(Config.FIGURES_DIR, "learning_curves_all_models.png")
    p2 = os.path.join(Config.FIGURES_DIR, "ablation_rq_comparison.png")
    plot_learning_curves(p1)
    plot_ablation_rq(p2)
    print(f"Đã tạo 2 biểu đồ 300 DPI:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()

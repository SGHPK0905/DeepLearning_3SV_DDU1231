"""
Sinh biểu đồ thực nghiệm chuẩn 300 DPI cho Báo cáo Giữa kỳ / Cuối kỳ từ log thật:
  1. figures/learning_curves_all_models.png (Hình 4.1)
  2. figures/ablation_rq_comparison.png     (Hình 4.2)
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap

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
    """Hình 4.2: Đối chứng RQ1/RQ2 (4 cấu hình) và RQ3 (Beam Width k=1,3,5,7 vs Latency)."""
    csv_path = os.path.join(Config.LOGS_DIR, "ablation_results.csv")
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=300)

    # Panel A: So sánh các cấu hình trên Test 1k tại k=3 (mặc định) & k=5
    ax = axes[0]
    base_k3 = df[(df["run_name"] == "EXP-01_baseline") & (df["beam_size"] == 3)].iloc[0]
    vit_k3 = df[(df["run_name"] == "EXP-03_vit") & (df["beam_size"] == 3)].iloc[0]
    att_k3 = df[df["run_name"].str.startswith("EXP-02") & (df["beam_size"] == 3)]
    ft_k3 = df[(df["run_name"] == "EXP-05_attn_finetune_s42") & (df["beam_size"] == 3)].iloc[0]

    base_k5 = df[(df["run_name"] == "EXP-01_baseline") & (df["beam_size"] == 5)].iloc[0]
    vit_k5 = df[(df["run_name"] == "EXP-03_vit") & (df["beam_size"] == 5)].iloc[0]
    att_k5 = df[df["run_name"].str.startswith("EXP-02") & (df["beam_size"] == 5)]
    ft_k5 = df[(df["run_name"] == "EXP-05_attn_finetune_s42") & (df["beam_size"] == 5)].iloc[0]

    labels = [
        "Baseline\n(5.75M)",
        "Attn Freeze\n3-seed (8.38M)",
        "Attn A4 (layer4 FT)\n(31.89M)",
        "ViT-B/16\n(106.4M)",
    ]
    x = np.arange(len(labels))
    w = 0.24

    cider_k3 = [
        base_k3["CIDEr"] * 100,
        att_k3["CIDEr"].mean() * 100,
        ft_k3["CIDEr"] * 100,
        vit_k3["CIDEr"] * 100,
    ]
    cider_k3_err = [0.0, att_k3["CIDEr"].std(ddof=1) * 100, 0.0, 0.0]

    cider_k5 = [
        base_k5["CIDEr"] * 100,
        att_k5["CIDEr"].mean() * 100,
        ft_k5["CIDEr"] * 100,
        vit_k5["CIDEr"] * 100,
    ]
    cider_k5_err = [0.0, att_k5["CIDEr"].std(ddof=1) * 100, 0.0, 0.0]

    bleu4_k3 = [
        base_k3["BLEU-4"] * 100,
        att_k3["BLEU-4"].mean() * 100,
        ft_k3["BLEU-4"] * 100,
        vit_k3["BLEU-4"] * 100,
    ]
    bleu4_k3_err = [0.0, att_k3["BLEU-4"].std(ddof=1) * 100, 0.0, 0.0]

    b1 = ax.bar(x - w, cider_k3, width=w, yerr=cider_k3_err, capsize=3.5, color="#2b6cb0", label="CIDEr (k=3)")
    b2 = ax.bar(x, cider_k5, width=w, yerr=cider_k5_err, capsize=3.5, color="#d62728", label="CIDEr (k=5)")
    b3 = ax.bar(x + w, bleu4_k3, width=w, yerr=bleu4_k3_err, capsize=3.5, color="#2f855a", label="BLEU-4 (k=3)")

    for bars, errs in ((b1, cider_k3_err), (b2, cider_k5_err), (b3, bleu4_k3_err)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.9, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.set_title("A. So sánh RQ1, RQ2 & A4 trên Flickr8k Test (1.000 ảnh)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Điểm đánh giá (×100)")
    ax.set_ylim(0, 78)
    ax.legend(loc="upper center", ncol=3, frameon=True)

    # Panel B: RQ3 / Ablation A3 — Beam width k=1,3,5,7 (CIDEr & Latency)
    ax2 = axes[1]
    ks = [1, 3, 5, 7]
    att42 = df[df["run_name"] == "EXP-02a_attention_s42"].sort_values("beam_size")
    att_ft = df[df["run_name"] == "EXP-05_attn_finetune_s42"].sort_values("beam_size")
    base42 = df[df["run_name"] == "EXP-01_baseline"].sort_values("beam_size")
    vit42 = df[df["run_name"] == "EXP-03_vit"].sort_values("beam_size")

    l0, = ax2.plot(ks, att_ft["CIDEr"] * 100, color="#e6550d", marker="D", lw=2.4, label="Attn A4 layer4 FT — CIDEr")
    l1, = ax2.plot(ks, att42["CIDEr"] * 100, color="#d62728", marker="o", lw=2.1, label="Attn Freeze s42 — CIDEr")
    l2, = ax2.plot(ks, base42["CIDEr"] * 100, color="#1f77b4", marker="s", lw=1.7, ls="--", label="Baseline s42 — CIDEr")
    l3, = ax2.plot(ks, vit42["CIDEr"] * 100, color="#2ca02c", marker="^", lw=1.7, ls="-.", label="ViT-B/16 s42 — CIDEr")

    for k_val, c_val in zip(ks, att_ft["CIDEr"] * 100):
        dy = 8
        dx = 0 if k_val != 7 else -10
        ax2.annotate(f"{c_val:.2f}", xy=(k_val, c_val), xytext=(dx, dy),
                     textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#c04000")

    for k_val, c_val in zip(ks, att42["CIDEr"] * 100):
        dy = 7 if k_val != 1 else 10
        dx = 12 if k_val == 1 else (-10 if k_val == 7 else 0)
        ax2.annotate(f"{c_val:.2f}", xy=(k_val, c_val), xytext=(dx, dy),
                     textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#d62728")

    ax2_r = ax2.twinx()
    l4, = ax2_r.plot(ks, att42["latency_ms_mean"], color="#7b3294", marker="v", lw=1.9, ls=":",
                     label="Attn Freeze — Latency decode (ms)")
    ax2_r.set_ylabel("Latency decode_only (ms/ảnh)", color="#7b3294")
    ax2_r.tick_params(axis="y", labelcolor="#7b3294")
    ax2_r.set_ylim(9, 28)
    ax2_r.grid(False)

    for k_val, lat_val in zip(ks, att42["latency_ms_mean"]):
        dy_l = -14
        dx_l = 18 if k_val == 1 else (-14 if k_val == 7 else 0)
        ax2_r.annotate(f"{lat_val:.2f}ms", xy=(k_val, lat_val), xytext=(dx_l, dy_l),
                       textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#7b3294")

    ax2.set_title("B. RQ3 / A3: Ảnh hưởng Beam Search k ∈ {1, 3, 5, 7}")
    ax2.set_xlabel("Độ rộng Beam Search (k)")
    ax2.set_ylabel("CIDEr (×100)")
    ax2.set_xticks(ks)
    ax2.set_ylim(49, 73.5)

    lines = [l0, l1, l2, l3, l4]
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", ncol=2, fontsize=7.5, frameon=True)

    fig.suptitle("Hình 4.2: Đối chứng RQ1–RQ2 & A4 (layer4 FT) và Đánh đổi Beam Size (RQ3)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_attention_heatmaps(out_path: str) -> None:
    """Hình 4.3: Trực quan hóa Attention Heatmap 7x7 theo từng từ trên ảnh thật Flickr8k."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from src.dataset import load_vocab
    from src.inference import ResNet50FeatureEncoder, generate_caption, load_captioning_model, prepare_visual_from_image

    device = torch.device("cpu")
    ckpt_path = os.path.join(Config.CHECKPOINTS_DIR, "best_attention_s42.pt")
    vocab = load_vocab()
    model, _ = load_captioning_model(ckpt_path, device)
    encoder = ResNet50FeatureEncoder(pretrained=True).to(device).eval()

    sample_ids = ["flickr8k_07000.jpg", "flickr8k_07001.jpg", "flickr8k_07004.jpg"]
    n_cols = 7  # ảnh gốc + tối đa 6 từ đầu tiêu biểu
    fig, axes = plt.subplots(len(sample_ids), n_cols, figsize=(14.5, 6.8), dpi=300)

    for r, img_name in enumerate(sample_ids):
        img_path = os.path.join(Config.RAW_DATA_DIR, "images", img_name)
        pil_img = Image.open(img_path).convert("RGB")
        # Resize/center crop khớp đầu vào 224x224 của ResNet-50
        w, h = pil_img.size
        scale = 256.0 / min(w, h)
        pil_resized = pil_img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
        rw, rh = pil_resized.size
        left, top = (rw - 224) // 2, (rh - 224) // 2
        img_224 = np.asarray(pil_resized.crop((left, top, left + 224, top + 224)))

        vis = prepare_visual_from_image(pil_img, "spatial", encoder, device)
        res = generate_caption(model, vis, vocab, beam_size=3, max_len=18)

        # Lấy các từ mang nội dung + cả tối đa 6 từ
        picks = [(i, wd) for i, wd in enumerate(res.words) if i < len(res.alphas)][:6]

        ax0 = axes[r, 0]
        ax0.imshow(img_224)
        ax0.set_title(f"{img_name}\n\"" + "\n".join(textwrap.wrap(res.caption, 24)) + "\"",
                      fontsize=8.2, fontweight="bold", color="#1b365d")
        ax0.axis("off")

        for c in range(1, n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c - 1 < len(picks):
                idx, wd = picks[c - 1]
                alpha_7x7 = res.alphas[idx].view(1, 1, 7, 7)
                up = F.interpolate(alpha_7x7, size=(224, 224), mode="bicubic", align_corners=False)
                heat = up.squeeze().numpy()
                heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
                ax.imshow(img_224)
                ax.imshow(heat, cmap="jet", alpha=0.48)
                ax.set_title(f"t={idx+1}: \"{wd}\"", fontsize=9.2, fontweight="bold")

    fig.suptitle("Hình 4.3: Trực quan hóa Bahdanau Attention Heatmap (7×7) theo từng bước sinh từ",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_error_analysis(out_path: str) -> None:
    """Hình 4.4: Đối chiếu dự đoán tốt và các lỗi điển hình (Failure Cases) giữa 3 kiến trúc."""
    from PIL import Image

    pred_dir = os.path.join(Config.LOGS_DIR, "predictions")
    df_b = pd.read_csv(os.path.join(pred_dir, "EXP-01_baseline_test_k3.csv")).set_index("image")
    df_a = pd.read_csv(os.path.join(pred_dir, "EXP-02a_attention_s42_test_k3.csv")).set_index("image")
    df_v = pd.read_csv(os.path.join(pred_dir, "EXP-03_vit_test_k3.csv")).set_index("image")

    cases = [
        ("flickr8k_07000.jpg", "Dự đoán chuẩn (Đếm & màu sắc)", "#2f855a"),
        ("flickr8k_07005.jpg", "Dự đoán khớp ngữ cảnh (Động tác)", "#2f855a"),
        ("flickr8k_07001.jpg", "Lỗi ảo giác đối tượng (Baseline)", "#c53030"),
        ("flickr8k_07003.jpg", "Lỗi lặp từ & sai số lượng (ViT/Base)", "#c53030"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2), dpi=300)
    for ax, (img_name, tag, clr) in zip(axes.flat, cases):
        img = Image.open(os.path.join(Config.RAW_DATA_DIR, "images", img_name)).convert("RGB")
        gt = str(df_a.loc[img_name, "reference_3"])
        pb = str(df_b.loc[img_name, "prediction"])
        pa = str(df_a.loc[img_name, "prediction"])
        pv = str(df_v.loc[img_name, "prediction"])

        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{img_name} — {tag}", fontsize=10, fontweight="bold", color=clr, pad=5)
        body = (
            f"GT: {textwrap.shorten(gt, 58, placeholder='...')}\n"
            f"Baseline: {pb} (CIDEr={df_b.loc[img_name, 'CIDEr']:.2f})\n"
            f"Attention: {pa} (CIDEr={df_a.loc[img_name, 'CIDEr']:.2f})\n"
            f"ViT-B/16: {pv} (CIDEr={df_v.loc[img_name, 'CIDEr']:.2f})"
        )
        ax.text(
            0.5, -0.04, body, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.2, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor=clr, lw=1.1),
        )

    fig.suptitle("Hình 4.4: Phân tích ví dụ dự đoán tốt và các lỗi điển hình trên tập Test Flickr8k (k=3)",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95], h_pad=4.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pipeline_diagram(out_path: str) -> None:
    """Hình 3.1: Sơ đồ Pipeline 2 giai đoạn do Nhóm 05 thiết kế."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def draw_box(x, y, w, h, title, desc, fc, ec="#1b365d"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                             facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color="#1a202c")
        ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center",
                fontsize=7.8, color="#2d3748")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.6, color="#2b6cb0"))

    # Stage headers
    ax.text(36, 44.5, "GIAI ĐOẠN 1: SINH CHÚ THÍCH TIẾNG ANH (PYTORCH — FLICKR8K)",
            ha="center", fontsize=10, fontweight="bold", color="#1b365d")
    ax.text(83.5, 44.5, "GIAI ĐOẠN 2: CHUYỂN NGỮ & DEMO",
            ha="center", fontsize=10, fontweight="bold", color="#7b341e")

    draw_box(2, 23, 14, 14, "Ảnh đầu vào", "RGB 224×224×3\nKarpathy 6k/1k/1k\n(0 data leakage)", "#ebf8ff", "#2b6cb0")
    draw_box(20, 30, 21, 10.5, "Visual Encoder", "M1/M2: ResNet-50 (Freeze/L4)\nM3: ViT-B/16 (197 tokens)", "#e6fffa", "#2c7a7b")
    draw_box(20, 14, 21, 11.5, "Attention & Decoder", "M1: Global LSTM | M2: Bahdanau 7×7\nM3: 4-Layer Transformer Decoder\nVocab = 2.538 (min_freq=5)", "#fefcbf", "#b7791f")
    draw_box(46, 23, 17, 14, "Decoding & Đánh giá", "Greedy (k=1) / Beam (k=3,5,7)\nNo-repeat 3-gram + Alpha 7×7\nBLEU-1..4, METEOR, ROUGE, CIDEr", "#f0fff4", "#2f855a")
    draw_box(68, 23, 14, 14, "Caption EN + Alpha", "Y_EN sạch\n+ Ma trận chú ý\n(T × 49 vùng)", "#edf2f7", "#4a5568")
    draw_box(86, 23, 12.5, 14, "EnViT5 NMT & App", "VietAI/envit5\n→ Caption VI\nDemo + Rubric 1–5", "#fff5f5", "#c53030")

    arrow(16.6, 30, 19.4, 35)
    arrow(30.5, 29.4, 30.5, 26.2)
    arrow(41.6, 20, 45.4, 28)
    arrow(63.6, 30, 67.4, 30)
    arrow(82.6, 30, 85.4, 30)

    # Bottom ablation bar
    draw_box(20, 2.5, 62, 7.5, "Thực nghiệm & Ablation Studies có kiểm soát (3 Seeds: 42, 123, 2026)",
             "A1: Baseline vs Attention | A2: ResNet+LSTM vs ViT+Transformer | A3: Beam k=1,3,5,7 | A4: Fine-tune layer4",
             "#f7fafc", "#718096")

    fig.suptitle("Hình 3.1: Sơ đồ Pipeline 2 Giai đoạn Song ngữ Anh – Việt của Nhóm 05",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_tensor_shapes_diagram(out_path: str) -> None:
    """Hình 3.3: Sơ đồ Tensor Shapes chi tiết của 3 kiến trúc PyTorch."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def lane(y_base, title, blocks, fc_head, ec):
        ax.text(1.5, y_base + 11.5, title, fontsize=9.5, fontweight="bold", color=ec)
        x = 1.5
        for idx, (btitle, shape_txt) in enumerate(blocks):
            w = 17.5 if idx < len(blocks) - 1 else 16.5
            box = FancyBboxPatch((x, y_base + 1.2), w, 8.6, boxstyle="round,pad=0.4,rounding_size=0.9",
                                 facecolor=fc_head, edgecolor=ec, linewidth=1.4)
            ax.add_patch(box)
            ax.text(x + w / 2, y_base + 7.1, btitle, ha="center", va="center", fontsize=8.3, fontweight="bold")
            ax.text(x + w / 2, y_base + 3.4, shape_txt, ha="center", va="center", fontsize=7.5, family="monospace")
            if idx < len(blocks) - 1:
                ax.annotate("", xy=(x + w + 2.1, y_base + 5.5), xytext=(x + w + 0.3, y_base + 5.5),
                            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.4, color=ec))
            x += w + 2.4

    lane(38, "Model 1 — BaselineCNNLSTM (5.75M params | Global Feature)", [
        ("ResNet-50 Global", "(B, 2048)"),
        ("Linear + Dropout", "(B, 512)"),
        ("Embed(Captions[:-1])", "(B, T-1, 512)"),
        ("1-Layer LSTM", "(B, T-1, 512)"),
        ("Linear Vocab Logits", "(B, T-1, 2538)"),
    ], "#ebf8ff", "#2b6cb0")

    lane(20, "Model 2 — ShowAttendTell (8.38M params | Spatial 7×7 + A4 layer4)", [
        ("Image / Spatial Feat", "(B,3,224,224)\n→ (B, 49, 2048)"),
        ("EncProj + MeanInit", "mem (B,49,512)\nh0,c0 (B, 512)"),
        ("Bahdanau Attn + β", "alpha (B, 49)\nz_t (B, 512)"),
        ("LSTMCell([emb; z_t])", "in (B, 1024)\nh_t (B, 512)"),
        ("Linear Vocab Logits", "(B, T-1, 2538)\nα (B, T-1, 49)"),
    ], "#fff5f5", "#c53030")

    lane(2, "Model 3 — ViTTransformerCaptioner (106.40M total / 19.84M train)", [
        ("Raw RGB Image", "(B, 3, 224, 224)"),
        ("ViT-B/16 Encoder", "(B, 197, 768)\n(196 patch + CLS)"),
        ("EncProj + LayerNorm", "(B, 197, 512)"),
        ("4L TransformerDec", "Causal Self+Cross\n(B, T-1, 512)"),
        ("Norm + Linear Vocab", "(B, T-1, 2538)"),
    ], "#f0fff4", "#2f855a")

    fig.suptitle("Hình 3.3: Sơ đồ Kích thước Tensor (Tensor Shapes) thực tế trong src/models/",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Sinh biểu đồ và sơ đồ 300 DPI cho Báo cáo")
    p.add_argument("--mode", default="all", choices=["all", "curves", "extra"])
    args = p.parse_args()

    _setup_style()
    os.makedirs(Config.FIGURES_DIR, exist_ok=True)
    if args.mode in ("all", "curves"):
        plot_learning_curves(os.path.join(Config.FIGURES_DIR, "learning_curves_all_models.png"))
        plot_ablation_rq(os.path.join(Config.FIGURES_DIR, "ablation_rq_comparison.png"))
    if args.mode in ("all", "extra"):
        plot_attention_heatmaps(os.path.join(Config.FIGURES_DIR, "attention_heatmap_samples.png"))
        plot_error_analysis(os.path.join(Config.FIGURES_DIR, "error_analysis_cases.png"))
        plot_pipeline_diagram(os.path.join(Config.FIGURES_DIR, "diagrams", "pipeline_2stage_group05.png"))
        plot_tensor_shapes_diagram(os.path.join(Config.FIGURES_DIR, "diagrams", "tensor_shapes_models.png"))
    print("Đã xuất biểu đồ/sơ đồ thành công vào figures/.")


if __name__ == "__main__":
    main()

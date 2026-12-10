"""
Giai đoạn 2 — Chuyển ngữ Anh → Việt với VietAI/envit5-translation (GĐ4).

Chức năng chính:
1. Chọn cố định 100 ảnh Flickr8k Test (seed=42) -> lưu data/processed/test_100_ids.json
   để toàn bộ thành viên và các mô hình dùng chung một tập đánh giá song ngữ.
2. Dịch batch các caption tiếng Anh (từ predictions CSV hoặc sinh trực tiếp) sang
   tiếng Việt bằng VietAI/envit5-translation.
3. Xuất file kết quả sẵn sàng dán vào tab DanhGia_Dich_EnVi trên Google Sheet
   (logs/translations_100_envit5.csv) + biểu đồ trực quan song ngữ 300 DPI.

Ví dụ:
    python src/translation.py \
        --predictions_csv logs/predictions/EXP-05_attn_finetune_s42_test_k3.csv \
        --num_samples 100 --seed 42 --showcase
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
import time
from typing import Dict, List, Optional, Sequence

# Tránh lỗi TLS của hf-xet trên một số môi trường proxy Windows; dùng HTTPS chuẩn.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import Config  # noqa: E402

DEFAULT_PREDICTIONS_CSV = os.path.join(
    Config.LOGS_DIR, "predictions", "EXP-05_attn_finetune_s42_test_k3.csv"
)
DEFAULT_SUBSET_JSON = os.path.join(Config.PROCESSED_DATA_DIR, "test_100_ids.json")
DEFAULT_OUTPUT_CSV = os.path.join(Config.LOGS_DIR, "translations_100_envit5.csv")
DEFAULT_SHOWCASE_PNG = os.path.join(Config.FIGURES_DIR, "bilingual_caption_samples.png")

_VI_PREFIX_RE = re.compile(r"^\s*vi\s*:\s*", flags=re.IGNORECASE)


def format_envit5_input(text: str) -> str:
    """Chuẩn hóa câu tiếng Anh đầu vào theo định dạng tiền tố 'en:' của EnViT5."""
    clean = str(text or "").strip()
    if clean.lower().startswith("en:"):
        return clean
    return f"en: {clean}"


def clean_envit5_output(text: str) -> str:
    """Loại bỏ tiền tố 'vi:' và khoảng trắng thừa ở đầu ra của EnViT5."""
    return _VI_PREFIX_RE.sub("", str(text or "").strip()).strip()


def load_envit5_tokenizer(model_name: str = Config.NMT_MODEL_NAME):
    """Nạp tokenizer EnViT5, tương thích cả transformers 4.x lẫn 5.x (SentencePiece)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    for local_only in (True, False):
        try:
            return AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        except TypeError:
            try:
                tok_file = hf_hub_download(model_name, "tokenizer.json", local_files_only=True)
            except Exception:
                tok_file = hf_hub_download(model_name, "tokenizer.json")
            return PreTrainedTokenizerFast(
                tokenizer_file=tok_file,
                eos_token="</s>",
                pad_token="<pad>",
                unk_token="<unk>",
            )
        except OSError:
            if not local_only:
                raise


class EnViT5Translator:
    """Wrapper chuyển ngữ Anh → Việt dùng pre-trained VietAI/envit5-translation."""

    def __init__(
        self,
        model_name: str = Config.NMT_MODEL_NAME,
        device: Optional[torch.device] = None,
        tokenizer=None,
        model=None,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device) if device is not None else Config.DEVICE
        if tokenizer is None or model is None:
            from transformers import AutoModelForSeq2SeqLM

            self.tokenizer = tokenizer or load_envit5_tokenizer(model_name)
            if model is not None:
                loaded = model
            else:
                try:
                    loaded = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
                except OSError:
                    loaded = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model = loaded.to(self.device).eval()
        else:
            self.tokenizer = tokenizer
            self.model = model.to(self.device).eval()

    @torch.no_grad()
    def translate_batch(
        self,
        captions_en: Sequence[str],
        batch_size: int = 16,
        num_beams: int = 4,
        max_new_tokens: int = 96,
    ) -> List[str]:
        """Dịch danh sách câu tiếng Anh sang tiếng Việt theo batch."""
        items = [str(c or "").strip() for c in captions_en]
        if not items:
            return []

        outputs: List[str] = []
        for start in range(0, len(items), batch_size):
            chunk = [format_envit5_input(c) for c in items[start : start + batch_size]]
            encoded = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            generated = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            outputs.extend(clean_envit5_output(t) for t in decoded)
        return outputs

    def translate_one(
        self,
        caption_en: str,
        num_beams: int = 4,
        max_new_tokens: int = 96,
    ) -> str:
        """Dịch 1 câu tiếng Anh sang tiếng Việt."""
        if not str(caption_en or "").strip():
            return ""
        return self.translate_batch(
            [caption_en],
            batch_size=1,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )[0]


def select_fixed_test_subset(
    image_ids: Sequence[str],
    num_samples: int = Config.EVAL_VI_SAMPLE_SIZE,
    seed: int = Config.SEED,
    subset_json_path: str = DEFAULT_SUBSET_JSON,
) -> List[str]:
    """Lấy hoặc nạp lại danh sách N Image_ID cố định từ tập Test (deterministic)."""
    available = sorted(set(str(x) for x in image_ids))
    if len(available) < num_samples:
        raise ValueError(
            f"Số ảnh hiện có ({len(available)}) nhỏ hơn num_samples ({num_samples})."
        )

    if subset_json_path and os.path.exists(subset_json_path):
        with open(subset_json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        saved_ids = payload.get("image_ids", []) if isinstance(payload, dict) else payload
        if len(saved_ids) == num_samples and set(saved_ids).issubset(available):
            return list(saved_ids)

    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(available), size=num_samples, replace=False))
    chosen = [available[i] for i in chosen_idx]

    if subset_json_path:
        os.makedirs(os.path.dirname(subset_json_path), exist_ok=True)
        with open(subset_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "seed": int(seed),
                    "num_samples": int(num_samples),
                    "image_ids": chosen,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    return chosen


def translate_predictions_subset(
    predictions_csv: str,
    translator: EnViT5Translator,
    num_samples: int = Config.EVAL_VI_SAMPLE_SIZE,
    seed: int = Config.SEED,
    subset_json_path: str = DEFAULT_SUBSET_JSON,
    batch_size: int = 16,
    num_beams: int = 4,
    max_new_tokens: int = 96,
) -> pd.DataFrame:
    """Dịch 100 mẫu Test cố định từ file predictions CSV -> DataFrame chuẩn DanhGia_Dich_EnVi."""
    df_pred = pd.read_csv(predictions_csv)
    if "image" not in df_pred.columns or "prediction" not in df_pred.columns:
        raise ValueError("predictions_csv phải có cột 'image' và 'prediction'.")

    chosen_ids = select_fixed_test_subset(
        df_pred["image"].tolist(),
        num_samples=num_samples,
        seed=seed,
        subset_json_path=subset_json_path,
    )
    sub = df_pred.set_index("image").loc[chosen_ids].reset_index()

    t0 = time.perf_counter()
    vi_list = translator.translate_batch(
        sub["prediction"].tolist(),
        batch_size=batch_size,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
    )
    total_sec = time.perf_counter() - t0
    per_sample_ms = (total_sec * 1000.0) / max(1, len(sub))

    ref_col = "reference_1" if "reference_1" in sub.columns else "prediction"
    out = pd.DataFrame(
        {
            "STT": np.arange(1, len(sub) + 1),
            "Image_ID": sub["image"].astype(str),
            "Ground_truth_EN": sub[ref_col].astype(str),
            "Predicted_EN": sub["prediction"].astype(str),
            "Translated_VI": vi_list,
            "TC1_BaoToanNghia": "",
            "TC2_TuNhienNguPhap": "",
            "TC3_PhuHopNguCanh": "",
            "Diem_TB": "",
            "PhanLoaiLoi_NhanXet": "",
            "EN_CIDEr": sub["CIDEr"].round(4) if "CIDEr" in sub.columns else np.nan,
            "NMT_latency_ms_avg": round(per_sample_ms, 2),
        }
    )
    return out


def plot_bilingual_showcase(
    df_trans: pd.DataFrame,
    checkpoint_path: str,
    out_path: str = DEFAULT_SHOWCASE_PNG,
    num_images: int = 4,
) -> None:
    """Xuất ảnh 300 DPI minh họa kết quả Caption EN + Heatmap 7x7 + Dịch VI trên mẫu Test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn.functional as F
    from PIL import Image

    from src.dataset import load_vocab
    from src.inference import (
        ResNet50FeatureEncoder,
        generate_caption,
        load_captioning_model,
        prepare_visual_from_image,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab()
    model, _ = load_captioning_model(checkpoint_path, device)
    encoder = None
    if getattr(model, "input_type", "spatial") != "image":
        encoder = ResNet50FeatureEncoder(pretrained=True).to(device).eval()

    # Chọn mẫu đa dạng cả CIDEr cao lẫn trung bình/lỗi nhẹ
    if "EN_CIDEr" in df_trans.columns and df_trans["EN_CIDEr"].notna().all():
        df_sorted = df_trans.sort_values("EN_CIDEr", ascending=False).reset_index(drop=True)
        n = len(df_sorted)
        picks_idx = sorted(set([0, min(1, n - 1), n // 2, max(0, n - 2)]))[:num_images]
        picked = df_sorted.iloc[picks_idx]
    else:
        picked = df_trans.head(num_images)

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.2, 3.15 * n_rows), dpi=300,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.48]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (_, row) in enumerate(picked.iterrows()):
        img_name = str(row["Image_ID"])
        img_path = os.path.join(Config.RAW_DATA_DIR, "images", img_name)
        pil_img = Image.open(img_path).convert("RGB")

        w, h = pil_img.size
        scale = 256.0 / min(w, h)
        pil_rs = pil_img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
        rw, rh = pil_rs.size
        left, top = (rw - 224) // 2, (rh - 224) // 2
        img_224 = np.asarray(pil_rs.crop((left, top, left + 224, top + 224)))

        vis = prepare_visual_from_image(pil_img, model.input_type, encoder, device)
        res = generate_caption(model, vis, vocab, beam_size=3, max_len=20)

        ax0, ax1, ax2 = axes[r, 0], axes[r, 1], axes[r, 2]
        ax0.imshow(img_224)
        ax0.set_title(f"{img_name}", fontsize=9.5, fontweight="bold", color="#1b365d")
        ax0.axis("off")

        ax1.imshow(img_224)
        if res.alphas is not None and len(res.alphas) > 0:
            # Chọn từ thực thể/động từ đầu tiên nếu có (bỏ mạo từ 'a', 'the', 'two'...)
            stop = {"a", "an", "the", "in", "on", "of", "with", "and", "is", "are", "to", "at"}
            pick_idx = 0
            for idx, wd in enumerate(res.words):
                if wd not in stop and idx < len(res.alphas):
                    pick_idx = idx
                    break
            a7 = res.alphas[pick_idx].detach().cpu().view(1, 1, 7, 7)
            up = F.interpolate(a7, size=(224, 224), mode="bicubic", align_corners=False).squeeze().numpy()
            up = (up - up.min()) / (up.max() - up.min() + 1e-8)
            ax1.imshow(up, cmap="jet", alpha=0.45)
            ax1.set_title(f"Attention tại từ \"{res.words[pick_idx]}\"", fontsize=9.5, fontweight="bold", color="#9b2c2c")
        else:
            ax1.set_title("Encoder Output", fontsize=9.5, fontweight="bold")
        ax1.axis("off")

        cider_val = row.get("EN_CIDEr", np.nan)
        cider_str = f" | CIDEr={float(cider_val):.2f}" if pd.notna(cider_val) else ""
        gt_wrap = "\n   ".join(textwrap.wrap(str(row["Ground_truth_EN"]), 42))
        en_wrap = "\n   ".join(textwrap.wrap(str(row["Predicted_EN"]), 42))
        vi_wrap = "\n   ".join(textwrap.wrap(str(row["Translated_VI"]), 42))
        box_txt = (
            f"GT (EN):\n   {gt_wrap}\n\n"
            f"PyTorch EN (EXP-05, k=3{cider_str}):\n   {en_wrap}\n\n"
            f"EnViT5 VI:\n   {vi_wrap}"
        )
        ax2.axis("off")
        ax2.text(
            0.01, 0.5, box_txt, transform=ax2.transAxes,
            va="center", ha="left", fontsize=9.4, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#2b6cb0", lw=1.2),
        )

    fig.suptitle(
        "Minh họa trực quan Pipeline 2 Giai đoạn: Show, Attend & Tell (EXP-05, k=3) → VietAI/envit5-translation",
        fontsize=11.8, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968], w_pad=1.0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dịch caption Flickr8k Test sang tiếng Việt với EnViT5")
    p.add_argument("--predictions_csv", default=DEFAULT_PREDICTIONS_CSV)
    p.add_argument("--checkpoint", default=os.path.join(Config.CHECKPOINTS_DIR, "EXP-05_attn_finetune_s42_best.pt"))
    p.add_argument("--model_name", default=Config.NMT_MODEL_NAME)
    p.add_argument("--num_samples", type=int, default=Config.EVAL_VI_SAMPLE_SIZE)
    p.add_argument("--seed", type=int, default=Config.SEED)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--subset_json", default=DEFAULT_SUBSET_JSON)
    p.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV)
    p.add_argument("--showcase", action="store_true", help="Xuất thêm ảnh minh họa song ngữ 300 DPI")
    p.add_argument("--showcase_out", default=DEFAULT_SHOWCASE_PNG)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    translator = EnViT5Translator(model_name=args.model_name)
    df_out = translate_predictions_subset(
        predictions_csv=args.predictions_csv,
        translator=translator,
        num_samples=args.num_samples,
        seed=args.seed,
        subset_json_path=args.subset_json,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
    )
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df_out.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(
        f"Đã dịch {len(df_out)} mẫu Test -> {args.output_csv} "
        f"(avg NMT latency={df_out['NMT_latency_ms_avg'].iloc[0]:.2f} ms/câu)"
    )

    if args.showcase and os.path.exists(args.checkpoint):
        plot_bilingual_showcase(df_out, checkpoint_path=args.checkpoint, out_path=args.showcase_out)
        print(f"Đã xuất ảnh minh họa song ngữ -> {args.showcase_out}")


if __name__ == "__main__":
    main()

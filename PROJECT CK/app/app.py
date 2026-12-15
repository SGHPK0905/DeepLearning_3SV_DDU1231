"""
Web Demo (Gradio) — Sinh chú thích ảnh tiếng Anh + Attention Heatmap 7x7 + bản dịch tiếng Việt (EnViT5).

Chạy từ thư mục PROJECT CK/:
    python app/app.py                                  # mở http://127.0.0.1:7860
    python app/app.py --checkpoint checkpoints/best_attention_s42.pt
    python app/app.py --share                          # tạo link public tạm thời (quay demo / gửi thầy)

Cần: checkpoints/*.pt (tải từ Drive 02_Checkpoints/), data/processed/vocab.pkl,
Internet ở lần chạy đầu để tải trọng số ResNet-50 và VietAI/envit5-translation.
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gradio as gr  # noqa: E402

from src.config import Config  # noqa: E402
from src.dataset import load_vocab  # noqa: E402
from src.inference import (  # noqa: E402
    ResNet50FeatureEncoder,
    generate_caption,
    load_captioning_model,
    prepare_visual_from_image,
)

DEFAULT_CKPT = "EXP-05_attn_finetune_s42_best.pt"
DEVICE = Config.DEVICE

# --------------------------------------------------------------------------- cache tài nguyên
_MODELS: Dict[str, Tuple[torch.nn.Module, Dict]] = {}
_STATE: Dict[str, object] = {"vocab": None, "encoder": None, "translator": None, "translator_error": None}


def list_checkpoints() -> List[str]:
    paths = glob.glob(os.path.join(Config.CHECKPOINTS_DIR, "*.pt")) + glob.glob(
        os.path.join(Config.CHECKPOINTS_DIR, "*.pth")
    )
    names = sorted(os.path.basename(p) for p in paths)
    # Ưu tiên model tốt nhất (EXP-05 A4) và các model Attention (có heatmap) lên đầu danh sách
    names.sort(key=lambda n: (0 if n == DEFAULT_CKPT else 1 if ("attention" in n or "attn" in n) else 2, n))
    return names


def get_vocab():
    if _STATE["vocab"] is None:
        _STATE["vocab"] = load_vocab()
    return _STATE["vocab"]


def get_model(name: str):
    path = name if os.path.isabs(name) else os.path.join(Config.CHECKPOINTS_DIR, name)
    if path not in _MODELS:
        _MODELS[path] = load_captioning_model(path, DEVICE)
    return _MODELS[path]


def get_encoder() -> ResNet50FeatureEncoder:
    if _STATE["encoder"] is None:
        _STATE["encoder"] = ResNet50FeatureEncoder(pretrained=True).to(DEVICE).eval()
    return _STATE["encoder"]


def get_translator():
    """Nạp EnViT5 1 lần; nếu lỗi (chưa có mạng) thì ghi nhớ lỗi, không thử lại mỗi lần bấm."""
    if _STATE["translator"] is None and _STATE["translator_error"] is None:
        try:
            from src.translation import EnViT5Translator

            _STATE["translator"] = EnViT5Translator(device=DEVICE)
        except Exception as e:  # noqa: BLE001
            first_line = str(e).strip().splitlines()[0] if str(e).strip() else ""
            _STATE["translator_error"] = f"{type(e).__name__}: {first_line}"
    return _STATE["translator"]


# --------------------------------------------------------------------------- heatmap
def model_view(image: Image.Image) -> np.ndarray:
    """Ảnh đúng như model nhìn: resize cạnh ngắn 256 → center crop 224 (khớp visualize.py)."""
    img = image.convert("RGB")
    w, h = img.size
    scale = 256.0 / min(w, h)
    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
    rw, rh = img.size
    left, top = (rw - 224) // 2, (rh - 224) // 2
    return np.asarray(img.crop((left, top, left + 224, top + 224)))


def attention_overlay(base: np.ndarray, alpha: torch.Tensor, opacity: float = 0.48) -> np.ndarray:
    """alpha (49,) → lưới 7x7 → nội suy bicubic 224x224 → tô màu 'jet' và chồng lên ảnh."""
    import matplotlib

    a = alpha.float().reshape(-1)
    g = int(round(a.numel() ** 0.5))
    heat = F.interpolate(a[: g * g].view(1, 1, g, g), size=base.shape[:2], mode="bicubic", align_corners=False)
    heat = heat.squeeze().numpy()
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    colored = matplotlib.colormaps["jet"](heat)[..., :3] * 255.0
    out = (1 - opacity) * base.astype(np.float32) + opacity * colored
    return out.clip(0, 255).astype(np.uint8)


def attention_grid_7x7(alpha: torch.Tensor) -> np.ndarray:
    """Lưới 7x7 thô (không nội suy), phóng to bằng nearest để thấy rõ từng ô."""
    import matplotlib

    a = alpha.float().reshape(-1).numpy()
    g = int(round(len(a) ** 0.5))
    a = a[: g * g].reshape(g, g)
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    colored = (matplotlib.colormaps["jet"](a)[..., :3] * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(colored).resize((224, 224), Image.NEAREST))


# --------------------------------------------------------------------------- xử lý chính
def run_pipeline(image, ckpt_name: str, beam_size, do_translate: bool, raw_grid: bool):
    if image is None:
        return "", "", "⚠️ Hãy tải ảnh lên hoặc chọn một ảnh ví dụ bên dưới.", []
    if not ckpt_name:
        return "", "", "⚠️ Chưa có checkpoint trong `checkpoints/` — tải file .pt từ Drive (02_Checkpoints/).", []

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    image = image.convert("RGB")
    k = int(beam_size)

    try:
        model, meta = get_model(ckpt_name)
    except Exception as e:  # noqa: BLE001
        return "", "", f"❌ Không nạp được checkpoint `{ckpt_name}`: {e}", []
    vocab = get_vocab()

    encoder = None
    if meta["input_type"] != "image":
        try:
            encoder = get_encoder()
        except Exception as e:  # noqa: BLE001
            return "", "", f"❌ Không nạp được ResNet-50 pretrained (cần Internet lần đầu): {e}", []

    # Caption (đo end-to-end: tiền xử lý + encoder + giải mã)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    visual = prepare_visual_from_image(image, meta["input_type"], encoder, DEVICE)
    result = generate_caption(model, visual, vocab, beam_size=k, no_repeat_ngram_size=3, ban_unk=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    cap_ms = (time.perf_counter() - t0) * 1000.0

    caption_en = result.caption
    caption_en_show = caption_en[:1].upper() + caption_en[1:] if caption_en else "(rỗng)"

    # Dịch
    caption_vi, vi_note = "", ""
    vi_ms = None
    if do_translate and caption_en:
        tr = get_translator()
        if tr is None:
            vi_note = f"⚠️ Chưa dịch được (cần Internet lần đầu để tải EnViT5): {_STATE['translator_error'][:160]}"
        else:
            t1 = time.perf_counter()
            caption_vi = tr.translate_one(caption_en)
            vi_ms = (time.perf_counter() - t1) * 1000.0

    # Heatmap theo từng từ
    gallery = []
    if result.alphas is not None and len(result.words) > 0:
        base = model_view(image)
        for i, w in enumerate(result.words[: len(result.alphas)]):
            img = attention_grid_7x7(result.alphas[i]) if raw_grid else attention_overlay(base, result.alphas[i])
            gallery.append((img, f"{i + 1}. {w}"))
        heat_note = f"Heatmap 7×7 cho {len(gallery)} từ."
    else:
        heat_note = "Model này không có attention theo vùng ảnh → không có heatmap (chỉ Model 2 Show, Attend & Tell)."

    gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    info = (
        f"**Model:** `{meta['model_class'].split('.')[-1]}` · checkpoint `{ckpt_name}` · input `{meta['input_type']}`  \n"
        f"**Giải mã:** {'Greedy' if k == 1 else 'Beam Search'} k={k}, no_repeat_ngram_size=3  \n"
        f"**Latency caption:** {cap_ms:.1f} ms (end-to-end) · "
        f"**Dịch:** {f'{vi_ms:.0f} ms' if vi_ms is not None else '—'} · **Thiết bị:** {gpu}  \n"
        f"{heat_note}"
        + (f"  \n{vi_note}" if vi_note else "")
    )
    return caption_en_show, caption_vi, info, gallery


def example_images(n: int = 6) -> List[str]:
    img_dir = os.path.join(Config.RAW_DATA_DIR, "images")
    ids_path = os.path.join(Config.PROCESSED_DATA_DIR, "test_100_ids.json")
    ids: List[str] = []
    if os.path.exists(ids_path):
        with open(ids_path, encoding="utf-8") as f:
            data = json.load(f)
        ids = data["image_ids"] if isinstance(data, dict) else list(data)
    paths = [os.path.join(img_dir, i) for i in ids if os.path.exists(os.path.join(img_dir, i))]
    if not paths and os.path.isdir(img_dir):
        paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    return paths[:n]


# --------------------------------------------------------------------------- giao diện
def build_demo(default_ckpt: Optional[str] = None) -> gr.Blocks:
    ckpts = list_checkpoints()
    if default_ckpt and default_ckpt not in ckpts:
        ckpts.insert(0, default_ckpt)
    value = default_ckpt or (ckpts[0] if ckpts else None)

    with gr.Blocks(title="Image Captioning Anh–Việt | Nhóm 05") as demo:
        gr.Markdown(
            "# 🖼️ Sinh chú thích ảnh & Chuyển ngữ Anh – Việt\n"
            "Nhóm 05 · Học sâu (858048) · ĐH Sài Gòn — ResNet-50 + Bahdanau Attention + LSTM → "
            "Beam Search → VietAI/envit5-translation"
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Ảnh đầu vào", height=320)
                ckpt_in = gr.Dropdown(choices=ckpts, value=value, label="Checkpoint", allow_custom_value=True)
                beam_in = gr.Radio(choices=[str(k) for k in Config.BEAM_SIZES], value=str(Config.DEFAULT_BEAM_SIZE),
                                   label="Beam size k (1 = Greedy)")
                with gr.Row():
                    vi_in = gr.Checkbox(value=True, label="Dịch sang tiếng Việt (EnViT5)")
                    grid_in = gr.Checkbox(value=False, label="Xem lưới 7×7 thô")
                run_btn = gr.Button("Sinh chú thích", variant="primary")
            with gr.Column(scale=1):
                en_out = gr.Textbox(label="🇬🇧 Caption tiếng Anh", lines=2)
                vi_out = gr.Textbox(label="🇻🇳 Bản dịch tiếng Việt (EnViT5)", lines=2)
                info_out = gr.Markdown()
        heat_out = gr.Gallery(label="Attention Heatmap 7×7 theo từng từ", columns=6, height="auto", object_fit="contain")

        inputs = [image_in, ckpt_in, beam_in, vi_in, grid_in]
        outputs = [en_out, vi_out, info_out, heat_out]
        run_btn.click(run_pipeline, inputs=inputs, outputs=outputs)

        examples = example_images()
        if examples:
            gr.Examples(examples=examples, inputs=[image_in], label="Ảnh ví dụ (tập Test Flickr8k)")
    return demo


def main():
    p = argparse.ArgumentParser(description="Web Demo Gradio — Image Captioning Anh–Việt (Nhóm 05)")
    p.add_argument("--checkpoint", default=None, help="Tên file trong checkpoints/ hoặc đường dẫn .pt")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Tạo link public tạm thời của Gradio")
    p.add_argument("--no_browser", action="store_true")
    args = p.parse_args()

    default = args.checkpoint
    if default is None and DEFAULT_CKPT in list_checkpoints():
        default = DEFAULT_CKPT
    demo = build_demo(default)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()

"""
Đánh giá model Image Captioning trên Flickr8k (val/test) theo chuẩn MULTI-REFERENCE
+ đo độ trễ suy luận (ms/ảnh) — dùng cho Baseline, Attention, ViT và Ablation A3 (k = 1, 3, 5, 7).

Ví dụ:
    # RQ3 / Ablation A3 trên cùng 1 checkpoint (EXP-04a..d)
    python src/evaluate.py --checkpoint checkpoints/attention_s42.pt --split test \
        --beam_sizes 1 3 5 7 --run_name EXP-04

    # Đánh giá nhanh trên val (dùng để chọn checkpoint / chọn k — KHÔNG dùng test cho việc này)
    python src/evaluate.py --checkpoint checkpoints/baseline_s42.pt --split val --beam_sizes 1

    # Đo latency end-to-end từ ảnh gốc (gồm cả ResNet-50 encoder) để so công bằng với ViT (RQ2)
    python src/evaluate.py --checkpoint checkpoints/attention_s42.pt --source images --beam_sizes 3

Đầu ra:
    logs/predictions/<run>_<split>_k<k>.csv   — caption từng ảnh + điểm từng ảnh + latency
    logs/ablation_results.csv                  — mỗi lần chạy (mỗi k) thêm 1 dòng tổng hợp
    logs/eval_<run>_<split>.json               — toàn bộ kết quả của lần chạy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import Config  # noqa: E402
from src.dataset import load_vocab  # noqa: E402
from src.inference import (  # noqa: E402
    ResNet50FeatureEncoder,
    generate_caption,
    load_captioning_model,
    prepare_visual_from_image,
)
from src.metrics import (  # noqa: E402
    METRIC_KEYS,
    build_references,
    compute_metrics,
    format_metrics,
    resolve_meteor_backend,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

ABLATION_CSV = os.path.join(Config.LOGS_DIR, "ablation_results.csv")
PRED_DIR = os.path.join(Config.LOGS_DIR, "predictions")


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def load_split(split: str) -> Tuple[pd.DataFrame, Dict[str, List[str]], List[str]]:
    """Trả về (DataFrame, {image: [refs]}, danh sách ảnh đã sắp xếp)."""
    if split not in ("val", "test", "train"):
        raise ValueError("split phải là val / test / train")
    df = pd.read_csv(os.path.join(Config.PROCESSED_DATA_DIR, f"{split}.csv"))
    refs = build_references(df)
    return df, refs, sorted(refs.keys())


class VisualProvider:
    """Cung cấp đầu vào (batch = 1) cho model theo input_type, từ feature cache hoặc ảnh gốc."""

    def __init__(self, input_type: str, source: str, device, encoder: Optional[nn.Module] = None):
        self.input_type = input_type
        self.device = device
        if input_type == "image":
            source = "images"  # ViT luôn đọc ảnh gốc
        self.source = source
        self.encoder = encoder
        self.features = None
        self.image_dir = os.path.join(Config.RAW_DATA_DIR, "images")

        if source == "features":
            fname = f"features_resnet50_{input_type}.pt"
            path = os.path.join(Config.PROCESSED_DATA_DIR, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Không tìm thấy {path}. Giải nén flickr8k_resnet50_features.zip vào data/processed/ "
                    "hoặc dùng --source images."
                )
            self.features = torch.load(path, map_location="cpu", weights_only=True)
        elif source == "images":
            if not os.path.isdir(self.image_dir):
                raise FileNotFoundError(f"Không thấy thư mục ảnh {self.image_dir} (giải nén flickr8k_raw.zip).")
            if input_type in ("global", "spatial") and self.encoder is None:
                self.encoder = ResNet50FeatureEncoder().to(device)
        else:
            raise ValueError("source phải là 'features' hoặc 'images'")

    @property
    def latency_scope(self) -> str:
        if self.source == "features":
            return "decode_only (cached ResNet-50 features)"
        if self.input_type == "image":
            return "end_to_end (load+preprocess+ViT encoder+decode)"
        return "end_to_end (load+preprocess+ResNet-50+decode)"

    def get(self, image_name: str) -> torch.Tensor:
        if self.source == "features":
            return self.features[image_name].float().unsqueeze(0).to(self.device)
        img = Image.open(os.path.join(self.image_dir, image_name))
        return prepare_visual_from_image(img, self.input_type, self.encoder, self.device)


@torch.no_grad()
def decode_images(
    model: nn.Module,
    vocab,
    provider: VisualProvider,
    images: Sequence[str],
    beam_size: int,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    warmup: int = 10,
    desc: str = "",
) -> Tuple[Dict[str, str], Dict[str, float]]:
    """Mỗi ảnh predict ĐÚNG 1 lần. Trả về ({image: caption}, {image: latency_ms})."""
    device = provider.device
    for name in images[: min(warmup, len(images))]:  # khởi động GPU/cuDNN, không tính giờ
        generate_caption(model, provider.get(name), vocab, beam_size, no_repeat_ngram_size=no_repeat_ngram_size,
                         length_penalty=length_penalty)

    preds: Dict[str, str] = {}
    latency: Dict[str, float] = {}
    for name in tqdm(images, desc=desc or f"k={beam_size}", leave=False):
        _sync(device)
        t0 = time.perf_counter()
        visual = provider.get(name)
        res = generate_caption(model, visual, vocab, beam_size, no_repeat_ngram_size=no_repeat_ngram_size,
                               length_penalty=length_penalty)
        _sync(device)
        latency[name] = (time.perf_counter() - t0) * 1000.0
        preds[name] = res.caption
    return preds, latency


def evaluate_model_on_split(
    model: nn.Module,
    vocab,
    split: str = "val",
    beam_size: int = 1,
    max_images: Optional[int] = None,
    device=None,
    meteor_backend: str = "none",
    no_repeat_ngram_size: int = 3,
) -> Dict:
    """
    Hàm gọn để train.py gọi cuối mỗi epoch (vd Early Stopping theo CIDEr trên VAL).
    Mặc định bỏ qua METEOR (meteor_backend="none") cho nhanh; Early Stopping chỉ cần CIDEr/BLEU-4.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    _, refs, images = load_split(split)
    if max_images:
        images = images[:max_images]
    provider = VisualProvider(model.input_type, "features", device)
    preds, lat = decode_images(model, vocab, provider, images, beam_size, no_repeat_ngram_size, warmup=0)
    scores = compute_metrics(preds, {k: refs[k] for k in images}, meteor_backend=meteor_backend)
    scores["latency_ms_mean"] = float(np.mean(list(lat.values())))
    if was_training:
        model.train()
    return scores


def _save_predictions(path, images, preds, latency, refs, per_image) -> None:
    rows = []
    max_refs = max(len(refs[i]) for i in images)
    for img in images:
        row = {"image": img, "prediction": preds[img], "latency_ms": round(latency[img], 3)}
        for k in ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr"):
            row[k] = round(per_image[img][k], 6)
        for j in range(max_refs):
            row[f"reference_{j + 1}"] = refs[img][j] if j < len(refs[img]) else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _append_ablation_row(row: Dict) -> None:
    os.makedirs(os.path.dirname(ABLATION_CSV), exist_ok=True)
    exists = os.path.exists(ABLATION_CSV)
    if exists:
        old = pd.read_csv(ABLATION_CSV)
        df = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(ABLATION_CSV, index=False, encoding="utf-8-sig")


def run(args) -> List[Dict]:
    device = torch.device(args.device) if args.device else Config.DEVICE
    torch.manual_seed(Config.SEED)
    meteor_backend = resolve_meteor_backend(args.meteor)  # kiểm tra trước khi giải mã
    print(f"METEOR backend: {meteor_backend}")
    vocab = load_vocab()
    model, meta = load_captioning_model(args.checkpoint, device)
    input_type = meta["input_type"]
    run_name = args.run_name or os.path.splitext(os.path.basename(args.checkpoint))[0]

    if args.split == "test":
        print("⚠️  Đang chấm trên TEST: chỉ dùng để BÁO CÁO kết quả cuối. "
              "Chọn epoch / checkpoint / k theo VAL (quy định của thầy).")

    _, refs, images = load_split(args.split)
    if args.max_images:
        images = images[: args.max_images]
    refs = {k: refs[k] for k in images}

    provider = VisualProvider(input_type, args.source, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {meta['model_class']} | input={input_type} | params={n_params / 1e6:.2f}M | device={device}")
    print(f"Split={args.split} | {len(images)} ảnh | TB {np.mean([len(v) for v in refs.values()]):.2f} câu GT/ảnh "
          f"| latency scope: {provider.latency_scope}")

    os.makedirs(PRED_DIR, exist_ok=True)
    all_results = []
    for k in args.beam_sizes:
        preds, lat = decode_images(model, vocab, provider, images, k, args.no_repeat_ngram_size,
                                   args.length_penalty, args.warmup, desc=f"{run_name} k={k}")
        scores = compute_metrics(preds, refs, meteor_backend=meteor_backend, return_per_image=True)
        per_image = scores.pop("per_image")
        lat_vals = np.array(list(lat.values()))

        pred_path = os.path.join(PRED_DIR, f"{run_name}_{args.split}_k{k}.csv")
        _save_predictions(pred_path, images, preds, lat, refs, per_image)

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_name": run_name,
            "checkpoint": os.path.relpath(args.checkpoint, Config.BASE_DIR) if os.path.isabs(args.checkpoint) else args.checkpoint,
            "model_class": meta["model_class"],
            "seed": meta.get("seed", ""),
            "split": args.split,
            "num_images": scores["num_images"],
            "beam_size": k,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "length_penalty": args.length_penalty,
            **{m: round(scores[m], 6) for m in METRIC_KEYS},
            "meteor_backend": scores["meteor_backend"],
            "latency_ms_mean": round(float(lat_vals.mean()), 3),
            "latency_ms_median": round(float(np.median(lat_vals)), 3),
            "latency_ms_p95": round(float(np.percentile(lat_vals, 95)), 3),
            "latency_scope": provider.latency_scope,
            "device": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
            "params_M": round(n_params / 1e6, 3),
            "avg_caption_len": round(float(np.mean([len(p.split()) for p in preds.values()])), 2),
            "vocab_coverage": len({w for p in preds.values() for w in p.split()}),
            "predictions_csv": os.path.relpath(pred_path, Config.BASE_DIR),
        }
        if not args.no_log:
            _append_ablation_row(row)
        all_results.append(row)
        print(f"[k={k}] {format_metrics(scores)} | latency={row['latency_ms_mean']:.2f} ms/ảnh "
              f"| len TB={row['avg_caption_len']} | {row['vocab_coverage']} từ khác nhau")

    with open(os.path.join(Config.LOGS_DIR, f"eval_{run_name}_{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Bảng gọn để copy sang Sheet ThucNghiem_HangNgay (BLEU/METEOR/ROUGE theo %, CIDEr x100)
    print("\nBẢNG TỔNG HỢP (dán vào Sheet ThucNghiem_HangNgay — cột BLEU-1 → CIDEr, Latency):")
    print("k\t" + "\t".join(METRIC_KEYS) + "\tLatency(ms/ảnh)")
    for r in all_results:
        vals = "\t".join(f"{r[m] * 100:.2f}" for m in METRIC_KEYS)
        print(f"{r['beam_size']}\t{vals}\t{r['latency_ms_mean']:.2f}")
    return all_results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đánh giá multi-reference + latency cho Image Captioning (Flickr8k)")
    p.add_argument("--checkpoint", required=True, help="Đường dẫn file .pt")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--beam_sizes", type=int, nargs="+", default=Config.BEAM_SIZES)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--length_penalty", type=float, default=1.0,
                   help="Chuẩn hóa độ dài khi chọn câu beam: score / len**lp (0 = không chuẩn hóa)")
    p.add_argument("--source", default="features", choices=["features", "images"],
                   help="features: dùng feature cache (nhanh); images: chạy cả encoder (latency end-to-end)")
    p.add_argument("--meteor", default="auto", choices=["auto", "coco", "nltk", "none"])
    p.add_argument("--max_images", type=int, default=None, help="Giới hạn số ảnh (debug nhanh)")
    p.add_argument("--warmup", type=int, default=10, help="Số ảnh chạy khởi động không tính latency")
    p.add_argument("--run_name", default=None, help="Tên lần chạy, vd EXP-04 (mặc định = tên checkpoint)")
    p.add_argument("--device", default=None, help="cuda / cpu (mặc định theo Config)")
    p.add_argument("--no_log", action="store_true", help="Không ghi thêm dòng vào logs/ablation_results.csv")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())

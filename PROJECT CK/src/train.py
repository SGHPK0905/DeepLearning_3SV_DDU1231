"""
Script huấn luyện dùng chung cho cả 3 kiến trúc Image Captioning trên Flickr8k:
  - baseline  : ResNet-50 (cached global 2048-d) + LSTM (Show and Tell)
  - attention : ResNet-50 (cached spatial 49x2048) + Bahdanau Attention + LSTM
  - vit       : ViT-B/16 (raw image 224x224) + Transformer Decoder

Hỗ trợ: cố định Seed, Mixed Precision (AMP), Gradient Clipping, Doubly Stochastic
Attention Regularization, Early Stopping trên Validation (KHÔNG chạm Test set),
lưu history CSV, config JSON và checkpoint chuẩn dict tương thích src/inference.py.

Ví dụ:
    python src/train.py --model baseline --seed 42
    python src/train.py --model attention --seed 42 --attn_reg 1.0 --eval_val_every 1
    python src/train.py --model vit --seed 42 --batch_size 16 --lr 1e-4 --finetune_encoder
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import Config  # noqa: E402
from src.dataset import (  # noqa: E402
    CaptionCollate,
    Flickr8kCachedFeatureDataset,
    Flickr8kImageDataset,
    get_image_transforms,
    load_vocab,
)
from src.evaluate import evaluate_model_on_split  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model_from_args(args, vocab_size: int) -> Tuple[nn.Module, str, Dict[str, Any], str]:
    """Khởi tạo model và trả về (model, model_class_path, model_kwargs, input_type)."""
    if args.model == "baseline":
        from src.models.baseline_cnn_lstm import BaselineCNNLSTM

        cls_path = "src.models.baseline_cnn_lstm.BaselineCNNLSTM"
        kwargs = {
            "vocab_size": vocab_size,
            "feature_dim": 2048,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.decoder_dim,
            "dropout": args.dropout,
            "pad_idx": 0,
            "start_idx": 1,
            "end_idx": 2,
        }
        model = BaselineCNNLSTM(**kwargs)
        input_type = getattr(model, "input_type", "global")
        return model, cls_path, kwargs, input_type

    if args.model == "attention":
        from src.models.attention_model import ShowAttendTell

        cls_path = "src.models.attention_model.ShowAttendTell"
        kwargs = {
            "vocab_size": vocab_size,
            "feat_dim": 2048,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.decoder_dim,
            "attention_dim": args.attention_dim,
            "dropout": args.dropout,
            "finetune_encoder": args.finetune_encoder,
        }
        try:
            model = ShowAttendTell(**kwargs)
        except TypeError:
            # Nếu cài bản cơ bản không có tham số finetune_encoder
            kwargs.pop("finetune_encoder", None)
            model = ShowAttendTell(**kwargs)
        input_type = "image" if args.finetune_encoder else getattr(model, "input_type", "spatial")
        model.input_type = input_type
        return model, cls_path, kwargs, input_type

    if args.model == "vit":
        from src.models.vit_transformer import ViTTransformerCaptioner

        cls_path = "src.models.vit_transformer.ViTTransformerCaptioner"
        kwargs = {
            "vocab_size": vocab_size,
            "d_model": args.embed_dim,
            "nhead": args.nhead,
            "num_decoder_layers": args.num_decoder_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "max_len": Config.MAX_CAPTION_LEN,
            "freeze_encoder": not args.finetune_encoder,
        }
        model = ViTTransformerCaptioner(**kwargs)
        input_type = getattr(model, "input_type", "image")
        return model, cls_path, kwargs, input_type

    raise ValueError(f"Model không hỗ trợ: {args.model}")


def make_train_val_loaders(args, input_type: str, vocab):
    pad_idx = vocab.stoi[Config.PAD_TOKEN]
    collate_fn = CaptionCollate(pad_idx=pad_idx)
    train_csv = os.path.join(Config.PROCESSED_DATA_DIR, "train.csv")
    val_csv = os.path.join(Config.PROCESSED_DATA_DIR, "val.csv")

    if input_type in ("global", "spatial"):
        feat_file = f"features_resnet50_{input_type}.pt"
        feat_path = os.path.join(Config.PROCESSED_DATA_DIR, feat_file)
        if not os.path.exists(feat_path):
            raise FileNotFoundError(
                f"Không tìm thấy {feat_path}. Hãy chạy 'python src/extract_features.py --mode {input_type}' trước."
            )
        features_dict = torch.load(feat_path, map_location="cpu", weights_only=True)
        train_ds = Flickr8kCachedFeatureDataset(train_csv, features_dict, vocab)
        val_ds = Flickr8kCachedFeatureDataset(val_csv, features_dict, vocab)
    elif input_type == "image":
        img_dir = os.path.join(Config.RAW_DATA_DIR, "images")
        train_ds = Flickr8kImageDataset(train_csv, img_dir, vocab, transform=get_image_transforms(True))
        val_ds = Flickr8kImageDataset(val_csv, img_dir, vocab, transform=get_image_transforms(False))
    else:
        raise ValueError(f"input_type không hợp lệ: {input_type}")

    if args.max_train_samples:
        train_ds = Subset(train_ds, range(min(args.max_train_samples, len(train_ds))))
    if args.max_val_samples:
        val_ds = Subset(val_ds, range(min(args.max_val_samples, len(val_ds))))

    num_workers = args.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def build_optimizer(model: nn.Module, args):
    enc_params, dec_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("encoder.", "cnn_encoder.")) or ".encoder." in name:
            enc_params.append(param)
        else:
            dec_params.append(param)

    param_groups = []
    if dec_params:
        param_groups.append({"params": dec_params, "lr": args.lr})
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.encoder_lr})

    if args.optimizer == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    return torch.optim.Adam(param_groups, weight_decay=args.weight_decay)


def _unpack_model_output(out):
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    attn_reg: float,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for visuals, captions, lengths in pbar:
        visuals = visuals.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        targets = captions[:, 1:]  # (B, T - 1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(visuals, captions, lengths)
            logits, alphas = _unpack_model_output(out)
            if logits.size(1) != targets.size(1):
                raise ValueError(
                    f"Output logits length ({logits.size(1)}) phải bằng captions.size(1) - 1 ({targets.size(1)})."
                )
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if alphas is not None and attn_reg > 0.0:
                # Doubly stochastic attention regularization (Xu et al., 2015), bỏ qua vị trí <pad>
                if alphas.dim() == 3:
                    valid_mask = (targets != criterion.ignore_index).to(alphas.dtype).unsqueeze(-1)
                    masked_alphas = alphas * valid_mask
                else:
                    masked_alphas = alphas
                loss = loss + attn_reg * ((1.0 - masked_alphas.sum(dim=1)) ** 2).mean()

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        scaler.step(optimizer)
        scaler.update()

        non_pad = int((targets != criterion.ignore_index).sum().item())
        total_loss += float(loss.item()) * max(non_pad, 1)
        total_tokens += max(non_pad, 1)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def validate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    attn_reg: float,
    epoch: int,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for visuals, captions, lengths in tqdm(loader, desc=f"Epoch {epoch} [Val]", leave=False):
        visuals = visuals.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        targets = captions[:, 1:]

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(visuals, captions, lengths)
            logits, alphas = _unpack_model_output(out)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if alphas is not None and attn_reg > 0.0:
                if alphas.dim() == 3:
                    valid_mask = (targets != criterion.ignore_index).to(alphas.dtype).unsqueeze(-1)
                    masked_alphas = alphas * valid_mask
                else:
                    masked_alphas = alphas
                loss = loss + attn_reg * ((1.0 - masked_alphas.sum(dim=1)) ** 2).mean()

        non_pad = int((targets != criterion.ignore_index).sum().item())
        total_loss += float(loss.item()) * max(non_pad, 1)
        total_tokens += max(non_pad, 1)

    return total_loss / max(total_tokens, 1)


def _safe_relpath(path: str, base: str) -> str:
    try:
        return os.path.relpath(path, base) if os.path.isabs(path) else path
    except ValueError:
        return path


def run_training(args, custom_model=None, custom_loaders=None, custom_vocab=None) -> Dict[str, Any]:
    """Hàm huấn luyện chính (cho phép truyền model/loader giả lập khi chạy unit test)."""
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else Config.DEVICE
    use_amp = bool(args.amp and device.type == "cuda")

    vocab = custom_vocab if custom_vocab is not None else load_vocab()
    pad_idx = vocab.stoi[Config.PAD_TOKEN]

    if custom_model is not None:
        model, cls_path, model_kwargs, input_type = custom_model
    else:
        model, cls_path, model_kwargs, input_type = build_model_from_args(args, len(vocab))

    model = model.to(device)
    if custom_loaders is not None:
        train_loader, val_loader = custom_loaders
    else:
        train_loader, val_loader = make_train_val_loaders(args, input_type, vocab)

    run_name = args.run_name or f"{args.model}_s{args.seed}"
    ckpt_dir = args.checkpoints_dir or Config.CHECKPOINTS_DIR
    logs_dir = args.logs_dir or Config.LOGS_DIR
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(
        f"Run: {run_name} | Model: {cls_path} | input={input_type} | device={device} | AMP={use_amp}\n"
        f"Params: {trainable_params / 1e6:.2f}M trainable / {total_params / 1e6:.2f}M total | "
        f"Train batches={len(train_loader)} | Val batches={len(val_loader)} | Seed={args.seed}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_metric = float("inf") if args.early_stop_metric == "val_loss" else -float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    best_ckpt_path = os.path.join(ckpt_dir, f"{run_name}_best.pt")

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, args.grad_clip, args.attn_reg, epoch
        )
        va_loss = validate_loss(
            model, val_loader, criterion, device, use_amp, args.attn_reg, epoch
        )
        scheduler.step(va_loss)

        val_bleu4: Optional[float] = None
        val_cider: Optional[float] = None
        if args.eval_val_every > 0 and (epoch % args.eval_val_every == 0) and custom_model is None:
            val_scores = evaluate_model_on_split(
                model,
                vocab,
                split="val",
                beam_size=1,
                max_images=args.eval_val_images,
                device=device,
                meteor_backend="none",
            )
            val_bleu4 = float(val_scores["BLEU-4"])
            val_cider = float(val_scores["CIDEr"])

        ep_sec = time.time() - ep_t0
        cur_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "val_loss": round(va_loss, 6),
            "val_bleu4": round(val_bleu4, 6) if val_bleu4 is not None else "",
            "val_cider": round(val_cider, 6) if val_cider is not None else "",
            "lr": cur_lr,
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(logs_dir, f"history_{run_name}.csv"), index=False)

        metric_str = f"train_loss={tr_loss:.4f} | val_loss={va_loss:.4f}"
        if val_cider is not None:
            metric_str += f" | val_BLEU4={val_bleu4 * 100:.2f} | val_CIDEr={val_cider:.3f}"
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | {metric_str} | lr={cur_lr:.2e} | {ep_sec:.1f}s")

        current_score = va_loss if args.early_stop_metric == "val_loss" else (val_cider if val_cider is not None else -va_loss)
        improved = (current_score < best_metric) if args.early_stop_metric == "val_loss" else (current_score > best_metric)

        if improved:
            best_metric = current_score
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_class": cls_path,
                    "model_name": args.model,
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "input_type": input_type,
                    "epoch": epoch,
                    "seed": args.seed,
                    "train_loss": tr_loss,
                    "val_loss": va_loss,
                    "val_bleu4": val_bleu4,
                    "val_cider": val_cider,
                },
                best_ckpt_path,
            )
            print(f"  -> Đã lưu best checkpoint tại {best_ckpt_path} ({args.early_stop_metric}={best_metric:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early Stopping tại epoch {epoch} (không cải thiện sau {args.patience} epochs).")
                break

    total_sec = time.time() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        "run_name": run_name,
        "model": args.model,
        "model_class": cls_path,
        "input_type": input_type,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "early_stop_metric": args.early_stop_metric,
        "best_metric": round(float(best_metric), 6),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "total_time_sec": round(total_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "device": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        "best_checkpoint": _safe_relpath(best_ckpt_path, Config.BASE_DIR),
        "args": {k: v for k, v in vars(args).items()},
    }
    with open(os.path.join(logs_dir, f"config_{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Hoàn tất {run_name} sau {total_sec:.1f}s | Best epoch={best_epoch} | Peak VRAM={peak_vram_mb} MB")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Huấn luyện mô hình Image Captioning bằng PyTorch (Flickr8k)")
    p.add_argument("--model", choices=["baseline", "attention", "vit"], required=True)
    p.add_argument("--run_name", default=None, help="Tên file log/checkpoint (mặc định: <model>_s<seed>)")
    p.add_argument("--seed", type=int, default=Config.SEED)
    p.add_argument("--epochs", type=int, default=Config.EPOCHS)
    p.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    p.add_argument("--encoder_lr", type=float, default=Config.ENCODER_LR)
    p.add_argument("--weight_decay", type=float, default=Config.WEIGHT_DECAY)
    p.add_argument("--grad_clip", type=float, default=Config.GRAD_CLIP)
    p.add_argument("--patience", type=int, default=Config.PATIENCE)
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--attn_reg", type=float, default=0.0, help="Trọng số Doubly Stochastic Attention (vd: 1.0)")
    p.add_argument("--finetune_encoder", action="store_true", help="Mở khóa fine-tune encoder (Ablation A4 / ViT)")
    p.add_argument("--amp", action="store_true", default=Config.USE_AMP, help="Bật Mixed Precision (fp16) trên CUDA")
    p.add_argument("--no_amp", action="store_false", dest="amp")

    # Model dimensions
    p.add_argument("--embed_dim", type=int, default=Config.EMBED_DIM)
    p.add_argument("--attention_dim", type=int, default=Config.ATTENTION_DIM)
    p.add_argument("--decoder_dim", type=int, default=Config.DECODER_DIM)
    p.add_argument("--dropout", type=float, default=Config.DROPOUT)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_decoder_layers", type=int, default=4)
    p.add_argument("--dim_feedforward", type=int, default=2048)

    # Validation metrics & debugging
    p.add_argument("--eval_val_every", type=int, default=0, help="Số epoch đánh giá BLEU-4/CIDEr trên VAL (0 = chỉ dùng val_loss)")
    p.add_argument("--eval_val_images", type=int, default=250, help="Số ảnh val tối đa khi chấm CIDEr mỗi epoch")
    p.add_argument("--early_stop_metric", choices=["val_loss", "cider"], default="val_loss")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--checkpoints_dir", default=None)
    p.add_argument("--logs_dir", default=None)
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())

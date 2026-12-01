"""
Script huấn luyện chuẩn cho Model 1 (BaselineCNNLSTM) và Model 2 (ShowAttendTell).
Tự sao lưu CSV lên Drive sau mỗi epoch và hỗ trợ --resume.
"""

import argparse
import csv
import os
import random
import shutil
import time
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from src.config import Config
    from src.dataset import build_dataloaders
    from src.models.attention_model import ShowAttendTell
    from src.models.baseline_cnn_lstm import BaselineCNNLSTM
except ImportError:
    from config import Config
    from dataset import build_dataloaders
    from models.attention_model import ShowAttendTell
    from models.baseline_cnn_lstm import BaselineCNNLSTM


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_loss(
    model_name: str,
    model: nn.Module,
    features: torch.Tensor,
    captions: torch.Tensor,
    lengths: torch.Tensor,
    criterion: nn.Module,
    pad_idx: int,
    attn_reg: float,
) -> Tuple[torch.Tensor, float, float]:
    targets = captions[:, 1:]

    if model_name == "baseline":
        logits = model(features, captions, lengths)
        ce_loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return ce_loss, ce_loss.item(), 0.0

    logits, alphas = model(features, captions, lengths)
    ce_loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    valid_mask = (targets != pad_idx).float().unsqueeze(-1)
    alpha_sum = (alphas * valid_mask).sum(dim=1)
    reg_loss = attn_reg * ((1.0 - alpha_sum) ** 2).mean()

    total_loss = ce_loss + reg_loss
    return total_loss, ce_loss.item(), reg_loss.item()


def train_one_epoch(
    model_name: str,
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    pad_idx: int,
    attn_reg: float,
) -> Tuple[float, float, float]:
    model.train()
    sum_total, sum_ce, sum_reg = 0.0, 0.0, 0.0
    num_batches = 0
    total_batches = len(loader)

    for step, (features, captions, lengths) in enumerate(loader, start=1):
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        total_loss, ce_val, reg_val = compute_loss(
            model_name, model, features, captions, lengths, criterion, pad_idx, attn_reg
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        sum_total += total_loss.item()
        sum_ce += ce_val
        sum_reg += reg_val
        num_batches += 1

        if device.type == "cpu" and step % 450 == 0:
            print(f"    [Batch {step}/{total_batches}] running_loss={sum_total / num_batches:.4f}")

    denom = max(num_batches, 1)
    return sum_total / denom, sum_ce / denom, sum_reg / denom


@torch.no_grad()
def evaluate_val(
    model_name: str,
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int,
    attn_reg: float,
) -> Tuple[float, float, float]:
    model.eval()
    sum_total, sum_ce, sum_reg = 0.0, 0.0, 0.0
    num_batches = 0

    for features, captions, lengths in loader:
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        total_loss, ce_val, reg_val = compute_loss(
            model_name, model, features, captions, lengths, criterion, pad_idx, attn_reg
        )
        sum_total += total_loss.item()
        sum_ce += ce_val
        sum_reg += reg_val
        num_batches += 1

    denom = max(num_batches, 1)
    return sum_total / denom, sum_ce / denom, sum_reg / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Baseline & Show, Attend & Tell")
    parser.add_argument("--model", choices=["baseline", "attention"], default="attention")
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=Config.WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=Config.GRAD_CLIP)
    parser.add_argument("--patience", type=int, default=Config.PATIENCE)
    parser.add_argument("--dropout", type=float, default=Config.DROPOUT)
    parser.add_argument("--attn_reg", type=float, default=Config.ATTN_REG)
    parser.add_argument("--history_csv", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = Config.DEVICE
    if device.type == "cpu":
        torch.set_num_threads(min(2, os.cpu_count() or 2))

    sub_dir = "baseline_cnn_lstm" if args.model == "baseline" else "attention_cnn_lstm"
    if args.history_csv is None:
        args.history_csv = os.path.join(
            Config.EXPERIMENTS_DIR, f"history_{args.model}_s{args.seed}.csv"
        )
    if args.ckpt_path is None:
        args.ckpt_path = f"/content/drive/MyDrive/02_Checkpoints/{sub_dir}/best_{args.model}_s{args.seed}.pt"
    drive_csv_path = f"/content/drive/MyDrive/02_Checkpoints/{sub_dir}/history_{args.model}_s{args.seed}.csv"

    feature_mode = "global" if args.model == "baseline" else "spatial"
    print(
        f"Thiết bị: {device} | Model: {args.model} ({feature_mode}) | "
        f"Seed: {args.seed} | attn_reg: {args.attn_reg if args.model == 'attention' else 0.0}"
    )

    train_loader, val_loader, vocab = build_dataloaders(
        use_cached_features=True,
        feature_mode=feature_mode,
        batch_size=args.batch_size,
        num_workers=Config.NUM_WORKERS,
    )

    pad_idx = vocab.stoi[Config.PAD_TOKEN]
    start_idx = vocab.stoi[Config.START_TOKEN]
    end_idx = vocab.stoi[Config.END_TOKEN]

    if args.model == "baseline":
        model = BaselineCNNLSTM(
            vocab_size=len(vocab),
            feature_dim=2048,
            embed_dim=Config.EMBED_DIM,
            hidden_dim=Config.DECODER_DIM,
            dropout=args.dropout,
            pad_idx=pad_idx,
            start_idx=start_idx,
            end_idx=end_idx,
        ).to(device)
        model_cfg = {
            "vocab_size": len(vocab),
            "feature_dim": 2048,
            "embed_dim": Config.EMBED_DIM,
            "hidden_dim": Config.DECODER_DIM,
            "dropout": args.dropout,
            "pad_idx": pad_idx,
            "start_idx": start_idx,
            "end_idx": end_idx,
        }
    else:
        model = ShowAttendTell(
            vocab_size=len(vocab),
            feat_dim=2048,
            embed_dim=Config.EMBED_DIM,
            hidden_dim=Config.DECODER_DIM,
            attention_dim=Config.ATTENTION_DIM,
            dropout=args.dropout,
            finetune_encoder=False,
            pad_idx=pad_idx,
            start_idx=start_idx,
            end_idx=end_idx,
        ).to(device)
        model_cfg = {
            "vocab_size": len(vocab),
            "feat_dim": 2048,
            "embed_dim": Config.EMBED_DIM,
            "hidden_dim": Config.DECODER_DIM,
            "attention_dim": Config.ATTENTION_DIM,
            "dropout": args.dropout,
            "finetune_encoder": False,
            "pad_idx": pad_idx,
            "start_idx": start_idx,
            "end_idx": end_idx,
        }

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.history_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_path)), exist_ok=True)

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_ce = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    file_mode = "w"

    if args.resume and not os.path.exists(args.history_csv) and os.path.exists(drive_csv_path):
        shutil.copy2(drive_csv_path, args.history_csv)

    if args.resume and os.path.exists(args.ckpt_path) and os.path.exists(args.history_csv):
        hist_df = pd.read_csv(args.history_csv)
        if len(hist_df) > 0:
            ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            best_row = hist_df.loc[hist_df["val_loss"].idxmin()]
            best_val_loss = float(best_row["val_loss"])
            best_val_ce = float(best_row["val_ce_loss"])
            best_epoch = int(best_row["epoch"])
            last_epoch = int(hist_df["epoch"].max())
            epochs_no_improve = max(0, last_epoch - best_epoch)
            start_epoch = last_epoch + 1
            file_mode = "a"
            print(
                f">>> RESUME từ Epoch {start_epoch} "
                f"(Best hiện tại: {best_val_loss:.6f} @Epoch {best_epoch}, no_improve={epochs_no_improve})"
            )

    if epochs_no_improve >= args.patience or start_epoch > args.epochs:
        print(
            f"\n=== ĐÃ HOÀN TẤT TỪ TRƯỚC: {args.model.upper()} (seed={args.seed}) | "
            f"Best Val Loss={best_val_loss:.6f} (Val CE={best_val_ce:.6f}) tại Epoch {best_epoch} ==="
        )
        return

    with open(args.history_csv, mode=file_mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if file_mode == "w":
            writer.writerow([
                "epoch",
                "train_loss",
                "train_ce_loss",
                "train_reg_loss",
                "val_loss",
                "val_ce_loss",
                "val_reg_loss",
                "lr",
                "epoch_time_sec",
            ])

        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            tr_tot, tr_ce, tr_reg = train_one_epoch(
                args.model,
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                args.grad_clip,
                pad_idx,
                args.attn_reg,
            )
            va_tot, va_ce, va_reg = evaluate_val(
                args.model,
                model,
                val_loader,
                criterion,
                device,
                pad_idx,
                args.attn_reg,
            )
            elapsed = time.time() - t0
            cur_lr = optimizer.param_groups[0]["lr"]

            writer.writerow([
                epoch,
                f"{tr_tot:.6f}",
                f"{tr_ce:.6f}",
                f"{tr_reg:.6f}",
                f"{va_tot:.6f}",
                f"{va_ce:.6f}",
                f"{va_reg:.6f}",
                f"{cur_lr:.6e}",
                f"{elapsed:.2f}",
            ])
            f.flush()
            shutil.copy2(args.history_csv, drive_csv_path)

            improved = ""
            if va_tot < best_val_loss:
                best_val_loss = va_tot
                best_val_ce = va_ce
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "seed": args.seed,
                        "model_name": args.model,
                        "input_type": getattr(model, "input_type", feature_mode),
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": va_tot,
                        "val_ce_loss": va_ce,
                        "val_reg_loss": va_reg,
                        "train_loss": tr_tot,
                        "attn_reg": args.attn_reg if args.model == "attention" else 0.0,
                        "config": model_cfg,
                    },
                    args.ckpt_path,
                )
                improved = " [SAVED BEST]"
            else:
                epochs_no_improve += 1

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train: {tr_tot:.4f} (CE={tr_ce:.4f}, Reg={tr_reg:.4f}) | "
                f"Val: {va_tot:.4f} (CE={va_ce:.4f}, Reg={va_reg:.4f}) | "
                f"Time: {elapsed:.1f}s{improved}"
            )

            if epochs_no_improve >= args.patience:
                print(
                    f"\nEarly Stopping tại epoch {epoch} "
                    f"(Val Loss không cải thiện sau {args.patience} epochs)."
                )
                break

    print(
        f"\n=== XONG {args.model.upper()} (seed={args.seed}) | "
        f"Best Val Loss={best_val_loss:.6f} (Val CE={best_val_ce:.6f}) tại Epoch {best_epoch} ==="
    )


if __name__ == "__main__":
    main()

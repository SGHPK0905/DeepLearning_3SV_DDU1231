"""
Script huấn luyện chuẩn cho bài toán Image Captioning (Flickr8k).
Đảm bảo tái lập kết quả (seed đầy đủ), Early Stopping chỉ theo Val Loss,
lưu lịch sử CSV và lưu checkpoint tốt nhất ra đường dẫn ngoài Git (Google Drive).
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

try:
    from src.config import Config
    from src.dataset import build_dataloaders
    from src.models.baseline_cnn_lstm import BaselineCNNLSTM
except ImportError:
    from config import Config
    from dataset import build_dataloaders
    from models.baseline_cnn_lstm import BaselineCNNLSTM


def set_seed(seed: int) -> None:
    """Cố định toàn bộ seed để đảm bảo tính tái lập (reproducibility)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for features, captions, lengths in loader:
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(features, captions, lengths)  # (B, T, V)
        targets = captions[:, 1:]  # (B, T)

        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_val_loss(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for features, captions, lengths in loader:
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        logits = model(features, captions, lengths)
        targets = captions[:, 1:]

        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Image Captioning")
    parser.add_argument("--model", choices=["baseline"], default="baseline")
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=Config.WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=Config.GRAD_CLIP)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument(
        "--history_csv",
        type=str,
        default=os.path.join(Config.EXPERIMENTS_DIR, "history_baseline_s42.csv"),
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/content/drive/MyDrive/02_Checkpoints/baseline_cnn_lstm/best_baseline_s42.pt",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = Config.DEVICE
    print(f"Thiết bị huấn luyện: {device} | Seed: {args.seed}")

    # Chỉ nạp tập Train và Val (tuyệt đối không chạm tập Test)
    train_loader, val_loader, vocab = build_dataloaders(
        use_cached_features=True,
        feature_mode="global",
        batch_size=args.batch_size,
        num_workers=Config.NUM_WORKERS,
    )

    pad_idx = vocab.stoi[Config.PAD_TOKEN]
    start_idx = vocab.stoi[Config.START_TOKEN]
    end_idx = vocab.stoi[Config.END_TOKEN]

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

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | Tổng tham số: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.history_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_path)), exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    with open(args.history_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_time_sec"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, args.grad_clip
            )
            val_loss = evaluate_val_loss(model, val_loader, criterion, device)
            elapsed = time.time() - t0
            cur_lr = optimizer.param_groups[0]["lr"]

            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{val_loss:.6f}",
                f"{cur_lr:.6e}",
                f"{elapsed:.2f}",
            ])
            f.flush()

            improved = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "seed": args.seed,
                        "model_name": args.model,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "train_loss": train_loss,
                        "config": {
                            "vocab_size": len(vocab),
                            "feature_dim": 2048,
                            "embed_dim": Config.EMBED_DIM,
                            "hidden_dim": Config.DECODER_DIM,
                            "dropout": args.dropout,
                            "pad_idx": pad_idx,
                            "start_idx": start_idx,
                            "end_idx": end_idx,
                        },
                    },
                    args.ckpt_path,
                )
                improved = " [SAVED BEST]"
            else:
                epochs_no_improve += 1

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"LR: {cur_lr:.2e} | Time: {elapsed:.1f}s{improved}"
            )

            if epochs_no_improve >= args.patience:
                print(
                    f"\nEarly Stopping kích hoạt tại epoch {epoch} "
                    f"(Val Loss không cải thiện sau {args.patience} epochs)."
                )
                break

    print(f"\n=== HOÀN TẤT HUẤN LUYỆN ===")
    print(f"Best Val Loss: {best_val_loss:.6f} tại Epoch {best_epoch}")
    print(f"Checkpoint lưu tại: {args.ckpt_path}")
    print(f"Lịch sử lưu tại: {args.history_csv}")


if __name__ == "__main__":
    main()

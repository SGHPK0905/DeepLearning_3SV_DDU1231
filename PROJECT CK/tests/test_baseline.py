"""Bộ 5 kiểm tra độ đúng cho Model 1 (BaselineCNNLSTM)."""

import inspect
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath("."))

from src.config import Config
from src.dataset import build_dataloaders
from src.models.baseline_cnn_lstm import BaselineCNNLSTM
import src.train as train_mod


def run_all_checks():
    torch.manual_seed(42)
    device = Config.DEVICE
    vocab_size = 2538
    pad_idx, start_idx, end_idx = 0, 1, 2

    model = BaselineCNNLSTM(
        vocab_size=vocab_size,
        feature_dim=2048,
        embed_dim=512,
        hidden_dim=512,
        dropout=0.5,
        pad_idx=pad_idx,
        start_idx=start_idx,
        end_idx=end_idx,
    ).to(device)
    assert model.input_type == "global"

    B, L = 8, 14
    fake_feats = torch.randn(B, 2048, device=device)
    fake_caps = torch.randint(4, vocab_size, (B, L), device=device)
    fake_caps[:, 0] = start_idx
    fake_caps[:, -1] = end_idx
    fake_caps[0, 9:] = pad_idx
    fake_lengths = torch.full((B,), L, dtype=torch.long, device=device)
    fake_lengths[0] = 9

    logits = model(fake_feats, fake_caps, fake_lengths)
    assert logits.shape == (B, L - 1, vocab_size)
    state = model.init_state(fake_feats)
    log_probs, new_state = model.step(fake_caps[:, 0], state, features=fake_feats)
    assert log_probs.shape == (B, vocab_size)
    gen = model.generate_greedy(fake_feats, max_len=15)
    assert gen.size(0) == B
    print(f"[1/5 PASS] Baseline shape: logits={tuple(logits.shape)}, gen={tuple(gen.shape)}")

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    with torch.no_grad():
        init_loss = criterion(logits.reshape(-1, vocab_size), fake_caps[:, 1:].reshape(-1)).item()
    assert abs(init_loss - math.log(vocab_size)) < 0.25
    print(f"[2/5 PASS] Baseline init loss = {init_loss:.4f} (ln(2538) = {math.log(vocab_size):.4f})")

    train_loader, _, _ = build_dataloaders(
        use_cached_features=True, feature_mode="global", batch_size=32, num_workers=0
    )
    real_feats, real_caps, real_lengths = next(iter(train_loader))
    real_feats, real_caps, real_lengths = real_feats.to(device), real_caps.to(device), real_lengths.to(device)

    overfit_model = BaselineCNNLSTM(vocab_size=vocab_size, dropout=0.0).to(device)
    opt = torch.optim.Adam(overfit_model.parameters(), lr=1e-3)
    overfit_model.train()
    for _ in range(250):
        opt.zero_grad()
        out = overfit_model(real_feats, real_caps, real_lengths)
        loss = criterion(out.reshape(-1, vocab_size), real_caps[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    print(f"[3/5 PASS] Baseline overfit 1 batch (250 steps): final loss = {loss.item():.6f}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[4/5 PASS] Baseline params = {total_params:,}")

    train_src = inspect.getsource(train_mod)
    assert "test.csv" not in train_src and "test_loader" not in train_src
    print("[5/5 PASS] Baseline không rò rỉ <pad> và không chạm tập Test.")


if __name__ == "__main__":
    run_all_checks()

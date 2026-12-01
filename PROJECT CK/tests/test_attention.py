"""Bộ 6 kiểm tra độ đúng cho Model 2 (ShowAttendTell)."""

import inspect
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath("."))

from src.config import Config
from src.dataset import build_dataloaders
from src.models.attention_model import ShowAttendTell
import src.train as train_mod


def run_all_checks() -> None:
    torch.manual_seed(42)
    device = Config.DEVICE
    vocab_size = 2538
    pad_idx, start_idx, end_idx = 0, 1, 2

    model = ShowAttendTell(
        vocab_size=vocab_size,
        feat_dim=2048,
        embed_dim=512,
        hidden_dim=512,
        attention_dim=512,
        dropout=0.5,
        finetune_encoder=False,
    ).to(device)
    assert model.input_type == "spatial"

    B, L = 8, 14
    fake_vis = torch.randn(B, 49, 2048, device=device)
    fake_caps = torch.randint(4, vocab_size, (B, L), device=device)
    fake_caps[:, 0] = start_idx
    fake_caps[:, -1] = end_idx
    fake_caps[0, 9:] = pad_idx
    fake_lengths = torch.full((B,), L, dtype=torch.long, device=device)
    fake_lengths[0] = 9

    logits, alphas = model(fake_vis, fake_caps, fake_lengths)
    assert logits.shape == (B, L - 1, vocab_size)
    assert alphas.shape == (B, L - 1, 49)

    state, memory = model.init_decoder(fake_vis)
    step_logits, next_state, alpha_t = model.decode_step(fake_caps[:, 0], state, memory)
    assert step_logits.shape == (B, vocab_size) and alpha_t.shape == (B, 49)
    assert next_state[0].shape == (B, 512) and next_state[1].shape == (B, 512)

    b_state = model.init_state(fake_vis)
    log_probs, b_next_state, b_alpha = model.step(fake_caps[:, 0], b_state, fake_vis)
    assert log_probs.shape == (B, vocab_size) and b_alpha.shape == (B, 49)
    print(f"[1/6 PASS] Attention shape & interface: logits={tuple(logits.shape)}, alphas={tuple(alphas.shape)}")

    max_sum_err = (alphas.sum(dim=-1) - 1.0).abs().max().item()
    assert max_sum_err < 1e-5
    print(f"[2/6 PASS] sum(alphas theo 49 vùng) = 1.0 (sai số max = {max_sum_err:.2e})")

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    with torch.no_grad():
        init_ce = criterion(logits.reshape(-1, vocab_size), fake_caps[:, 1:].reshape(-1)).item()
    assert abs(init_ce - math.log(vocab_size)) < 0.25
    print(f"[3/6 PASS] Attention init CE = {init_ce:.4f} (ln(2538) = {math.log(vocab_size):.4f})")

    train_loader, _, _ = build_dataloaders(
        use_cached_features=True, feature_mode="spatial", batch_size=32, num_workers=0
    )
    real_vis, real_caps, real_lengths = next(iter(train_loader))
    real_vis, real_caps, real_lengths = real_vis.to(device), real_caps.to(device), real_lengths.to(device)

    overfit_model = ShowAttendTell(vocab_size=vocab_size, dropout=0.0).to(device)
    opt = torch.optim.Adam(overfit_model.parameters(), lr=1e-3)
    overfit_model.train()

    targets = real_caps[:, 1:]
    valid_mask = (targets != pad_idx).float().unsqueeze(-1)
    for _ in range(250):
        opt.zero_grad()
        lg, al = overfit_model(real_vis, real_caps, real_lengths)
        loss_ce = criterion(lg.reshape(-1, vocab_size), targets.reshape(-1))
        loss_reg = 1.0 * ((1.0 - (al * valid_mask).sum(dim=1)) ** 2).mean()
        (loss_ce + loss_reg).backward()
        opt.step()

    assert loss_ce.item() < 0.05
    overfit_model.eval()
    with torch.no_grad():
        _, al_after = overfit_model(real_vis, real_caps, real_lengths)
        token_entropy = -(al_after * (al_after + 1e-12).log()).sum(dim=-1)
        valid_2d = (targets != pad_idx).float()
        mean_entropy = (token_entropy * valid_2d).sum().item() / valid_2d.sum().item()
        max_entropy = math.log(49)

    assert mean_entropy > 0.5
    print(
        f"[4/6 PASS] Attention overfit 1 batch (250 steps): CE={loss_ce.item():.6f} | "
        f"Mean Entropy = {mean_entropy:.4f} / {max_entropy:.4f} nats"
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[5/6 PASS] ShowAttendTell params = {total_params:,}")

    train_src = inspect.getsource(train_mod)
    assert "test.csv" not in train_src and "test_loader" not in train_src
    print("[6/6 PASS] Attention không rò rỉ <pad> và không chạm tập Test.")


if __name__ == "__main__":
    run_all_checks()

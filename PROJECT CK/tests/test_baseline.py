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

    # 1. Unit test shape forward / init_state / step / generate_greedy với batch giả
    B, L = 8, 14
    fake_feats = torch.randn(B, 2048, device=device)
    fake_caps = torch.randint(4, vocab_size, (B, L), device=device)
    fake_caps[:, 0] = start_idx
    fake_caps[:, -1] = end_idx
    fake_caps[0, 9:] = pad_idx
    fake_lengths = torch.full((B,), L, dtype=torch.long, device=device)
    fake_lengths[0] = 9

    logits = model(fake_feats, fake_caps, fake_lengths)
    assert logits.shape == (B, L - 1, vocab_size), f"Sai shape logits: {logits.shape}"

    state = model.init_state(fake_feats)
    assert len(state) == 2 and state[0].shape == (1, B, 512) and state[1].shape == (1, B, 512)

    log_probs, new_state = model.step(fake_caps[:, 0], state, features=fake_feats)
    assert log_probs.shape == (B, vocab_size), f"Sai shape log_probs: {log_probs.shape}"
    assert new_state[0].shape == (1, B, 512) and new_state[1].shape == (1, B, 512)

    gen = model.generate_greedy(fake_feats, max_len=15)
    assert gen.dim() == 2 and gen.size(0) == B and gen.size(1) <= 15
    print(
        f"[1/5 PASS] Unit test shape: logits={tuple(logits.shape)}, "
        f"state={tuple(state[0].shape)}, step_log_probs={tuple(log_probs.shape)}, gen={tuple(gen.shape)}"
    )

    # 2. Loss ban đầu xấp xỉ ln(2538) ≈ 7.84
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    with torch.no_grad():
        init_loss = criterion(logits.reshape(-1, vocab_size), fake_caps[:, 1:].reshape(-1)).item()
    expected_loss = math.log(vocab_size)
    assert abs(init_loss - expected_loss) < 0.25, f"Loss khởi tạo lệch: {init_loss:.4f} vs {expected_loss:.4f}"
    print(f"[2/5 PASS] Loss ban đầu = {init_loss:.4f} (lý thuyết ln(2538) = {expected_loss:.4f})")

    # 3. Overfit thử 1 batch 32 mẫu thật từ train_loader
    train_loader, _, _ = build_dataloaders(
        use_cached_features=True, feature_mode="global", batch_size=32, num_workers=0
    )
    real_feats, real_caps, real_lengths = next(iter(train_loader))
    real_feats = real_feats.to(device)
    real_caps = real_caps.to(device)
    real_lengths = real_lengths.to(device)

    overfit_model = BaselineCNNLSTM(
        vocab_size=vocab_size, dropout=0.0, pad_idx=pad_idx, start_idx=start_idx, end_idx=end_idx
    ).to(device)
    opt = torch.optim.Adam(overfit_model.parameters(), lr=1e-3)
    overfit_model.train()

    loss_start, loss_end = None, None
    for step in range(1, 251):
        opt.zero_grad()
        out = overfit_model(real_feats, real_caps, real_lengths)
        loss = criterion(out.reshape(-1, vocab_size), real_caps[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        if step == 1:
            loss_start = loss.item()
        loss_end = loss.item()

    assert loss_end < 0.05, f"Overfit 1 batch chưa hội tụ đủ sâu: {loss_end:.4f}"
    print(f"[3/5 PASS] Overfit 1 batch 32 mẫu (250 bước): loss giảm từ {loss_start:.4f} -> {loss_end:.6f}")

    # 4. In tổng số tham số
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[4/5 PASS] Số tham số model: Total = {total_params:,} | Trainable = {trainable_params:,}")

    # 5. Kiểm tra không rò rỉ (<pad> không vào loss, không dùng test.csv)
    targets = fake_caps[:, 1:].clone()
    pad_mask = targets == pad_idx
    assert pad_mask.any(), "Cần có ít nhất 1 vị trí <pad> để kiểm tra."
    logits_perturbed = logits.detach().clone()
    logits_perturbed[pad_mask] = 999.0  # Phá cực đại logit tại vị trí <pad>
    loss_orig = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1)).item()
    loss_pert = criterion(logits_perturbed.reshape(-1, vocab_size), targets.reshape(-1)).item()
    assert abs(loss_orig - loss_pert) < 1e-7, "Rò rỉ <pad> vào hàm loss!"

    train_src = inspect.getsource(train_mod)
    assert "test.csv" not in train_src and "test_loader" not in train_src, "Phát hiện tham chiếu tập Test trong train.py!"
    print("[5/5 PASS] Không rò rỉ: <pad> bị loại hoàn toàn khỏi loss và không chạm tập Test.")

    # 6. Tương thích interface chung src/inference.py (Greedy, Beam k=3,5 và load checkpoint legacy 'config')
    import tempfile
    from src.eda_preprocess import Vocabulary
    from src.inference import generate_caption, load_captioning_model

    tmp_vocab = Vocabulary(freq_threshold=1)
    tmp_vocab.build_vocabulary(["a dog runs on grass", "the cat sits on mat"])
    small_m = BaselineCNNLSTM(vocab_size=len(tmp_vocab), dropout=0.0).eval()
    x1 = torch.randn(1, 2048)
    for k in (1, 3, 5):
        res = generate_caption(small_m, x1, tmp_vocab, beam_size=k, max_len=8)
        assert 1 <= len(res.tokens) <= 8

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "legacy_baseline.pt")
        torch.save({
            "model_name": "baseline",
            "model_state_dict": small_m.state_dict(),
            "config": {"vocab_size": len(tmp_vocab), "feature_dim": 2048, "embed_dim": 512, "hidden_dim": 512, "dropout": 0.0},
            "epoch": 22,
            "seed": 42,
        }, p)
        loaded, meta = load_captioning_model(p, torch.device("cpu"))
        assert meta["input_type"] == "global"
        assert generate_caption(loaded, x1, tmp_vocab, beam_size=3, max_len=8).tokens == generate_caption(small_m, x1, tmp_vocab, beam_size=3, max_len=8).tokens
    print("[6/6 PASS] Tương thích hoàn toàn với inference.py (Beam Search k=1,3,5 & checkpoint legacy).")


if __name__ == "__main__":
    run_all_checks()

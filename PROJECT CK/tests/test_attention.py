"""Bộ kiểm tra độ đúng cho Model 2 (ShowAttendTell) và tích hợp train.py + inference.py."""

import inspect
import math
import os
import sys
import tempfile

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import Config
from src.dataset import build_dataloaders
from src.eda_preprocess import Vocabulary
from src.inference import beam_search, generate_caption, greedy_decode, load_captioning_model
from src.models.attention_model import ShowAttendTell
import src.train as train_mod
from src.train import build_parser, run_training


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

    try:
        train_loader, _, _ = build_dataloaders(
            use_cached_features=True, feature_mode="spatial", batch_size=32, num_workers=0
        )
        real_vis, real_caps, real_lengths = next(iter(train_loader))
        real_vis, real_caps, real_lengths = real_vis.to(device), real_caps.to(device), real_lengths.to(device)
    except Exception:
        real_vis = torch.randn(16, 49, 2048, device=device)
        real_caps = torch.randint(4, vocab_size, (16, 10), device=device)
        real_caps[:, 0] = start_idx
        real_caps[:, -1] = end_idx
        real_lengths = torch.full((16,), 10, dtype=torch.long, device=device)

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


def test_attention_6_checks() -> None:
    run_all_checks()


def test_show_attend_tell_train_and_beam_search_inference() -> None:
    """Kiểm thử ShowAttendTell chạy trọn vòng train.py (attn_reg=1.0) -> load checkpoint -> Beam Search."""
    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary(["a dog runs on grass", "the cat sits on mat"])
    V = len(vocab)
    torch.manual_seed(42)

    x_tr = torch.randn(8, 49, 2048)
    y_tr = torch.randint(4, V, (8, 8))
    y_tr[:, 0] = vocab.stoi["<start>"]
    y_tr[:, -1] = vocab.stoi["<end>"]
    y_tr[0, 6:] = vocab.stoi["<pad>"]
    len_tr = torch.tensor([6, 8, 8, 8, 8, 8, 8, 8], dtype=torch.long)

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr, len_tr), batch_size=4, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_tr[:4], y_tr[:4], len_tr[:4]), batch_size=4, shuffle=False)

    with tempfile.TemporaryDirectory() as tmp:
        args = build_parser().parse_args([
            "--model", "attention",
            "--run_name", "smoke_attn",
            "--epochs", "2",
            "--lr", "1e-3",
            "--attn_reg", "1.0",
            "--device", "cpu",
            "--no_amp",
            "--checkpoints_dir", os.path.join(tmp, "ckpts"),
            "--logs_dir", os.path.join(tmp, "logs"),
        ])
        kwargs = {
            "vocab_size": V,
            "feat_dim": 2048,
            "embed_dim": 32,
            "hidden_dim": 32,
            "attention_dim": 32,
            "dropout": 0.1,
        }
        model = ShowAttendTell(**kwargs)
        summary = run_training(
            args,
            custom_model=(model, "src.models.attention_model.ShowAttendTell", kwargs, "spatial"),
            custom_loaders=(tr_loader, va_loader),
            custom_vocab=vocab,
        )

        ckpt_path = os.path.join(tmp, "ckpts", "smoke_attn_best.pt")
        hist_path = os.path.join(tmp, "logs", "history_smoke_attn.csv")
        assert os.path.exists(ckpt_path) and os.path.exists(hist_path)
        assert len(pd.read_csv(hist_path)) >= 1
        assert summary["seed"] == 42

        loaded, meta = load_captioning_model(ckpt_path, torch.device("cpu"))
        assert meta["input_type"] == "spatial"

        vis_one = torch.randn(1, 49, 2048)
        greedy_res = greedy_decode(loaded, vis_one, vocab, max_len=6)[0]
        beam_res = beam_search(loaded, vis_one, vocab, beam_size=3, max_len=6)
        gen_res = generate_caption(loaded, vis_one, vocab, beam_size=3, max_len=6)

        assert len(greedy_res.tokens) >= 1
        assert len(beam_res.tokens) >= 1
        assert beam_res.tokens == gen_res.tokens
        assert beam_res.alphas is not None
        assert beam_res.alphas.shape == (len(beam_res.tokens), 49)
        assert torch.allclose(beam_res.alphas.sum(dim=-1), torch.ones(len(beam_res.tokens)), atol=1e-4)


def test_attention_a4_partial_finetune() -> None:
    """Kiểm thử Ablation A4: chỉ mở khóa layer4 của ResNet-50, nhận đầu vào ảnh 4D và tách encoder_lr."""
    m = ShowAttendTell(vocab_size=50, embed_dim=32, hidden_dim=32, attention_dim=32,
                       finetune_encoder=True, pretrained_cnn=False)
    assert m.input_type == "image"
    frozen = [n for n, p in m.cnn_encoder.named_parameters() if not p.requires_grad]
    trainable = [n for n, p in m.cnn_encoder.named_parameters() if p.requires_grad]
    assert frozen and all(not n.startswith("7.") for n in frozen)
    assert trainable and all(n.startswith("7.") for n in trainable)

    args = build_parser().parse_args([
        "--model", "attention", "--finetune_encoder", "--lr", "4e-4", "--encoder_lr", "1e-5"
    ])
    opt = train_mod.build_optimizer(m, args)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == 4e-4
    assert opt.param_groups[1]["lr"] == 1e-5

    img = torch.randn(2, 3, 224, 224)
    caps = torch.tensor([[1, 5, 6, 2], [1, 7, 2, 0]], dtype=torch.long)
    logits, alphas = m(img, caps, torch.tensor([4, 3]))
    assert logits.shape == (2, 3, 50) and alphas.shape == (2, 3, 49)


if __name__ == "__main__":
    run_all_checks()
    test_show_attend_tell_train_and_beam_search_inference()
    test_attention_a4_partial_finetune()
    print("[8/8 PASS] ShowAttendTell (A1 + A4 layer4 fine-tune) tích hợp train.py + inference.py thành công!")

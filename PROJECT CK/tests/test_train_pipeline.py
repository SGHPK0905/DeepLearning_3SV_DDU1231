"""
Kiểm thử vòng lặp huấn luyện src/train.py với model mẫu, lưu history CSV,
Early Stopping và khả năng load lại checkpoint bằng src/inference.load_captioning_model.
"""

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
sys.path.insert(0, os.path.join(ROOT, "tests"))

from dummy_models import TinyShowAndTell  # noqa: E402
from src.eda_preprocess import Vocabulary  # noqa: E402
from src.inference import generate_caption, load_captioning_model  # noqa: E402
from src.train import build_parser, run_training  # noqa: E402


class TrainableTinyShowAndTell(TinyShowAndTell):
    """Mở rộng TinyShowAndTell thêm hàm forward(visual, captions, lengths) đúng hợp đồng train.py."""

    def forward(self, visual, captions, lengths):
        state, memory = self.init_decoder(visual)
        logits_list = []
        for t in range(captions.size(1) - 1):
            step_logits, state, _ = self.decode_step(captions[:, t], state, memory)
            logits_list.append(step_logits.unsqueeze(1))
        return torch.cat(logits_list, dim=1)


def _make_dummy_vocab():
    v = Vocabulary(freq_threshold=1)
    v.build_vocabulary(["a dog runs on grass", "the cat sits on mat"])
    return v


def test_train_loop_and_checkpoint_roundtrip():
    vocab = _make_dummy_vocab()
    V = len(vocab)
    torch.manual_seed(42)

    x_tr = torch.randn(12, 2048)
    y_tr = torch.randint(4, V, (12, 8))
    y_tr[:, 0] = vocab.stoi["<start>"]
    y_tr[:, -1] = vocab.stoi["<end>"]
    len_tr = torch.full((12,), 8, dtype=torch.long)

    x_va = torch.randn(6, 2048)
    y_va = y_tr[:6].clone()
    len_va = len_tr[:6].clone()

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr, len_tr), batch_size=4, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va, len_va), batch_size=4, shuffle=False)

    with tempfile.TemporaryDirectory() as tmp:
        args = build_parser().parse_args([
            "--model", "baseline",
            "--run_name", "smoke_tiny",
            "--epochs", "3",
            "--lr", "1e-3",
            "--device", "cpu",
            "--no_amp",
            "--checkpoints_dir", os.path.join(tmp, "ckpts"),
            "--logs_dir", os.path.join(tmp, "logs"),
        ])
        model = TrainableTinyShowAndTell(vocab_size=V)
        summary = run_training(
            args,
            custom_model=(model, "test_train_pipeline.TrainableTinyShowAndTell", {"vocab_size": V}, "global"),
            custom_loaders=(tr_loader, va_loader),
            custom_vocab=vocab,
        )

        ckpt_path = os.path.join(tmp, "ckpts", "smoke_tiny_best.pt")
        hist_path = os.path.join(tmp, "logs", "history_smoke_tiny.csv")
        cfg_path = os.path.join(tmp, "logs", "config_smoke_tiny.json")
        assert os.path.exists(ckpt_path)
        assert os.path.exists(hist_path)
        assert os.path.exists(cfg_path)
        assert len(pd.read_csv(hist_path)) >= 1
        assert summary["seed"] == 42

        loaded, meta = load_captioning_model(ckpt_path, torch.device("cpu"))
        assert meta["input_type"] == "global"
        res = generate_caption(loaded, torch.randn(1, 2048), vocab, beam_size=3, max_len=6)
        assert len(res.tokens) >= 1


if __name__ == "__main__":
    test_train_loop_and_checkpoint_roundtrip()
    print("OK  test_train_loop_and_checkpoint_roundtrip")

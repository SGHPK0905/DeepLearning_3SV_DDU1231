"""
Model 1: Show & Tell Baseline (Vinyals et al., 2015) cho bài toán Image Captioning.
Kiến trúc: Global ResNet-50 (2048-d) -> Linear(2048 -> 512) + Dropout -> LSTM 1 tầng (t=0)
           -> Embedding(V, 512) + Dropout -> LSTM 1 tầng (t>=1) -> Linear(512 -> V).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineCNNLSTM(nn.Module):
    """Kiến trúc Show & Tell (CNN Encoder đã trích xuất + LSTM Decoder 1 tầng)."""

    input_type = "global"

    def __init__(
        self,
        vocab_size: int = 2538,
        feature_dim: int = 2048,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        dropout: float = 0.5,
        pad_idx: int = 0,
        start_idx: int = 1,
        end_idx: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx
        self.start_idx = start_idx
        self.end_idx = end_idx

        # Chiếu đặc trưng ảnh toàn cục (2048 -> 512) làm đầu vào bước t=0 của LSTM
        self.img_proj = nn.Linear(feature_dim, embed_dim)
        self.img_dropout = nn.Dropout(dropout)

        # Lớp nhúng từ và Decoder LSTM 1 tầng
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        self.out_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Nạp đặc trưng ảnh toàn cục tại bước t=0 để khởi tạo trạng thái ẩn LSTM.

        Args:
            features: Tensor đặc trưng ảnh shape (B, 2048).

        Returns:
            state: Tuple (h, c), mỗi tensor có shape (1, B, hidden_dim).
        """
        if features.dim() != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                f"Kỳ vọng features shape (B, {self.feature_dim}), nhận được {tuple(features.shape)}"
            )
        img_emb = self.img_dropout(self.img_proj(features)).unsqueeze(1)  # (B, 1, embed_dim)
        _, state = self.lstm(img_emb)
        return state

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Lan truyền thuận chế độ Teacher Forcing.

        Args:
            features: Tensor đặc trưng ảnh shape (B, 2048).
            captions: Tensor chỉ số từ shape (B, L_max), chứa [<start>, w1, ..., <end>, <pad>...].
            lengths: Tensor độ dài thật shape (B,) (giữ để đồng bộ giao diện chung).

        Returns:
            logits: Tensor phân phối chưa chuẩn hóa shape (B, T, V) với T = L_max - 1.
        """
        state = self.init_state(features)
        # Bỏ token cuối (<end> hoặc <pad>) ở đầu vào; target tương ứng là captions[:, 1:]
        dec_inputs = captions[:, :-1]  # (B, T)
        emb = self.emb_dropout(self.embedding(dec_inputs))  # (B, T, embed_dim)
        out, _ = self.lstm(emb, state)  # (B, T, hidden_dim)
        logits = self.fc_out(self.out_dropout(out))  # (B, T, vocab_size)
        return logits

    def step(
        self,
        prev_tokens: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Giải mã từng bước thời gian (dùng chung cho Greedy Search và Beam Search).

        Args:
            prev_tokens: Tensor token bước trước shape (B,) hoặc (B, 1).
            state: Tuple (h, c) hiện tại, mỗi tensor shape (1, B, hidden_dim).
            features: Tham số tùy chọn (không dùng trong Baseline, giữ đồng bộ với Attention).

        Returns:
            log_probs: Tensor log-xác suất shape (B, V).
            new_state: Tuple (h_new, c_new), mỗi tensor shape (1, B, hidden_dim).
        """
        if prev_tokens.dim() == 1:
            prev_tokens = prev_tokens.unsqueeze(1)  # (B, 1)
        emb = self.emb_dropout(self.embedding(prev_tokens))  # (B, 1, embed_dim)
        out, new_state = self.lstm(emb, state)  # out: (B, 1, hidden_dim)
        logits = self.fc_out(self.out_dropout(out.squeeze(1)))  # (B, vocab_size)
        log_probs = F.log_softmax(logits, dim=-1)  # (B, vocab_size)
        return log_probs, new_state

    @torch.no_grad()
    def generate_greedy(self, features: torch.Tensor, max_len: int = 20) -> torch.Tensor:
        """
        Sinh chuỗi chú thích bằng Greedy Search (dùng nội bộ để kiểm tra model).

        Args:
            features: Tensor đặc trưng ảnh shape (B, 2048).
            max_len: Số bước sinh từ tối đa.

        Returns:
            generated: Tensor token IDs shape (B, seq_len) (không gồm <start>).
        """
        was_training = self.training
        self.eval()

        batch_size = features.size(0)
        device = features.device
        state = self.init_state(features)

        cur_tokens = torch.full(
            (batch_size,), self.start_idx, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated_steps = []

        for _ in range(max_len):
            log_probs, state = self.step(cur_tokens, state, features=features)
            next_tokens = log_probs.argmax(dim=-1)  # (B,)
            next_tokens = torch.where(
                finished, torch.full_like(next_tokens, self.pad_idx), next_tokens
            )
            generated_steps.append(next_tokens)
            finished = finished | (next_tokens == self.end_idx)
            cur_tokens = next_tokens
            if finished.all():
                break

        if was_training:
            self.train()

        if not generated_steps:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)
        return torch.stack(generated_steps, dim=1)  # (B, seq_len)

    # ------------------------------------------------------------------
    # Adapter tương thích interface chuẩn src/inference.py & src/evaluate.py
    # (Giữ nguyên toàn bộ tên tầng trọng số để load lại checkpoint cũ ở Drive)
    # ------------------------------------------------------------------
    def init_decoder(
        self, visual: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], None]:
        """Khởi tạo decoder từ global features (B, 2048) -> ((h, c), None)."""
        return self.init_state(visual), None

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], None]:
        """1 bước giải mã cho inference.py: trả về raw logits (chưa log_softmax), state mới và alpha=None."""
        if prev_tokens.dim() == 1:
            prev_tokens = prev_tokens.unsqueeze(1)
        emb = self.emb_dropout(self.embedding(prev_tokens))
        out, new_state = self.lstm(emb, state)
        logits = self.fc_out(self.out_dropout(out.squeeze(1)))
        return logits, new_state, None

    @staticmethod
    def reorder_state(
        state: Tuple[torch.Tensor, torch.Tensor], index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sắp xếp lại trạng thái LSTM (1, B, hidden_dim) theo chiều batch dim=1 cho Beam Search."""
        idx = index.to(state[0].device)
        return state[0].index_select(1, idx), state[1].index_select(1, idx)


# Alias tương thích MODEL_REGISTRY trong src/inference.py
ShowAndTell = BaselineCNNLSTM

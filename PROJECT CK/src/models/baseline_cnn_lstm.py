"""
Model 1: Show & Tell Baseline (Vinyals et al., 2015) cho bài toán Image Captioning.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineCNNLSTM(nn.Module):
    input_type: str = "global"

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
        self.input_type = "global"
        self.pad_idx = pad_idx
        self.start_idx = start_idx
        self.end_idx = end_idx

        self.img_proj = nn.Linear(feature_dim, embed_dim)
        self.img_dropout = nn.Dropout(dropout)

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
        if features.dim() != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                f"Kỳ vọng features shape (B, {self.feature_dim}), nhận được {tuple(features.shape)}"
            )
        img_emb = self.img_dropout(self.img_proj(features)).unsqueeze(1)
        _, state = self.lstm(img_emb)
        return state

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        state = self.init_state(features)
        dec_inputs = captions[:, :-1]
        emb = self.emb_dropout(self.embedding(dec_inputs))
        out, _ = self.lstm(emb, state)
        logits = self.fc_out(self.out_dropout(out))
        return logits

    def step(
        self,
        prev_tokens: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if prev_tokens.dim() == 1:
            prev_tokens = prev_tokens.unsqueeze(1)
        emb = self.emb_dropout(self.embedding(prev_tokens))
        out, new_state = self.lstm(emb, state)
        logits = self.fc_out(self.out_dropout(out.squeeze(1)))
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, new_state

    @torch.no_grad()
    def generate_greedy(self, features: torch.Tensor, max_len: int = 20) -> torch.Tensor:
        was_training = self.training
        self.eval()

        batch_size = features.size(0)
        device = features.device
        state = self.init_state(features)

        cur_tokens = torch.full((batch_size,), self.start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated_steps = []

        for _ in range(max_len):
            log_probs, state = self.step(cur_tokens, state, features=features)
            next_tokens = log_probs.argmax(dim=-1)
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
        return torch.stack(generated_steps, dim=1)

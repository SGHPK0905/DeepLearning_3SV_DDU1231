"""
Model 2: Show, Attend & Tell (Xu et al., 2015) với Soft Bahdanau Attention.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.W_a = nn.Linear(encoder_dim, attention_dim)
        self.W_h = nn.Linear(decoder_dim, attention_dim)
        self.v = nn.Linear(attention_dim, 1)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor,
        proj_encoder: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        att_enc = proj_encoder if proj_encoder is not None else self.W_a(encoder_out)
        att_dec = self.W_h(decoder_hidden).unsqueeze(1)
        energy = self.v(torch.tanh(att_enc + att_dec)).squeeze(-1)
        alpha = F.softmax(energy, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1), encoder_out).squeeze(1)
        return context, alpha


class ShowAttendTell(nn.Module):
    input_type: str = "spatial"

    def __init__(
        self,
        vocab_size: int = 2538,
        feat_dim: int = 2048,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        dropout: float = 0.5,
        finetune_encoder: bool = False,
        pretrained_cnn: bool = True,
        pad_idx: int = 0,
        start_idx: int = 1,
        end_idx: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        self.finetune_encoder = finetune_encoder
        self.input_type = "image" if finetune_encoder else "spatial"
        self.pad_idx = pad_idx
        self.start_idx = start_idx
        self.end_idx = end_idx

        self.cnn_encoder: Optional[nn.Module] = None
        if self.finetune_encoder:
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained_cnn else None
            backbone = resnet50(weights=weights)
            # Chỉ mở khóa layer4 (block cuối), đóng băng conv1..layer3 cho Ablation A4
            self.cnn_encoder = nn.Sequential(*list(backbone.children())[:-2])
            for layer in list(self.cnn_encoder.children())[:-1]:
                for param in layer.parameters():
                    param.requires_grad = False

        self.enc_proj = nn.Linear(feat_dim, embed_dim)
        self.enc_dropout = nn.Dropout(dropout)

        self.init_h = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.init_c = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        self.attention = BahdanauAttention(embed_dim, hidden_dim, attention_dim)
        self.f_beta = nn.Linear(hidden_dim, 1)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm_cell = nn.LSTMCell(embed_dim + embed_dim, hidden_dim)
        self.out_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def train(self, mode: bool = True):
        super().train(mode)
        # Giữ thống kê BatchNorm của các tầng đóng băng (conv1..layer3) ở chế độ eval
        if mode and self.cnn_encoder is not None:
            for layer in list(self.cnn_encoder.children())[:-1]:
                layer.eval()
        return self

    def encode_visual(self, visual: torch.Tensor) -> torch.Tensor:
        if visual.dim() == 4:
            if self.cnn_encoder is None:
                raise RuntimeError(
                    "Nhận đầu vào ảnh 4D nhưng finetune_encoder=False. "
                    "Hãy truyền spatial features (B, 49, 2048)."
                )
            feat_map = self.cnn_encoder(visual)
            visual = feat_map.flatten(2).permute(0, 2, 1)

        if visual.dim() != 3 or visual.size(-1) != self.feat_dim:
            raise ValueError(
                f"Kỳ vọng visual shape (B, 49, {self.feat_dim}), nhận được {tuple(visual.shape)}"
            )
        return self.enc_dropout(self.enc_proj(visual))

    def init_decoder(
        self, visual: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        memory = self.encode_visual(visual)
        mean_enc = memory.mean(dim=1)
        h0 = self.init_h(mean_enc)
        c0 = self.init_c(mean_enc)
        return (h0, c0), memory

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        memory: torch.Tensor,
        proj_memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if prev_tokens.dim() == 2:
            prev_tokens = prev_tokens.squeeze(1)

        h_prev, c_prev = state
        context, alpha = self.attention(memory, h_prev, proj_encoder=proj_memory)
        beta = torch.sigmoid(self.f_beta(h_prev))
        gated_context = beta * context

        emb = self.emb_dropout(self.embedding(prev_tokens))
        lstm_input = torch.cat([emb, gated_context], dim=-1)
        h_new, c_new = self.lstm_cell(lstm_input, (h_prev, c_prev))

        logits = self.fc_out(self.out_dropout(h_new))
        return logits, (h_new, c_new), alpha

    def init_state(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        state, _ = self.init_decoder(features)
        return state

    def step(
        self,
        prev_tokens: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if features.dim() == 3 and features.size(-1) == self.embed_dim and self.feat_dim != self.embed_dim:
            memory = features
        else:
            memory = self.encode_visual(features)
        logits, new_state, alpha = self.decode_step(prev_tokens, state, memory)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, new_state, alpha

    def forward(
        self,
        visual: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        state, memory = self.init_decoder(visual)
        proj_memory = self.attention.W_a(memory)

        dec_inputs = captions[:, :-1]
        seq_len = dec_inputs.size(1)

        logits_list = []
        alphas_list = []
        for t in range(seq_len):
            logits_t, state, alpha_t = self.decode_step(
                dec_inputs[:, t], state, memory, proj_memory=proj_memory
            )
            logits_list.append(logits_t)
            alphas_list.append(alpha_t)

        logits = torch.stack(logits_list, dim=1)
        alphas = torch.stack(alphas_list, dim=1)
        return logits, alphas

    @torch.no_grad()
    def generate_greedy(
        self,
        features: torch.Tensor,
        max_len: int = 20,
        return_alphas: bool = False,
    ):
        was_training = self.training
        self.eval()

        batch_size = features.size(0)
        device = features.device
        state, memory = self.init_decoder(features)
        proj_memory = self.attention.W_a(memory)

        cur_tokens = torch.full((batch_size,), self.start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated_steps = []
        alpha_steps = []

        for _ in range(max_len):
            logits, state, alpha = self.decode_step(
                cur_tokens, state, memory, proj_memory=proj_memory
            )
            next_tokens = logits.argmax(dim=-1)
            next_tokens = torch.where(
                finished, torch.full_like(next_tokens, self.pad_idx), next_tokens
            )
            generated_steps.append(next_tokens)
            alpha_steps.append(alpha)
            finished = finished | (next_tokens == self.end_idx)
            cur_tokens = next_tokens
            if finished.all():
                break

        if was_training:
            self.train()

        tokens_out = (
            torch.stack(generated_steps, dim=1)
            if generated_steps
            else torch.empty((batch_size, 0), dtype=torch.long, device=device)
        )
        if return_alphas:
            alphas_out = (
                torch.stack(alpha_steps, dim=1)
                if alpha_steps
                else torch.empty((batch_size, 0, 49), dtype=torch.float32, device=device)
            )
            return tokens_out, alphas_out
        return tokens_out

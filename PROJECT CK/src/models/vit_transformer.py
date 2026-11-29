"""
Model 3 (Mở rộng — trả lời RQ2): ViT-B/16 Encoder + Transformer Decoder trên PyTorch.
Tuân thủ đầy đủ hợp đồng giao diện của src/inference.py và src/train.py:
  - input_type = "image"
  - forward(visual, captions, lengths) -> (B, T - 1, vocab_size)
  - init_decoder(visual) -> (state, memory)
  - decode_step(prev_tokens, state, memory) -> (logits, new_state, None)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ViT_B_16_Weights, vit_b_16

try:
    from src.config import Config
except ImportError:
    from config import Config


class ViTTransformerCaptioner(nn.Module):
    """Encoder ViT-Base/16 (196 patch tokens + CLS) + Transformer Decoder đa tầng."""

    input_type = "image"

    def __init__(
        self,
        vocab_size: int,
        d_model: int = Config.EMBED_DIM,
        nhead: int = 8,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = Config.DROPOUT,
        max_len: int = Config.MAX_CAPTION_LEN,
        pad_idx: int = 0,
        freeze_encoder: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.freeze_encoder = freeze_encoder

        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        # Tên thuộc tính `self.encoder` khớp với build_optimizer trong src/train.py
        self.encoder = vit_b_16(weights=weights)
        vit_hidden = self.encoder.hidden_dim  # 768

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.enc_proj = nn.Sequential(
            nn.Linear(vit_hidden, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = nn.Embedding(max_len + 8, d_model)
        self.embed_drop = nn.Dropout(dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Ảnh (B, 3, 224, 224) -> chuỗi 197 visual tokens (B, 197, d_model)."""
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self._extract_vit_tokens(images)
        else:
            feats = self._extract_vit_tokens(images)
        return self.enc_proj(feats)

    def _extract_vit_tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = self.encoder._process_input(images)  # (B, 196, 768)
        n = x.shape[0]
        cls_tok = self.encoder.class_token.expand(n, -1, -1)
        x = torch.cat([cls_tok, x], dim=1)  # (B, 197, 768)
        return self.encoder.encoder(x)

    def _embed_targets(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t = tokens.shape
        pos_ids = torch.arange(t, device=tokens.device).clamp(max=self.pos_embed.num_embeddings - 1)
        tok = self.tok_embed(tokens) * math.sqrt(self.d_model)
        pos = self.pos_embed(pos_ids).unsqueeze(0).expand(b, -1, -1)
        return self.embed_drop(tok + pos)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Huấn luyện Teacher Forcing: trả về logits (B, T - 1, vocab_size)."""
        memory = self.encode(images)
        tgt_tokens = captions[:, :-1]
        t = tgt_tokens.size(1)

        tgt = self._embed_targets(tgt_tokens)
        tgt_mask = self._causal_mask(t, images.device)
        tgt_pad_mask = tgt_tokens == self.pad_idx

        out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        return self.fc(self.dec_norm(out))

    def init_decoder(self, visual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        memory = self.encode(visual)
        empty_seq = torch.empty((visual.size(0), 0), dtype=torch.long, device=visual.device)
        return empty_seq, memory

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        state: torch.Tensor,
        memory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, None]:
        seq = torch.cat([state, prev_tokens.unsqueeze(1)], dim=1)
        t = seq.size(1)
        tgt = self._embed_targets(seq)
        tgt_mask = self._causal_mask(t, seq.device)
        out = self.decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)
        logits = self.fc(self.dec_norm(out[:, -1, :]))
        return logits, seq, None

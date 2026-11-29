"""
Model "tí hon" cài đúng INTERFACE trong src/inference.py — dùng để kiểm thử
metrics / inference / evaluate / app khi chưa có checkpoint thật.
Cũng là ví dụ tham khảo cho cách cài init_decoder() / decode_step() ở 3 model thật.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyShowAndTell(nn.Module):
    """Kiểu Model 1: global feature 2048-d → (h0, c0) → LSTMCell."""

    input_type = "global"

    def __init__(self, vocab_size: int, feat_dim: int = 2048, embed_dim: int = 32, hidden_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.init_h = nn.Linear(feat_dim, hidden_dim)
        self.init_c = nn.Linear(feat_dim, hidden_dim)
        self.cell = nn.LSTMCell(embed_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_decoder(self, visual):
        return (torch.tanh(self.init_h(visual)), torch.tanh(self.init_c(visual))), None

    def decode_step(self, prev_tokens, state, memory):
        h, c = self.cell(self.embed(prev_tokens), state)
        return self.fc(h), (h, c), None


class TinyShowAttendTell(nn.Module):
    """Kiểu Model 2: spatial feature (49, 2048) + Bahdanau attention → trả alpha (B, 49)."""

    input_type = "spatial"

    def __init__(self, vocab_size: int, feat_dim: int = 2048, embed_dim: int = 32, hidden_dim: int = 32, att_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.enc_att = nn.Linear(feat_dim, att_dim)
        self.dec_att = nn.Linear(hidden_dim, att_dim)
        self.full_att = nn.Linear(att_dim, 1)
        self.init_h = nn.Linear(feat_dim, hidden_dim)
        self.init_c = nn.Linear(feat_dim, hidden_dim)
        self.cell = nn.LSTMCell(embed_dim + feat_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_decoder(self, visual):
        mean = visual.mean(1)
        state = (torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean)))
        memory = {"feats": visual, "proj": self.enc_att(visual)}  # chiếu trước 1 lần
        return state, memory

    def decode_step(self, prev_tokens, state, memory):
        h, c = state
        e = self.full_att(torch.tanh(memory["proj"] + self.dec_att(h).unsqueeze(1))).squeeze(-1)
        alpha = F.softmax(e, dim=1)  # (B, 49)
        context = (memory["feats"] * alpha.unsqueeze(-1)).sum(1)
        h, c = self.cell(torch.cat([self.embed(prev_tokens), context], -1), (h, c))
        return self.fc(h), (h, c), alpha


class TinyImageTransformer(nn.Module):
    """Kiểu Model 3: nhận ảnh (B,3,224,224); state = chuỗi token đã sinh (B, t)."""

    input_type = "image"

    def __init__(self, vocab_size: int, d_model: int = 32):
        super().__init__()
        self.patch = nn.Conv2d(3, d_model, kernel_size=32, stride=32)  # 7x7 patch
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 64, d_model))
        layer = nn.TransformerDecoderLayer(d_model, nhead=2, dim_feedforward=64, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=1)
        self.fc = nn.Linear(d_model, vocab_size)

    def init_decoder(self, visual):
        mem = self.patch(visual).flatten(2).transpose(1, 2)  # (B, 49, d)
        empty = torch.zeros(visual.size(0), 0, dtype=torch.long, device=visual.device)
        return empty, mem

    def decode_step(self, prev_tokens, state, memory):
        seq = torch.cat([state, prev_tokens.unsqueeze(1)], dim=1)  # (B, t+1)
        t = seq.size(1)
        x = self.embed(seq) + self.pos[:, :t]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=seq.device), diagonal=1)
        out = self.decoder(x, memory, tgt_mask=mask)
        return self.fc(out[:, -1]), seq, None

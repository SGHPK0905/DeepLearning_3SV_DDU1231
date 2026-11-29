"""
Suy luận (sinh caption) dùng CHUNG cho cả 3 model: Greedy Search (k=1) và Beam Search (k=3, 5, 7),
có chặn lặp n-gram (`no_repeat_ngram_size=3`) và trả về trọng số Attention để vẽ heatmap.

======================================================================================
INTERFACE CHUNG MÀ MỌI MODEL CẦN CÀI (Baseline / Attention / ViT)
======================================================================================
    class MyCaptioner(nn.Module):
        input_type = "global"   # "global" (B,2048) | "spatial" (B,49,2048) | "image" (B,3,224,224)

        def forward(self, visual, captions, lengths): ...      # dùng khi train (teacher forcing)

        def init_decoder(self, visual):
            '''Mã hóa ảnh 1 lần trước khi giải mã.
            Trả về (state, memory):
                state  : trạng thái decoder ban đầu (Tensor / tuple / dict Tensor, CHIỀU 0 = batch)
                memory : thông tin ảnh dùng lại ở mọi bước (vd spatial feature đã chiếu, hoặc
                         encoder output của ViT); có thể là None. Chiều 0 = batch.'''

        def decode_step(self, prev_tokens, state, memory):
            '''1 bước giải mã.
                prev_tokens : LongTensor (B,) — token vừa sinh ở bước trước (bước đầu là <start>)
            Trả về (logits, new_state, alpha):
                logits : (B, vocab_size) — CHƯA softmax
                alpha  : (B, 49) trọng số attention (Model 2) hoặc None (Model 1, 3 nếu không dùng)'''

        # (tuỳ chọn) nếu state có chiều batch KHÔNG nằm ở dim 0 (vd h,c của nn.LSTM là (layers,B,H)):
        def reorder_state(self, state, index): ...

    Gợi ý:
      - Model 1/2: dùng nn.LSTMCell → state = (h, c) mỗi cái (B, 512) → không cần reorder_state.
      - Model 3 (Transformer): state = chuỗi token đã sinh (B, t); decode_step nối prev_tokens vào
        rồi chạy decoder trên cả chuỗi, trả logits của vị trí cuối.

Checkpoint nên lưu dạng dict để `load_captioning_model` tự dựng lại model:
    torch.save({
        "model_class": "src.models.attention_model.ShowAttendTell",  # đường dẫn import đầy đủ
        "model_kwargs": {...},           # tham số __init__
        "model_state_dict": model.state_dict(),
        "input_type": "spatial",         # global | spatial | image
        "epoch": ep, "val_loss": vl, "seed": 42,
    }, "checkpoints/attention_s42.pt")
======================================================================================
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.config import Config
except ImportError:  # chạy trực tiếp trong thư mục src/
    from config import Config

VALID_INPUT_TYPES = ("global", "spatial", "image")

# Tên rút gọn → class mặc định (chỉ dùng khi checkpoint KHÔNG lưu "model_class")
MODEL_REGISTRY = {
    "baseline": "src.models.baseline_cnn_lstm.ShowAndTell",
    "attention": "src.models.attention_model.ShowAttendTell",
    "vit": "src.models.vit_transformer.ViTTransformerCaptioner",
}
DEFAULT_INPUT_TYPE = {"baseline": "global", "attention": "spatial", "vit": "image"}


# --------------------------------------------------------------------------------------
# Kết quả giải mã
# --------------------------------------------------------------------------------------
@dataclass
class DecodeResult:
    tokens: List[int]                       # các token sinh ra (không gồm <start>, không gồm <end>)
    caption: str                            # câu tiếng Anh
    words: List[str] = field(default_factory=list)
    score: float = 0.0                      # tổng log-prob (đã chuẩn hóa độ dài với beam)
    alphas: Optional[torch.Tensor] = None   # (T, L) attention cho từng từ (nếu model trả alpha)


def special_ids(vocab) -> Dict[str, int]:
    return {
        "pad": vocab.stoi[Config.PAD_TOKEN],
        "start": vocab.stoi[Config.START_TOKEN],
        "end": vocab.stoi[Config.END_TOKEN],
        "unk": vocab.stoi[Config.UNK_TOKEN],
    }


def tokens_to_words(token_ids: Sequence[int], vocab) -> List[str]:
    ids = special_ids(vocab)
    words = []
    for t in token_ids:
        t = int(t)
        if t == ids["end"]:
            break
        if t in (ids["start"], ids["pad"]):
            continue
        words.append(vocab.itos[t])
    return words


# --------------------------------------------------------------------------------------
# Tiện ích cho cấu trúc state lồng nhau (Tensor / tuple / list / dict)
# --------------------------------------------------------------------------------------
def _index_select(obj: Any, index: torch.Tensor) -> Any:
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj.index_select(0, index.to(obj.device))
    if isinstance(obj, tuple):
        return tuple(_index_select(o, index) for o in obj)
    if isinstance(obj, list):
        return [_index_select(o, index) for o in obj]
    if isinstance(obj, dict):
        return {k: _index_select(v, index) for k, v in obj.items()}
    return obj  # số / chuỗi: giữ nguyên


def _reorder(model: nn.Module, state: Any, index: torch.Tensor) -> Any:
    if hasattr(model, "reorder_state"):
        return model.reorder_state(state, index)
    return _index_select(state, index)


def _banned_ngram_tokens(seq: Sequence[int], n: int) -> List[int]:
    """Token bị cấm ở bước kế tiếp để KHÔNG lặp lại n-gram đã xuất hiện trong seq."""
    if n <= 0 or len(seq) < n - 1:
        return []
    if n == 1:
        return list(set(seq))
    prefix = tuple(seq[len(seq) - (n - 1):])
    banned = []
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n - 1]) == prefix:
            banned.append(seq[i + n - 1])
    return banned


def _apply_constraints(
    log_probs: torch.Tensor,
    histories: Sequence[Sequence[int]],
    ids: Dict[str, int],
    step: int,
    no_repeat_ngram_size: int,
    min_len: int,
    ban_unk: bool,
) -> torch.Tensor:
    log_probs[:, ids["pad"]] = -float("inf")
    log_probs[:, ids["start"]] = -float("inf")
    if ban_unk:
        log_probs[:, ids["unk"]] = -float("inf")
    if step < min_len:
        log_probs[:, ids["end"]] = -float("inf")
    if no_repeat_ngram_size > 0:
        for b, hist in enumerate(histories):
            banned = _banned_ngram_tokens(hist, no_repeat_ngram_size)
            if banned:
                log_probs[b, banned] = -float("inf")
    return log_probs


def check_model_interface(model: nn.Module) -> None:
    missing = [m for m in ("init_decoder", "decode_step") if not hasattr(model, m)]
    if missing:
        raise AttributeError(
            f"Model {type(model).__name__} thiếu hàm {missing}. Xem phần INTERFACE ở đầu src/inference.py."
        )


# --------------------------------------------------------------------------------------
# Greedy Search (k = 1) — chạy được theo batch
# --------------------------------------------------------------------------------------
@torch.no_grad()
def greedy_decode(
    model: nn.Module,
    visual: torch.Tensor,
    vocab,
    max_len: int = Config.MAX_CAPTION_LEN,
    no_repeat_ngram_size: int = 3,
    min_len: int = 1,
    ban_unk: bool = False,
) -> List[DecodeResult]:
    check_model_interface(model)
    ids = special_ids(vocab)
    B = visual.size(0)
    device = visual.device

    state, memory = model.init_decoder(visual)
    prev = torch.full((B,), ids["start"], dtype=torch.long, device=device)
    histories: List[List[int]] = [[] for _ in range(B)]
    scores = torch.zeros(B, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    alpha_steps: List[Optional[torch.Tensor]] = []

    for step in range(max_len):
        logits, state, alpha = model.decode_step(prev, state, memory)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        log_probs = _apply_constraints(log_probs, histories, ids, step, no_repeat_ngram_size, min_len, ban_unk)
        best_lp, next_tok = log_probs.max(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, ids["end"]), next_tok)
        scores = scores + torch.where(finished, torch.zeros_like(best_lp), best_lp)
        alpha_steps.append(alpha.detach().float().cpu() if alpha is not None else None)
        for b in range(B):
            if not finished[b] and next_tok[b].item() != ids["end"]:
                histories[b].append(int(next_tok[b].item()))
        finished |= next_tok == ids["end"]
        prev = next_tok
        if bool(finished.all()):
            break

    results = []
    for b in range(B):
        toks = histories[b]
        words = [vocab.itos[t] for t in toks]
        alphas = None
        if alpha_steps and alpha_steps[0] is not None:
            # lấy attention của các bước sinh ra từ thật (len(toks) bước đầu)
            alphas = torch.stack([a[b] for a in alpha_steps[: len(toks)]], 0) if toks else None
        results.append(DecodeResult(toks, " ".join(words), words, float(scores[b].item()), alphas))
    return results


# --------------------------------------------------------------------------------------
# Beam Search (k >= 1) — 1 ảnh mỗi lần (k beam xếp theo chiều batch)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def beam_search(
    model: nn.Module,
    visual: torch.Tensor,
    vocab,
    beam_size: int = 3,
    max_len: int = Config.MAX_CAPTION_LEN,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    min_len: int = 1,
    ban_unk: bool = False,
) -> DecodeResult:
    """
    Beam Search chuẩn cho 1 ảnh (visual có batch = 1).
    Điểm xếp hạng câu hoàn chỉnh = tổng log-prob / (số token sinh ra) ** length_penalty
    (length_penalty = 0 → không chuẩn hóa; 1.0 → trung bình log-prob mỗi token).
    """
    check_model_interface(model)
    if visual.size(0) != 1:
        raise ValueError("beam_search xử lý 1 ảnh mỗi lần (visual.shape[0] phải = 1).")
    ids = special_ids(vocab)
    device = visual.device
    k = beam_size

    state, memory = model.init_decoder(visual)
    memory_k = _index_select(memory, torch.zeros(k, dtype=torch.long, device=device))

    # Bắt đầu với 1 giả thuyết duy nhất để tránh k beam trùng nhau ở bước 0
    live_tokens: List[List[int]] = [[]]
    live_scores = torch.zeros(1, device=device)
    live_alphas: Optional[torch.Tensor] = None  # (n_live, t, L)
    prev = torch.full((1,), ids["start"], dtype=torch.long, device=device)
    finished: List[Tuple[float, List[int], Optional[torch.Tensor], float]] = []

    def norm_score(raw: float, length: int) -> float:
        return raw / (max(length, 1) ** length_penalty) if length_penalty else raw

    for step in range(max_len):
        n_live = len(live_tokens)
        mem = _index_select(memory_k, torch.arange(n_live, device=device))
        logits, new_state, alpha = model.decode_step(prev, state, mem)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        log_probs = _apply_constraints(log_probs, live_tokens, ids, step, no_repeat_ngram_size, min_len, ban_unk)

        V = log_probs.size(-1)
        cand = (live_scores.unsqueeze(1) + log_probs).view(-1)
        n_cand = min(2 * k, cand.numel())
        top_scores, top_idx = cand.topk(n_cand)

        next_tokens, next_scores, parents = [], [], []
        for s, idx in zip(top_scores.tolist(), top_idx.tolist()):
            if s == -float("inf"):
                break
            parent, tok = divmod(idx, V)
            if tok == ids["end"]:
                hyp = live_tokens[parent]
                alp = live_alphas[parent] if live_alphas is not None else None
                finished.append((norm_score(s, len(hyp) + 1), hyp, alp, s))
            else:
                next_tokens.append(live_tokens[parent] + [tok])
                next_scores.append(s)
                parents.append(parent)
            if len(next_tokens) == k:
                break

        # Dừng sớm: đủ k câu hoàn chỉnh, hoặc không còn giả thuyết sống
        if len(finished) >= k or not next_tokens:
            break

        parent_idx = torch.tensor(parents, dtype=torch.long, device=device)
        state = _reorder(model, new_state, parent_idx)
        if alpha is not None:
            a = alpha.detach().float().cpu()[parents].unsqueeze(1)  # (n, 1, L)
            live_alphas = a if live_alphas is None else torch.cat([live_alphas[parents], a], dim=1)
        live_tokens = next_tokens
        live_scores = torch.tensor(next_scores, device=device)
        prev = torch.tensor([t[-1] for t in next_tokens], dtype=torch.long, device=device)

    if not finished:  # chạm max_len mà chưa có <end>: lấy các giả thuyết đang sống
        for i, toks in enumerate(live_tokens):
            alp = live_alphas[i] if live_alphas is not None else None
            raw = float(live_scores[i].item())
            finished.append((norm_score(raw, len(toks)), toks, alp, raw))

    best_norm, best_toks, best_alpha, _ = max(finished, key=lambda x: x[0])
    words = [vocab.itos[t] for t in best_toks]
    return DecodeResult(best_toks, " ".join(words), words, float(best_norm), best_alpha)


def generate_caption(
    model: nn.Module,
    visual: torch.Tensor,
    vocab,
    beam_size: int = Config.DEFAULT_BEAM_SIZE,
    max_len: int = Config.MAX_CAPTION_LEN,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    ban_unk: bool = False,
) -> DecodeResult:
    """Sinh caption cho 1 ảnh: k=1 → Greedy, k>1 → Beam Search."""
    if visual.dim() in (1, 2) and getattr(model, "input_type", None) in ("global", "spatial"):
        # cho phép truyền (2048,) hoặc (49, 2048)
        if (model.input_type == "global" and visual.dim() == 1) or (
            model.input_type == "spatial" and visual.dim() == 2
        ):
            visual = visual.unsqueeze(0)
    if visual.dim() == 3 and getattr(model, "input_type", None) == "image":
        visual = visual.unsqueeze(0)
    if beam_size <= 1:
        return greedy_decode(model, visual, vocab, max_len, no_repeat_ngram_size, ban_unk=ban_unk)[0]
    return beam_search(model, visual, vocab, beam_size, max_len, no_repeat_ngram_size, length_penalty, ban_unk=ban_unk)


# --------------------------------------------------------------------------------------
# Nạp model từ checkpoint
# --------------------------------------------------------------------------------------
def _import_class(path: str):
    module_name, cls_name = path.rsplit(".", 1)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        # thử bỏ tiền tố "src." khi chạy trong thư mục src/
        if module_name.startswith("src."):
            module = importlib.import_module(module_name[4:])
        else:
            raise
    return getattr(module, cls_name)


def load_captioning_model(checkpoint_path: str, device: Optional[torch.device] = None) -> Tuple[nn.Module, Dict]:
    """
    Nạp model từ checkpoint của nhóm. Hỗ trợ:
      1) dict có "model_class" (đường dẫn import) + "model_kwargs" + "model_state_dict" (khuyến nghị)
      2) dict có "model_name" ∈ {baseline, attention, vit} (tra MODEL_REGISTRY)
      3) cả object nn.Module được torch.save(model)
    Lưu ý: chỉ nạp checkpoint do nhóm tự tạo (torch.load với weights_only=False có thể chạy code).
    Trả về (model.eval(), meta).
    """
    device = device or Config.DEVICE
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    meta: Dict[str, Any] = {"checkpoint": checkpoint_path}
    if isinstance(ckpt, nn.Module):
        model = ckpt
        meta["model_class"] = f"{type(model).__module__}.{type(model).__name__}"
    elif isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if state_dict is None:
            raise KeyError("Checkpoint thiếu 'model_state_dict'.")
        cls_path = ckpt.get("model_class")
        name = ckpt.get("model_name")
        if cls_path is None:
            if name not in MODEL_REGISTRY:
                raise KeyError(
                    "Checkpoint cần 'model_class' (vd 'src.models.attention_model.ShowAttendTell') "
                    f"hoặc 'model_name' thuộc {list(MODEL_REGISTRY)}."
                )
            cls_path = MODEL_REGISTRY[name]
        cls = _import_class(cls_path)
        model_kwargs = ckpt.get("model_kwargs")
        if model_kwargs is None:
            model_kwargs = ckpt.get("config", {})
        model = cls(**model_kwargs)
        model.load_state_dict(state_dict)
        meta.update({k: v for k, v in ckpt.items() if k not in ("model_state_dict", "state_dict", "optimizer_state_dict")})
        meta["model_class"] = cls_path
        if "input_type" in ckpt and not hasattr(model, "input_type"):
            model.input_type = ckpt["input_type"]
        if not hasattr(model, "input_type") and name in DEFAULT_INPUT_TYPE:
            model.input_type = DEFAULT_INPUT_TYPE[name]
    else:
        raise TypeError(f"Định dạng checkpoint không hỗ trợ: {type(ckpt)}")

    input_type = getattr(model, "input_type", None)
    if input_type not in VALID_INPUT_TYPES:
        raise ValueError(
            f"model.input_type = {input_type!r}; cần một trong {VALID_INPUT_TYPES} (khai báo trong class hoặc checkpoint)."
        )
    check_model_interface(model)
    meta["input_type"] = input_type
    meta.setdefault("model_name", type(model).__name__)
    return model.to(device).eval(), meta


# --------------------------------------------------------------------------------------
# Encoder ResNet-50 cho ảnh mới (Demo / đo latency end-to-end) — giống hệt extract_features.py
# --------------------------------------------------------------------------------------
class ResNet50FeatureEncoder(nn.Module):
    """Ảnh (B,3,224,224) → global (B,2048) & spatial (B,49,2048). Ép qua float16 như feature cache."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.conv = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fmap = self.conv(images)
        global_feat = self.pool(fmap).flatten(1).half().float()
        spatial_feat = fmap.flatten(2).permute(0, 2, 1).half().float()
        return global_feat, spatial_feat


def prepare_visual_from_image(image, input_type: str, encoder: Optional[ResNet50FeatureEncoder], device) -> torch.Tensor:
    """PIL.Image → tensor đầu vào phù hợp với input_type của model (batch = 1)."""
    try:
        from src.dataset import get_image_transforms
    except ImportError:
        from dataset import get_image_transforms

    x = get_image_transforms(is_train=False)(image.convert("RGB")).unsqueeze(0).to(device)
    if input_type == "image":
        return x
    if encoder is None:
        raise ValueError("Cần ResNet50FeatureEncoder cho model dùng global/spatial feature.")
    g, s = encoder(x)
    return g if input_type == "global" else s


def caption_image(
    model: nn.Module,
    image,
    vocab,
    encoder: Optional[ResNet50FeatureEncoder] = None,
    beam_size: int = Config.DEFAULT_BEAM_SIZE,
    no_repeat_ngram_size: int = 3,
    device: Optional[torch.device] = None,
) -> DecodeResult:
    """Tiện ích end-to-end cho Demo: PIL.Image → DecodeResult."""
    device = device or next(model.parameters()).device
    visual = prepare_visual_from_image(image, model.input_type, encoder, device)
    return generate_caption(model, visual, vocab, beam_size=beam_size, no_repeat_ngram_size=no_repeat_ngram_size)


def main():
    import argparse
    from PIL import Image

    try:
        from src.dataset import load_vocab
    except ImportError:
        from dataset import load_vocab

    p = argparse.ArgumentParser(description="Sinh caption cho 1 ảnh")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--beam_size", type=int, default=Config.DEFAULT_BEAM_SIZE)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    args = p.parse_args()

    device = Config.DEVICE
    vocab = load_vocab()
    model, meta = load_captioning_model(args.checkpoint, device)
    encoder = ResNet50FeatureEncoder().to(device) if meta["input_type"] != "image" else None
    res = caption_image(model, Image.open(args.image), vocab, encoder, args.beam_size, args.no_repeat_ngram_size, device)
    print(f"[k={args.beam_size}] {res.caption}  (score={res.score:.3f})")


if __name__ == "__main__":
    main()

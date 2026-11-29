"""
Kiểm thử Model 3 (ViTTransformerCaptioner): forward, Greedy/Beam Search và checkpoint round-trip.
Dùng pretrained=False để chạy offline siêu nhanh mà không cần tải trọng số 330MB khi test.
"""

import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eda_preprocess import Vocabulary  # noqa: E402
from src.inference import generate_caption, load_captioning_model  # noqa: E402
from src.models.vit_transformer import ViTTransformerCaptioner  # noqa: E402


def _make_vocab():
    v = Vocabulary(freq_threshold=1)
    v.build_vocabulary(["a dog runs on grass", "the cat sits on mat"])
    return v


def test_vit_transformer_forward_and_decoding():
    torch.manual_seed(42)
    vocab = _make_vocab()
    V = len(vocab)

    kwargs = {
        "vocab_size": V,
        "d_model": 64,
        "nhead": 4,
        "num_decoder_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.1,
        "max_len": 20,
        "freeze_encoder": True,
        "pretrained": False,
    }
    model = ViTTransformerCaptioner(**kwargs).eval()

    imgs = torch.randn(2, 3, 224, 224)
    caps = torch.randint(4, V, (2, 7))
    caps[:, 0] = vocab.stoi["<start>"]
    caps[:, -1] = vocab.stoi["<end>"]
    logits = model(imgs, caps)
    assert logits.shape == (2, 6, V), logits.shape

    for k in (1, 3):
        res = generate_caption(model, imgs[:1], vocab, beam_size=k, max_len=8)
        assert 1 <= len(res.tokens) <= 8
        assert res.alphas is None

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = os.path.join(tmp, "vit_test.pt")
        torch.save({
            "model_class": "src.models.vit_transformer.ViTTransformerCaptioner",
            "model_kwargs": kwargs,
            "model_state_dict": model.state_dict(),
            "input_type": "image",
            "seed": 42,
        }, ckpt_path)
        loaded, meta = load_captioning_model(ckpt_path, torch.device("cpu"))
        assert meta["input_type"] == "image"
        res2 = generate_caption(loaded, imgs[:1], vocab, beam_size=3, max_len=8)
        assert res2.tokens == generate_caption(model, imgs[:1], vocab, beam_size=3, max_len=8).tokens


if __name__ == "__main__":
    test_vit_transformer_forward_and_decoding()
    print("OK  test_vit_transformer_forward_and_decoding")

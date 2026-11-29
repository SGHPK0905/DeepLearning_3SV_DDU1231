"""
Kiểm thử metrics.py + inference.py (không cần GPU, không cần checkpoint thật).
Chạy:  python -m pytest tests -q      hoặc      python tests/test_eval_pipeline.py
"""

import os
import sys
import tempfile

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from src.eda_preprocess import Vocabulary  # noqa: E402
from src.inference import (  # noqa: E402
    _banned_ngram_tokens,
    beam_search,
    generate_caption,
    greedy_decode,
    load_captioning_model,
)
from src.metrics import compute_metrics, normalize_caption  # noqa: E402
from dummy_models import TinyImageTransformer, TinyShowAndTell, TinyShowAttendTell  # noqa: E402


class _FakeWordnet:
    """Thay WordNet khi máy chưa tải dữ liệu nltk (chỉ để test đường code METEOR)."""

    def synsets(self, *args, **kwargs):
        return []


def make_vocab(words=("a", "dog", "runs", "on", "grass", "cat", "sits", "the", "x1", "x2", "x3", "x4", "x5")):
    v = Vocabulary(freq_threshold=1)
    v.build_vocabulary([" ".join(words)])
    return v


# ------------------------------------------------------------------ metrics
def test_metrics_perfect_and_multi_ref():
    refs = {"a.jpg": ["a dog runs on the grass", "a brown dog runs"], "b.jpg": ["a cat sits on a mat", "the cat sits"]}
    perfect = {"a.jpg": "a dog runs on the grass", "b.jpg": "a cat sits on a mat"}
    s = compute_metrics(perfect, refs, meteor_backend="nltk", wordnet=_FakeWordnet())
    assert s["BLEU-1"] > 0.99 and s["BLEU-4"] > 0.99 and s["ROUGE-L"] > 0.99
    assert s["num_images"] == 2 and s["avg_refs_per_image"] == 2
    bad = {"a.jpg": "people walk in the city", "b.jpg": "a man rides a bike"}
    s2 = compute_metrics(bad, refs, meteor_backend="nltk", wordnet=_FakeWordnet())
    assert s2["CIDEr"] < s["CIDEr"] and s2["BLEU-4"] < 0.01


def test_metrics_rejects_non_dict_and_missing_refs():
    refs = {"a.jpg": ["a dog"]}
    for bad in ([("a.jpg", "a dog")], {"z.jpg": "a dog"}):
        try:
            compute_metrics(bad, refs, meteor_backend="none")
        except (TypeError, KeyError):
            continue
        raise AssertionError("phải báo lỗi")


def test_normalize_caption():
    assert normalize_caption("<start> A Dog, runs! <end> <pad>") == "a dog runs"


# ------------------------------------------------------------------ decoding
class OracleModel(nn.Module):
    """Bảng chuyển xác suất cố định: greedy chọn sai nhánh, beam phải tìm ra câu tốt hơn."""

    input_type = "global"

    def __init__(self, vocab):
        super().__init__()
        V = len(vocab)
        s = vocab.stoi
        P = torch.full((V, V), 1e-9)
        P[s["<start>"], s["a"]] = 0.55
        P[s["<start>"], s["the"]] = 0.45
        for w in ("x1", "x2", "x3", "x4", "x5"):
            P[s["a"], s[w]] = 0.2
            P[s[w], s["<end>"]] = 0.99
        P[s["the"], s["cat"]] = 0.95
        P[s["cat"], s["<end>"]] = 0.99
        P[s["<end>"], s["<end>"]] = 1.0
        self.register_buffer("logP", P.log())
        self.dummy = nn.Parameter(torch.zeros(1))

    def init_decoder(self, visual):
        return torch.zeros(visual.size(0), dtype=torch.long), None

    def decode_step(self, prev_tokens, state, memory):
        return self.logP[prev_tokens], prev_tokens, None


def test_beam_beats_greedy():
    vocab = make_vocab()
    m = OracleModel(vocab).eval()
    x = torch.zeros(1, 2048)
    g = greedy_decode(m, x, vocab, no_repeat_ngram_size=0)[0]
    b = beam_search(m, x, vocab, beam_size=3, no_repeat_ngram_size=0)
    assert g.words[0] == "a" and len(g.words) == 2
    assert b.caption == "the cat", b.caption


def test_banned_ngrams():
    assert _banned_ngram_tokens([5, 6, 7, 5, 6], 3) == [7]
    assert _banned_ngram_tokens([5, 6], 3) == []


class RepeatModel(nn.Module):
    """Luôn muốn sinh 'a dog a dog a dog ...' → no_repeat_ngram_size=3 phải chặn."""

    input_type = "global"

    def __init__(self, vocab):
        super().__init__()
        self.s = vocab.stoi
        self.V = len(vocab)
        self.dummy = nn.Parameter(torch.zeros(1))

    def init_decoder(self, visual):
        return torch.zeros(visual.size(0), dtype=torch.long), None

    def decode_step(self, prev_tokens, state, memory):
        logits = torch.zeros(prev_tokens.size(0), self.V)
        for i, t in enumerate(prev_tokens.tolist()):
            nxt = self.s["dog"] if t == self.s["a"] else self.s["a"]
            logits[i, nxt] = 10.0
            logits[i, self.s["<end>"]] = 1.0
        return logits, state, None


def _has_repeated_trigram(words):
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return len(tri) != len(set(tri))


def test_no_repeat_ngram():
    vocab = make_vocab()
    m = RepeatModel(vocab)
    x = torch.zeros(1, 2048)
    free = greedy_decode(m, x, vocab, max_len=12, no_repeat_ngram_size=0)[0]
    assert _has_repeated_trigram(free.words)
    for k in (1, 3, 5, 7):
        r = generate_caption(m, x, vocab, beam_size=k, max_len=12, no_repeat_ngram_size=3)
        assert not _has_repeated_trigram(r.words), (k, r.words)


def test_three_model_types_all_beams():
    torch.manual_seed(0)
    vocab = make_vocab()
    V = len(vocab)
    cases = [
        (TinyShowAndTell(V), torch.randn(1, 2048)),
        (TinyShowAttendTell(V), torch.randn(1, 49, 2048)),
        (TinyImageTransformer(V), torch.randn(1, 3, 224, 224)),
    ]
    for model, x in cases:
        model.eval()
        for k in (1, 3, 5, 7):
            r = generate_caption(model, x, vocab, beam_size=k, max_len=10)
            assert 1 <= len(r.tokens) <= 10
            if isinstance(model, TinyShowAttendTell):
                assert r.alphas is not None and r.alphas.shape == (len(r.tokens), 49)
                assert torch.allclose(r.alphas.sum(-1), torch.ones(len(r.tokens)), atol=1e-4)
            else:
                assert r.alphas is None
    # greedy theo batch == greedy từng ảnh
    m = TinyShowAttendTell(V).eval()
    xb = torch.randn(4, 49, 2048)
    batch = greedy_decode(m, xb, vocab, max_len=10)
    single = [greedy_decode(m, xb[i:i + 1], vocab, max_len=10)[0] for i in range(4)]
    assert [b.tokens for b in batch] == [s.tokens for s in single]


def test_checkpoint_roundtrip():
    vocab = make_vocab()
    m = TinyShowAttendTell(len(vocab)).eval()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.pt")
        torch.save({
            "model_class": "dummy_models.TinyShowAttendTell",
            "model_kwargs": {"vocab_size": len(vocab)},
            "model_state_dict": m.state_dict(),
            "seed": 42,
        }, path)
        m2, meta = load_captioning_model(path, torch.device("cpu"))
    x = torch.randn(1, 49, 2048)
    assert meta["input_type"] == "spatial" and meta["seed"] == 42
    assert generate_caption(m, x, vocab, 3).tokens == generate_caption(m2, x, vocab, 3).tokens


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("OK ", name)

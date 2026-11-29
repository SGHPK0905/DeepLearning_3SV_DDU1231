"""
Bộ độ đo MULTI-REFERENCE cho Image Captioning: BLEU-1..4, METEOR, ROUGE-L, CIDEr(-D).

Nguyên tắc multi-reference (đúng chuẩn COCO-caption):
    - Mỗi ảnh chỉ có ĐÚNG 1 câu dự đoán (predict 1 lần).
    - Câu dự đoán đó được so với TẤT CẢ câu ground-truth của ảnh (thường 5 câu, có ảnh chỉ 4 câu).
    - KHÔNG nhân bản câu dự đoán thành 5 cặp (pred, ref) rồi chấm riêng từng cặp.

Cài đặt BLEU / ROUGE-L / CIDEr-D là bản port thuần Python của `pycocoevalcap`
(Chen et al., 2015 — Microsoft COCO Captions), cho kết quả trùng khớp với thư viện gốc
nhưng không cần Java. METEOR có 2 backend:
    - "coco": METEOR 1.5 chính thức (Java, qua `pycocoevalcap`) → dùng để so sánh với bài báo.
    - "nltk": `nltk.translate.meteor_score` (thuần Python, cần `wordnet`) → giá trị KHÁC bản Java.
    - "auto": dùng "coco" nếu có Java + pycocoevalcap, ngược lại dùng "nltk".
Backend thực tế luôn được ghi vào kết quả (`meteor_backend`) để báo cáo nhất quán.

Ví dụ:
    >>> preds = {"img1.jpg": "a dog runs on the grass"}
    >>> refs = {"img1.jpg": ["a dog is running on grass", "a brown dog runs outside"]}
    >>> scores = compute_metrics(preds, refs, meteor_backend="nltk")
"""

from __future__ import annotations

import math
import re
import shutil
import warnings
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SPECIAL_TOKENS = {"<pad>", "<start>", "<end>", "<unk>"}
METRIC_KEYS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]


# --------------------------------------------------------------------------------------
# Chuẩn hóa văn bản (khớp với clean_english_caption trong eda_preprocess.py)
# --------------------------------------------------------------------------------------
def normalize_caption(text: str, drop_unk: bool = False) -> str:
    """Lowercase, bỏ dấu câu, bỏ token đặc biệt <start>/<end>/<pad> (và <unk> nếu drop_unk)."""
    tokens = str(text).lower().strip().split()
    drop = {"<pad>", "<start>", "<end>"} | ({"<unk>"} if drop_unk else set())
    tokens = [t for t in tokens if t not in drop]
    text = " ".join(tokens)
    # Giữ nguyên <unk> (nếu còn) như 1 token, xóa dấu câu ở phần còn lại
    parts = []
    for tok in text.split():
        if tok == "<unk>":
            parts.append(tok)
        else:
            tok = re.sub(r"[^a-z0-9\s]", " ", tok)
            parts.extend(tok.split())
    return " ".join(parts)


def build_references(df, image_col: str = "image", caption_col: str = "caption") -> Dict[str, List[str]]:
    """Gom các caption ground-truth theo từng ảnh từ DataFrame (vd: data/processed/test.csv)."""
    refs: Dict[str, List[str]] = defaultdict(list)
    for img, cap in zip(df[image_col].astype(str), df[caption_col].astype(str)):
        refs[img].append(cap)
    return dict(refs)


def _validate_inputs(
    predictions: Mapping[str, str], references: Mapping[str, Sequence[str]]
) -> Tuple[List[str], List[str], List[List[str]]]:
    if not isinstance(predictions, Mapping):
        raise TypeError(
            "predictions phải là dict {image_id: caption} — mỗi ảnh đúng 1 câu dự đoán (multi-reference)."
        )
    if len(predictions) == 0:
        raise ValueError("predictions rỗng.")
    missing = [k for k in predictions if k not in references]
    if missing:
        raise KeyError(f"{len(missing)} ảnh trong predictions không có ground-truth, vd: {missing[:3]}")
    ids = sorted(predictions.keys())
    hyps = [normalize_caption(predictions[i]) for i in ids]
    refs = []
    for i in ids:
        r = [normalize_caption(x) for x in references[i]]
        r = [x for x in r if x]
        if not r:
            raise ValueError(f"Ảnh {i} không có caption ground-truth hợp lệ.")
        refs.append(r)
    return ids, hyps, refs


def _ngrams(words: Sequence[str], n: int) -> Counter:
    counts: Counter = Counter()
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            counts[tuple(words[i : i + k])] += 1
    return counts


# --------------------------------------------------------------------------------------
# BLEU-1..4 (corpus-level, "closest" reference length — giống pycocoevalcap.bleu)
# --------------------------------------------------------------------------------------
def corpus_bleu(hyps: List[str], refs: List[List[str]], n: int = 4) -> Tuple[List[float], List[List[float]]]:
    tiny, small = 1e-15, 1e-9
    total_testlen = 0
    total_reflen = 0
    total_guess = [0] * n
    total_correct = [0] * n
    per_image: List[List[float]] = [[] for _ in range(n)]

    for hyp, ref_list in zip(hyps, refs):
        ref_tokens = [r.split() for r in ref_list]
        ref_lens = [len(r) for r in ref_tokens]
        max_counts: Dict[tuple, int] = {}
        for rt in ref_tokens:
            for ng, c in _ngrams(rt, n).items():
                max_counts[ng] = max(max_counts.get(ng, 0), c)

        words = hyp.split()
        testlen = len(words)
        reflen = min((abs(l - testlen), l) for l in ref_lens)[1]  # closest
        guess = [max(0, testlen - k + 1) for k in range(1, n + 1)]
        correct = [0] * n
        for ng, c in _ngrams(words, n).items():
            correct[len(ng) - 1] += min(max_counts.get(ng, 0), c)

        # điểm từng ảnh (dùng cho failure-case analysis)
        bleu = 1.0
        img_scores = []
        for k in range(n):
            bleu *= (correct[k] + tiny) / (guess[k] + small)
            img_scores.append(bleu ** (1.0 / (k + 1)))
        ratio = (testlen + tiny) / (reflen + small)
        if ratio < 1:
            img_scores = [s * math.exp(1 - 1 / ratio) for s in img_scores]
        for k in range(n):
            per_image[k].append(img_scores[k])

        total_testlen += testlen
        total_reflen += reflen
        for k in range(n):
            total_guess[k] += guess[k]
            total_correct[k] += correct[k]

    bleu = 1.0
    scores = []
    for k in range(n):
        bleu *= (total_correct[k] + tiny) / (total_guess[k] + small)
        scores.append(bleu ** (1.0 / (k + 1)))
    ratio = (total_testlen + tiny) / (total_reflen + small)
    if ratio < 1:
        scores = [s * math.exp(1 - 1 / ratio) for s in scores]
    return scores, per_image


# --------------------------------------------------------------------------------------
# ROUGE-L (LCS, beta = 1.2 — giống pycocoevalcap.rouge)
# --------------------------------------------------------------------------------------
def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(hyps: List[str], refs: List[List[str]], beta: float = 1.2) -> Tuple[float, List[float]]:
    per_image = []
    for hyp, ref_list in zip(hyps, refs):
        h = hyp.split()
        if not h:
            per_image.append(0.0)
            continue
        precs, recs = [], []
        for r in ref_list:
            rt = r.split()
            l = _lcs(h, rt)
            precs.append(l / len(h))
            recs.append(l / len(rt) if rt else 0.0)
        p, r = max(precs), max(recs)
        if p != 0 and r != 0:
            per_image.append(((1 + beta**2) * p * r) / (r + beta**2 * p))
        else:
            per_image.append(0.0)
    return float(np.mean(per_image)), per_image


# --------------------------------------------------------------------------------------
# CIDEr-D (sigma = 6, clipping, x10 — giống pycocoevalcap.cider)
# --------------------------------------------------------------------------------------
def cider_d(hyps: List[str], refs: List[List[str]], n: int = 4, sigma: float = 6.0) -> Tuple[float, List[float]]:
    crefs = [[_ngrams(r.split(), n) for r in ref_list] for ref_list in refs]
    ctest = [_ngrams(h.split(), n) for h in hyps]

    doc_freq: Counter = Counter()
    for ref_counts in crefs:
        for ng in set(ng for rc in ref_counts for ng in rc):
            doc_freq[ng] += 1
    ref_len = math.log(float(len(crefs)))

    def counts2vec(cnts: Counter):
        vec = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for ng, tf in cnts.items():
            df = math.log(max(1.0, doc_freq[ng]))
            k = len(ng) - 1
            vec[k][ng] = float(tf) * (ref_len - df)
            norm[k] += vec[k][ng] ** 2
            if k == 1:  # giữ nguyên quirk của bản gốc: độ dài tính theo số bigram
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def sim(vec_h, vec_r, norm_h, norm_r, len_h, len_r):
        delta = float(len_h - len_r)
        val = np.zeros(n)
        for k in range(n):
            for ng in vec_h[k]:
                val[k] += min(vec_h[k][ng], vec_r[k][ng]) * vec_r[k][ng]
            if norm_h[k] != 0 and norm_r[k] != 0:
                val[k] /= norm_h[k] * norm_r[k]
            val[k] *= math.e ** (-(delta**2) / (2 * sigma**2))
        return val

    per_image = []
    for test, ref_counts in zip(ctest, crefs):
        vec, norm, length = counts2vec(test)
        score = np.zeros(n)
        for rc in ref_counts:
            vec_r, norm_r, length_r = counts2vec(rc)
            score += sim(vec, vec_r, norm, norm_r, length, length_r)
        s = float(np.mean(score)) / len(ref_counts) * 10.0
        per_image.append(s)
    return float(np.mean(per_image)), per_image


# --------------------------------------------------------------------------------------
# METEOR
# --------------------------------------------------------------------------------------
def coco_meteor_available() -> bool:
    if shutil.which("java") is None:
        return False
    try:
        import pycocoevalcap.meteor.meteor  # noqa: F401
    except Exception:
        return False
    return True


def nltk_wordnet_available(try_download: bool = True) -> bool:
    try:
        from nltk.corpus import wordnet as wn

        wn.ensure_loaded()
        return True
    except LookupError:
        if not try_download:
            return False
    except Exception:
        return False
    try:  # máy có Internet: tự tải 1 lần (~10 MB)
        import nltk

        ok = nltk.download("wordnet", quiet=True) and nltk.download("omw-1.4", quiet=True)
        if not ok:
            return False
        from nltk.corpus import wordnet as wn

        wn.ensure_loaded()
        return True
    except Exception:
        return False


def resolve_meteor_backend(backend: str = "auto") -> str:
    """Chốt backend METEOR TRƯỚC khi chạy giải mã (fail-fast, tránh chạy 1.000 ảnh xong mới lỗi)."""
    if backend in ("none",):
        return backend
    if backend == "coco":
        if not coco_meteor_available():
            raise RuntimeError("METEOR 'coco' cần Java (java -version) và `pip install pycocoevalcap`.")
        return backend
    if backend == "nltk":
        if not nltk_wordnet_available():
            raise LookupError(
                "METEOR (nltk) cần dữ liệu WordNet. Chạy 1 lần:\n"
                "    python -c \"import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')\""
            )
        return backend
    if backend == "auto":
        if coco_meteor_available():
            return "coco"
        if nltk_wordnet_available():
            return "nltk"
        warnings.warn("Không có Java/pycocoevalcap lẫn WordNet → bỏ qua METEOR (NaN).")
        return "none"
    raise ValueError(f"meteor_backend không hợp lệ: {backend}")


def meteor_coco(ids: List[str], hyps: List[str], refs: List[List[str]]) -> Tuple[float, List[float]]:
    from pycocoevalcap.meteor.meteor import Meteor

    gts = {i: r for i, r in zip(ids, refs)}
    res = {i: [h if h else "<empty>"] for i, h in zip(ids, hyps)}
    scorer = Meteor()
    try:
        score, per_image = scorer.compute_score(gts, res)
    finally:
        try:
            scorer.close()
        except Exception:
            pass
    return float(score), [float(x) for x in per_image]


def meteor_nltk(hyps: List[str], refs: List[List[str]], wordnet=None) -> Tuple[float, List[float]]:
    from nltk.translate.meteor_score import meteor_score

    kwargs = {"wordnet": wordnet} if wordnet is not None else {}
    per_image = []
    for h, r in zip(hyps, refs):
        ht = h.split()
        per_image.append(meteor_score([x.split() for x in r], ht, **kwargs) if ht else 0.0)
    return float(np.mean(per_image)), per_image


# --------------------------------------------------------------------------------------
# API chính
# --------------------------------------------------------------------------------------
def compute_metrics(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    meteor_backend: str = "auto",
    return_per_image: bool = False,
    wordnet=None,
) -> Dict:
    """
    Tính BLEU-1..4, METEOR, ROUGE-L, CIDEr theo multi-reference.

    Args:
        predictions: {image_id: caption dự đoán} — mỗi ảnh đúng 1 câu.
        references:  {image_id: [caption gốc 1, ..., caption gốc 5]}.
        meteor_backend: "auto" | "coco" | "nltk" | "none".
        return_per_image: trả thêm điểm từng ảnh (BLEU-4, METEOR, ROUGE-L, CIDEr) để phân tích lỗi.

    Returns:
        dict gồm các khóa trong METRIC_KEYS (thang 0–1, riêng CIDEr thang 0–10 như COCO),
        cùng `num_images`, `meteor_backend` và (tùy chọn) `per_image`.
    """
    ids, hyps, refs = _validate_inputs(predictions, references)

    bleu, bleu_per = corpus_bleu(hyps, refs)
    rouge, rouge_per = rouge_l(hyps, refs)
    cider, cider_per = cider_d(hyps, refs)

    backend = meteor_backend
    if backend == "auto" or (backend == "nltk" and wordnet is None):
        backend = resolve_meteor_backend(backend)
    if backend == "coco":
        meteor, meteor_per = meteor_coco(ids, hyps, refs)
    elif backend == "nltk":
        meteor, meteor_per = meteor_nltk(hyps, refs, wordnet=wordnet)
    elif backend == "none":
        meteor, meteor_per = float("nan"), [float("nan")] * len(ids)
    else:
        raise ValueError(f"meteor_backend không hợp lệ: {meteor_backend}")

    result: Dict = {
        "BLEU-1": bleu[0],
        "BLEU-2": bleu[1],
        "BLEU-3": bleu[2],
        "BLEU-4": bleu[3],
        "METEOR": meteor,
        "ROUGE-L": rouge,
        "CIDEr": cider,
        "num_images": len(ids),
        "avg_refs_per_image": float(np.mean([len(r) for r in refs])),
        "meteor_backend": backend,
    }
    if return_per_image:
        result["per_image"] = {
            img: {
                "BLEU-4": bleu_per[3][i],
                "METEOR": meteor_per[i],
                "ROUGE-L": rouge_per[i],
                "CIDEr": cider_per[i],
            }
            for i, img in enumerate(ids)
        }
    return result


def format_metrics(scores: Mapping, percent: bool = True) -> str:
    """In gọn 1 dòng: BLEU-1..4 / METEOR / ROUGE-L theo %, CIDEr theo thang x100 (chuẩn bài báo)."""
    parts = []
    for k in METRIC_KEYS:
        v = scores.get(k, float("nan"))
        parts.append(f"{k}={v * 100:.2f}" if percent else f"{k}={v:.4f}")
    return " | ".join(parts) + f" | METEOR backend={scores.get('meteor_backend')}"


if __name__ == "__main__":
    demo_refs = {
        "a.jpg": ["a dog runs on the grass", "a brown dog is running outside", "the dog plays in a field"],
        "b.jpg": ["two children play in the water", "kids are swimming in a pool"],
    }
    demo_preds = {"a.jpg": "a dog is running on the grass", "b.jpg": "two kids play in the water"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(format_metrics(compute_metrics(demo_preds, demo_refs, meteor_backend="auto")))

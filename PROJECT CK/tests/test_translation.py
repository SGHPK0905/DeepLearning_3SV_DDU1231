"""
Kiểm thử module dịch En -> Vi (src/translation.py) không cần tải model nặng hay mạng.
Chạy:  python tests/test_translation.py
"""

import os
import sys
import tempfile

import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.translation import (  # noqa: E402
    EnViT5Translator,
    clean_envit5_output,
    format_envit5_input,
    select_fixed_test_subset,
    translate_predictions_subset,
)


class _DummyTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=128):
        self.calls.append(list(texts))
        bsz = len(texts)
        return {
            "input_ids": torch.ones((bsz, 4), dtype=torch.long),
            "attention_mask": torch.ones((bsz, 4), dtype=torch.long),
        }

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return [f"vi: bản dịch mẫu {int(row[0])}" for row in token_ids]


class _DummySeq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def generate(self, input_ids, attention_mask=None, max_new_tokens=64, num_beams=4):
        bsz = input_ids.size(0)
        return torch.arange(1, bsz + 1, device=input_ids.device).unsqueeze(1)


def test_prefix_formatting_and_cleaning():
    assert format_envit5_input("  a dog runs  ") == "en: a dog runs"
    assert format_envit5_input("en: already prefixed") == "en: already prefixed"
    assert clean_envit5_output("vi: một con chó đang chạy") == "một con chó đang chạy"
    assert clean_envit5_output("VI :   hai chú chó") == "hai chú chó"
    print("[1/4 PASS] Tiền xử lý 'en:' và hậu xử lý 'vi:' chính xác.")


def test_fixed_subset_reproducibility():
    ids = [f"img_{i:04d}.jpg" for i in range(50)]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test_10_ids.json")
        sub1 = select_fixed_test_subset(ids, num_samples=10, seed=42, subset_json_path=path)
        sub2 = select_fixed_test_subset(ids, num_samples=10, seed=42, subset_json_path=path)
        assert len(sub1) == 10 and len(set(sub1)) == 10
        assert sub1 == sub2, "Lần đọc lại từ JSON phải giữ đúng thứ tự 100%."
    print("[2/4 PASS] select_fixed_test_subset tái lập 100%.")


def test_translator_batch_and_empty():
    tok = _DummyTokenizer()
    mdl = _DummySeq2Seq()
    translator = EnViT5Translator(device=torch.device("cpu"), tokenizer=tok, model=mdl)
    assert translator.translate_batch([]) == []
    assert translator.translate_one("   ") == ""

    res = translator.translate_batch(["a dog", "two cats", "a boy"], batch_size=2)
    assert len(res) == 3
    assert tok.calls[0] == ["en: a dog", "en: two cats"]
    assert tok.calls[1] == ["en: a boy"]
    assert all(not r.lower().startswith("vi:") for r in res)
    print("[3/4 PASS] EnViT5Translator translate_batch chia chunk và strip tiền tố đúng.")


def test_translate_predictions_subset_schema():
    tok = _DummyTokenizer()
    mdl = _DummySeq2Seq()
    translator = EnViT5Translator(device=torch.device("cpu"), tokenizer=tok, model=mdl)

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = os.path.join(tmp, "preds.csv")
        sub_json = os.path.join(tmp, "subset.json")
        pd.DataFrame(
            {
                "image": [f"flickr8k_{i:05d}.jpg" for i in range(7000, 7020)],
                "prediction": [f"a dog runs {i}" for i in range(20)],
                "reference_1": [f"the dog runs {i}" for i in range(20)],
                "CIDEr": [0.5 + 0.01 * i for i in range(20)],
            }
        ).to_csv(pred_csv, index=False)

        out = translate_predictions_subset(
            pred_csv, translator, num_samples=5, seed=42, subset_json_path=sub_json, batch_size=3
        )
        expected_cols = [
            "STT",
            "Image_ID",
            "Ground_truth_EN",
            "Predicted_EN",
            "Translated_VI",
            "TC1_BaoToanNghia",
            "TC2_TuNhienNguPhap",
            "TC3_PhuHopNguCanh",
            "Diem_TB",
            "PhanLoaiLoi_NhanXet",
            "EN_CIDEr",
            "NMT_latency_ms_avg",
        ]
        assert list(out.columns) == expected_cols
        assert len(out) == 5
        assert out["STT"].tolist() == [1, 2, 3, 4, 5]
    print("[4/4 PASS] Output CSV khớp schema Tab DanhGia_Dich_EnVi.")


if __name__ == "__main__":
    test_prefix_formatting_and_cleaning()
    test_fixed_subset_reproducibility()
    test_translator_batch_and_empty()
    test_translate_predictions_subset_schema()
    print("OK  tests/test_translation.py (4/4)")

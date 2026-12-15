# Xây dựng Quy trình Tự động Sinh Chú thích Ảnh và Chuyển ngữ Anh – Việt Thích ứng Ngữ cảnh
### A Deep Learning Pipeline for Automated Image Captioning and Context-Aware English-to-Vietnamese Translation

> **Học phần:** Học sâu (Deep Learning) — **Mã HP:** 858048 — **Lớp:** DDU1231  
> **Trường:** Đại học Sài Gòn (SGU) — Khoa Toán - Ứng dụng | Bộ môn Khoa học Dữ liệu  
> **Giảng viên hướng dẫn:** TS. Đỗ Như Tài  
> **Repository chính thức:** [https://github.com/SGHPK0905/DeepLearning_3SV_DDU1231](https://github.com/SGHPK0905/DeepLearning_3SV_DDU1231)  
> **Google Drive (Dataset & Checkpoints):** [https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY](https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY)  
> **Google Sheets (Nhật ký Tiến độ & Thực nghiệm):** [https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing](https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing)  
> **Trạng thái hiện tại (GĐ 4 — 15/12/2026):** Đã hoàn thành **GĐ 1–GĐ 4** (`EDA & Cache`, `Baseline`, `Bahdanau Attention 3 seeds`, `ViT-B/16 + Transformer`, `Beam Search RQ3`, `Ablation A4 layer4`, `VietAI/envit5-translation` + chấm 100 ảnh, `Web Demo Gradio` tại `app/app.py`); đang hoàn thiện **GĐ 5** (Báo cáo Cuối kỳ, Slide & Poster).  
> **Hạn nộp cuối kỳ:** `12/2026`

---

## 1. Thông tin Nhóm & Tỷ lệ đóng góp (Tổng = 100%)

| STT | Họ và tên | MSSV | Vai trò | Nhiệm vụ chính phụ trách | Đóng góp (%) |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | **Nguyễn Trương Cao Sơn** | `3123580040` | **Nhóm trưởng** | Thiết kế pipeline, `config.py`, `dataset.py`, `extract_features.py`, `train.py`, `ViT-B/16 + Transformer`, Attention multi-seed (`EXP-02b/c`), Ablation A4 (`EXP-05`), `visualize.py`, `translation.py` & tổng hợp Báo cáo. | **34%** |
| 2 | **Đặng Thanh Phương** | `3123580036` | Thành viên | Triển khai & huấn luyện `Baseline CNN-LSTM` và `Show, Attend and Tell` (`s42`), ghi nhận log thực nghiệm RQ1; cắt hình nền tảng, chấm 50 câu dịch En–Vi, Chương 1–2 & Poster. | **33%** |
| 3 | **Phạm Trung Hiếu** | `3123580014` | Thành viên | Xây dựng bộ đánh giá multi-ref (`metrics.py`), `Greedy/Beam Search` (`inference.py`), `evaluate.py` + unit tests; chấm 50 câu dịch En–Vi, `Web Demo Gradio` (`app/app.py`), video demo & Slide thuyết trình. | **33%** |
| | **Tổng cộng** | | | | **100%** |

---

## 2. Điều chỉnh Phạm vi Dữ liệu & Tài nguyên Tải về
- **Tập dữ liệu triển khai chính thức:** **Flickr8k** từ [`jxie/flickr8k`](https://huggingface.co/datasets/jxie/flickr8k) theo **Karpathy Split**: `6.000 train` (`29.983` câu) / `1.000 val` (`4.999` câu) / `1.000 test` (`4.999` câu) = `8.000` ảnh, `39.981` captions hợp lệ, từ điển `2.538` tokens (`min_freq = 5`, fit duy nhất trên tập Train, `0` ảnh trùng giữa 3 tập).
- **Lý do điều chỉnh từ Flickr30k (Proposal) sang Flickr8k:** Phù hợp phần cứng GPU 4GB VRAM (`RTX 3050 Laptop` / `Colab T4`), bảo đảm thực hiện công bằng và đầy đủ `Baseline + Attention (3 seeds) + ViT-B/16 + Ablation Studies`. Hướng mở rộng Flickr30k được phân tích ở Chương 5.
- **Tài nguyên dung lượng lớn & Theo dõi trực tuyến:**
  - **Google Drive (`Nhom05_ImageCaptioning_Resources`):** [https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY](https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY) (`01_Dataset_Flickr8k/` chứa `flickr8k_raw.zip`, `flickr8k_resnet50_features.zip`; `02_Checkpoints/` chứa weights `baseline_cnn_lstm/`, `attention_cnn_lstm/` và `vit_transformer/`).
  - **Google Sheets (Nhật ký Tiến độ, Thực nghiệm & RQ/Ablation 6 Tabs):** [https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing](https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing)

---

## 3. Quy trình 2 Giai đoạn & Câu hỏi Nghiên cứu (RQs)

```text
[Ảnh đầu vào (224x224x3)]
        │
        ▼ (Giai đoạn 1: PyTorch Deep Learning trên Flickr8k — ĐÃ HOÀN THÀNH)
┌────────────────────────────────────────────────────────┐
│  Visual Encoder (ResNet-50 / ViT-B/16)                 │
│        ▼                                               │
│  Bahdanau Spatial Attention / Cross-Attention          │
│        ▼                                               │
│  Language Decoder (LSTM / Transformer Decoder)         │
│  + Decoding (Greedy k=1 vs Beam Search k=3, 5, 7)      │
└────────────────────────────────────────────────────────┘
        │
        ▼ [Caption Tiếng Anh (Y_EN)] → BLEU-1..4, METEOR, ROUGE-L, CIDEr
        │
        ▼ (Giai đoạn 2: Chuyển ngữ Anh – Việt — ĐÃ HOÀN THÀNH)
┌────────────────────────────────────────────────────────┐
│  Pre-trained NMT (VietAI/envit5-translation)           │
│  + Đánh giá 100 ảnh Test (Rubric 1–5 & Cosine Sim.)    │
└────────────────────────────────────────────────────────┘
```

1. **RQ1 (Cơ chế chú ý):** Khi giữ nguyên ResNet-50 (freeze) và LSTM, bổ sung Bahdanau Spatial Attention (`attn_reg=1.0`) có cải thiện BLEU-1..4, METEOR, ROUGE-L và CIDEr so với Baseline không Attention qua 3 seeds (`42, 123, 2026`) không?
2. **RQ2 (Cấu hình Encoder–Decoder):** Trong cùng điều kiện Flickr8k, `ResNet-50 + Bahdanau Attention + LSTM` và `ViT-B/16 + Transformer Decoder` khác nhau thế nào về chất lượng caption và chi phí tính toán?
3. **RQ3 (Chiến lược giải mã):** Trên cùng checkpoint (`EXP-02a`), độ rộng Beam Search `k ∈ {1, 3, 5, 7}` ảnh hưởng ra sao đến BLEU/CIDEr và độ trễ suy luận (`ms/ảnh`)?

---

## 4. Kết quả Thực nghiệm Hiện tại trên Tập Test (1.000 ảnh)

| Run_ID | Mô hình | Seed | Params | Best Ep | Val CE Loss | Beam `k` | BLEU-4 (%) | METEOR (%) | ROUGE-L (%) | CIDEr (×100) | Latency (ms/ảnh) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-01` | Baseline CNN-LSTM | 42 | 5.75M | 22/25 | 2.7428 | 1 / 3 | 20.35 / 21.93 | 41.10 / 43.04 | 46.21 / 47.63 | 52.54 / 57.26 | 19.07 *(dec)* / 29.86 *(e2e @ k=3)* |
| `EXP-02a` | Bahdanau Attention (Freeze) | 42 | 8.38M | 15/19 | 2.7765 | 3 | 22.93 | 43.14 | 47.67 | 57.84 | 14.16 *(dec)* / 39.68 *(e2e)* |
| `EXP-02b` | Bahdanau Attention (Freeze) | 123 | 8.38M | 13/17 | 2.7737 | 3 | 22.12 | 44.07 | 48.21 | 58.22 | 15.34 *(decode)* |
| `EXP-02c` | Bahdanau Attention (Freeze) | 2026 | 8.38M | 15/19 | 2.7700 | 3 | 22.18 | 42.95 | 47.53 | 58.86 | 14.37 *(decode)* |
| **Mean±Std** | **Attention Freeze (3 seeds)** | — | **8.38M** | — | **2.7734±0.0033** | **3** | **22.41±0.45** | **43.39±0.60** | **47.80±0.36** | **58.30±0.52** | **14.63±0.63** *(decode)* |
| `EXP-03` | ViT-B/16 + Transformer | 42 | 106.40M | 15/15 | 2.7992 | 3 / 5 | 21.51 / 21.99 | 43.06 / 43.21 | 47.85 / 47.94 | 56.92 / 58.37 | 159.75 / 168.77 *(e2e)* |
| `EXP-04d` | Attention s42 (`k=7`) | 42 | 8.38M | 15/19 | 2.7765 | 7 | 23.37 | 43.61 | 48.18 | 60.39 | 15.60 *(decode)* |
| **`EXP-05`** | **Attention A4 (`layer4` FT)** | 42 | **31.89M** | 15/15 | **3.3108** *(total)* | **3 / 7** | **24.82** / 24.50 | **45.36** / 45.34 | 49.74 / **49.75** | **64.45 / 64.66** | **46.17 / 49.03** *(e2e)* |

- **Giai đoạn 2 (`VietAI/envit5-translation` trên `100` ảnh Test cố định, `seed=42`):**
  - Tốc độ chuyển ngữ trung bình: **`41.94 ms/câu`** (~`88.1 ms/ảnh` trọn pipeline `EXP-05 + EnViT5` trên RTX 3050).
  - **Cross-lingual Cosine Similarity** (`paraphrase-multilingual-MiniLM-L12-v2`, `cos(Pred_EN, Trans_VI)`): mean **`0.8817`**, median **`0.9084`** (`89/100` câu `>= 0.75`).
  - **Đánh giá thủ công Rubric `1–5` (`100` ảnh):** Bảo toàn nghĩa **`4.38`** · Tự nhiên ngữ pháp **`4.31`** · Phù hợp ngữ cảnh **`4.26`** · **Điểm TB = `4.32 / 5.0`**.

---

## 5. Hướng dẫn Cài đặt & Tái lập Thực nghiệm

```powershell
# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Tải dữ liệu jxie/flickr8k, chạy EDA (300 DPI) & trích xuất cache đặc trưng ResNet-50
python src/download_data.py
python src/eda_preprocess.py
python src/extract_features.py --mode both

# 3. Huấn luyện từng mô hình (hoặc tải checkpoint từ Drive)
python src/train.py --model baseline --seed 42 --epochs 25 --batch_size 32 --lr 4e-4
python src/train.py --model attention --seed 42 --epochs 25 --batch_size 32 --lr 4e-4 --dropout 0.5 --patience 4 --attn_reg 1.0
python src/train.py --model attention --run_name EXP-05_attn_finetune_s42 --finetune_encoder --seed 42 --epochs 15 --patience 4 --batch_size 32 --lr 4e-4 --encoder_lr 1e-5 --dropout 0.5 --attn_reg 1.0 --amp --num_workers 0
python src/train.py --model vit --seed 42 --epochs 15 --batch_size 16 --lr 1e-4

# 4. Đánh giá multi-reference (k = 1, 3, 5, 7), dịch 100 ảnh EnViT5 & sinh bộ hình 300 DPI
python src/evaluate.py --checkpoint checkpoints/EXP-05_attn_finetune_s42_best.pt --split test --beam_sizes 1 3 5 7 --run_name EXP-05_attn_finetune_s42
python src/translation.py --predictions_csv logs/predictions/EXP-05_attn_finetune_s42_test_k3.csv --num_samples 100 --seed 42 --showcase
python src/visualize.py

# 5. Chạy Web Demo Gradio (mặc định nạp EXP-05 + Attention Heatmap + EnViT5)
python app/app.py

# 6. Chạy bộ kiểm thử đơn vị (6 suites)
python tests/test_baseline.py
python tests/test_attention.py
python tests/test_vit_model.py
python tests/test_train_pipeline.py
python tests/test_eval_pipeline.py
python tests/test_translation.py
```

---

## 6. Cấu trúc Thư mục Dự án

```text
PROJECT CK/
├── app/
│   └── app.py                      # Web Demo Gradio song ngữ EN/VI + Attention Heatmap 7x7
├── data/
│   ├── raw/                        # Ảnh Flickr8k & captions (ignore trên Git)
│   └── processed/                  # train/val/test.csv, test_100_ids.json, vocab.pkl, cached .pt
├── src/
│   ├── config.py                   # Seed, paths, hyperparams (min_freq=5, Flickr8k)
│   ├── download_data.py            # Tải jxie/flickr8k từ Hugging Face
│   ├── eda_preprocess.py           # EDA 300 DPI, Karpathy split chống leakage & vocab.pkl
│   ├── extract_features.py         # Cache ResNet-50 global (2048-d) & spatial (49x2048)
│   ├── dataset.py                  # Flickr8kImageDataset, CachedFeatureDataset, CaptionCollate
│   ├── models/
│   │   ├── baseline_cnn_lstm.py    # Model 1: Show and Tell (ResNet-50 + LSTM)
│   │   ├── attention_model.py      # Model 2: Show, Attend and Tell (Bahdanau + A4 layer4 FT)
│   │   └── vit_transformer.py      # Model 3: ViT-B/16 + Transformer Decoder
│   ├── train.py                    # Script huấn luyện dùng chung (AMP, Early Stopping, Seed)
│   ├── inference.py                # Greedy & Beam Search (k=1,3,5,7, ban_unk) + interface chung
│   ├── metrics.py                  # Multi-ref BLEU-1..4, METEOR, ROUGE-L, CIDEr-D
│   ├── evaluate.py                 # Đánh giá Test & đo latency ms/ảnh -> logs/
│   ├── translation.py              # Chuyển ngữ EN->VI (VietAI/envit5-translation) 100 mẫu Test
│   └── visualize.py                # Xuất biểu đồ, heatmap, error analysis & sơ đồ 300 DPI
├── tests/                          # 6 bộ unit test kiểm chứng toàn pipeline
├── experiments/                    # History CSV 3 seeds Baseline & Attention, RQ1 summary
├── logs/                           # History, ablation_results.csv, translations_100_envit5.csv & eval JSON
├── figures/                        # EDA, learning curves, RQ1-RQ3+A4, heatmaps, error analysis, diagrams, Demo UI
├── references/                     # 9 bài báo khoa học gốc (PDF), README & BibTeX
├── checkpoints/                    # Lưu .pt (qua Google Drive)
├── report/                         # Proposal (.docx/.pdf) & Báo cáo Cuối kỳ (.docx)
├── NhatKy_ThucNghiem_CK.xlsx       # Sổ tay theo dõi tiến độ & thực nghiệm (6 tabs)
├── requirements.txt
└── README.md
```

*Ghi chú Giai đoạn 5 (chuẩn bị nộp bài):* Đang hoàn thiện điền đầy đủ Chương 4–5 vào `report/Nhom05_BaoCao_CuoiKy.docx`, Slide thuyết trình & Poster trước khi đóng gói `.zip` đại diện nộp.

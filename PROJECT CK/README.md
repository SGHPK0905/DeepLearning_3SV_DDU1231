# Xây dựng Quy trình Tự động Sinh Chú thích Ảnh và Chuyển ngữ Anh – Việt Thích ứng Ngữ cảnh
### A Deep Learning Pipeline for Automated Image Captioning and Context-Aware English-to-Vietnamese Translation

> **Học phần:** Học sâu (Deep Learning) — **Mã HP:** 858048 — **Lớp:** DDU1231  
> **Trường:** Đại học Sài Gòn (SGU) — Khoa Toán - Ứng dụng | Bộ môn Khoa học Dữ liệu  
> **Giảng viên hướng dẫn:** TS. Đỗ Như Tài  
> **Repository chính thức:** [https://github.com/SGHPK0905/DeepLearning_3SV_DDU1231](https://github.com/SGHPK0905/DeepLearning_3SV_DDU1231)  
> **Google Drive (Dataset & Checkpoints):** [https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY](https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY)  
> **Google Sheets (Nhật ký Tiến độ & Thực nghiệm):** [https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing](https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing)  
> **Google Docs (Báo cáo trực tuyến):** [https://docs.google.com/document/d/1WILKXIlJS9Yytaxq3tNf_wRlXUXYN2M9wqLmYAfK3Mg/edit?usp=sharing](https://docs.google.com/document/d/1WILKXIlJS9Yytaxq3tNf_wRlXUXYN2M9wqLmYAfK3Mg/edit?usp=sharing)  
> **Trạng thái hiện tại (Nộp Giữa kỳ — 05/12/2026):** Đã hoàn thành **GĐ 1–GĐ 3** (`EDA & Cache`, `Baseline`, `Bahdanau Attention 3 seeds`, `ViT-B/16 + Transformer`, `Beam Search RQ3`); đang chuẩn bị **GĐ 4** (`Ablation A4`, `VietAI/envit5-translation`, `Web Demo`).  
> **Hạn nộp cuối kỳ chốt cứng:** `14/12/2026`

---

## 1. Thông tin Nhóm & Tỷ lệ đóng góp (Tổng = 100%)

| STT | Họ và tên | MSSV | Vai trò | Nhiệm vụ chính phụ trách | Đóng góp (%) |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | **Nguyễn Trương Cao Sơn** | `3123580040` | **Nhóm trưởng** | Thiết kế kiến trúc pipeline, `config.py`, `dataset.py`, `extract_features.py`, `train.py`; mô hình mở rộng `ViT-B/16 + Transformer Decoder`; tổng hợp Ablation, biểu đồ & Báo cáo. | **34%** |
| 2 | **Đặng Thanh Phương** | `3123580036` | Thành viên | Triển khai & huấn luyện `Baseline CNN-LSTM` và `Show, Attend and Tell` (Bahdanau Spatial Attention) qua 3 random seeds (`42, 123, 2026`), ghi nhận log thực nghiệm RQ1. | **33%** |
| 3 | **Phạm Trung Hiếu** | `3123580014` | Thành viên | Xây dựng bộ đánh giá multi-reference (`metrics.py`), `Greedy/Beam Search` (`inference.py`), `evaluate.py` + unit tests; kế hoạch GĐ4: `EnViT5` chấm 100 ảnh, Web Demo & Slide/Poster. | **33%** |
| | **Tổng cộng** | | | | **100%** |

---

## 2. Điều chỉnh Phạm vi Dữ liệu & Tài nguyên Tải về
- **Tập dữ liệu triển khai chính thức:** **Flickr8k** từ [`jxie/flickr8k`](https://huggingface.co/datasets/jxie/flickr8k) theo **Karpathy Split**: `6.000 train` (`29.983` câu) / `1.000 val` (`4.999` câu) / `1.000 test` (`4.999` câu) = `8.000` ảnh, `39.981` captions hợp lệ, từ điển `2.538` tokens (`min_freq = 5`, fit duy nhất trên tập Train, `0` ảnh trùng giữa 3 tập).
- **Lý do điều chỉnh từ Flickr30k (Proposal) sang Flickr8k:** Phù hợp phần cứng GPU 4GB VRAM (`RTX 3050 Laptop` / `Colab T4`), bảo đảm thực hiện công bằng và đầy đủ `Baseline + Attention (3 seeds) + ViT-B/16 + Ablation Studies`. Hướng mở rộng Flickr30k được phân tích ở Chương 5.
- **Tài nguyên dung lượng lớn & Theo dõi trực tuyến:**
  - **Google Drive (`Nhom05_ImageCaptioning_Resources`):** [https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY](https://drive.google.com/drive/folders/1tZ63WHnXk-Y5Leh_Rw1nejGjJFP_XaLY) (`01_Dataset_Flickr8k/` chứa `flickr8k_raw.zip`, `flickr8k_resnet50_features.zip`; `02_Checkpoints/` chứa weights `baseline_cnn_lstm/`, `attention_cnn_lstm/` và `vit_transformer/`).
  - **Google Sheets (Nhật ký Tiến độ, Thực nghiệm & RQ/Ablation 6 Tabs):** [https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing](https://docs.google.com/spreadsheets/d/17uQ0Cj97K8SwpARJZLBrKKiDzYJc2RDkT-GkdMcjaT0/edit?usp=sharing)
  - **Google Docs (Bản thảo Báo cáo trực tuyến):** [https://docs.google.com/document/d/1WILKXIlJS9Yytaxq3tNf_wRlXUXYN2M9wqLmYAfK3Mg/edit?usp=sharing](https://docs.google.com/document/d/1WILKXIlJS9Yytaxq3tNf_wRlXUXYN2M9wqLmYAfK3Mg/edit?usp=sharing)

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
        ▼ (Giai đoạn 2: Chuyển ngữ Anh – Việt — THUỘC MỐC GĐ4 TIẾP THEO)
┌────────────────────────────────────────────────────────┐
│  Pre-trained NMT (VietAI/envit5-translation)           │
│  + Đánh giá thủ công 100 ảnh test (Rubric 1–5)         │
└────────────────────────────────────────────────────────┘
```

1. **RQ1 (Cơ chế chú ý):** Khi giữ nguyên ResNet-50 (freeze) và LSTM, bổ sung Bahdanau Spatial Attention (`attn_reg=1.0`) có cải thiện BLEU-1..4, METEOR, ROUGE-L và CIDEr so với Baseline không Attention qua 3 seeds (`42, 123, 2026`) không?
2. **RQ2 (Cấu hình Encoder–Decoder):** Trong cùng điều kiện Flickr8k, `ResNet-50 + Bahdanau Attention + LSTM` và `ViT-B/16 + Transformer Decoder` khác nhau thế nào về chất lượng caption và chi phí tính toán?
3. **RQ3 (Chiến lược giải mã):** Trên cùng checkpoint (`EXP-02a`), độ rộng Beam Search `k ∈ {1, 3, 5, 7}` ảnh hưởng ra sao đến BLEU/CIDEr và độ trễ suy luận (`ms/ảnh`)?

---

## 4. Kết quả Thực nghiệm Hiện tại trên Tập Test (1.000 ảnh)

| Run_ID | Mô hình | Seed | Params | Best Ep | Val CE Loss | Beam `k` | BLEU-4 (%) | METEOR (%) | ROUGE-L (%) | CIDEr (×100) | Latency (ms/ảnh) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-01` | Baseline CNN-LSTM | 42 | 5.75M | 22/25 | 2.7428 | 1 / 3 | 20.35 / 21.93 | 41.10 / 43.04 | 46.21 / 47.63 | 52.54 / 57.26 | 16.88 / 19.07 *(decode)* |
| `EXP-02a` | Bahdanau Attention | 42 | 8.38M | 15/19 | 2.7765 | 3 | 22.93 | 43.14 | 47.67 | 57.84 | 14.16 *(decode)* |
| `EXP-02b` | Bahdanau Attention | 123 | 8.38M | 13/17 | 2.7737 | 3 | 22.12 | 44.07 | 48.21 | 58.22 | 15.34 *(decode)* |
| `EXP-02c` | Bahdanau Attention | 2026 | 8.38M | 15/19 | 2.7700 | 3 | 22.18 | 42.95 | 47.53 | 58.86 | 14.37 *(decode)* |
| **Mean±Std** | **Attention (3 seeds)** | — | **8.38M** | — | **2.7734±0.0033** | **3** | **22.41±0.45** | **43.39±0.60** | **47.80±0.36** | **58.30±0.52** | **14.63±0.63** *(decode)* |
| `EXP-03` | ViT-B/16 + Transformer | 42 | 106.40M | 15/15 | 2.7992 | 3 / 5 | 21.51 / 21.99 | 43.06 / 43.21 | 47.85 / 47.94 | 56.92 / 58.37 | 159.75 / 168.77 *(e2e)* |
| `EXP-04d` | Attention s42 (`k=7`) | 42 | 8.38M | 15/19 | 2.7765 | 7 | **23.37** | **43.61** | **48.18** | **60.39** | 15.60 *(decode)* |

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
python src/train.py --model vit --seed 42 --epochs 15 --batch_size 16 --lr 1e-4

# 4. Đánh giá multi-reference trên tập Test (k = 1, 3, 5, 7) & sinh biểu đồ
python src/evaluate.py --checkpoint checkpoints/best_attention_s42.pt --split test --beam_sizes 1 3 5 7 --run_name EXP-02a_attention_s42
python src/visualize.py

# 5. Chạy bộ kiểm thử đơn vị (5 suites)
python tests/test_baseline.py
python tests/test_attention.py
python tests/test_vit_model.py
python tests/test_train_pipeline.py
python tests/test_eval_pipeline.py
```

---

## 6. Cấu trúc Thư mục Dự án

```text
PROJECT CK/
├── data/
│   ├── raw/                        # Ảnh Flickr8k & captions (ignore trên Git)
│   └── processed/                  # train/val/test.csv, vocab.pkl, cached features .pt
├── src/
│   ├── config.py                   # Seed, paths, hyperparams (min_freq=5, Flickr8k)
│   ├── download_data.py            # Tải jxie/flickr8k từ Hugging Face
│   ├── eda_preprocess.py           # EDA 300 DPI, Karpathy split chống leakage & vocab.pkl
│   ├── extract_features.py         # Cache ResNet-50 global (2048-d) & spatial (49x2048)
│   ├── dataset.py                  # Flickr8kImageDataset, CachedFeatureDataset, CaptionCollate
│   ├── models/
│   │   ├── baseline_cnn_lstm.py    # Model 1: Show and Tell (ResNet-50 + LSTM)
│   │   ├── attention_model.py      # Model 2: Show, Attend and Tell (Bahdanau Attention)
│   │   └── vit_transformer.py      # Model 3: ViT-B/16 + Transformer Decoder
│   ├── train.py                    # Script huấn luyện dùng chung (AMP, Early Stopping, Seed)
│   ├── inference.py                # Greedy & Beam Search (k=1,3,5,7) + interface chung
│   ├── metrics.py                  # Multi-ref BLEU-1..4, METEOR, ROUGE-L, CIDEr-D
│   ├── evaluate.py                 # Đánh giá Test & đo latency ms/ảnh -> logs/
│   └── visualize.py                # Xuất biểu đồ 300 DPI learning curves & RQ1–RQ3
├── tests/                          # 5 bộ unit test kiểm chứng toàn pipeline
├── experiments/                    # History CSV 3 seeds Baseline & Attention, RQ1 summary
├── logs/                           # History ViT, ablation_results.csv, eval JSON & predictions/
├── figures/                        # 5 biểu đồ EDA + 2 biểu đồ thực nghiệm (300 DPI)
├── references/                     # 9 bài báo khoa học gốc (PDF), README & BibTeX
├── checkpoints/                    # Lưu .pt (qua Google Drive)
├── report/                         # Proposal (.docx/.pdf) & Báo cáo Đồ án (.docx/.pdf)
├── NhatKy_ThucNghiem_CK.xlsx       # Sổ tay theo dõi tiến độ & thực nghiệm (6 tabs)
├── requirements.txt
└── README.md
```

*Ghi chú tiến độ Giai đoạn 4 (sẽ hoàn thiện tiếp trước `14/12/2026`):* `src/translation.py` (`VietAI/envit5-translation`), chấm thủ công 100 ảnh Test, `notebooks/` (phân tích lỗi & attention heatmap), `app/app.py` (Web Demo Streamlit/Gradio) và Slide/Poster cuối kỳ.

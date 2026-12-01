# Nhật Ký Thực Nghiệm & Sự Cố Kỹ Thuật (Điền Google Sheet `ThucNghiem_HangNgay`)

## 1. Tổng hợp kết quả Validation Loss (3 Seed: 42, 123, 2026)
- **Cấu hình đồng nhất:** Adam (`lr=4e-4`, `weight_decay=1e-4`), `batch_size=32`, `dropout=0.5`, `grad_clip=5.0`, Early Stopping `patience=4` theo Val Loss (tuyệt đối không chạm tập Test).
- **Model 1 — Baseline (Global ResNet-50 + LSTM):**
  - Val Loss (CE): **2.7960 ± 0.1024** (s42=2.9142 @ep5, s123=2.7371 @ep21, s2026=2.7366 @ep22).
- **Model 2 — Show, Attend & Tell (Spatial 7x7 ResNet-50 + Bahdanau Attention + Gating beta, `attn_reg=1.0`):**
  - Val Loss Tổng (CE + Reg): **3.3553 ± 0.0033**
  - Val CE Loss thuần: **2.7734 ± 0.0033** (s42: tot=3.3583, ce=2.7765 @ep15, s123: tot=3.3557, ce=2.7737 @ep13, s2026: tot=3.3518, ce=2.7700 @ep15).

## 2. Ghi chú các lỗi & điểm thấp đã xử lý
1. **Colab hết slot GPU T4 & ngắt phiên chạy liên tục trên CPU:** Tận dụng đặc trưng ResNet-50 cache sẵn (`.pt`), tự động lưu `.csv` và checkpoint `.pt` lên Google Drive (`02_Checkpoints/`) sau từng epoch và hỗ trợ `--resume` để nối tiếp trên T4 GPU mà không mất tiến độ.
2. **Lỗi `AttributeError` khi unpickle `vocab.pkl` & `TypeError` khi gọi `Flickr8kCachedFeatureDataset(split=...)`:** Chuẩn hóa luồng nạp dữ liệu qua `build_dataloaders()` trong `src/dataset.py`.
3. **Overfitting sớm trên Flickr8k (6,000 ảnh train):** Áp dụng Early Stopping `patience=4` trên tập Validation, `dropout=0.5` và `weight_decay=1e-4`.
4. **Thang đo Loss của Attention có thêm Doubly Stochastic Regularization (`lambda=1.0`):** Giá trị `val_loss` tổng của Attention cộng thêm `val_reg_loss` (~0.58) so với `val_ce_loss`; cần đối chiếu thêm chỉ số **BLEU-4 / CIDEr / METEOR** trên tập Test (giai đoạn đánh giá của Hiếu) để kết luận toàn diện.

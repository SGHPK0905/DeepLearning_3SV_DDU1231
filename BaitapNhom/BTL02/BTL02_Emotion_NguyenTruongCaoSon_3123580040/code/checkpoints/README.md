# Model Checkpoints

File trọng số mô hình Champion Model (est_model.pt, ~130MB) được huấn luyện từ PyTorch thuần.
- Vì dung lượng file checkpoint vượt giới hạn nộp bài của nhiều hệ thống LMS/Classroom, file .pt không đính kèm mặc định trong gói mã nguồn nhẹ.
- File trọng số đã được lưu cục bộ tại thư mục checkpoints/best_model.pt của máy trạm thực nghiệm.
- Để nạp trọng số đánh giá nhanh: đặt est_model.pt vào thư mục checkpoints/ này và chạy python main.py --train_champion hoặc gọi mô hình qua src.models.MediumCNN.

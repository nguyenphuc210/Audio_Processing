# Hệ thống Tổng hợp Tiếng nói Hội thoại Tiếng Việt (Conversational TTS)

**Đề tài:** Tổng hợp tiếng nói hội thoại trong ngữ cảnh phân biệt **Câu hỏi (Question)**, **Câu xác nhận (Confirmation)** và **Câu nhắc lại (Repetition)**  
**Học phần:** Xử lý Âm thanh và Tiếng nói

---

## 1. Cấu trúc Mã nguồn & Thành phần Dự án

| Tệp / Thư mục | Chức năng chính |
| :--- | :--- |
| `app_demo.py` | **Web Demo Gradio (2 Tab):** Tổng hợp đơn lẻ (tích hợp `ProsodyPredictor` PyTorch + dò ranh giới âm học RMS + vẽ Waveform/F0/Mel) và So sánh Bộ ba Ngữ điệu song song trên cùng 1 câu văn bản. |
| `api_server.py` | **Backend REST API (FastAPI):** Cung cấp các endpoint `/health`, `/api/v1/classify-sentence`, `/api/v1/tts`, `/api/v1/audio/{filename}`. |
| `vietnamese_g2p.py` | Bộ chuyển đổi văn bản sang chuỗi âm vị tiếng Việt kèm nhãn 6 thanh điệu (`0`–`5`, `6` cho ngắt nghỉ `pau`). |
| `preprocess_audio.py` | Tiền xử lý audio thu âm (đưa về mono 22.05 kHz, cắt khoảng lặng, đệm 50 ms, peak normalization `-3 dBFS`). |
| `extract_prosody_discrete.py` | Trích xuất log-$F_0$ (pYIN), chuẩn hóa Z-score theo người nói, K-Means 15 cụm $F_0$ và Balanced Clustering 15 cụm Duration. |
| `prepare_prosody_dataset.py` | Đọc file `.TextGrid` (MFA), Data Augmentation (pitch shift & tempo scaling) và xuất dataset `.pt`. |
| `prosody_predictor.py` | Mô hình học sâu PyTorch (`PhonemeTextEncoder` + `ConversationalProsodyPredictor` 2-layer Bi-LSTM + `OrdinalRegressionLoss` 14 ngưỡng). |
| `evaluate.py` | Đánh giá định lượng (`triplet_acoustics`, `reference_compare`) và phân tích khảo sát người nghe (`survey` $\rightarrow$ MOS 95% CI & Confusion Matrix). |
| `recording_script_sample.csv` | Kịch bản thu âm chuẩn gồm **60 bộ ba (180 câu)** cân bằng 3 lớp và phủ đủ thanh điệu tiếng Việt. |

---

## 2. Hướng dẫn Chạy Nhanh (Chưa cần dữ liệu thu âm)

### Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Khởi chạy Web Demo (Gradio)
```powershell
python app_demo.py
```
Truy cập trình duyệt tại: `http://127.0.0.1:7860`

### Khởi chạy Backend API (FastAPI)
```powershell
uvicorn api_server:app --host 127.0.0.1 --port 8000
```
Xem tài liệu Swagger UI tại: `http://127.0.0.1:8000/docs`

### Huấn luyện kiểm chứng mô hình Prosody Predictor & Đánh giá
```powershell
# 1. Huấn luyện kiểm thử với dữ liệu kịch bản tiếng Việt
python prosody_predictor.py --mode synthetic_benchmark --epochs 35

# 2. Chạy đánh giá định lượng & sinh biểu đồ báo cáo vào evaluation/figures/
python evaluate.py --mode triplet_acoustics --num_sentences 5
```

---

## 3. Quy trình Cắm dữ liệu Thu âm Thật (Plug-and-Play khi có audio)

1. Thu âm các câu trong `recording_script_sample.csv` vào `./data/raw_wavs/` (đặt tên theo cột `target_audio_name`, ví dụ `TRIP_001_Q.wav`).
2. Chuẩn hóa âm thanh:
   ```powershell
   python preprocess_audio.py --input_dir ./data/raw_wavs --output_dir ./data/wavs_clean
   ```
3. Chạy Montreal Forced Aligner (MFA) để sinh file `.TextGrid` vào `./data/textgrids/`.
4. Rời rạc hóa 15 cụm & tăng cường dữ liệu:
   ```powershell
   python prepare_prosody_dataset.py --wav_dir ./data/wavs_clean --textgrid_dir ./data/textgrids --metadata_csv ./recording_script_sample.csv --output_dir ./data/processed --augment
   ```
5. Huấn luyện mô hình trên dữ liệu thật:
   ```powershell
   python prosody_predictor.py --mode train --data_path ./data/processed/prosody_dataset.pt --ckpt_dir ./checkpoints --epochs 50
   ```
6. Cho người nghe điền cột `perceived_act` và `mos_naturalness_1_to_5` trong `evaluation/survey_listening_sheet.csv` rồi chạy:
   ```powershell
   python evaluate.py --mode survey --survey_csv ./evaluation/survey_listening_sheet.csv
   ```


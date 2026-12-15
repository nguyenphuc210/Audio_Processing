# Hệ thống Tổng hợp Tiếng nói Hội thoại Tiếng Việt (Conversational TTS)

**Đề tài:** Tổng hợp tiếng nói hội thoại trong ngữ cảnh phân biệt **Câu hỏi (Question)**, **Câu xác nhận (Confirmation)** và **Câu nhắc lại (Repetition)**  
**Học phần:** Xử lý Âm thanh và Tiếng nói

---

## 1. Cấu trúc Mã nguồn & Thành phần Dự án

| Tệp / Thư mục | Chức năng chính |
| :--- | :--- |
| `app_demo.py` | **Lõi xử lý & Web Demo Gradio:** Tích hợp `VieNeu-TTS v3 Turbo` (chuẩn Bắc), `gTTS`, `Edge-TTS`, biến đổi ngữ điệu miền thời gian **Praat TD-PSOLA** (`praat-parselmouth`) + dò ranh giới RMS + `ProsodyPredictor`. |
| `api_server.py` | **Backend REST API (FastAPI):** Phục vụ Web UI tĩnh (`frontend/`) và các endpoint `/health`, `/api/v1/classify-sentence`, `/api/v1/tts`, `/api/v1/tts-triplet`, `/api/v1/audio/{filename}`. |
| `frontend/` | **Giao diện Web HTML/CSS/JS thuần:** Hỗ trợ Tổng hợp & Phân tích chi tiết, So sánh Bộ ba Ngữ điệu trực quan (Chart.js) và cấu hình deploy Vercel. |
| `vietnamese_g2p.py` | Bộ chuyển đổi văn bản sang chuỗi âm vị tiếng Việt kèm nhãn 6 thanh điệu (`0`–`5`, `6` cho ngắt nghỉ `pau`). |
| `preprocess_audio.py` & `create_data_manifest.py` | Tiền xử lý audio (mono 22.05 kHz, cắt khoảng lặng, `-3 dBFS`), kiểm tra toàn vẹn SHA-256 và chia tập `train/val/test` theo `triplet_id`. |
| `align_vietnamese_ctc.py` | Căn chỉnh thời gian tự động (Wav2Vec2 CTC tiếng Việt) xuất `.TextGrid` 2 tiers (`words`, `phones`). |
| `extract_prosody_discrete.py` | Trích xuất log-$F_0$ (pYIN), chuẩn hóa Z-score theo người nói, K-Means 15 cụm $F_0$ và Balanced Clustering 15 cụm Duration. |
| `prepare_prosody_dataset.py` | Đọc file `.TextGrid`, Data Augmentation (chỉ trên tập `train`) và xuất dataset `.pt` chống rò rỉ dữ liệu. |
| `prosody_predictor.py` | Mô hình học sâu PyTorch (`PhonemeTextEncoder` + `ConversationalProsodyPredictor` 2-layer Bi-LSTM + `OrdinalRegressionLoss` 14 ngưỡng). |
| `evaluate.py` | Đánh giá định lượng (`triplet_acoustics`, `reference_compare`) và phân tích khảo sát người nghe (`survey` $\rightarrow$ MOS 95% CI & Confusion Matrix). |
| `recording_script_sample.csv` | Kịch bản thu âm chuẩn gồm **60 bộ ba (180 câu)** cân bằng 3 lớp và phủ đủ thanh điệu tiếng Việt. |

---

## 2. Hướng dẫn Chạy Nhanh (Web UI + API + Demo)

### Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Khởi chạy Web UI + Backend API (Khuyên dùng — cổng 8000)
```powershell
python -X utf8 api_server.py
```
- Giao diện Web chính: `http://127.0.0.1:8000`
- Tài liệu Swagger UI: `http://127.0.0.1:8000/docs`

### Hoặc chạy giao diện Gradio Demo (cổng 7860)
```powershell
python -X utf8 app_demo.py
```

### Đánh giá mô hình & xuất biểu đồ báo cáo
```powershell
# 1. Đánh giá phân tách ngữ điệu & ProsodyPredictor -> evaluation/figures/
python -X utf8 evaluate.py --mode triplet_acoustics --num_sentences 5 --force

# 2. Đối chiếu với audio tham chiếu tập Held-out Test (24 câu)
python -X utf8 evaluate.py --mode reference_compare --generate_test_synth --force
```

---

## 3. Quy trình Huấn luyện trên Bộ Dữ liệu Thật

1. Chuẩn hóa âm thanh thu âm / tổng hợp vào `./data/wavs_clean/` (`python -X utf8 preprocess_audio.py --input_dir ./data/raw_wavs --output_dir ./data/wavs_clean`).
2. Tạo manifest và chia tập theo `triplet_id` (`python -X utf8 create_data_manifest.py`).
3. Căn chỉnh âm vị tiếng Việt sang `.TextGrid` (`python -X utf8 align_vietnamese_ctc.py`).
4. Rời rạc hóa 15 cụm & tăng cường dữ liệu tập train:
   ```powershell
   python -X utf8 prepare_prosody_dataset.py --wav_dir ./data/wavs_clean --textgrid_dir ./data/textgrids --metadata_csv ./data/dataset_manifest.csv --output_dir ./data/processed --augment
   ```
5. Huấn luyện mô hình trên dữ liệu thật:
   ```powershell
   python -X utf8 prosody_predictor.py --mode train --data_path ./data/processed/prosody_dataset.pt --ckpt_dir ./checkpoints --epochs 25 --batch_size 32
   ```
6. Cho người nghe điền cột `perceived_act` và `mos_naturalness_1_to_5` trong `evaluation/survey_listening_sheet.csv` rồi chạy:
   ```powershell
   python -X utf8 evaluate.py --mode survey --survey_csv ./evaluation/survey_listening_sheet.csv
   ```


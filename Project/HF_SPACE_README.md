---
title: VN-ConvTTS Backend API
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# VN-ConvTTS Backend API (FastAPI + ProsodyPredictor + VieNeu-TTS + Praat TD-PSOLA)

Backend API cho đồ án **Tổng hợp Tiếng nói Hội thoại Tiếng Việt** (phân biệt Câu hỏi, Câu xác nhận và Câu nhắc lại).

## Các Endpoint chính
- `GET /health`: Kiểm tra trạng thái API, danh sách giọng đọc và mô hình `ProsodyPredictor`.
- `POST /api/v1/classify-sentence`: Phân loại ngữ cảnh câu tiếng Việt.
- `POST /api/v1/tts`: Tổng hợp tiếng nói theo ngữ cảnh (`rule_based` / `predictor_driven`).
- `POST /api/v1/tts-triplet`: Tổng hợp song song 4 biến thể (`neutral`, `question`, `confirmation`, `repetition`).

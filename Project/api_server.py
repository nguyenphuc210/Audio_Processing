#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Backend REST API (FastAPI) cho Hệ thống Tổng hợp Tiếng nói Hội thoại Tiếng Việt
Thiết kế phục vụ cả chạy cục bộ lẫn triển khai tách Frontend (Vercel) + Backend (HF Spaces / Render / Tunnel):
- GET  /                   (Phục vụ giao diện Web Frontend nếu có thư mục frontend/)
- GET  /health
- POST /api/v1/classify-sentence
- POST /api/v1/tts
- POST /api/v1/tts-triplet
- GET  /api/v1/audio/{filename}
"""

import os
import io
import time
import uuid
import base64
from typing import Optional, Literal
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app_demo import (
    BASE_DIR,
    OUTPUT_DIR,
    VOICE_MAP,
    fetch_base_tts_audio,
    apply_prosody_transformation,
    apply_predictor_driven_td_psola,
    extract_f0_and_metrics,
    trim_and_pad_audio,
    auto_detect_dialogue_act,
    predict_neural_prosody,
    get_neural_prosody_predictor,
    cleanup_old_outputs,
)

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(
    title="Conversational Vietnamese TTS API",
    description="API tổng hợp tiếng nói hội thoại phân biệt Câu hỏi, Câu xác nhận và Câu nhắc lại.",
    version="1.1.0",
)

# Bật CORS để Frontend trên Vercel hoặc localhost gọi API không bị trình duyệt chặn
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

SentenceTypeLiteral = Literal["auto", "neutral", "question", "confirmation", "repetition"]
ProsodyModeLiteral = Literal["rule_based", "predictor_driven"]


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Văn bản tiếng Việt cần phân loại ngữ cảnh.")


class ClassifyResponse(BaseModel):
    text: str
    sentence_type: str
    explanation: str


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Nội dung câu tiếng Việt.")
    sentence_type: SentenceTypeLiteral = Field(default="question", description="Ngữ cảnh: auto, neutral, question, confirmation, repetition")
    speaker_id: int = Field(default=0, ge=0, le=8, description="ID giọng đọc trả về từ /health (0..8)")
    prosody_mode: ProsodyModeLiteral = Field(default="rule_based", description="Chế độ điều biến: rule_based hoặc predictor_driven")
    speed: float = Field(default=1.0, ge=0.7, le=1.3, description="Tốc độ đọc")
    pitch_shift: float = Field(default=0.0, ge=-6.0, le=6.0, description="Dịch chuyển cao độ thủ công (semitones)")
    pitch_range: float = Field(default=1.0, ge=0.5, le=1.5, description="Cường độ biến thiên ngữ điệu")
    return_base64: bool = Field(default=True, description="Trả về chuỗi WAV mã hóa Base64 trong JSON")


class TripletTTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Nội dung câu văn bản cần đối chiếu 4 chế độ ngữ điệu.")
    speaker_id: int = Field(default=0, ge=0, le=8, description="ID giọng đọc trả về từ /health (0..8)")
    prosody_mode: ProsodyModeLiteral = Field(default="rule_based", description="Chế độ điều biến: rule_based hoặc predictor_driven")
    speed: float = Field(default=1.0, ge=0.7, le=1.3, description="Tốc độ đọc")
    pitch_range: float = Field(default=1.0, ge=0.5, le=1.5, description="Cường độ biến thiên ngữ điệu")
    return_base64: bool = Field(default=True, description="Trả về chuỗi WAV mã hóa Base64 cho từng biến thể")


def _map_ui_choice_to_key(choice_str: str) -> str:
    if "Câu hỏi" in choice_str:
        return "question"
    if "Câu xác nhận" in choice_str:
        return "confirmation"
    if "Câu nhắc lại" in choice_str:
        return "repetition"
    return "neutral"


def _encode_wav_base64(y: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_f0_contour_payload(metrics: dict, num_bins: int = 60) -> dict:
    """
    Lấy mẫu đường cong F0 (Hz) theo trục thời gian chuẩn hóa [0..100%] và giây
    để Frontend vẽ trực tiếp bằng Chart.js.
    """
    f0 = metrics["f0"]
    times = metrics["times"]
    valid = metrics["valid"]
    dur = max(float(metrics["duration"]), 1e-4)

    if len(f0) == 0 or np.sum(valid) == 0:
        return {"times_sec": [], "norm_pct": [], "f0_hz": []}

    indices = np.linspace(0, len(f0) - 1, min(num_bins, len(f0))).astype(int)
    times_sec = []
    norm_pct = []
    f0_hz = []
    for idx in indices:
        t_val = float(times[idx])
        times_sec.append(round(t_val, 3))
        norm_pct.append(round(min(100.0, (t_val / dur) * 100.0), 1))
        if valid[idx] and not np.isnan(f0[idx]):
            f0_hz.append(round(float(f0[idx]), 1))
        else:
            f0_hz.append(None)

    return {"times_sec": times_sec, "norm_pct": norm_pct, "f0_hz": f0_hz}


@app.get("/health")
async def health_check():
    predictor_loaded = get_neural_prosody_predictor() is not None
    return {
        "status": "ok",
        "neural_prosody_predictor_loaded": predictor_loaded,
        "available_voices": [
            {"id": i, "label": lbl, "voice_id": vid}
            for i, (lbl, vid) in enumerate(VOICE_MAP.items())
        ],
    }


@app.post("/api/v1/classify-sentence", response_model=ClassifyResponse)
async def classify_sentence(req: ClassifyRequest):
    choice_ui, explanation = auto_detect_dialogue_act(req.text)
    detected_type = _map_ui_choice_to_key(choice_ui)
    return ClassifyResponse(
        text=req.text,
        sentence_type=detected_type,
        explanation=explanation.replace("**", ""),
    )


@app.post("/api/v1/tts")
async def synthesize_tts(req: TTSRequest):
    t0 = time.perf_counter()
    voice_ids = list(VOICE_MAP.values())
    voice_id = voice_ids[req.speaker_id] if req.speaker_id < len(voice_ids) else voice_ids[0]

    act_type = req.sentence_type
    if act_type == "auto":
        choice_ui, _ = auto_detect_dialogue_act(req.text)
        act_type = _map_ui_choice_to_key(choice_ui)

    sr = 22050
    try:
        y_raw = await fetch_base_tts_audio(req.text, voice_id, sr=sr)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Lỗi TTS engine: {e}")

    base_metrics = extract_f0_and_metrics(trim_and_pad_audio(y_raw, sr), sr)
    base_stats = (base_metrics["mu_log"], base_metrics["sigma_log"])

    effective_mode = req.prosody_mode
    if req.prosody_mode == "predictor_driven":
        if get_neural_prosody_predictor() is None:
            effective_mode = "rule_based"
        y_out, split_times = apply_predictor_driven_td_psola(
            y_raw, sr,
            text=req.text,
            sentence_type=act_type,
            voice_id=voice_id,
            manual_pitch_shift=req.pitch_shift,
            speed_scale=req.speed,
            pitch_range_scale=req.pitch_range,
        )
    else:
        y_out, split_times = apply_prosody_transformation(
            y_raw, sr,
            sentence_type=act_type,
            manual_pitch_shift=req.pitch_shift,
            speed_scale=req.speed,
            pitch_range_scale=req.pitch_range,
        )
    metrics = extract_f0_and_metrics(y_out, sr, base_stats=base_stats)
    neural_pred = predict_neural_prosody(req.text, act_type, voice_id=voice_id)

    cleanup_old_outputs()
    filename = f"api_{act_type}_{uuid.uuid4().hex[:6]}.wav"
    out_path = os.path.join(OUTPUT_DIR, filename)
    sf.write(out_path, y_out, sr, subtype="PCM_16")

    audio_b64: Optional[str] = _encode_wav_base64(y_out, sr) if req.return_base64 else None
    elapsed = time.perf_counter() - t0
    rtf = elapsed / max(metrics["duration"], 1e-4)

    return {
        "text": req.text,
        "sentence_type": act_type,
        "prosody_mode": req.prosody_mode,
        "effective_prosody_mode": effective_mode,
        "voice_id": voice_id,
        "sample_rate": sr,
        "duration_sec": round(metrics["duration"], 3),
        "processing_sec": round(elapsed, 3),
        "rtf": round(rtf, 3),
        "split_times_sec": [round(float(t), 3) for t in split_times],
        "acoustic_metrics": {
            "mean_f0_hz": round(metrics["mean_f0"], 2),
            "min_f0_hz": round(metrics["min_f0"], 2),
            "max_f0_hz": round(metrics["max_f0"], 2),
            "head_f0_hz": round(metrics["head_f0"], 2),
            "tail_f0_hz": round(metrics["tail_f0"], 2),
            "range_f0_hz": round(metrics["range_f0"], 2),
            "acoustic_f0_tokens_15": metrics["tokens_f0"],
        },
        "f0_contour": _build_f0_contour_payload(metrics),
        "neural_prosody_prediction": neural_pred,
        "wav_filename": filename,
        "wav_file": out_path,
        "audio_base64": audio_b64,
    }


@app.post("/api/v1/tts-triplet")
async def synthesize_tts_triplet(req: TripletTTSRequest):
    """Sinh đồng thời 4 phiên bản (Neutral, Question, Confirmation, Repetition) từ cùng 1 câu."""
    t0 = time.perf_counter()
    voice_ids = list(VOICE_MAP.values())
    voice_id = voice_ids[req.speaker_id] if req.speaker_id < len(voice_ids) else voice_ids[0]
    sr = 22050

    try:
        y_raw = await fetch_base_tts_audio(req.text, voice_id, sr=sr)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Lỗi TTS engine: {e}")

    y_clean = trim_and_pad_audio(y_raw, sr)
    base_m = extract_f0_and_metrics(y_clean, sr)
    base_stats = (base_m["mu_log"], base_m["sigma_log"])

    cleanup_old_outputs()
    variants = {}
    for act in ["neutral", "question", "confirmation", "repetition"]:
        if req.prosody_mode == "predictor_driven" and act != "neutral":
            y_out, _ = apply_predictor_driven_td_psola(
                y_raw, sr,
                text=req.text,
                sentence_type=act,
                voice_id=voice_id,
                manual_pitch_shift=0.0,
                speed_scale=req.speed,
                pitch_range_scale=req.pitch_range,
            )
        else:
            y_out, _ = apply_prosody_transformation(
                y_raw, sr,
                sentence_type=act,
                manual_pitch_shift=0.0,
                speed_scale=req.speed,
                pitch_range_scale=req.pitch_range,
            )
        m = extract_f0_and_metrics(y_out, sr, base_stats=base_stats)
        filename = f"api_triplet_{act}_{uuid.uuid4().hex[:6]}.wav"
        out_path = os.path.join(OUTPUT_DIR, filename)
        sf.write(out_path, y_out, sr, subtype="PCM_16")

        variants[act] = {
            "sentence_type": act,
            "duration_sec": round(m["duration"], 3),
            "acoustic_metrics": {
                "mean_f0_hz": round(m["mean_f0"], 2),
                "head_f0_hz": round(m["head_f0"], 2),
                "tail_f0_hz": round(m["tail_f0"], 2),
                "range_f0_hz": round(m["range_f0"], 2),
                "acoustic_f0_tokens_15": m["tokens_f0"],
            },
            "f0_contour": _build_f0_contour_payload(m, num_bins=50),
            "neural_prosody_prediction": predict_neural_prosody(req.text, act, voice_id=voice_id) if act != "neutral" else None,
            "wav_filename": filename,
            "audio_base64": _encode_wav_base64(y_out, sr) if req.return_base64 else None,
        }

    base_head = variants["neutral"]["acoustic_metrics"]["head_f0_hz"]
    base_tail = variants["neutral"]["acoustic_metrics"]["tail_f0_hz"]
    for act in variants:
        am = variants[act]["acoustic_metrics"]
        am["delta_head_hz"] = round(am["head_f0_hz"] - base_head, 2)
        am["delta_tail_hz"] = round(am["tail_f0_hz"] - base_tail, 2)

    return {
        "text": req.text,
        "voice_id": voice_id,
        "sample_rate": sr,
        "processing_sec": round(time.perf_counter() - t0, 3),
        "variants": variants,
    }


@app.get("/api/v1/audio/{filename}")
async def get_audio_file(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(OUTPUT_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh.")
    return FileResponse(path, media_type="audio/wav", filename=safe_name)


# Phục vụ giao diện web HTML tĩnh khi chạy FastAPI cục bộ hoặc trên Hugging Face Spaces
if os.path.isdir(FRONTEND_DIR):
    @app.get("/", include_in_schema=False)
    async def serve_frontend_index():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
elif os.path.exists(os.path.join(BASE_DIR, "index.html")):
    @app.get("/", include_in_schema=False)
    async def serve_root_index():
        return FileResponse(os.path.join(BASE_DIR, "index.html"))

    @app.get("/app.js", include_in_schema=False)
    async def serve_root_js():
        return FileResponse(os.path.join(BASE_DIR, "app.js"))

    @app.get("/styles.css", include_in_schema=False)
    async def serve_root_css():
        return FileResponse(os.path.join(BASE_DIR, "styles.css"))
else:
    @app.get("/", include_in_schema=False)
    async def serve_api_root():
        return {"status": "ok", "service": "Conversational Vietnamese TTS API"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

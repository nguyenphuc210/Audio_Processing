#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Smoke test tu dong kiem tra tinh nhat quan cua du lieu, checkpoint ProsodyPredictor,
anh xa speaker ID (el_nam / el_nu) va schema cac endpoint FastAPI.
"""

import csv
from pathlib import Path
import torch
from fastapi.testclient import TestClient

import soundfile as sf
from app_demo import predict_neural_prosody, get_neural_prosody_predictor, apply_predictor_driven_td_psola
from api_server import app

PROJECT_DIR = Path(__file__).resolve().parent


def test_data_artifacts():
    manifest = PROJECT_DIR / "data" / "dataset_manifest.csv"
    wavs_dir = PROJECT_DIR / "data" / "wavs_clean"
    tg_dir = PROJECT_DIR / "data" / "textgrids"
    ds_path = PROJECT_DIR / "data" / "processed" / "prosody_dataset.pt"

    assert manifest.exists(), f"Missing {manifest}"
    with manifest.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 162, f"Expected 162 manifest rows, got {len(rows)}"

    wav_count = len(list(wavs_dir.glob("*.wav")))
    tg_count = len(list(tg_dir.glob("*.TextGrid")))
    assert wav_count == 162, f"Expected 162 clean WAVs, got {wav_count}"
    assert tg_count == 162, f"Expected 162 TextGrids, got {tg_count}"

    ds = torch.load(ds_path, map_location="cpu", weights_only=False)
    assert len(ds["samples"]) == 1530, f"Expected 1530 tensor samples, got {len(ds['samples'])}"
    assert len(ds["ph2id"]) == 65, f"Expected 65 phoneme vocab, got {len(ds['ph2id'])}"
    print("[PASS] Data artifacts: 162 WAV, 162 TextGrid, 1,530 tensor samples, 65 phonemes.")


def test_predictor_and_speaker_mapping():
    loaded = get_neural_prosody_predictor()
    assert loaded is not None, "Failed to load checkpoints/prosody_predictor_best.pt"

    res_male = predict_neural_prosody("Chiều nay nhóm mình họp lúc năm giờ đúng không?", "question", voice_id="vieneu:Hải Đăng")
    res_female = predict_neural_prosody("Chiều nay nhóm mình họp lúc năm giờ đúng không?", "question", voice_id="vieneu:Ngọc Huyền")
    assert res_male is not None and res_female is not None
    assert res_male["speaker_name"] == "el_nam", f"Unexpected male mapping: {res_male['speaker_name']}"
    assert res_female["speaker_name"] == "el_nu", f"Unexpected female mapping: {res_female['speaker_name']}"
    assert len(res_male["f0"]) == len(res_male["phonemes"]) == len(res_male["dur"])
    sample_wav = next((PROJECT_DIR / "data" / "wavs_clean").glob("*.wav"))
    y_s, sr_s = sf.read(str(sample_wav))
    y_pred, _ = apply_predictor_driven_td_psola(
        y_s, sr_s,
        text="Chiều nay nhóm mình họp lúc năm giờ đúng không?",
        sentence_type="question",
        voice_id="vieneu:Hải Đăng",
    )
    assert len(y_pred) > int(0.5 * sr_s), "Predictor-driven TD-PSOLA output too short"
    print(f"[PASS] ProsodyPredictor inference & predictor-driven TD-PSOLA OK (male={res_male['speaker_name']}, female={res_female['speaker_name']}, out_samples={len(y_pred)}).")


def test_api_schema():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200, f"/health failed: {r_health.status_code}"
    data_h = r_health.json()
    assert data_h.get("status") == "ok"
    assert len(data_h.get("available_voices", [])) == 9, f"Expected 9 voices, got {len(data_h.get('available_voices', []))}"
    assert data_h.get("neural_prosody_predictor_loaded") is True

    r_cls = client.post("/api/v1/classify-sentence", json={"text": "Chiều nay nhóm mình họp lúc năm giờ đúng không?"})
    assert r_cls.status_code == 200, f"/api/v1/classify-sentence failed: {r_cls.status_code}"
    assert r_cls.json().get("sentence_type") == "question"
    r_bad = client.post("/api/v1/tts", json={"text": "Xin chào", "speaker_id": 9})
    assert r_bad.status_code == 422, f"Expected 422 for speaker_id=9, got {r_bad.status_code}"
    print("[PASS] FastAPI schema OK (/health=9 voices, /api/v1/classify-sentence=question, speaker_id=9 -> HTTP 422).")


if __name__ == "__main__":
    test_data_artifacts()
    test_predictor_and_speaker_mapping()
    test_api_schema()
    print("[ALL SMOKE TESTS PASSED]")

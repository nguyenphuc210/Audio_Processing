#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Hệ thống Tổng hợp Tiếng nói Hội thoại Tiếng Việt (Conversational TTS)
Phân biệt: Câu hỏi (Question) - Câu xác nhận (Confirmation) - Câu nhắc lại (Repetition)
Đồ án môn: Xử lý Âm thanh và Tiếng nói

Phiên bản nâng cấp:
1. Tự động dò ranh giới âm tiết/cụm từ theo cực tiểu năng lượng RMS (Acoustic Boundary Snapping).
2. Biến đổi đường cong cao độ (Progressive Pitch Contour) bảo toàn độ mượt và thanh điệu tiếng Việt.
3. Tích hợp lượng tử hóa nhãn ngữ điệu rời rạc 15 cụm (Discrete F0 Tokens 1..15) theo bài báo Samsung AI (Paper.pdf).
4. Tab 2: So sánh song song Bộ ba Ngữ điệu (Triplet Comparison) trên cùng 1 văn bản + Biểu đồ chồng đường cong F0.
"""

import os
import re
import time
import uuid
import glob
import asyncio
import tempfile
import threading
import numpy as np
import librosa
import librosa.display
import soundfile as sf
import parselmouth
from parselmouth.praat import call
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import edge_tts
from gtts import gTTS
import torch
import gradio as gr

from vietnamese_g2p import text_to_phoneme_sequence
from prosody_predictor import (
    ConversationalProsodyPredictor,
    ACT_NAME_TO_ID,
    decode_ordinal_logits,
)

# Thiết lập cấu hình biểu đồ
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 0.8

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "demo_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PREDICTOR_CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "prosody_predictor_best.pt")
if not os.path.exists(PREDICTOR_CKPT_PATH):
    _alt_ckpt = os.path.join(BASE_DIR, "prosody_predictor_best.pt")
    if os.path.exists(_alt_ckpt):
        PREDICTOR_CKPT_PATH = _alt_ckpt
_PREDICTOR_CACHE = None


def get_neural_prosody_predictor():
    """Tải mô hình PyTorch ProsodyPredictor đã huấn luyện (nếu có checkpoint)."""
    global _PREDICTOR_CACHE
    if _PREDICTOR_CACHE is not None:
        return _PREDICTOR_CACHE
    if not os.path.exists(PREDICTOR_CKPT_PATH):
        return None
    try:
        ckpt = torch.load(PREDICTOR_CKPT_PATH, map_location="cpu", weights_only=False)
        ph2id = ckpt["ph2id"]
        spk2id = ckpt["spk2id"]
        model = ConversationalProsodyPredictor(
            vocab_size=len(ph2id),
            num_speakers=max(2, len(spk2id)),
            num_acts=3,
            num_clusters=15,
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _PREDICTOR_CACHE = (model, ph2id, spk2id)
        return _PREDICTOR_CACHE
    except Exception:
        return None


def resolve_predictor_speaker_id(voice_id: str | None, spk2id: dict) -> tuple[int, str]:
    """Ánh xạ giọng đọc demo/API (nam/nữ) về speaker_id tương ứng trong mô hình ProsodyPredictor."""
    female_markers = ("Ngọc Huyền", "Trúc Ly", "gtts:vi", "HoaiMy", "Hoài My")
    if voice_id and any(m in str(voice_id) for m in female_markers):
        spk_name = "el_nu"
        return int(spk2id.get("el_nu", 1)), spk_name
    spk_name = "el_nam"
    return int(spk2id.get("el_nam", 0)), spk_name


def predict_neural_prosody(text: str, act_key: str, voice_id: str | None = None):
    """Dự đoán chuỗi nhãn F0 & Duration (1..15) ở cấp độ âm vị bằng PyTorch ProsodyPredictor."""
    loaded = get_neural_prosody_predictor()
    if loaded is None or act_key not in ACT_NAME_TO_ID:
        return None
    model, ph2id, spk2id = loaded
    phs, tones = text_to_phoneme_sequence(text)
    if not phs:
        return None
    spk_idx, spk_name = resolve_predictor_speaker_id(voice_id, spk2id)
    ph_ids = torch.tensor([[ph2id.get(p, ph2id["<unk>"]) for p in phs]], dtype=torch.long)
    tone_ids = torch.tensor([tones], dtype=torch.long)
    act_tensor = torch.tensor([ACT_NAME_TO_ID[act_key]], dtype=torch.long)
    spk_tensor = torch.tensor([spk_idx], dtype=torch.long)
    with torch.no_grad():
        f0_logits, dur_logits = model(ph_ids, tone_ids, act_tensor, spk_tensor)
        f0_pred = decode_ordinal_logits(f0_logits)[0].tolist()
        dur_pred = decode_ordinal_logits(dur_logits)[0].tolist()
    f0_clean = [0 if p == "pau" else v for p, v in zip(phs, f0_pred)]
    dur_clean = [0 if p == "pau" else v for p, v in zip(phs, dur_pred)]
    return {"phonemes": phs, "f0": f0_clean, "dur": dur_clean, "speaker_id": spk_idx, "speaker_name": spk_name}


_CLUSTER_STATS_CACHE = None


def get_prosody_cluster_stats():
    """Tải tâm cụm F0 (15 cụm Z-score) và thống kê speaker từ prosody_dataset.pt."""
    global _CLUSTER_STATS_CACHE
    if _CLUSTER_STATS_CACHE is not None:
        return _CLUSTER_STATS_CACHE
    ds_path = os.path.join(BASE_DIR, "data", "processed", "prosody_dataset.pt")
    if not os.path.exists(ds_path):
        _alt_ds = os.path.join(BASE_DIR, "prosody_dataset.pt")
        if os.path.exists(_alt_ds):
            ds_path = _alt_ds
    f0_centers = np.linspace(-2.0, 2.0, 15, dtype=np.float64)
    speaker_stats = {"el_nam": (5.0544, 0.2124), "el_nu": (5.5435, 0.2083)}
    if os.path.exists(ds_path):
        try:
            ds = torch.load(ds_path, map_location="cpu", weights_only=False)
            if "f0_centers" in ds:
                f0_centers = np.asarray(ds["f0_centers"], dtype=np.float64).reshape(-1)
            if "speaker_stats" in ds:
                speaker_stats = ds["speaker_stats"]
        except Exception:
            pass
    _CLUSTER_STATS_CACHE = (f0_centers, speaker_stats)
    return _CLUSTER_STATS_CACHE


def apply_predictor_driven_td_psola(
    y: np.ndarray,
    sr: int,
    text: str,
    sentence_type: str,
    voice_id: str | None = None,
    manual_pitch_shift: float = 0.0,
    speed_scale: float = 1.0,
    pitch_range_scale: float = 1.0,
):
    """
    Điều biến ngữ điệu trực tiếp từ chuỗi nhãn 15 cụm F0 & Duration do mạng
    ConversationalProsodyPredictor dự đoán (sát quy trình bài báo Ellinas et al., 2023):
    - Dự đoán nhãn (1..15) cho cả 3 hành vi (Q/C/R) của cùng câu và tách phần dư ngữ cảnh
      delta_z_i = z_i(act) - mean_act(z_i) để bảo toàn thanh điệu tự thân của giọng nền.
    - Chuyển delta_z_i sang bán cung bằng sigma_log của speaker (el_nam/el_nu) và ánh xạ
      vào PitchTier, đồng thời ánh xạ phần dư Duration vào DurationTier của Praat TD-PSOLA.
    """
    y_clean = trim_and_pad_audio(y, sr)
    if len(y_clean) == 0 or sentence_type == "neutral":
        return apply_prosody_transformation(
            y, sr, "neutral",
            manual_pitch_shift=manual_pitch_shift,
            speed_scale=speed_scale,
            pitch_range_scale=pitch_range_scale,
        )

    preds = {}
    for act in ("question", "confirmation", "repetition"):
        res = predict_neural_prosody(text, act, voice_id=voice_id)
        if res is None:
            return apply_prosody_transformation(
                y, sr, sentence_type,
                manual_pitch_shift=manual_pitch_shift,
                speed_scale=speed_scale,
                pitch_range_scale=pitch_range_scale,
            )
        preds[act] = res

    if sentence_type not in preds:
        return y_clean, []

    f0_centers, speaker_stats = get_prosody_cluster_stats()
    spk_name = preds[sentence_type].get("speaker_name", "el_nam")
    _, sigma_log = speaker_stats.get(spk_name, (5.0544, 0.2124))
    ln2_over_12 = np.log(2.0) / 12.0

    phs = preds[sentence_type]["phonemes"]
    valid_idx = [i for i, p in enumerate(phs) if p != "pau"]
    if len(valid_idx) < 2:
        return y_clean, []

    def _to_z(seq):
        return np.array([f0_centers[min(max(int(seq[i]) - 1, 0), len(f0_centers) - 1)] for i in valid_idx], dtype=np.float64)

    def _to_d(seq):
        return np.array([float(seq[i]) for i in valid_idx], dtype=np.float64)

    z_all = np.stack([_to_z(preds[a]["f0"]) for a in ("question", "confirmation", "repetition")], axis=0)
    d_all = np.stack([_to_d(preds[a]["dur"]) for a in ("question", "confirmation", "repetition")], axis=0)

    z_mean = np.mean(z_all, axis=0)
    d_mean = np.mean(d_all, axis=0)

    z_target = _to_z(preds[sentence_type]["f0"])
    d_target = _to_d(preds[sentence_type]["dur"])

    # Phần dư ngữ điệu do hành vi hội thoại tạo ra (đơn vị semitone)
    delta_st = ((z_target - z_mean) * float(sigma_log) / ln2_over_12) * float(pitch_range_scale)
    # Làm mượt nhẹ trên chuỗi âm vị để tránh bậc thang đột ngột giữa các âm tiết
    if len(delta_st) >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        delta_st = np.convolve(np.pad(delta_st, (1, 1), mode="edge"), kernel, mode="valid")
    delta_st = np.clip(delta_st, -4.5, 4.5)

    # Hệ số trường độ tương đối từ phần dư cụm Duration (1..15)
    inv_speed = 1.0 / max(0.5, float(speed_scale))
    dur_factors = np.clip(1.0 + 0.035 * (d_target - d_mean), 0.84, 1.20) * inv_speed
    if len(dur_factors) >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        dur_factors = np.convolve(np.pad(dur_factors, (1, 1), mode="edge"), kernel, mode="valid")

    dur = len(y_clean) / float(sr)
    pos_t = np.linspace(0.02 * dur, 0.98 * dur, len(valid_idx))

    def _pred_pitch_fn(t_val: float, _d: float) -> float:
        st_val = float(np.interp(t_val, pos_t, delta_st))
        return float(manual_pitch_shift) + st_val

    # Lấy tối đa 12 điểm nút DurationTier phân bố đều dọc câu để tránh quá dày
    step_idx = np.linspace(0, len(valid_idx) - 1, min(12, len(valid_idx))).astype(int)
    dur_pts = [(float(pos_t[i]), float(dur_factors[i])) for i in step_idx]

    y_out = _apply_td_psola(y_clean, sr, _pred_pitch_fn, dur_pts)
    peak = float(np.max(np.abs(y_out))) if len(y_out) > 0 else 0.0
    if peak > 1e-6:
        y_out = y_out * (0.92 / peak)
    return y_out.astype(np.float32), []

VOICE_MAP = {
    "Nam (Hải Đăng - Chuẩn Bắc ⭐)": "vieneu:Hải Đăng",
    "Nam (Phạm Tuyên - Chuẩn Bắc)": "vieneu:Phạm Tuyên",
    "Nam (Quốc Tuấn - Chuẩn Bắc)": "vieneu:Quốc Tuấn",
    "Nam (Minh Đức - Bắc, Tin tức)": "vieneu:Minh Đức",
    "Nữ (Ngọc Huyền - Chuẩn Bắc ⭐)": "vieneu:Ngọc Huyền",
    "Nữ (Trúc Ly - Chuẩn Bắc)": "vieneu:Trúc Ly",
    "Nữ (Google TTS - Chuẩn Bắc)": "gtts:vi",
    "Nam (Nam Minh - Miền Nam)": "vi-VN-NamMinhNeural",
    "Nữ (Hoài My - Miền Nam)": "vi-VN-HoaiMyNeural",
}
DEFAULT_VOICE_KEY = next(iter(VOICE_MAP.keys()))

SENTENCE_TYPE_CHOICES = [
    "⚪ Trung tính / Gốc (Neutral Baseline)",
    "❓ Câu hỏi (Question) — Lên giọng cuối câu, kéo dài âm tiết cuối",
    "✅ Câu xác nhận (Confirmation) — Xuống giọng cuối câu, dứt khoát quả quyết",
    "🔄 Câu nhắc lại (Repetition) — Nhấn mạnh cao độ ở từ khóa, ngắt nghỉ nhẹ",
]

# 15 tâm cụm z-score F0 chuẩn hóa tham chiếu (từ -2.1 đến +2.1 sigma) theo bài báo Samsung
REFERENCE_F0_CENTERS = np.linspace(-2.1, 2.1, 15)


def cleanup_old_outputs(max_keep: int = 30):
    """Dọn bớt file sinh ra quá cũ trong demo_outputs để tránh đầy thư mục."""
    wav_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "out_*.wav")), key=os.path.getmtime)
    if len(wav_files) > max_keep:
        for old_f in wav_files[:-max_keep]:
            try:
                os.remove(old_f)
            except OSError:
                pass


def trim_and_pad_audio(y: np.ndarray, sr: int, top_db: float = 28.0, pad_ms: int = 40) -> np.ndarray:
    """Cắt bỏ khoảng lặng thừa ở 2 đầu và đệm 40ms sạch để trích xuất F0 ổn định."""
    if len(y) == 0:
        return y
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if len(trimmed) == 0:
        return y
    pad_samples = int(sr * (pad_ms / 1000.0))
    return np.pad(trimmed, (pad_samples, pad_samples), mode='constant')


def find_acoustic_split_point(
    y: np.ndarray,
    sr: int,
    target_ratio: float,
    search_window_ratio: float = 0.12
) -> int:
    """
    Dò điểm ranh giới âm tiết/cụm từ gần vị trí target_ratio bằng cách tìm
    cực tiểu năng lượng ngắn hạn (RMS energy valley), tránh cắt ngang nguyên âm.
    """
    total_len = len(y)
    if total_len < int(sr * 0.3):
        return int(total_len * target_ratio)

    hop_length = 128
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=hop_length)[0]
    # Làm mượt đường bao năng lượng
    kernel = np.ones(5) / 5.0
    rms_smooth = np.convolve(rms, kernel, mode='same')

    num_frames = len(rms_smooth)
    min_frame = max(1, int(num_frames * max(0.15, target_ratio - search_window_ratio)))
    max_frame = min(num_frames - 2, int(num_frames * min(0.90, target_ratio + search_window_ratio)))

    if min_frame >= max_frame:
        return int(total_len * target_ratio)

    best_frame = min_frame + int(np.argmin(rms_smooth[min_frame:max_frame + 1]))
    split_sample = min(max(int(best_frame * hop_length), int(total_len * 0.12)), int(total_len * 0.92))
    return split_sample


def smooth_crossfade(seg_a: np.ndarray, seg_b: np.ndarray, sr: int, fade_ms: int = 35) -> np.ndarray:
    """Nối 2 đoạn âm thanh bằng cross-fade đường cong cosine mượt mà."""
    if len(seg_a) == 0:
        return seg_b
    if len(seg_b) == 0:
        return seg_a
    cross_len = min(int(sr * (fade_ms / 1000.0)), len(seg_a) // 2, len(seg_b) // 2)
    if cross_len <= 1:
        return np.concatenate([seg_a, seg_b])

    t = np.linspace(0.0, np.pi / 2.0, cross_len)
    fade_out = np.cos(t) ** 2
    fade_in = np.sin(t) ** 2

    out_a = seg_a.copy()
    out_a[-cross_len:] = out_a[-cross_len:] * fade_out + seg_b[:cross_len] * fade_in
    return np.concatenate([out_a, seg_b[cross_len:]])


def _cosine_ease(x: float) -> float:
    """Nội suy đường cong cosine mượt trên đoạn [0, 1]."""
    x_clamped = min(1.0, max(0.0, float(x)))
    return 0.5 * (1.0 - np.cos(np.pi * x_clamped))


def _apply_td_psola(
    y: np.ndarray,
    sr: int,
    pitch_shift_fn,
    duration_points: list[tuple[float, float]],
) -> np.ndarray:
    """
    Biến đổi ngữ điệu bằng Praat TD-PSOLA (Time-Domain Pitch-Synchronous Overlap-Add)
    trong một lượt duy nhất, tránh hiện tượng méo pha / loãng âm cuối câu của Phase Vocoder.
    """
    dur = len(y) / float(sr)
    if dur < 0.12:
        return y.copy()

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.01, 55.0, 500.0)
    pitch_tier = call(manip, "Extract pitch tier")
    dur_tier = call(manip, "Extract duration tier")

    n_pts = int(call(pitch_tier, "Get number of points"))
    if n_pts > 0:
        new_pts = []
        for i in range(1, n_pts + 1):
            t_val = float(call(pitch_tier, "Get time from index", i))
            f0_hz = float(call(pitch_tier, "Get value at index", i))
            st_shift = float(pitch_shift_fn(t_val, dur))
            target_f0 = f0_hz * (2.0 ** (st_shift / 12.0))
            target_f0 = min(550.0, max(50.0, target_f0))
            new_pts.append((t_val, target_f0))

        call(pitch_tier, "Remove points between", 0.0, dur + 1.0)
        for t_val, target_f0 in new_pts:
            call(pitch_tier, "Add point", t_val, target_f0)
        call([manip, pitch_tier], "Replace pitch tier")

    if duration_points:
        call(dur_tier, "Remove points between", 0.0, dur + 1.0)
        for t_val, factor in sorted(duration_points, key=lambda p: p[0]):
            t_clamped = min(max(0.0, float(t_val)), dur)
            call(dur_tier, "Add point", t_clamped, float(max(0.4, min(2.2, factor))))
        call([manip, dur_tier], "Replace duration tier")

    resynth = call(manip, "Get resynthesis (overlap-add)")
    y_out = np.asarray(resynth.values[0], dtype=np.float32)
    if y_out.size == 0:
        return y.copy()
    return y_out


def apply_prosody_transformation(
    y: np.ndarray,
    sr: int,
    sentence_type: str,
    manual_pitch_shift: float = 0.0,
    speed_scale: float = 1.0,
    pitch_range_scale: float = 1.0
):
    """
    Biến đổi ngữ điệu bằng Praat TD-PSOLA kết hợp Acoustic Boundary Snapping:
    - neutral: Giữ nguyên bản gốc chuẩn hóa (chỉ dùng TD-PSOLA nếu có chỉnh slider thủ công).
    - question: Nâng cao độ tăng tiến mượt theo đường cong cosine ở phần cuối câu (+2.6 st), không làm nhòe/loãng âm đuôi.
    - confirmation: Hạ dốc cao độ dứt khoát ở đuôi câu (-2.0 st), nhịp điệu gọn gàng.
    - repetition: Nhấn cao độ trọng tâm đầu câu (+2.6 st), ngắt nghỉ vi mô 65ms, phần sau nâng nhẹ (+1.0 st).
    Trả về: (y_transformed, split_times_sec)
    """
    y_clean = trim_and_pad_audio(y, sr)
    total_len = len(y_clean)
    if total_len == 0:
        return y_clean, []

    dur = total_len / float(sr)
    inv_speed = 1.0 / max(0.5, float(speed_scale))
    split_times = []

    if sentence_type == "question":
        split_pt = find_acoustic_split_point(y_clean, sr, target_ratio=0.70, search_window_ratio=0.10)
        tail = y_clean[split_pt:]
        sub_pt = find_acoustic_split_point(tail, sr, target_ratio=0.45, search_window_ratio=0.15) if len(tail) > int(sr * 0.25) else int(len(tail) * 0.5)
        t_split = split_pt / float(sr)
        t_ramp_start = max(0.0, t_split - 0.06)
        t_peak = min(dur, (split_pt + sub_pt) / float(sr) + 0.06)

        def _q_shift(t_val: float, _d: float) -> float:
            if t_val <= t_ramp_start:
                return manual_pitch_shift
            span = max(0.08, t_peak - t_ramp_start)
            alpha = _cosine_ease((t_val - t_ramp_start) / span)
            return manual_pitch_shift + (2.6 * pitch_range_scale) * alpha

        t_pad_guard = max(t_split + 0.03, dur - 0.045)
        dur_pts = [
            (0.0, inv_speed),
            (t_split, inv_speed),
            (min(dur, t_split + 0.025), 1.05 * inv_speed),
            (min(dur, t_pad_guard), 1.05 * inv_speed),
            (dur, inv_speed),
        ]
        transformed = _apply_td_psola(y_clean, sr, _q_shift, dur_pts)
        split_times.append(t_split * inv_speed)

    elif sentence_type == "confirmation":
        split_pt = find_acoustic_split_point(y_clean, sr, target_ratio=0.72, search_window_ratio=0.10)
        t_split = split_pt / float(sr)
        t_ramp_start = max(0.0, t_split - 0.06)
        t_end_target = min(dur, max(t_ramp_start + 0.10, dur - 0.06))

        def _c_shift(t_val: float, _d: float) -> float:
            if t_val <= t_ramp_start:
                return manual_pitch_shift
            span = max(0.08, t_end_target - t_ramp_start)
            alpha = _cosine_ease((t_val - t_ramp_start) / span)
            return manual_pitch_shift + (-2.0 * pitch_range_scale) * alpha

        dur_pts = [
            (0.0, inv_speed),
            (t_split, inv_speed),
            (min(dur, t_split + 0.02), 0.95 * inv_speed),
            (dur, 0.95 * inv_speed),
        ]
        transformed = _apply_td_psola(y_clean, sr, _c_shift, dur_pts)
        split_times.append(t_split * inv_speed)

    elif sentence_type == "repetition":
        split_pt = find_acoustic_split_point(y_clean, sr, target_ratio=0.40, search_window_ratio=0.12)
        t_split = split_pt / float(sr)
        t_trans_a = max(0.02, t_split - 0.035)
        t_trans_b = min(dur, t_split + 0.035)

        def _r_shift(t_val: float, _d: float) -> float:
            hi = 2.6 * pitch_range_scale
            lo = 1.0 * pitch_range_scale
            if t_val <= t_trans_a:
                return manual_pitch_shift + hi
            if t_val >= t_trans_b:
                return manual_pitch_shift + lo
            alpha = _cosine_ease((t_val - t_trans_a) / max(1e-4, t_trans_b - t_trans_a))
            return manual_pitch_shift + hi + (lo - hi) * alpha

        focus_factor = 1.06
        dur_pts = [
            (0.0, focus_factor * inv_speed),
            (max(0.0, t_split - 0.01), focus_factor * inv_speed),
            (min(dur, t_split + 0.02), inv_speed),
            (dur, inv_speed),
        ]
        psola_out = _apply_td_psola(y_clean, sr, _r_shift, dur_pts)

        # Chèn khoảng nghỉ vi mô 65ms tại ranh giới sau khi resynth
        out_split_idx = min(max(int(round(t_split * focus_factor * inv_speed * sr)), 1), len(psola_out) - 1)
        seg_a = psola_out[:out_split_idx].copy()
        seg_b = psola_out[out_split_idx:].copy()
        fade_n = min(int(sr * 0.006), len(seg_a) // 4, len(seg_b) // 4)
        if fade_n > 1:
            seg_a[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            seg_b[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        pause = np.zeros(int(sr * 0.065), dtype=np.float32)
        transformed = np.concatenate([seg_a, pause, seg_b])
        split_times.append(out_split_idx / float(sr))

    else:
        if manual_pitch_shift != 0.0 or speed_scale != 1.0:
            transformed = _apply_td_psola(
                y_clean,
                sr,
                lambda _t, _d: manual_pitch_shift,
                [(0.0, inv_speed), (dur, inv_speed)],
            )
        else:
            transformed = y_clean.copy()

    # Chuẩn hóa biên độ -3 dBFS
    peak = np.max(np.abs(transformed))
    if peak > 0:
        transformed = transformed * (0.707 / peak)

    return transformed, split_times


def extract_f0_and_metrics(y: np.ndarray, sr: int, base_stats=None):
    """
    Trích xuất đường cong F0 bằng pYIN, thống kê chỉ số vùng đầu/đuôi và
    lượng tử hóa thành chuỗi 8 nhãn rời rạc (1..15) theo bài báo Samsung.
    """
    hop_length = 256
    f0, voiced_flag, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, hop_length=hop_length)
    f0_times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    valid_mask = ~np.isnan(f0) & voiced_flag

    if np.sum(valid_mask) < 3:
        return {
            "f0": f0, "times": f0_times, "valid": valid_mask,
            "mean_f0": 0.0, "min_f0": 0.0, "max_f0": 0.0, "range_f0": 0.0,
            "head_f0": 0.0, "tail_f0": 0.0, "duration": len(y) / sr,
            "tokens_f0": [], "mu_log": np.log(180.0), "sigma_log": 0.15
        }

    valid_f0 = f0[valid_mask]
    valid_t = f0_times[valid_mask]
    total_dur = len(y) / sr

    head_vals = valid_f0[valid_t <= total_dur * 0.40]
    tail_vals = valid_f0[valid_t >= total_dur * 0.70]

    mean_f0 = float(np.mean(valid_f0))
    min_f0 = float(np.min(valid_f0))
    max_f0 = float(np.max(valid_f0))
    head_f0 = float(np.mean(head_vals)) if len(head_vals) > 0 else mean_f0
    tail_f0 = float(np.mean(tail_vals)) if len(tail_vals) > 0 else mean_f0

    # Lượng tử hóa thành 8 đoạn đại diện với 15 nhãn rời rạc (1..15) theo chuẩn bài báo
    log_f0 = np.log(valid_f0)
    if base_stats is not None:
        mu_log, sigma_log = base_stats
    else:
        mu_log = float(np.mean(log_f0))
        sigma_log = float(max(np.std(log_f0), 0.12))

    # Chia trục thời gian hữu thanh thành 8 chunk đều nhau để biểu diễn chuỗi nhãn ngữ điệu
    num_chunks = min(8, len(log_f0))
    chunks = np.array_split(log_f0, num_chunks)
    tokens_f0 = []
    for ch in chunks:
        z_val = (float(np.mean(ch)) - mu_log) / max(sigma_log, 1e-4)
        label = int(np.argmin(np.abs(REFERENCE_F0_CENTERS - z_val))) + 1  # 1..15
        tokens_f0.append(label)

    return {
        "f0": f0, "times": f0_times, "valid": valid_mask,
        "mean_f0": mean_f0, "min_f0": min_f0, "max_f0": max_f0,
        "range_f0": max_f0 - min_f0, "head_f0": head_f0, "tail_f0": tail_f0,
        "duration": total_dur, "tokens_f0": tokens_f0,
        "mu_log": mu_log, "sigma_log": sigma_log
    }


def generate_prosody_plot(y: np.ndarray, sr: int, title: str, metrics: dict, split_times: list):
    """Vẽ 3 biểu đồ: Waveform (+ ranh giới cắt âm học), F0 Pitch Contour, Mel-Spectrogram."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True)
    fig.patch.set_facecolor('#FAFAFA')

    times = np.arange(len(y)) / sr
    clean_title = re.sub(r'[^\w\s\(\)\-\–\,\.\:]', '', title).strip()

    # 1. Waveform
    axes[0].plot(times, y, color='#1976D2', alpha=0.85, linewidth=0.8)
    axes[0].set_ylabel('Biên độ', fontsize=10, fontweight='bold')
    axes[0].set_title(f'Phân tích Âm học: {clean_title}', fontsize=12, fontweight='bold', color='#0D47A1')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # 2. F0 Pitch Contour
    f0 = metrics["f0"]
    f0_times = metrics["times"]
    valid_mask = metrics["valid"]

    if np.sum(valid_mask) > 0:
        axes[1].plot(
            f0_times[valid_mask], f0[valid_mask],
            color='#C2185B', marker='o', markersize=2.5, linewidth=2.0,
            label='Đường cao độ F0 (Hz)'
        )
        axes[1].set_ylabel('Cao độ F0 (Hz)', fontsize=10, fontweight='bold')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend(loc='upper right', frameon=True)
        axes[1].set_title(
            f'Đường cong Cao độ (F0 Contour) — TB: {metrics["mean_f0"]:.1f} Hz | '
            f'Đầu: {metrics["head_f0"]:.1f} Hz | Đuôi: {metrics["tail_f0"]:.1f} Hz | '
            f'Biên độ biến thiên: {metrics["range_f0"]:.1f} Hz',
            fontsize=9.5, color='#263238'
        )
    else:
        axes[1].text(0.5, 0.5, 'Tín hiệu vô thanh hoặc năng lượng thấp', ha='center', transform=axes[1].transAxes)

    # Đánh dấu ranh giới âm học trên cả Waveform và F0
    for idx, st in enumerate(split_times):
        lbl = 'Ranh giới âm học (Acoustic Split)' if idx == 0 else None
        axes[0].axvline(st, color='#FF6F00', linestyle='--', linewidth=1.4)
        axes[1].axvline(st, color='#FF6F00', linestyle='--', linewidth=1.4, label=lbl)
    if split_times and np.sum(valid_mask) > 0:
        axes[1].legend(loc='upper right', frameon=True, fontsize=8.5)

    # 3. Mel-Spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80, hop_length=256)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, hop_length=256, ax=axes[2], cmap='magma')
    axes[2].set_ylabel('Tần số Mel', fontsize=10, fontweight='bold')
    axes[2].set_xlabel('Thời gian (giây)', fontsize=10, fontweight='bold')
    fig.colorbar(img, ax=axes[2], format='%+2.0f dB', pad=0.02)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, f"plot_{uuid.uuid4().hex[:8]}.png")
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)
    return plot_path


def generate_triplet_comparison_plot(variants: dict) -> str:
    """
    Vẽ biểu đồ chuyên sâu phục vụ báo cáo & demo trực tiếp:
    - Panel 1: Chồng 4 đường cong F0 (Trung tính vs Câu hỏi vs Xác nhận vs Nhắc lại) theo trục thời gian chuẩn hóa (0% -> 100%).
    - Panel 2: Biểu đồ cột nhóm so sánh Mean F0, Head F0 (40% đầu), Tail F0 (30% cuối).
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), gridspec_kw={'height_ratios': [1.35, 1]})
    fig.patch.set_facecolor('#FAFAFA')

    styles = {
        "neutral":      {"label": "Trung tính (Baseline)", "color": "#607D8B", "ls": "--", "lw": 1.6, "alpha": 0.75},
        "question":     {"label": "Câu hỏi (Question)",    "color": "#D81B60", "ls": "-",  "lw": 2.4, "alpha": 0.95},
        "confirmation": {"label": "Câu xác nhận (Confirm)","color": "#1E88E5", "ls": "-",  "lw": 2.4, "alpha": 0.95},
        "repetition":   {"label": "Câu nhắc lại (Repeat)", "color": "#FB8C00", "ls": "-",  "lw": 2.4, "alpha": 0.95},
    }

    # Panel 1: Overlay F0 contours trên trục thời gian chuẩn hóa [0%, 100%]
    ax1 = axes[0]
    for key in ["neutral", "confirmation", "question", "repetition"]:
        m = variants[key]["metrics"]
        valid = m["valid"]
        if np.sum(valid) > 1:
            norm_t = (m["times"][valid] / max(m["duration"], 1e-4)) * 100.0
            st = styles[key]
            ax1.plot(
                norm_t, m["f0"][valid],
                label=st["label"], color=st["color"],
                linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"],
                marker='o', markersize=2.2
            )

    ax1.axvspan(0, 40, color='#FFF3E0', alpha=0.45, label='Vùng trọng tâm (Nhắc lại: 0-40%)')
    ax1.axvspan(70, 100, color='#FCE4EC', alpha=0.45, label='Vùng đuôi câu (Hỏi/Xác nhận: 70-100%)')
    ax1.set_title('So sánh Chồng Đường cong Cao độ F0 (Overlay F0 Contour Comparison)', fontsize=12, fontweight='bold', color='#0D47A1')
    ax1.set_xlabel('Tiến trình thời gian chuẩn hóa của câu (%)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Cao độ F0 (Hz)', fontsize=10, fontweight='bold')
    ax1.set_xlim(0, 100)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right', ncol=2, fontsize=8.5, frameon=True)

    # Panel 2: Grouped bar chart theo vùng câu
    ax2 = axes[1]
    categories = ['F0 Trung bình toàn câu', 'F0 Vùng đầu (0-40%)', 'F0 Vùng đuôi (70-100%)']
    keys_order = ["neutral", "question", "confirmation", "repetition"]
    x = np.arange(len(categories))
    width = 0.19

    for i, key in enumerate(keys_order):
        m = variants[key]["metrics"]
        vals = [m["mean_f0"], m["head_f0"], m["tail_f0"]]
        bars = ax2.bar(
            x + (i - 1.5) * width, vals, width,
            label=styles[key]["label"], color=styles[key]["color"], alpha=0.88
        )
        for b in bars:
            h = b.get_height()
            ax2.annotate(
                f'{h:.0f}', xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8
            )

    ax2.set_title('So sánh Cao độ Trung bình theo từng Vùng Ngữ điệu (Hz)', fontsize=11.5, fontweight='bold', color='#263238')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=10, fontweight='bold')
    ax2.set_ylabel('Cao độ F0 (Hz)', fontsize=10, fontweight='bold')
    ax2.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax2.legend(loc='upper left', ncol=2, fontsize=8.5, frameon=True)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, f"triplet_compare_{uuid.uuid4().hex[:8]}.png")
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    return plot_path


_BASE_TTS_CACHE: dict[tuple[str, str, int], np.ndarray] = {}
_VIENEU_ENGINE = None
_VIENEU_LOCK = threading.RLock()


def _get_vieneu_engine():
    """Khởi tạo và cache engine VieNeu-TTS v3 Turbo (ONNX CPU) dùng chung giữa các request."""
    global _VIENEU_ENGINE
    if _VIENEU_ENGINE is not None:
        return _VIENEU_ENGINE
    with _VIENEU_LOCK:
        if _VIENEU_ENGINE is None:
            from vieneu import Vieneu
            _VIENEU_ENGINE = Vieneu(device="cpu", backend="onnx")
        return _VIENEU_ENGINE


def _synthesize_vieneu_sync(text: str, preset_name: str, sr: int = 22050) -> np.ndarray:
    """Tổng hợp audio bằng VieNeu-TTS (48kHz chuẩn Bắc), chống clipping và resample về sr."""
    engine = _get_vieneu_engine()
    with _VIENEU_LOCK:
        voice_data = engine.get_preset_voice(preset_name)
        audio = engine.infer(text=text, voice=voice_data)
        src_sr = int(getattr(engine, "sample_rate", 48000))

    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise RuntimeError(f"VieNeu-TTS không trả về dữ liệu âm thanh cho giọng {preset_name}")

    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = y * (0.95 / peak)

    if src_sr != sr:
        y = librosa.resample(y, orig_sr=src_sr, target_sr=sr)
    return y.astype(np.float32)


async def fetch_base_tts_audio(text: str, voice_id: str, sr: int = 22050) -> np.ndarray:
    """Tổng hợp giọng nền từ VieNeu-TTS (chuẩn Bắc), gTTS (Nữ Bắc) hoặc Edge-TTS (NamMinh/HoaiMy miền Nam)."""
    clean_text = text.strip()
    cache_key = (voice_id, clean_text, sr)
    if cache_key in _BASE_TTS_CACHE:
        return _BASE_TTS_CACHE[cache_key].copy()

    def _cache_return(y_arr: np.ndarray) -> np.ndarray:
        if len(_BASE_TTS_CACHE) >= 32:
            oldest_key = next(iter(_BASE_TTS_CACHE))
            _BASE_TTS_CACHE.pop(oldest_key, None)
        _BASE_TTS_CACHE[cache_key] = y_arr
        return y_arr.copy()

    if voice_id.startswith("vieneu:"):
        preset_name = voice_id.split(":", 1)[1].strip()
        y = await asyncio.to_thread(_synthesize_vieneu_sync, clean_text, preset_name, sr)
        return _cache_return(y)

    temp_mp3 = os.path.join(tempfile.gettempdir(), f"raw_{uuid.uuid4().hex[:8]}.mp3")
    last_err = None
    alt_text = clean_text.rstrip(".!?") or clean_text

    try:
        if voice_id.startswith("gtts:"):
            lang_code = voice_id.split(":", 1)[1] or "vi"
            for attempt in range(3):
                try:
                    await asyncio.to_thread(lambda: gTTS(text=clean_text, lang=lang_code).save(temp_mp3))
                    if os.path.exists(temp_mp3) and os.path.getsize(temp_mp3) > 100:
                        y, _ = librosa.load(temp_mp3, sr=sr, mono=True)
                        return _cache_return(y)
                except Exception as e:
                    last_err = e
                    await asyncio.sleep(0.8 * (attempt + 1))
            raise RuntimeError(f"Không nhận được âm thanh từ Google TTS ({lang_code}): {last_err}")

        candidates = [
            (voice_id, clean_text),
            (voice_id, alt_text),
            (voice_id, clean_text),
            (voice_id, f"{alt_text}."),
        ]
        for attempt, (vid, txt) in enumerate(candidates):
            try:
                communicate = edge_tts.Communicate(txt, vid, connect_timeout=15, receive_timeout=45)
                await communicate.save(temp_mp3)
                if os.path.exists(temp_mp3) and os.path.getsize(temp_mp3) > 100:
                    y, _ = librosa.load(temp_mp3, sr=sr, mono=True)
                    return _cache_return(y)
            except Exception as e:
                last_err = e
                await asyncio.sleep(0.8 * (attempt + 1))

        raise RuntimeError(f"Không nhận được âm thanh từ giọng {voice_id}: {last_err}")
    finally:
        if os.path.exists(temp_mp3):
            try:
                os.remove(temp_mp3)
            except OSError:
                pass


def auto_detect_dialogue_act(text: str):
    """Nhận diện gợi ý loại câu hội thoại từ văn bản tiếng Việt (Rule-based NLP)."""
    t = text.strip().lower()
    if not t:
        return SENTENCE_TYPE_CHOICES[0], "Vui lòng nhập văn bản trước khi nhận diện."

    # Dấu hiệu câu nhắc lại / hỏi lại ngạc nhiên
    rep_patterns = [r'\?\s*\S+', r'\b(cơ à|thật à|thế á|vậy á|á\?|hả\?|sao cơ)\b', r'(\?|\.{3}|—)\s*']
    if any(re.search(p, t) for p in rep_patterns[:2]) or t.count('?') >= 2:
        return SENTENCE_TYPE_CHOICES[3], "🔍 Hệ thống gợi ý: **Câu nhắc lại (Repetition)** (phát hiện cấu trúc hỏi vặn / từ khóa lặp kèm sắc thái ngạc nhiên)."

    # Dấu hiệu câu hỏi
    q_words = ['?', 'à', 'ư', 'hả', 'nhỉ', 'chứ', 'không', 'chưa', 'sao', 'nào', 'đâu', 'gì', 'ai', 'mấy', 'bao nhiêu']
    if '?' in t or any(re.search(rf'\b{w}\b', t.rstrip('.!,')) for w in q_words[1:]):
        return SENTENCE_TYPE_CHOICES[1], "🔍 Hệ thống gợi ý: **Câu hỏi (Question)** (phát hiện dấu hỏi hoặc tiểu từ nghi vấn)."

    # Dấu hiệu câu xác nhận
    c_words = ['rồi', 'đấy', 'nhé', 'nha', 'chắc chắn', 'đúng rồi', 'xong rồi', 'luôn']
    if any(re.search(rf'\b{w}\b', t) for w in c_words) or t.endswith('.'):
        return SENTENCE_TYPE_CHOICES[2], "🔍 Hệ thống gợi ý: **Câu xác nhận (Confirmation)** (phát hiện ngữ khí khẳng định / kết thúc dứt khoát)."

    return SENTENCE_TYPE_CHOICES[0], "🔍 Hệ thống gợi ý: **Trung tính** (chưa thấy dấu hiệu câu hỏi/nhắc lại rõ ràng)."


async def synthesize_speech(
    text: str,
    sentence_type_ui: str,
    voice_choice: str,
    manual_pitch_shift: float,
    speed_scale: float,
    pitch_range_scale: float
):
    if not text or not text.strip():
        return None, None, "⚠️ Vui lòng nhập nội dung câu văn bản tiếng Việt."

    t0 = time.perf_counter()

    type_key = "neutral"
    title_display = "⚪ TRUNG TÍNH / GỐC (NEUTRAL BASELINE)"
    analysis_text = "• **Chế độ Trung tính:** Giữ nguyên ngữ điệu gốc từ mô hình Neural TTS để làm mốc đối chiếu."

    if "Câu hỏi" in sentence_type_ui:
        type_key = "question"
        title_display = "❓ CÂU HỎI (QUESTION)"
        analysis_text = "• **Ngữ điệu Câu hỏi:** Dò ranh giới âm tiết cuối theo cực tiểu năng lượng RMS, nâng cao độ tăng tiến (+1.5 → +3.3 semitones) và kéo giãn nhẹ thời lượng phần đuôi câu."
    elif "Câu xác nhận" in sentence_type_ui:
        type_key = "confirmation"
        title_display = "✅ CÂU XÁC NHẬN (CONFIRMATION)"
        analysis_text = "• **Ngữ điệu Câu xác nhận:** Dò ranh giới phần kết câu, hạ dốc cao độ (-2.3 semitones) và nén gọn tốc độ phần đuôi để tạo cảm giác quả quyết, chắc chắn."
    elif "Câu nhắc lại" in sentence_type_ui:
        type_key = "repetition"
        title_display = "🔄 CÂU NHẮC LẠI (REPETITION / ECHO)"
        analysis_text = "• **Ngữ điệu Câu nhắc lại:** Tập trung trọng âm cao độ (+3.6 semitones) vào cụm từ khóa đầu câu, chèn khoảng nghỉ vi mô 75ms và nâng nhẹ phần sau để biểu đạt sự kiểm chứng."

    voice_id = VOICE_MAP.get(voice_choice, "vi-VN-HoaiMyNeural")
    sr = 22050

    try:
        y_raw = await fetch_base_tts_audio(text, voice_id, sr=sr)
    except Exception as e:
        return None, None, f"❌ Lỗi kết nối TTS engine: {e}"

    # Lấy thống kê gốc để làm tham chiếu chuẩn hóa Z-score cho nhãn 15 cụm
    base_metrics = extract_f0_and_metrics(trim_and_pad_audio(y_raw, sr), sr)
    base_stats = (base_metrics["mu_log"], base_metrics["sigma_log"])

    y_transformed, split_times = apply_prosody_transformation(
        y_raw, sr,
        sentence_type=type_key,
        manual_pitch_shift=manual_pitch_shift,
        speed_scale=speed_scale,
        pitch_range_scale=pitch_range_scale
    )

    metrics = extract_f0_and_metrics(y_transformed, sr, base_stats=base_stats)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / max(metrics["duration"], 1e-4)

    cleanup_old_outputs()
    output_wav_path = os.path.join(OUTPUT_DIR, f"out_{type_key}_{uuid.uuid4().hex[:6]}.wav")
    sf.write(output_wav_path, y_transformed, sr, subtype='PCM_16')
    plot_img_path = generate_prosody_plot(y_transformed, sr, title_display, metrics, split_times)

    tokens_str = " → ".join([f"`{tok}`" for tok in metrics["tokens_f0"]]) if metrics["tokens_f0"] else "N/A"

    neural_res = predict_neural_prosody(text, type_key, voice_id=voice_id)
    if neural_res is not None:
        preview_n = min(14, len(neural_res["f0"]))
        suffix = " ..." if len(neural_res["f0"]) > preview_n else ""
        neural_f0_str = " ".join(str(v) for v in neural_res["f0"][:preview_n]) + suffix
        neural_dur_str = " ".join(str(v) for v in neural_res["dur"][:preview_n]) + suffix
        neural_block = (
            f"\n- **Dự đoán từ PyTorch ProsodyPredictor ({len(neural_res['phonemes'])} âm vị):**\n"
            f"  - F0 (1..15): `{neural_f0_str}`\n"
            f"  - Duration (1..15): `{neural_dur_str}`"
        )
    else:
        neural_block = ""

    status_info = f"""
### 🎯 Kết quả Phân tích: {title_display}
{analysis_text}

---
**🔢 Nhãn Ngữ điệu Rời rạc 15 cụm (Theo bài báo Samsung AI):**
- Chuỗi F0 đo từ âm thanh (8 đoạn, `1` trầm → `15` bổng): {tokens_str}{neural_block}

**📊 Thống kê Tín hiệu & Hiệu năng:**
- Thời lượng audio: **{metrics["duration"]:.2f} s** | Thời gian xử lý: **{elapsed:.2f} s** | **RTF:** `{rtf:.3f}`
- Cao độ F0 trung bình: **{metrics["mean_f0"]:.1f} Hz** (Đầu câu: **{metrics["head_f0"]:.1f} Hz** | Đuôi câu: **{metrics["tail_f0"]:.1f} Hz**)
- Dải biến thiên F0: **{metrics["range_f0"]:.1f} Hz** (Min: {metrics["min_f0"]:.1f} Hz — Max: {metrics["max_f0"]:.1f} Hz)
- Tham số điều chỉnh tay: Pitch `{manual_pitch_shift:+0.1f} st` | Speed `{speed_scale:.2f}x` | Range `{pitch_range_scale:.2f}x`
    """
    return output_wav_path, plot_img_path, status_info


async def compare_triplet_speech(text: str, voice_choice: str, pitch_range_scale: float):
    """
    Tổng hợp đồng thời 4 phiên bản từ CÙNG 1 CÂU VĂN BẢN (Neutral, Question, Confirmation, Repetition)
    từ đúng 1 audio gốc để chứng minh khả năng điều khiển ngữ điệu độc lập với nội dung chữ.
    """
    if not text or not text.strip():
        return None, None, None, None, None, "⚠️ Vui lòng nhập một câu văn bản tiếng Việt để so sánh."

    t0 = time.perf_counter()
    voice_id = VOICE_MAP.get(voice_choice, "vi-VN-HoaiMyNeural")
    sr = 22050

    try:
        y_raw = await fetch_base_tts_audio(text, voice_id, sr=sr)
    except Exception as e:
        return None, None, None, None, None, f"❌ Lỗi kết nối TTS engine: {e}"

    y_clean = trim_and_pad_audio(y_raw, sr)
    base_m = extract_f0_and_metrics(y_clean, sr)
    base_stats = (base_m["mu_log"], base_m["sigma_log"])

    cleanup_old_outputs()
    variants = {}
    for key in ["neutral", "question", "confirmation", "repetition"]:
        y_var, _ = apply_prosody_transformation(
            y_raw, sr,
            sentence_type=key,
            manual_pitch_shift=0.0,
            speed_scale=1.0,
            pitch_range_scale=pitch_range_scale
        )
        wav_path = os.path.join(OUTPUT_DIR, f"out_triplet_{key}_{uuid.uuid4().hex[:6]}.wav")
        sf.write(wav_path, y_var, sr, subtype='PCM_16')
        m = extract_f0_and_metrics(y_var, sr, base_stats=base_stats)
        variants[key] = {"wav": wav_path, "metrics": m}

    plot_path = generate_triplet_comparison_plot(variants)
    elapsed = time.perf_counter() - t0

    # Tạo bảng so sánh định lượng Markdown
    rows = []
    labels_vn = {
        "neutral": "⚪ Trung tính (Baseline)",
        "question": "❓ Câu hỏi (Question)",
        "confirmation": "✅ Câu xác nhận (Confirm)",
        "repetition": "🔄 Câu nhắc lại (Repeat)",
    }
    base_tail = variants["neutral"]["metrics"]["tail_f0"]
    base_head = variants["neutral"]["metrics"]["head_f0"]

    for key in ["neutral", "question", "confirmation", "repetition"]:
        m = variants[key]["metrics"]
        d_head = m["head_f0"] - base_head
        d_tail = m["tail_f0"] - base_tail
        toks = "[" + ",".join(str(x) for x in m["tokens_f0"]) + "]"
        rows.append(
            f"| {labels_vn[key]} | {m['duration']:.2f}s | {m['mean_f0']:.1f} Hz | "
            f"{m['head_f0']:.1f} Hz ({d_head:+.1f}) | {m['tail_f0']:.1f} Hz ({d_tail:+.1f}) | "
            f"{m['range_f0']:.1f} Hz | `{toks}` |"
        )

    table_md = f"""
### ⚖️ Bảng Đối chiếu Định lượng Ngữ điệu trên Cùng 1 Câu (Thời gian xử lý: {elapsed:.2f}s)

| Ngữ cảnh Hội thoại | Thời lượng | F0 Trung bình | F0 Vùng đầu (0-40%) | F0 Vùng đuôi (70-100%) | Dải F0 | Chuỗi nhãn 15-cụm |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
{chr(10).join(rows)}

> **Nhận xét tự động:**
> - **❓ Câu hỏi** nâng cao độ vùng đuôi câu so với bản gốc ({variants["question"]["metrics"]["tail_f0"] - base_tail:+.1f} Hz).
> - **✅ Câu xác nhận** hạ cao độ vùng đuôi câu ({variants["confirmation"]["metrics"]["tail_f0"] - base_tail:+.1f} Hz) tạo ngữ khí dứt khoát.
> - **🔄 Câu nhắc lại** đẩy cao độ trọng tâm đầu câu ({variants["repetition"]["metrics"]["head_f0"] - base_head:+.1f} Hz) kèm ngắt nghỉ nhấn mạnh.
"""

    return (
        variants["neutral"]["wav"],
        variants["question"]["wav"],
        variants["confirmation"]["wav"],
        variants["repetition"]["wav"],
        plot_path,
        table_md
    )


def create_demo():
    with gr.Blocks(title="Conversational TTS Demo - Phân biệt Hỏi, Xác nhận, Nhắc lại") as demo:
        gr.HTML("""
        <div style="text-align: center; margin-bottom: 18px; padding: 20px; background: linear-gradient(135deg, #1565C0, #0D47A1); color: white; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);">
            <h1 style="margin: 0 0 6px 0; font-size: 25px; font-weight: 700;">🎙️ HỆ THỐNG TỔNG HỢP TIẾNG NÓI HỘI THOẠI TIẾNG VIỆT</h1>
            <p style="margin: 0; font-size: 15px; opacity: 0.95;">Đề tài: <b>Tổng hợp tiếng nói hội thoại trong ngữ cảnh phân biệt câu hỏi, xác nhận và nhắc lại</b></p>
            <p style="margin: 6px 0 0 0; font-size: 12.5px; opacity: 0.85;">Ranh giới âm học RMS • Lượng tử hóa F0 15 cụm (<i>Samsung AI - Paper.pdf</i>) • Kiểm soát ngữ điệu đa chiều (<i>Apple - 2009.06775</i>)</p>
        </div>
        """)

        with gr.Tabs():
            # ==================== TAB 1: TỔNG HỢP & PHÂN TÍCH ĐƠN LẺ ====================
            with gr.Tab("🎙️ Tổng hợp & Phân tích Chi tiết"):
                with gr.Row():
                    with gr.Column(scale=5):
                        text_input = gr.Textbox(
                            label="📝 Nội dung văn bản tiếng Việt:",
                            placeholder="Nhập câu tiếng Việt cần tổng hợp ngữ điệu...",
                            value="Bạn vừa nộp bài tập lớn môn xử lý tiếng nói rồi à?",
                            lines=3
                        )

                        with gr.Row():
                            detect_btn = gr.Button("🔍 Tự động gợi ý loại câu từ văn bản", size="sm")
                        detect_msg = gr.Markdown("")

                        sentence_type_radio = gr.Radio(
                            label="🎭 Chọn Ngữ cảnh Hội thoại (Dialogue Act):",
                            choices=SENTENCE_TYPE_CHOICES,
                            value=SENTENCE_TYPE_CHOICES[1]
                        )

                        voice_dropdown = gr.Dropdown(
                            label="🗣️ Giọng đọc nền tảng:",
                            choices=list(VOICE_MAP.keys()),
                            value=DEFAULT_VOICE_KEY
                        )

                        with gr.Accordion("⚙️ Thanh điều khiển ngữ điệu nâng cao (Controllable Prosody Sliders)", open=False):
                            manual_pitch_slider = gr.Slider(
                                minimum=-6.0, maximum=6.0, value=0.0, step=0.5,
                                label="Dịch chuyển cao độ tổng thể F0 (Semitones) [-6 đến +6]"
                            )
                            speed_slider = gr.Slider(
                                minimum=0.7, maximum=1.3, value=1.0, step=0.05,
                                label="Tốc độ nói / Thời lượng (Speaking Rate) [0.7x đến 1.3x]"
                            )
                            range_slider = gr.Slider(
                                minimum=0.5, maximum=1.5, value=1.0, step=0.1,
                                label="Cường độ biến thiên ngữ điệu (Pitch Accent Range)"
                            )

                        submit_btn = gr.Button("🚀 Tổng hợp Tiếng nói & Phân tích Ngữ điệu", variant="primary", size="lg")

                        gr.Examples(
                            examples=[
                                ["Bạn vừa nộp bài tập lớn môn xử lý tiếng nói rồi à?", SENTENCE_TYPE_CHOICES[1]],
                                ["Tôi vừa nộp bài tập lớn môn xử lý tiếng nói rồi đấy.", SENTENCE_TYPE_CHOICES[2]],
                                ["Bài tập lớn á? Nộp rồi cơ à?", SENTENCE_TYPE_CHOICES[3]],
                                ["Chiều nay nhóm mình họp lúc năm giờ đúng không?", SENTENCE_TYPE_CHOICES[1]],
                                ["Chiều nay nhóm mình họp lúc năm giờ nhé.", SENTENCE_TYPE_CHOICES[2]],
                                ["Năm giờ chiều? Sao họp muộn thế?", SENTENCE_TYPE_CHOICES[3]],
                            ],
                            inputs=[text_input, sentence_type_radio],
                            label="💡 Kịch bản hội thoại mẫu thử nghiệm nhanh:"
                        )

                    with gr.Column(scale=6):
                        audio_output = gr.Audio(label="🔊 Âm thanh Hội thoại sinh ra (Audio Output):", type="filepath")
                        info_output = gr.Markdown(label="Thông tin phân tích")
                        plot_output = gr.Image(label="📊 Đồ thị Âm học: Waveform, F0 Contour (kèm ranh giới âm học) & Mel-Spectrogram:")

                detect_btn.click(
                    fn=auto_detect_dialogue_act,
                    inputs=[text_input],
                    outputs=[sentence_type_radio, detect_msg]
                )

                submit_btn.click(
                    fn=synthesize_speech,
                    inputs=[
                        text_input,
                        sentence_type_radio,
                        voice_dropdown,
                        manual_pitch_slider,
                        speed_slider,
                        range_slider
                    ],
                    outputs=[audio_output, plot_output, info_output]
                )

            # ==================== TAB 2: SO SÁNH BỘ BA NGỮ ĐIỆU ====================
            with gr.Tab("⚖️ So sánh Bộ ba Ngữ điệu (Triplet Compare)"):
                gr.Markdown("""
                **Mục đích khoa học:** Nhập **cùng 1 nội dung văn bản**, hệ thống giữ nguyên giọng gốc trung tính và áp dụng 3 bộ biến đổi ngữ điệu khác nhau để nghe đối chiếu trực tiếp và vẽ chồng 3 đường cong cao độ $F_0$ (phù hợp đưa vào Slide & Báo cáo đồ án).
                """)
                with gr.Row():
                    with gr.Column(scale=6):
                        triplet_text = gr.Textbox(
                            label="📝 Nhập 1 câu văn bản trung tính để kiểm thử cả 3 ngữ điệu:",
                            value="Hôm nay bạn đi học về rồi à",
                            lines=2
                        )
                    with gr.Column(scale=3):
                        triplet_voice = gr.Dropdown(
                            label="🗣️ Giọng đọc:",
                            choices=list(VOICE_MAP.keys()),
                            value=DEFAULT_VOICE_KEY
                        )
                    with gr.Column(scale=3):
                        triplet_range = gr.Slider(
                            minimum=0.6, maximum=1.5, value=1.0, step=0.1,
                            label="Cường độ ngữ điệu:"
                        )

                compare_btn = gr.Button("⚡ Tổng hợp & So sánh cả 3 Ngữ điệu (cùng bản gốc)", variant="primary", size="lg")

                gr.Examples(
                    examples=[
                        ["Hôm nay bạn đi học về rồi à"],
                        ["Chiều nay nhóm mình họp lúc năm giờ"],
                        ["Anh vừa gửi báo cáo môn xử lý tiếng nói rồi"],
                        ["Độ chính xác đạt trên tám mươi phần trăm"],
                    ],
                    inputs=[triplet_text],
                    label="💡 Câu thử nghiệm nhanh cho chế độ So sánh:"
                )

                with gr.Row():
                    aud_neutral = gr.Audio(label="⚪ Trung tính (Baseline)", type="filepath")
                    aud_question = gr.Audio(label="❓ Câu hỏi (Question)", type="filepath")
                    aud_confirm = gr.Audio(label="✅ Câu xác nhận (Confirmation)", type="filepath")
                    aud_repeat = gr.Audio(label="🔄 Câu nhắc lại (Repetition)", type="filepath")

                compare_table = gr.Markdown()
                compare_plot = gr.Image(label="📈 Biểu đồ Chồng Đường cong F0 & Thống kê Vùng Ngữ điệu:")

                compare_btn.click(
                    fn=compare_triplet_speech,
                    inputs=[triplet_text, triplet_voice, triplet_range],
                    outputs=[aud_neutral, aud_question, aud_confirm, aud_repeat, compare_plot, compare_table]
                )

    return demo


if __name__ == "__main__":
    # Đảm bảo kết nối nội bộ localhost/127.0.0.1 không bị đi vòng qua proxy hệ thống
    existing_no_proxy = os.environ.get("NO_PROXY", "")
    bypass_hosts = [h for h in ["127.0.0.1", "localhost"] if h not in existing_no_proxy]
    if bypass_hosts:
        new_no_proxy = ",".join([existing_no_proxy] + bypass_hosts) if existing_no_proxy else ",".join(bypass_hosts)
        os.environ["NO_PROXY"] = new_no_proxy
        os.environ["no_proxy"] = new_no_proxy

    demo = create_demo()
    print("[*] Đang khởi động Web Demo nâng cấp tại: http://127.0.0.1:7860")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)

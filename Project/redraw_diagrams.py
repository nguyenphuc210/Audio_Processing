# -*- coding: utf-8 -*-
"""
Ve lai 4 bieu do Phan tich & Thiet ke He thong don sac (100% den - trang)
khop 100% voi ma nguon thuc te:
- diag2_entities_data.png: data/textgrids/, f0_pyin_mean, OrdinalRegressionLoss, val_loss 0,6566, /api/v1/tts
- diag3_architecture_3tier.png: /health, /api/v1/*, PhonemeTextEncoder (Conv1D+BN+BiLSTM) + 2 nhanh BiLSTM (KHONG Attention), TD-PSOLA luat Q/C/R
- diag4_sequence_tts.png: POST /api/v1/tts -> TD-PSOLA (luat Q/C/R) tao waveform, ProsodyPredictor du doan nhan hien thi JSON
- diag5_activity_pipeline.png: align_vietnamese_ctc.py, pYIN mean + K-Means/Balanced Clustering, 6 pitch + 6 tempo (x13), prosody_predictor.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

FIG_DIR = Path(r"D:\Year4\XLAT\Project\report_figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["text.color"] = "black"


def _draw_entity_box(ax, x, y, w, h, title, fields):
    header_h = 0.46
    ax.add_patch(patches.Rectangle((x, y), w, h, facecolor="white", edgecolor="black", linewidth=1.35, zorder=3))
    ax.plot([x, x + w], [y + h - header_h, y + h - header_h], color="black", linewidth=1.1, zorder=4)
    ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="black", zorder=4)
    step = (h - header_h - 0.16) / max(len(fields), 1)
    for i, f in enumerate(fields):
        fy = y + h - header_h - 0.12 - (i + 0.45) * step
        ax.text(x + 0.12, fy, f, ha="left", va="center", fontsize=7.8, color="black", zorder=4)


def draw_diag2_entities_data():
    fig, ax = plt.subplots(figsize=(12.2, 6.8), dpi=220)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    _draw_entity_box(
        ax, 0.35, 5.15, 4.35, 3.05,
        "AUDIO_CORPUS_MANIFEST",
        [
            "PK  sample_id (162 mẫu)",
            "    triplet_id (TRIP_001..027)",
            "    act_label (Q / C / R)",
            "    speaker_id (el_nam / el_nu)",
            "    source (ElevenLabs WAV)",
            "    wav_path (data/wavs_clean/)",
            "    duration_sec (22.05 kHz)"
        ]
    )

    _draw_entity_box(
        ax, 5.55, 5.15, 4.35, 3.05,
        "TEXTGRID_ALIGNMENT",
        [
            "PK  alignment_id (162 file)",
            "FK  sample_id",
            "    path (data/textgrids/)",
            "    tool (align_vietnamese_ctc.py)",
            "    phoneme_seq (7.203 âm vị)",
            "    f0_pyin_mean (np.mean Hz)",
            "    phoneme_dur_sec"
        ]
    )

    _draw_entity_box(
        ax, 10.75, 5.15, 4.40, 3.05,
        "PROSODY_DATASET_PT",
        [
            "PK  split_name (Train/Val/Test)",
            "FK  triplet_id (không rò rỉ)",
            "    vocab_size (65 âm vị)",
            "    train_samples (114 -> 1.482)",
            "    val/test (24 / 24 gốc)",
            "    f0_labels (K-Means 15 cụm)",
            "    dur_labels (Balanced 15 cụm)"
        ]
    )

    _draw_entity_box(
        ax, 10.75, 0.55, 4.40, 3.05,
        "MODEL_CHECKPOINT",
        [
            "PK  checkpoint_id (best.pt)",
            "    model_size (9,5 MB)",
            "    loss (OrdinalRegressionLoss)",
            "    val_loss (0,6566)",
            "    val_f0_acc_pm1 (68,13%)",
            "    test_f0_acc_pm1 (66,36%)",
            "    test_dur_acc_pm1 (35,06%)"
        ]
    )

    _draw_entity_box(
        ax, 5.55, 0.55, 4.35, 3.05,
        "TTS_API_SESSION",
        [
            "PK  request_id (FastAPI)",
            "FK  checkpoint_id",
            "    endpoint (/api/v1/tts*)",
            "    voice_id (9 giọng -> el_nam/nu)",
            "    td_psola_rules (Q / C / R)",
            "    neural_prosody_prediction",
            "    rtf_dsp (TB 0,0767)"
        ]
    )

    _draw_entity_box(
        ax, 0.35, 0.55, 4.35, 3.05,
        "EVALUATION_SURVEY",
        [
            "PK  eval_sample_id (15 mẫu)",
            "FK  request_id",
            "    blind_code (SAMPLE_01..15)",
            "    true_act_label (ẩn)",
            "    predicted_act (người nghe)",
            "    mos_naturalness (1..5)",
            "    mos_clarity (1..5)"
        ]
    )

    def rel(p1, p2, card1="", card2="", c1_off=(0, 0), c2_off=(0, 0)):
        arr = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="black", zorder=3)
        ax.add_patch(arr)
        if card1:
            ax.text(p1[0] + c1_off[0], p1[1] + c1_off[1], card1, ha="center", va="center", fontsize=8.0, fontweight="bold")
        if card2:
            ax.text(p2[0] + c2_off[0], p2[1] + c2_off[1], card2, ha="center", va="center", fontsize=8.0, fontweight="bold")

    rel((4.70, 6.68), (5.55, 6.68), "1", "1", (0.18, 0.22), (-0.18, 0.22))
    rel((9.90, 6.68), (10.75, 6.68), "N", "1", (0.18, 0.22), (-0.18, 0.22))
    rel((12.95, 5.15), (12.95, 3.60), "1", "1", (0.24, -0.22), (0.24, 0.25))
    rel((10.75, 2.08), (9.90, 2.08), "1", "N", (-0.18, 0.22), (0.18, 0.22))
    rel((5.55, 2.08), (4.70, 2.08), "1", "N", (-0.18, 0.22), (0.18, 0.22))

    arr_cmp = FancyArrowPatch(
        (2.52, 3.60), (2.52, 5.15), arrowstyle="<->", mutation_scale=11,
        linestyle="--", linewidth=1.05, color="black", zorder=3
    )
    ax.add_patch(arr_cmp)
    ax.text(2.65, 4.38, "Đối chiếu 24 cặp Test\n(Cross-speaker RMSE/VDE)", ha="left", va="center", fontsize=7.6, style="italic")

    out_path = FIG_DIR / "diag2_entities_data.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


def draw_diag3_architecture_3tier():
    fig, ax = plt.subplots(figsize=(12.4, 8.2), dpi=220)
    ax.set_xlim(0, 15.8)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def tier_box(x, y, w, h, title):
        ax.add_patch(patches.Rectangle((x, y), w, h, facecolor="white", edgecolor="black", linewidth=1.4, linestyle="--", zorder=1))
        ax.text(x + 0.18, y + h - 0.18, title, ha="left", va="top", fontsize=9.0, fontweight="bold", color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=7)

    def comp_box(x, y, w, h, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor="white", edgecolor="black", linewidth=1.25, zorder=3))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color="black", zorder=4)
        ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center", fontsize=7.6, color="black", zorder=4)

    # TANG 1
    tier_box(0.35, 7.80, 15.1, 2.25, "TẦNG 1: TRÌNH DIỄN (PRESENTATION TIER)")
    comp_box(0.85, 8.10, 6.55, 1.35, "Giao diện Web SPA (frontend/index.html & app.js)",
             "Nhập văn bản, chọn hành vi (Q/C/R), chọn 9 giọng đọc,\nnghe phát lại WAV, xem F0 & nhãn dự đoán ProsodyPredictor")
    comp_box(8.40, 8.10, 6.55, 1.35, "Giao diện Thử nghiệm nhanh (Gradio - app_demo.py)",
             "Demo nội bộ, so sánh bộ ba Triplet trực tiếp,\nkiểm thử tham số TD-PSOLA và trực quan hóa phổ âm")

    # TANG 2
    tier_box(0.35, 5.05, 15.1, 2.20, "TẦNG 2: ỨNG DỤNG VÀ DỊCH VỤ API (APPLICATION TIER - FastAPI)")
    comp_box(0.85, 5.35, 4.75, 1.32, "REST API Router (api_server.py)",
             "GET /health | POST /api/v1/classify-sentence\nPOST /api/v1/tts | POST /api/v1/tts-triplet\nGET /api/v1/audio/{filename}")
    comp_box(5.95, 5.35, 4.15, 1.32, "Bộ đệm & Phân loại gợi ý",
             "_BASE_TTS_CACHE lưu giọng nền\n+ auto_detect_dialogue_act()\n(bộ luật NLP từ khóa/dấu câu)")
    comp_box(10.45, 5.35, 4.50, 1.32, "Bộ điều phối & Đóng gói JSON",
             "Trả về audio_base64 (WAV),\nđường cong F0 (pYIN), chỉ số RTF\nvà neural_prosody_prediction")

    # TANG 3
    tier_box(0.35, 0.45, 15.1, 4.05, "TẦNG 3: XỬ LÝ TÍN HIỆU VÀ HỌC SÂU (CORE NEURAL-DSP TIER)")
    comp_box(0.85, 2.48, 4.35, 1.48, "1. Động cơ TTS nền (Base TTS)",
             "• VieNeu-TTS v3 Turbo (6 giọng Bắc)\n• Edge-TTS (2 giọng Nam)\n• gTTS (1 giọng tiêu chuẩn)\n→ Tạo waveform nền trung tính")
    comp_box(5.60, 2.48, 4.65, 1.48, "2. Điều biến Praat TD-PSOLA & pYIN",
             "• Chế độ rule_based (luật Q/C/R, RMS, cosine)\n• Chế độ predictor_driven (nhận 15 cụm F0/Dur)\n• Tái tổng hợp 1-pass PitchTier & DurationTier\n→ Tạo waveform đầu ra & trích F0 pYIN")
    comp_box(10.65, 2.48, 4.30, 1.48, "3. ProsodyPredictor (PyTorch)",
             "Phoneme+Tone -> Conv1D+BN+BiLSTM\n+ Act/Speaker Emb -> 2 nhánh BiLSTM\n→ Dự đoán 15 cụm F0/Dur (Ordinal)\n→ Hiển thị JSON & cấp cho predictor_driven")

    comp_box(0.85, 0.72, 14.10, 1.25, "Kho Lưu trữ Dữ liệu, Trọng số & Đánh giá (Storage Layer)",
             "data/wavs_clean/ (162 WAV)  |  data/textgrids/ (162 TextGrid)  |  data/processed/prosody_dataset.pt\n"
             "checkpoints/prosody_predictor_best.pt (9,5 MB)  |  evaluation/blind_survey/ (15 mẫu khảo sát mù)")

    def arrow(p1, p2, lbl="", lbl_xy=None):
        arr = FancyArrowPatch(p1, p2, arrowstyle="<->", mutation_scale=12, linewidth=1.2, color="black", zorder=5)
        ax.add_patch(arr)
        if lbl and lbl_xy:
            ax.text(lbl_xy[0], lbl_xy[1], lbl, ha="center", va="center", fontsize=7.6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=6)

    def arrow1(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="black", zorder=5))

    arrow((3.20, 8.10), (3.20, 6.67), "HTTP / JSON (CORS)", (3.20, 7.45))
    arrow((11.65, 8.10), (11.65, 6.67), "Gọi trực tiếp hàm lõi", (11.65, 7.45))
    arrow1((5.60, 6.01), (5.95, 6.01))
    arrow1((10.10, 6.01), (10.45, 6.01))

    arrow((3.02, 5.35), (3.02, 3.96), "Sinh WAV nền", (3.02, 4.72))
    arrow((7.92, 5.35), (7.92, 3.96), "Điều biến luật Q/C/R", (7.92, 4.72))
    arrow((12.80, 5.35), (12.80, 3.96), "Dự đoán nhãn hiển thị", (12.80, 4.72))

    # Luong waveform: Base TTS -> TD-PSOLA va ProsodyPredictor -> TD-PSOLA (che do predictor_driven)
    arrow1((5.20, 3.22), (5.60, 3.22))
    ax.add_patch(FancyArrowPatch((10.65, 3.22), (10.25, 3.22), arrowstyle="-|>", mutation_scale=12,
                                 linestyle="--", linewidth=1.2, color="black", zorder=5))

    # Tang 3 -> Storage
    arrow((7.92, 2.48), (7.92, 1.97))

    out_path = FIG_DIR / "diag3_architecture_3tier.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


def draw_diag4_sequence_tts():
    fig, ax = plt.subplots(figsize=(12.2, 7.6), dpi=220)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    lifelines = [
        (1.6, "Trình duyệt\n(Web UI)"),
        (4.8, "FastAPI Server\n(api_server.py)"),
        (8.0, "Base TTS\n(VieNeu/Edge)"),
        (11.1, "Praat TD-PSOLA\n& pYIN (1-pass)"),
        (14.0, "ProsodyPredictor\n(15 cụm F0/Dur)"),
    ]

    for x, lbl in lifelines:
        ax.add_patch(patches.Rectangle((x - 1.25, 9.10), 2.50, 0.80, facecolor="white", edgecolor="black", linewidth=1.3, zorder=3))
        ax.text(x, 9.50, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color="black", zorder=4)
        ax.plot([x, x], [0.45, 9.10], color="black", linestyle="--", linewidth=1.0, zorder=1)

    bars = [
        (1.6, 0.90, 8.65),
        (4.8, 1.05, 8.55),
        (8.0, 5.55, 7.60),
        (11.1, 3.70, 5.05),
        (14.0, 2.35, 3.35),
    ]
    for x, y1, y2 in bars:
        ax.add_patch(patches.Rectangle((x - 0.12, y1), 0.24, y2 - y1, facecolor="white", edgecolor="black", linewidth=1.1, zorder=2))

    # Khung alt [_BASE_TTS_CACHE]
    ax.add_patch(patches.Rectangle((3.95, 5.30), 5.20, 2.55, facecolor="none", edgecolor="black", linewidth=1.15, zorder=3))
    ax.add_patch(patches.Rectangle((3.95, 7.45), 1.05, 0.40, facecolor="white", edgecolor="black", linewidth=1.1, zorder=4))
    ax.text(4.47, 7.65, "alt", ha="center", va="center", fontsize=8.5, fontweight="bold", color="black", zorder=6)
    ax.text(5.15, 7.65, "[Chưa có trong _BASE_TTS_CACHE]", ha="left", va="center", fontsize=7.9, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=6)
    ax.plot([3.95, 9.15], [6.15, 6.15], color="black", linestyle="--", linewidth=0.95, zorder=3)
    ax.text(5.15, 5.95, "[Đã có trong _BASE_TTS_CACHE]", ha="left", va="center", fontsize=7.9, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=6)

    def msg(x1, x2, y, text, dashed=False):
        ls = "--" if dashed else "-"
        arr = FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=11,
                              linestyle=ls, linewidth=1.1, color="black", zorder=4)
        ax.add_patch(arr)
        mid = (x1 + x2) / 2
        ax.text(mid, y + 0.14, text, ha="center", va="bottom", fontsize=7.6, color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)

    msg(1.72, 4.68, 8.45, "1: POST /api/v1/tts (text, act, speaker_id, prosody_mode)")
    msg(4.92, 7.88, 7.15, "2: fetch_base_tts_audio(text, voice_id)")
    msg(7.88, 4.92, 6.55, "3: base_wav (22.05 kHz) → Lưu Cache", dashed=True)
    ax.plot([4.92, 5.55, 5.55, 4.92], [5.68, 5.68, 5.45, 5.45], color="black", linewidth=1.05, zorder=4)
    ax.add_patch(FancyArrowPatch((5.05, 5.45), (4.92, 5.45), arrowstyle="-|>", mutation_scale=10, color="black", zorder=4))
    ax.text(5.65, 5.56, "4: Lấy base_wav từ Cache", ha="left", va="center", fontsize=7.6)

    msg(4.92, 10.98, 4.88, "5: TD-PSOLA (rule_based hoặc predictor_driven)")
    msg(10.98, 4.92, 3.95, "6: modulated_wav + pYIN F0 stats (Head/Tail Hz)", dashed=True)
    msg(4.92, 13.88, 3.22, "7: predict_neural_prosody(text, act_type, voice_id)")
    msg(13.88, 4.92, 2.52, "8: 15 cụm F0/Dur (JSON & Pitch/DurTier)", dashed=True)

    ax.plot([4.92, 5.55, 5.55, 4.92], [2.10, 2.10, 1.84, 1.84], color="black", linewidth=1.05, zorder=4)
    ax.add_patch(FancyArrowPatch((5.05, 1.84), (4.92, 1.84), arrowstyle="-|>", mutation_scale=10, color="black", zorder=4))
    ax.text(5.65, 1.97, "9: Mã hóa Base64 WAV & đóng gói JSON", ha="left", va="center", fontsize=7.6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=6)

    msg(4.68, 1.72, 1.30, "10: HTTP 200 OK (audio_base64, f0_contour, neural_pred)", dashed=True)

    out_path = FIG_DIR / "diag4_sequence_tts.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


def draw_diag5_activity_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=220)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def act_node(cx, cy, w, h, text):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                    boxstyle="round,pad=0.04,rounding_size=0.22",
                                    facecolor="white", edgecolor="black", linewidth=1.25, zorder=3))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=8.2, color="black", zorder=4)

    def arrow(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, linewidth=1.15, color="black", zorder=3))

    ax.add_patch(Circle((7.0, 10.15), 0.22, facecolor="black", edgecolor="black", zorder=4))
    arrow((7.0, 9.93), (7.0, 9.48))

    act_node(7.0, 9.05, 9.4, 0.78, "1. Thu thập ElevenLabs & Chuẩn hóa (preprocess_audio.py -> 162 WAV, 22.05 kHz Mono)")
    arrow((7.0, 8.66), (7.0, 8.22))

    act_node(7.0, 7.78, 9.4, 0.78, "2. Gióng hàng cưỡng bức Wav2Vec2-CTC (align_vietnamese_ctc.py -> data/textgrids/, 7.203 âm vị)")
    arrow((7.0, 7.39), (7.0, 6.95))

    act_node(7.0, 6.50, 9.4, 0.78, "3. Trích xuất F0 trung bình (pYIN) & Thời lượng → Z-score, K-Means (15 cụm) & Balanced Clustering")
    arrow((7.0, 6.11), (7.0, 5.65))

    act_node(7.0, 5.20, 9.4, 0.78, "4. Chia tập theo cấp độ Triplet (19 Train / 4 Val / 4 Test — Chống rò rỉ dữ liệu)")
    arrow((7.0, 4.81), (7.0, 4.42))

    ax.add_patch(patches.Rectangle((2.2, 4.32), 9.6, 0.10, facecolor="black", edgecolor="black", zorder=4))
    arrow((4.2, 4.32), (4.2, 3.82))
    arrow((9.8, 4.32), (9.8, 3.82))

    act_node(4.2, 3.30, 5.4, 0.92, "Nhánh Train (114 WAV gốc)\nTăng cường 12 phép (6 pitch + 6 tempo, ×13)\n→ 1.482 mẫu huấn luyện")
    act_node(9.8, 3.30, 5.4, 0.92, "Nhánh Val (24) & Test (24)\nGiữ nguyên mẫu gốc sạch\n(Tuyệt đối không tăng cường)")

    arrow((4.2, 2.84), (4.2, 2.38))
    arrow((9.8, 2.84), (9.8, 2.38))

    ax.add_patch(patches.Rectangle((2.2, 2.28), 9.6, 0.10, facecolor="black", edgecolor="black", zorder=4))
    arrow((7.0, 2.28), (7.0, 1.88))

    act_node(7.0, 1.42, 9.4, 0.80, "5. Huấn luyện ProsodyPredictor (prosody_predictor.py, OrdinalRegressionLoss) → Lưu best checkpoint")
    arrow((7.0, 1.02), (7.0, 0.65))

    ax.add_patch(Circle((7.0, 0.40), 0.24, facecolor="white", edgecolor="black", linewidth=1.5, zorder=4))
    ax.add_patch(Circle((7.0, 0.40), 0.14, facecolor="black", edgecolor="black", zorder=5))

    out_path = FIG_DIR / "diag5_activity_pipeline.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    for fn in (draw_diag2_entities_data, draw_diag3_architecture_3tier, draw_diag4_sequence_tts, draw_diag5_activity_pipeline):
        p = fn()
        print(f"Updated: {p} ({p.stat().st_size:,} bytes)")


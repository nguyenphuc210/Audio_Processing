#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Bộ công cụ Đánh giá Thực nghiệm cho Hệ thống Conversational TTS Tiếng Việt
Hỗ trợ 3 chế độ:
1. triplet_acoustics: Đo tách biệt ngữ điệu (Head/Tail F0, Delta F0, RTF) & đánh giá PyTorch ProsodyPredictor.
2. reference_compare: Tính F0 RMSE, GPE (>20%), VDE giữa audio tổng hợp và audio thu âm thật.
3. survey: Tạo mẫu khảo sát MOS/Perception và phân tích kết quả thành Confusion Matrix + Biểu đồ MOS (95% CI).
"""

import os
import csv
import json
import time
import math
import asyncio
import argparse
import numpy as np
import librosa
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from app_demo import (
    VOICE_MAP,
    fetch_base_tts_audio,
    apply_prosody_transformation,
    extract_f0_and_metrics,
    trim_and_pad_audio,
)
from prosody_predictor import (
    ConversationalProsodyPredictor,
    ProsodyDataset,
    collate_prosody_batch,
    build_synthetic_vietnamese_dataset,
    _split_samples_by_triplet,
    _evaluate_loader,
    compute_metrics as compute_ordinal_metrics,
    decode_ordinal_logits,
    ACT_NAME_TO_ID,
)
from vietnamese_g2p import text_to_phoneme_sequence

plt.rcParams["font.sans-serif"] = "DejaVu Sans"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
FIG_DIR = os.path.join(EVAL_DIR, "figures")
AUDIO_EVAL_DIR = os.path.join(EVAL_DIR, "audio_samples")


def compute_f0_pair_metrics(ref_wav: str, syn_wav: str, sr: int = 22050):
    """
    Tính F0 RMSE (Hz), Gross Pitch Error (GPE > 20%) và Voicing Decision Error (VDE)
    giữa audio tham chiếu (Ground Truth) và audio tổng hợp.
    """
    y_ref, _ = librosa.load(ref_wav, sr=sr, mono=True)
    y_syn, _ = librosa.load(syn_wav, sr=sr, mono=True)

    hop = 256
    f0_ref, v_ref, _ = librosa.pyin(y_ref, fmin=60, fmax=500, sr=sr, hop_length=hop)
    f0_syn, v_syn, _ = librosa.pyin(y_syn, fmin=60, fmax=500, sr=sr, hop_length=hop)

    # Căn chỉnh độ dài theo nội suy tuyến tính trên trục frame nếu độ dài khác nhau
    n_ref = len(f0_ref)
    if len(f0_syn) != n_ref and len(f0_syn) > 1:
        x_old = np.linspace(0, 1, len(f0_syn))
        x_new = np.linspace(0, 1, n_ref)
        f0_syn_clean = np.nan_to_num(f0_syn, nan=0.0)
        f0_syn = np.interp(x_new, x_old, f0_syn_clean)
        v_syn = np.interp(x_new, x_old, v_syn.astype(float)) >= 0.5

    v_ref_bool = (~np.isnan(f0_ref)) & v_ref
    v_syn_bool = (~np.isnan(f0_syn)) & v_syn & (f0_syn > 0)

    vde = float(np.mean(v_ref_bool != v_syn_bool))

    both_voiced = v_ref_bool & v_syn_bool
    if np.sum(both_voiced) == 0:
        return {"f0_rmse_hz": 0.0, "gpe_pct": 0.0, "vde_pct": vde * 100.0, "voiced_frames": 0}

    ref_vals = f0_ref[both_voiced]
    syn_vals = f0_syn[both_voiced]
    f0_rmse = float(np.sqrt(np.mean((ref_vals - syn_vals) ** 2)))
    # Sai số đường bao cao độ (semitones) sau khi căn chỉnh trung bình người nói (Pitch Contour RMSE)
    ref_st = 12.0 * np.log2(np.maximum(ref_vals, 1.0))
    syn_st = 12.0 * np.log2(np.maximum(syn_vals, 1.0))
    ref_st_centered = ref_st - np.mean(ref_st)
    syn_st_centered = syn_st - np.mean(syn_st)
    contour_rmse_st = float(np.sqrt(np.mean((ref_st_centered - syn_st_centered) ** 2)))

    rel_err = np.abs(ref_vals - syn_vals) / np.maximum(ref_vals, 1e-4)
    gpe = float(np.mean(rel_err > 0.20) * 100.0)

    return {
        "f0_rmse_hz": round(f0_rmse, 2),
        "contour_rmse_st": round(contour_rmse_st, 2),
        "gpe_pct": round(gpe, 2),
        "vde_pct": round(vde * 100.0, 2),
        "voiced_frames": int(np.sum(both_voiced)),
    }


def evaluate_neural_predictor(ckpt_path: str, csv_path: str, real_dataset_path: str = None):
    """
    Đánh giá hiệu năng mô hình PyTorch ProsodyPredictor:
    - Ưu tiên đánh giá trên tập Validation & Held-out Test của dữ liệu thật (data/processed/prosody_dataset.pt).
    - Nếu chưa có prosody_dataset.pt thì fallback sang dữ liệu synthetic.
    """
    if not os.path.exists(ckpt_path):
        return None

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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

    if real_dataset_path is None:
        real_dataset_path = os.path.join(BASE_DIR, "data", "processed", "prosody_dataset.pt")

    data_source = "synthetic"
    if os.path.exists(real_dataset_path):
        bundle = torch.load(real_dataset_path, map_location="cpu", weights_only=False)
        data_source = "real_processed_pt"
    else:
        bundle = build_synthetic_vietnamese_dataset(csv_path, num_repeats=4)

    _, val_samples, test_samples = _split_samples_by_triplet(bundle["samples"], seed=42)
    eval_samples = test_samples if test_samples else val_samples
    eval_split_name = "held_out_test" if test_samples else "val"

    loader = torch.utils.data.DataLoader(
        ProsodyDataset(eval_samples), batch_size=32, shuffle=False, collate_fn=collate_prosody_batch
    )

    f0_maes, f0_exact, f0_w1 = [], [], []
    dur_maes, dur_exact, dur_w1 = [], [], []

    with torch.no_grad():
        for b in loader:
            f0_l, dur_l = model(b["phoneme_ids"], b["tone_ids"], b["act_ids"], b["speaker_ids"])
            m1, e1, w1 = compute_ordinal_metrics(f0_l, b["f0_labels"], b["valid_mask"])
            m2, e2, w2 = compute_ordinal_metrics(dur_l, b["dur_labels"], b["valid_mask"])
            f0_maes.append(m1); f0_exact.append(e1); f0_w1.append(w1)
            dur_maes.append(m2); dur_exact.append(e2); dur_w1.append(w2)

    # Thu thập quỹ đạo dự đoán trung bình theo 10 bin vị trí câu trên tối đa 15 câu test
    test_texts = []
    manifest_csv = os.path.join(BASE_DIR, "data", "dataset_manifest.csv")
    if os.path.exists(manifest_csv):
        with open(manifest_csv, "r", encoding="utf-8-sig") as f:
            seen = set()
            for r in csv.DictReader(f):
                if r.get("split") == "test" and r["text"] not in seen:
                    seen.add(r["text"])
                    test_texts.append(r["text"])
    if not test_texts and os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if i % 3 == 0 and len(test_texts) < 15:
                    test_texts.append(r["text"])
    if not test_texts:
        test_texts = ["Hôm nay bạn đi học về rồi à"]

    trajectories = {act: [] for act in ["question", "confirmation", "repetition"]}
    with torch.no_grad():
        for txt in test_texts[:15]:
            phs, tones = text_to_phoneme_sequence(txt)
            ph_ids = torch.tensor([[ph2id.get(p, ph2id["<unk>"]) for p in phs]], dtype=torch.long)
            t_ids = torch.tensor([tones], dtype=torch.long)
            spk_ids = torch.tensor([0], dtype=torch.long)
            for act in trajectories:
                act_ids = torch.tensor([ACT_NAME_TO_ID[act]], dtype=torch.long)
                f0_l, _ = model(ph_ids, t_ids, act_ids, spk_ids)
                preds = decode_ordinal_logits(f0_l)[0].numpy()
                valid_preds = np.array([v for p, v in zip(phs, preds) if p != "pau"], dtype=float)
                if len(valid_preds) >= 2:
                    resampled = np.interp(np.linspace(0, 1, 10), np.linspace(0, 1, len(valid_preds)), valid_preds)
                    trajectories[act].append(resampled)

    mean_traj = {act: np.mean(vals, axis=0).tolist() for act, vals in trajectories.items() if vals}

    return {
        "data_source": data_source,
        "eval_split": eval_split_name,
        "eval_samples": len(eval_samples),
        "val_samples": len(val_samples),
        "f0_mae_clusters": round(float(np.mean(f0_maes)), 3),
        "f0_exact_acc_pct": round(float(np.mean(f0_exact)) * 100.0, 2),
        "f0_within1_acc_pct": round(float(np.mean(f0_w1)) * 100.0, 2),
        "dur_mae_clusters": round(float(np.mean(dur_maes)), 3),
        "dur_exact_acc_pct": round(float(np.mean(dur_exact)) * 100.0, 2),
        "dur_within1_acc_pct": round(float(np.mean(dur_w1)) * 100.0, 2),
        "mean_10bin_f0_trajectory": mean_traj,
    }


async def run_triplet_acoustic_eval(num_sentences: int = 5, force_regen: bool = False):
    """Chạy đánh giá định lượng trên N bộ ba câu tổng hợp và xuất biểu đồ báo cáo."""
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(AUDIO_EVAL_DIR, exist_ok=True)

    test_sentences = [
        ("EVAL_01", "Hôm nay bạn đi học về rồi à"),
        ("EVAL_02", "Chiều nay nhóm mình họp lúc năm giờ"),
        ("EVAL_03", "Anh vừa gửi báo cáo môn xử lý tiếng nói rồi"),
        ("EVAL_04", "Độ chính xác đạt trên tám mươi phần trăm"),
        ("EVAL_05", "Thầy giáo đã gửi phản hồi về đề cương đồ án"),
    ][:num_sentences]

    voice_id = list(VOICE_MAP.values())[0]
    sr = 22050

    records = []
    survey_rows = []

    print(f"[*] Chạy đánh giá âm học ({voice_id} + TD-PSOLA) trên {len(test_sentences)} câu (x4 chế độ = {len(test_sentences)*4} mẫu)...")
    for sid, text in test_sentences:
        cached_neutral = os.path.join(AUDIO_EVAL_DIR, f"{sid}_neutral.wav")
        if not force_regen and os.path.exists(cached_neutral) and os.path.getsize(cached_neutral) > 1000:
            y_raw, _ = librosa.load(cached_neutral, sr=sr, mono=True)
        else:
            if not voice_id.startswith("vieneu:"):
                await asyncio.sleep(1.0)
            y_raw = await fetch_base_tts_audio(text, voice_id, sr=sr)
        base_m = extract_f0_and_metrics(trim_and_pad_audio(y_raw, sr), sr)
        base_stats = (base_m["mu_log"], base_m["sigma_log"])

        per_act = {}
        for act in ["neutral", "question", "confirmation", "repetition"]:
            t_dsp0 = time.perf_counter()
            y_out, _ = apply_prosody_transformation(y_raw, sr, sentence_type=act)
            dsp_time = time.perf_counter() - t_dsp0

            wav_name = f"{sid}_{act}.wav"
            wav_path = os.path.join(AUDIO_EVAL_DIR, wav_name)
            sf.write(wav_path, y_out, sr, subtype="PCM_16")

            m = extract_f0_and_metrics(y_out, sr, base_stats=base_stats)
            dsp_rtf = dsp_time / max(m["duration"], 1e-4)
            per_act[act] = m

            records.append({
                "sentence_id": sid,
                "text": text,
                "act": act,
                "duration_sec": round(m["duration"], 3),
                "dsp_rtf": round(dsp_rtf, 4),
                "mean_f0_hz": round(m["mean_f0"], 2),
                "head_f0_hz": round(m["head_f0"], 2),
                "tail_f0_hz": round(m["tail_f0"], 2),
                "range_f0_hz": round(m["range_f0"], 2),
                "delta_head_hz": round(m["head_f0"] - per_act["neutral"]["head_f0"], 2) if "neutral" in per_act else 0.0,
                "delta_tail_hz": round(m["tail_f0"] - per_act["neutral"]["tail_f0"], 2) if "neutral" in per_act else 0.0,
            })

            if act != "neutral":
                survey_rows.append({
                    "audio_file": wav_name,
                    "sentence_id": sid,
                    "text": text,
                    "true_act": act,
                    "perceived_act": "",
                    "mos_naturalness_1_to_5": "",
                    "mos_clarity_1_to_5": "",
                })

    # Lưu CSV kết quả định lượng
    csv_out = os.path.join(EVAL_DIR, "triplet_metrics.csv")
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Lưu phiếu khảo sát trống + phiếu mẫu giả lập để test quy trình survey
    sheet_path = os.path.join(EVAL_DIR, "survey_listening_sheet.csv")
    with open(sheet_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(survey_rows[0].keys()))
        writer.writeheader()
        writer.writerows(survey_rows)

    # Đánh giá Neural Prosody Predictor
    ckpt_path = os.path.join(BASE_DIR, "checkpoints", "prosody_predictor_best.pt")
    script_csv = os.path.join(BASE_DIR, "recording_script_sample.csv")
    neural_eval = evaluate_neural_predictor(ckpt_path, script_csv)

    # Vẽ Hình 1: Độ lệch Delta F0 (Head vs Tail) trên 3 ngữ cảnh
    acts_plot = ["question", "confirmation", "repetition"]
    labels_vn = {"question": "Câu hỏi\n(Question)", "confirmation": "Câu xác nhận\n(Confirmation)", "repetition": "Câu nhắc lại\n(Repetition)"}

    delta_heads = {a: [r["delta_head_hz"] for r in records if r["act"] == a] for a in acts_plot}
    delta_tails = {a: [r["delta_tail_hz"] for r in records if r["act"] == a] for a in acts_plot}

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fig.patch.set_facecolor("#FAFAFA")
    x = np.arange(len(acts_plot))
    w = 0.34

    head_means = [np.mean(delta_heads[a]) for a in acts_plot]
    head_stds = [np.std(delta_heads[a]) for a in acts_plot]
    tail_means = [np.mean(delta_tails[a]) for a in acts_plot]
    tail_stds = [np.std(delta_tails[a]) for a in acts_plot]

    b1 = ax.bar(x - w/2, head_means, w, yerr=head_stds, capsize=4, label="Delta F0 Vùng đầu (0-40%)", color="#FB8C00", alpha=0.88)
    b2 = ax.bar(x + w/2, tail_means, w, yerr=tail_stds, capsize=4, label="Delta F0 Vùng đuôi (70-100%)", color="#D81B60", alpha=0.88)
    ax.axhline(0, color="#455A64", linewidth=1.0, linestyle="--")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            offset = 4 if h >= 0 else -12
            ax.annotate(f"{h:+.1f} Hz", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, offset), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([labels_vn[a] for a in acts_plot], fontsize=10, fontweight="bold")
    ax.set_ylabel("Độ dịch chuyển F0 so với Trung tính (Hz)", fontsize=10, fontweight="bold")
    ax.set_title(f"Phân tách Ngữ điệu Theo Vùng Câu (Trung bình trên {len(test_sentences)} câu)", fontsize=12, fontweight="bold", color="#0D47A1")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "fig1_triplet_f0_profiles.png")
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # Vẽ Hình 2: Quỹ đạo dự đoán 15 cụm từ PyTorch ProsodyPredictor
    fig2_path = None
    if neural_eval and neural_eval.get("mean_10bin_f0_trajectory"):
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        fig.patch.set_facecolor("#FAFAFA")
        bins_x = np.linspace(10, 100, 10)
        traj = neural_eval["mean_10bin_f0_trajectory"]
        styles = {
            "question": ("Câu hỏi (Question)", "#D81B60", "o"),
            "confirmation": ("Câu xác nhận (Confirmation)", "#1E88E5", "s"),
            "repetition": ("Câu nhắc lại (Repetition)", "#FB8C00", "^"),
        }
        for act, (lbl, col, mk) in styles.items():
            if act in traj:
                ax.plot(bins_x, traj[act], label=lbl, color=col, marker=mk, linewidth=2.3, markersize=6)

        ax.set_ylim(1, 15)
        ax.set_yticks(range(1, 16, 2))
        ax.set_xlabel("Vị trí tương đối trong câu (%)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Nhãn cụm F0 dự đoán (1..15)", fontsize=10, fontweight="bold")
        ax.set_title("Quỹ đạo Nhãn Ngữ điệu Rời rạc Dự đoán bởi PyTorch ProsodyPredictor", fontsize=11.5, fontweight="bold", color="#0D47A1")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        fig2_path = os.path.join(FIG_DIR, "fig2_predictor_cluster_comparison.png")
        fig.savefig(fig2_path, dpi=150)
        plt.close(fig)

    summary = {
        "num_sentences": len(test_sentences),
        "dsp_mean_rtf": round(float(np.mean([r["dsp_rtf"] for r in records])), 4),
        "acoustic_separation": {
            a: {
                "mean_delta_head_hz": round(float(np.mean(delta_heads[a])), 2),
                "mean_delta_tail_hz": round(float(np.mean(delta_tails[a])), 2),
            }
            for a in acts_plot
        },
        "neural_prosody_predictor": neural_eval,
        "outputs": {
            "triplet_metrics_csv": csv_out,
            "survey_sheet_csv": sheet_path,
            "fig1": fig1_path,
            "fig2": fig2_path,
        },
    }

    summary_path = os.path.join(EVAL_DIR, "objective_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("HOÀN TẤT ĐÁNH GIÁ ĐỊNH LƯỢNG (OBJECTIVE EVALUATION):")
    print(f"- DSP Mean RTF: {summary['dsp_mean_rtf']}")
    for a, vals in summary["acoustic_separation"].items():
        print(f"- {a:12s}: Delta Head F0 = {vals['mean_delta_head_hz']:+6.2f} Hz | Delta Tail F0 = {vals['mean_delta_tail_hz']:+6.2f} Hz")
    if neural_eval:
        print(f"- PyTorch ProsodyPredictor: F0 MAE={neural_eval['f0_mae_clusters']} (Acc+-1={neural_eval['f0_within1_acc_pct']}%) | Dur MAE={neural_eval['dur_mae_clusters']} (Acc+-1={neural_eval['dur_within1_acc_pct']}%)")
    print(f"- Đã lưu kết quả JSON: {summary_path}")
    print(f"- Đã tạo mẫu khảo sát MOS/Perception: {sheet_path}")
    print("=" * 60)


def analyze_survey_responses(survey_csv: str):
    """
    Phân tích bảng khảo sát người nghe (MOS & Perception Confusion Matrix).
    Nếu chưa có file phản hồi thực, có thể dùng --create_demo_survey để xem quy trình vẽ biểu đồ.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(survey_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    valid_rows = [r for r in rows if r.get("perceived_act", "").strip() and r.get("mos_naturalness_1_to_5", "").strip()]
    if not valid_rows:
        print(f"[!] File {survey_csv} chưa có dữ liệu điền cột 'perceived_act' và 'mos_naturalness_1_to_5'.")
        return

    acts = ["question", "confirmation", "repetition"]
    cm = np.zeros((3, 3), dtype=int)
    mos_by_act = {a: [] for a in acts}

    for r in valid_rows:
        t_act = r["true_act"].strip().lower()
        p_act = r["perceived_act"].strip().lower()
        if t_act in acts and p_act in acts:
            cm[acts.index(t_act), acts.index(p_act)] += 1
        if t_act in acts:
            mos_by_act[t_act].append(float(r["mos_naturalness_1_to_5"]))

    total_acc = np.trace(cm) / max(1, np.sum(cm)) * 100.0

    # Vẽ Confusion Matrix & MOS 95% CI
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.patch.set_facecolor("#FAFAFA")

    # 1. Confusion Matrix
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    short_lbl = ["Question", "Confirm", "Repeat"]
    axes[0].set_xticklabels(short_lbl, fontweight="bold")
    axes[0].set_yticklabels(short_lbl, fontweight="bold")
    axes[0].set_xlabel("Nhãn Người nghe đoán (Perceived)", fontweight="bold")
    axes[0].set_ylabel("Nhãn Mục tiêu (Ground Truth)", fontweight="bold")
    axes[0].set_title(f"Ma trận Nhầm lẫn Nhận diện Ngữ điệu\n(Accuracy = {total_acc:.1f}%)", fontweight="bold", color="#0D47A1")

    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2.0 else "black"
            axes[0].text(j, i, str(val), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    # 2. MOS Chart with 95% CI
    means, cis = [], []
    for a in acts:
        arr = np.array(mos_by_act[a], dtype=float)
        m = float(np.mean(arr)) if len(arr) > 0 else 0.0
        ci = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
        means.append(m)
        cis.append(ci)

    colors = ["#D81B60", "#1E88E5", "#FB8C00"]
    bars = axes[1].bar(short_lbl, means, yerr=cis, capsize=5, color=colors, alpha=0.88, width=0.52)
    axes[1].set_ylim(1.0, 5.2)
    axes[1].set_ylabel("Điểm Tự nhiên MOS (1 - 5)", fontweight="bold")
    axes[1].set_title("Đánh giá Chủ quan MOS (kèm 95% CI)", fontweight="bold", color="#0D47A1")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    for b, m, c in zip(bars, means, cis):
        axes[1].annotate(f"{m:.2f}±{c:.2f}", xy=(b.get_x() + b.get_width()/2, m + c),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    fig3_path = os.path.join(FIG_DIR, "fig3_confusion_matrix_mos.png")
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)
    print(f"[*] Đã phân tích {len(valid_rows)} lượt nghe | Accuracy={total_acc:.1f}% | Lưu biểu đồ: {fig3_path}")


async def generate_heldout_test_synth(manifest_csv: str, out_dir: str, force_regen: bool = False):
    """Sinh các file WAV tổng hợp cùng tên với tập test giữ lại (held-out test) để đối chiếu reference_compare."""
    os.makedirs(out_dir, exist_ok=True)
    male_voice = VOICE_MAP.get("Nam (Hải Đăng - Chuẩn Bắc ⭐)", list(VOICE_MAP.values())[0])
    female_voice = VOICE_MAP.get("Nữ (Ngọc Huyền - Chuẩn Bắc ⭐)", next((v for k, v in VOICE_MAP.items() if k.startswith("Nữ")), list(VOICE_MAP.values())[0]))
    with open(manifest_csv, "r", encoding="utf-8-sig") as f:
        test_rows = [r for r in csv.DictReader(f) if r.get("split") == "test"]

    print(f"[*] Tổng hợp {len(test_rows)} file test giữ lại ({male_voice} / {female_voice} + TD-PSOLA) để đối chiếu với audio thật...")
    sr = 22050
    for r in test_rows:
        sid = r["sentence_id"].strip()
        out_path = os.path.join(out_dir, f"{sid}.wav")
        if not force_regen and os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
            continue
        voice_id = male_voice if r["speaker_id"].strip() == "el_nam" else female_voice
        if not voice_id.startswith("vieneu:"):
            await asyncio.sleep(1.0)
        try:
            y_raw = await fetch_base_tts_audio(r["text"], voice_id, sr=sr)
            y_out, _ = apply_prosody_transformation(y_raw, sr, sentence_type=r["type"].strip().lower())
            sf.write(out_path, y_out, sr, subtype="PCM_16")
        except Exception as e:
            print(f"[Cảnh báo] Bỏ qua {sid} do lỗi TTS engine: {e}")


def main():
    parser = argparse.ArgumentParser(description="Đánh giá Thực nghiệm Conversational TTS")
    parser.add_argument("--mode", type=str, default="triplet_acoustics", choices=["triplet_acoustics", "reference_compare", "survey"])
    parser.add_argument("--num_sentences", type=int, default=5, help="Số câu test cho triplet_acoustics")
    parser.add_argument("--ref_dir", type=str, default=os.path.join(BASE_DIR, "data", "wavs_clean"), help="Thư mục audio gốc (reference_compare)")
    parser.add_argument("--syn_dir", type=str, default=os.path.join(EVAL_DIR, "test_ref_synth"), help="Thư mục audio tổng hợp")
    parser.add_argument("--generate_test_synth", action="store_true", help="Tự động tổng hợp 24 câu held-out test trùng tên để đối chiếu")
    parser.add_argument("--force", action="store_true", help="Tạo lại toàn bộ audio mẫu kể cả khi đã tồn tại file cache")
    parser.add_argument("--survey_csv", type=str, default=os.path.join(EVAL_DIR, "survey_listening_sheet.csv"), help="File CSV phản hồi khảo sát")
    args = parser.parse_args()

    if args.mode == "triplet_acoustics":
        asyncio.run(run_triplet_acoustic_eval(num_sentences=args.num_sentences, force_regen=args.force))
    elif args.mode == "reference_compare":
        if args.generate_test_synth:
            manifest_csv = os.path.join(BASE_DIR, "data", "dataset_manifest.csv")
            asyncio.run(generate_heldout_test_synth(manifest_csv, args.syn_dir, force_regen=args.force))

        if not os.path.exists(args.ref_dir) or not os.path.exists(args.syn_dir):
            print("[!] Cần có đủ cả --ref_dir và --syn_dir chứa các file .wav trùng tên để đối chiếu.")
            return
        results = []
        for fn in sorted(os.listdir(args.ref_dir)):
            if fn.endswith(".wav") and os.path.exists(os.path.join(args.syn_dir, fn)):
                res = compute_f0_pair_metrics(os.path.join(args.ref_dir, fn), os.path.join(args.syn_dir, fn))
                res["file"] = fn
                results.append(res)
        if not results:
            print("[!] Không tìm thấy cặp file .wav trùng tên nào.")
            return
        ref_summary = {
            "num_pairs": len(results),
            "mean_f0_rmse_hz": round(float(np.mean([r["f0_rmse_hz"] for r in results])), 2),
            "mean_contour_rmse_st": round(float(np.mean([r["contour_rmse_st"] for r in results])), 2),
            "mean_gpe_pct": round(float(np.mean([r["gpe_pct"] for r in results])), 2),
            "mean_vde_pct": round(float(np.mean([r["vde_pct"] for r in results])), 2),
            "pairs": results,
        }
        os.makedirs(EVAL_DIR, exist_ok=True)
        ref_json = os.path.join(EVAL_DIR, "reference_compare_results.json")
        with open(ref_json, "w", encoding="utf-8") as f:
            json.dump(ref_summary, f, ensure_ascii=False, indent=2)
        print(f"Đã đối chiếu {len(results)} cặp file (lưu tại {ref_json}):")
        print(f"- Mean Raw F0 RMSE:     {ref_summary['mean_f0_rmse_hz']:.2f} Hz")
        print(f"- Mean Contour RMSE:    {ref_summary['mean_contour_rmse_st']:.2f} semitones (sau căn chỉnh giọng)")
        print(f"- Mean GPE (>20%):      {ref_summary['mean_gpe_pct']:.2f}%")
        print(f"- Mean VDE:             {ref_summary['mean_vde_pct']:.2f}%")
    elif args.mode == "survey":
        analyze_survey_responses(args.survey_csv)


if __name__ == "__main__":
    main()


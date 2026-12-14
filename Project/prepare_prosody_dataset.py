#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline Chuẩn bị Dữ liệu Ngữ điệu Rời rạc (TextGrid + Augmentation + 15-Cluster Quantization)
Kế thừa quy trình từ bài báo Samsung AI (Paper.pdf - Mục 2.1 & 2.2):
1. Đọc file căn chỉnh thời gian .TextGrid từ Montreal Forced Aligner (MFA).
2. Tăng cường dữ liệu (Data Augmentation): Pitch shift [-6,-4,-2,+2,+4,+6] & Tempo [0.7..1.3].
3. Trích xuất log-F0 trung bình theo từng âm vị, chuẩn hóa Z-score theo từng người nói.
4. Phân cụm K-Means 15 cụm cho F0 và Balanced Clustering (theo từng lớp âm vị) 15 cụm cho Duration.
5. Xuất tập dữ liệu huấn luyện (.pt) sẵn sàng cho prosody_predictor.py.
"""

import os
import re
import csv
import pickle
import argparse
import tempfile
from collections import defaultdict
import numpy as np
import librosa
import soundfile as sf
import torch

from extract_prosody_discrete import (
    fit_f0_kmeans,
    quantize_f0,
    balanced_duration_clustering,
    quantize_duration,
)
from vietnamese_g2p import (
    build_phoneme_vocab,
    text_to_phoneme_sequence,
    strip_tone,
)
from create_data_manifest import assign_triplet_splits

PAUSE_TOKENS = {"", "sil", "sp", "spn", "pau", "<eps>"}

# 12 phép biến đổi Data Augmentation chuẩn theo Paper.pdf (trang 7)
PITCH_AUG_STEPS = [-6, -4, -2, 2, 4, 6]
TEMPO_AUG_RATES = [0.70, 0.80, 0.90, 1.10, 1.20, 1.30]

DIALOGUE_ACT_MAP = {
    "question": 0,
    "confirmation": 1,
    "repetition": 2,
}


def parse_textgrid(tg_path: str, target_tier: str = "phones"):
    """
    Bộ đọc file Praat .TextGrid thuần Python (hỗ trợ cả định dạng Long và Short TextGrid).
    Trả về danh sách tuple: [(phoneme_label, xmin, xmax), ...]
    """
    with open(tg_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip() != ""]

    tiers = {}
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        # Định dạng Long: item [k]:
        if re.match(r'^item\s*\[\d+\]:$', line) or line == '"IntervalTier"':
            tier_name = None
            intervals = []
            if line == '"IntervalTier"' and i + 4 < n:
                # Short TextGrid format
                tier_name = lines[i + 1].strip('"')
                num_int = int(lines[i + 4])
                idx = i + 5
                for _ in range(num_int):
                    if idx + 2 < n:
                        xmin = float(lines[idx])
                        xmax = float(lines[idx + 1])
                        lbl = lines[idx + 2].strip('"')
                        intervals.append((lbl, xmin, xmax))
                        idx += 3
                tiers[tier_name.lower()] = intervals
                i = idx
                continue

            # Long TextGrid format
            i += 1
            while i < n and not re.match(r'^item\s*\[\d+\]:$', lines[i]):
                cur = lines[i]
                if cur.startswith("name ="):
                    tier_name = cur.split("=", 1)[1].strip().strip('"')
                elif cur.startswith("xmin =") and i + 2 < n and lines[i + 1].startswith("xmax =") and lines[i + 2].startswith("text ="):
                    # Chỉ lấy interval con (không phải header tier)
                    if i > 0 and "intervals [" in lines[i - 1]:
                        xmin = float(cur.split("=", 1)[1].strip())
                        xmax = float(lines[i + 1].split("=", 1)[1].strip())
                        lbl = lines[i + 2].split("=", 1)[1].strip().strip('"')
                        intervals.append((lbl, xmin, xmax))
                        i += 2
                i += 1
            if tier_name:
                tiers[tier_name.lower()] = intervals
            continue
        i += 1

    if not tiers:
        raise ValueError(f"Không đọc được IntervalTier nào trong file TextGrid: {tg_path}")

    key = target_tier.lower()
    if key in tiers:
        return tiers[key]
    for candidate in ["phones", "phonemes", "phone", "words"]:
        if candidate in tiers:
            return tiers[candidate]
    # Fallback: lấy tier cuối cùng (thường là tier chi tiết nhất)
    return list(tiers.values())[-1]


def write_synthetic_textgrid(tg_path: str, intervals: list):
    """Tạo file Praat .TextGrid chuẩn Long format từ danh sách [(label, xmin, xmax), ...]."""
    xmax_total = max((iv[2] for iv in intervals), default=1.0)
    os.makedirs(os.path.dirname(tg_path), exist_ok=True)
    with open(tg_path, "w", encoding="utf-8") as f:
        f.write('File type = "ooTextFile"\n')
        f.write('Object class = "TextGrid"\n\n')
        f.write('xmin = 0\n')
        f.write(f'xmax = {xmax_total:.6f}\n')
        f.write('tiers? <exists>\n')
        f.write('size = 1\n')
        f.write('item []:\n')
        f.write('    item [1]:\n')
        f.write('        class = "IntervalTier"\n')
        f.write('        name = "phones"\n')
        f.write('        xmin = 0\n')
        f.write(f'        xmax = {xmax_total:.6f}\n')
        f.write(f'        intervals: size = {len(intervals)}\n')
        for idx, (lbl, t0, t1) in enumerate(intervals, start=1):
            f.write(f'        intervals [{idx}]:\n')
            f.write(f'            xmin = {t0:.6f}\n')
            f.write(f'            xmax = {t1:.6f}\n')
            f.write(f'            text = "{lbl}"\n')


def extract_f0_contour_from_array(y: np.ndarray, sr: int = 22050, hop_length: int = 256):
    """Trích xuất log-F0 theo frame và nội suy tuyến tính qua vùng vô thanh."""
    f0, voiced_flag, _ = librosa.pyin(y, fmin=55, fmax=550, sr=sr, hop_length=hop_length)
    nonzero_idx = np.where(voiced_flag & (~np.isnan(f0)) & (f0 > 0))[0]
    if len(nonzero_idx) == 0:
        log_f0 = np.full(len(f0), np.log(160.0), dtype=np.float32)
    else:
        log_f0 = np.zeros(len(f0), dtype=np.float32)
        log_f0[nonzero_idx] = np.log(f0[nonzero_idx])
        all_idx = np.arange(len(f0))
        log_f0 = np.interp(all_idx, nonzero_idx, log_f0[nonzero_idx]).astype(np.float32)
    return log_f0, hop_length / sr


def parse_phoneme_and_tone(raw_label: str):
    """
    Chuẩn hóa nhãn âm vị từ TextGrid:
    - Nếu là pause ('', 'sil', 'sp', 'spn') -> ('pau', 6, True)
    - Nếu có hậu tố thanh điệu (vd 'a_2' hoặc 'a2') -> tách phoneme và tone_id
    """
    lbl = raw_label.strip()
    if lbl.lower() in PAUSE_TOKENS:
        return "pau", 6, True

    m = re.match(r'^(.+?)[_]?([0-5])$', lbl)
    if m:
        return m.group(1), int(m.group(2)), False

    base, tone_id = strip_tone(lbl)
    return (base if base else lbl), tone_id, False


def extract_phoneme_features(y: np.ndarray, sr: int, intervals: list):
    """
    Ánh xạ log-F0 frame-level và duration vào từng âm vị theo mốc thời gian TextGrid.
    Trả về danh sách dict cho mỗi âm vị trong câu.
    """
    log_f0, frame_dur = extract_f0_contour_from_array(y, sr=sr)
    num_frames = len(log_f0)

    items = []
    for raw_lbl, t_start, t_end in intervals:
        ph, tone_id, is_pause = parse_phoneme_and_tone(raw_lbl)
        dur = max(float(t_end - t_start), 1e-4)

        if is_pause:
            items.append({
                "phoneme": ph,
                "tone_id": 6,
                "is_pause": True,
                "mean_log_f0": None,
                "duration": dur,
            })
            continue

        f_start = int(np.floor(t_start / frame_dur))
        f_end = int(np.ceil(t_end / frame_dur))
        f_start = max(0, min(f_start, num_frames - 1))
        f_end = max(f_start + 1, min(f_end, num_frames))

        mean_lf0 = float(np.mean(log_f0[f_start:f_end]))
        items.append({
            "phoneme": ph,
            "tone_id": tone_id,
            "is_pause": False,
            "mean_log_f0": mean_lf0,
            "duration": dur,
        })
    return items


def generate_augmented_items(y: np.ndarray, sr: int, intervals: list, full_augment: bool = False):
    """
    Tạo bản ghi tăng cường dữ liệu (Data Augmentation) theo Paper.pdf:
    - Pitch shifting: thay đổi F0, giữ nguyên mốc thời gian TextGrid.
    - Tempo change: thay đổi tốc độ, tự động co giãn mốc thời gian TextGrid (t_new = t / rate).
    """
    pitch_steps = PITCH_AUG_STEPS if full_augment else [-3, 3]
    tempo_rates = TEMPO_AUG_RATES if full_augment else [0.85, 1.15]

    augmented = [("orig", y, intervals)]

    for step in pitch_steps:
        y_ps = librosa.effects.pitch_shift(y, sr=sr, n_steps=float(step))
        augmented.append((f"pitch_{step:+d}", y_ps, intervals))

    for rate in tempo_rates:
        y_ts = librosa.effects.time_stretch(y, rate=float(rate))
        scaled_intervals = [(lbl, t0 / rate, t1 / rate) for (lbl, t0, t1) in intervals]
        augmented.append((f"tempo_{rate:.2f}", y_ts, scaled_intervals))

    return augmented


def _infer_triplet_id(rec: dict) -> str:
    if rec.get("triplet_id"):
        return str(rec["triplet_id"]).strip()
    m = re.search(r"(TRIP_\d+)", rec.get("sentence_id", ""), re.IGNORECASE)
    return m.group(1).upper() if m else rec["sentence_id"]


def build_dataset_from_records(
    records: list,
    output_dir: str,
    full_augment: bool = False,
    sr: int = 22050,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
):
    """
    Chạy toàn bộ pipeline chống rò rỉ dữ liệu (Anti-Leakage):
    1. Chia tập train / val / test theo triplet_id gốc TRƯỚC khi tăng cường dữ liệu.
    2. Chỉ chạy Data Augmentation trên tập train (giữ nguyên âm thanh gốc ở val/test).
    3. Tính thống kê Z-score (mu, sigma) và khớp K-Means 15 cụm F0 + Balanced Duration
       CHỈ trên tập train, sau đó áp dụng cố định lên val và test.
    4. Lưu dataset prosody_dataset.pt kèm nhãn split và clustering_artifacts.pkl.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Gán split theo triplet_id gốc trước khi xử lý/augmentation
    for rec in records:
        rec["triplet_id"] = _infer_triplet_id(rec)

    if all(rec.get("split") in ("train", "val", "test") for rec in records):
        split_map = {rec["triplet_id"]: rec["split"] for rec in records}
    else:
        split_map = assign_triplet_splits(
            [rec["triplet_id"] for rec in records],
            seed=seed,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

    raw_utterances = []
    train_speaker_f0_pool = defaultdict(list)

    pitch_steps = PITCH_AUG_STEPS if full_augment else [-3, 3]
    tempo_rates = TEMPO_AUG_RATES if full_augment else [0.85, 1.15]
    ln2_over_12 = float(np.log(2.0) / 12.0)

    print(f"[*] Bắt đầu xử lý {len(records)} câu gốc (full_augment={full_augment}, chia theo {len(split_map)} triplets)...")
    for rec in records:
        split_name = rec.get("split") or split_map.get(rec["triplet_id"], "train")
        y, _ = librosa.load(rec["wav_path"], sr=sr, mono=True)
        intervals = parse_textgrid(rec["tg_path"])

        # Trích xuất đặc trưng F0 & Duration 1 lần duy nhất trên audio gốc (nhanh gấp >10x)
        orig_items = extract_phoneme_features(y, sr, intervals)

        if split_name == "train":
            for it in orig_items:
                if not it["is_pause"] and it["mean_log_f0"] is not None:
                    train_speaker_f0_pool[rec["speaker_id"]].append(it["mean_log_f0"])

        raw_utterances.append({
            "sentence_id": f"{rec['sentence_id']}_orig",
            "triplet_id": rec["triplet_id"],
            "split": split_name,
            "dialogue_act": rec["dialogue_act"],
            "speaker_id": rec["speaker_id"],
            "is_augmented": False,
            "items": orig_items,
        })

        # Chỉ augment tập train; val và test giữ nguyên bản gốc ('orig')
        if split_name == "train":
            # 1) Pitch shifting: log_f0_new = log_f0 + (semitones/12)*ln(2), giữ nguyên duration
            for step in pitch_steps:
                delta_lf0 = float(step) * ln2_over_12
                ps_items = []
                for it in orig_items:
                    new_it = dict(it)
                    if not it["is_pause"] and it["mean_log_f0"] is not None:
                        new_it["mean_log_f0"] = it["mean_log_f0"] + delta_lf0
                    ps_items.append(new_it)
                raw_utterances.append({
                    "sentence_id": f"{rec['sentence_id']}_pitch_{step:+d}",
                    "triplet_id": rec["triplet_id"],
                    "split": split_name,
                    "dialogue_act": rec["dialogue_act"],
                    "speaker_id": rec["speaker_id"],
                    "is_augmented": True,
                    "items": ps_items,
                })

            # 2) Tempo change: duration_new = duration / rate, giữ nguyên log_f0
            for rate in tempo_rates:
                ts_items = []
                for it in orig_items:
                    new_it = dict(it)
                    new_it["duration"] = it["duration"] / float(rate)
                    ts_items.append(new_it)
                raw_utterances.append({
                    "sentence_id": f"{rec['sentence_id']}_tempo_{rate:.2f}",
                    "triplet_id": rec["triplet_id"],
                    "split": split_name,
                    "dialogue_act": rec["dialogue_act"],
                    "speaker_id": rec["speaker_id"],
                    "is_augmented": True,
                    "items": ts_items,
                })

    # 2. Tính mu, sigma per-speaker CHỈ trên dữ liệu gốc của tập train
    #    (Để pitch shifting thực sự mở rộng phân bố ra các cụm biên 1..3 và 13..15 theo Paper.pdf)
    speaker_stats = {}
    for spk_key, vals in train_speaker_f0_pool.items():
        arr = np.array(vals, dtype=np.float32)
        speaker_stats[spk_key] = (float(np.mean(arr)), float(max(np.std(arr), 1e-4)))

    train_norm_f0 = []
    train_phoneme_durations = defaultdict(list)
    train_durations = []

    for utt in raw_utterances:
        mu, sigma = speaker_stats.get(utt["speaker_id"], (float(np.log(180.0)), 0.15))
        for it in utt["items"]:
            if not it["is_pause"]:
                z_f0 = (it["mean_log_f0"] - mu) / sigma
                it["norm_f0"] = float(z_f0)
                if utt["split"] == "train":
                    train_norm_f0.append(z_f0)
                    train_phoneme_durations[it["phoneme"]].append(it["duration"])
                    train_durations.append(it["duration"])
            else:
                it["norm_f0"] = 0.0

    # 3. Khớp K-Means 15 cụm F0 & Balanced Duration Clustering CHỈ trên tập train
    num_f0_clusters = min(15, max(2, len(train_norm_f0)))
    f0_centers = fit_f0_kmeans(train_norm_f0, num_clusters=15 if len(train_norm_f0) >= 15 else num_f0_clusters)

    global_dur_thresholds = balanced_duration_clustering(train_durations, num_clusters=15)
    per_phoneme_dur_thresholds = {}
    for ph, durs in train_phoneme_durations.items():
        if len(durs) >= 15:
            per_phoneme_dur_thresholds[ph] = balanced_duration_clustering(durs, num_clusters=15)
        else:
            per_phoneme_dur_thresholds[ph] = global_dur_thresholds

    # 4. Lượng tử hóa toàn bộ mẫu (train/val/test) theo đúng ngưỡng của tập train
    all_phonemes_seen = set()
    for utt in raw_utterances:
        for it in utt["items"]:
            all_phonemes_seen.add(it["phoneme"])

    ph2id, id2ph = build_phoneme_vocab(sorted(all_phonemes_seen))
    unique_speakers = sorted({r["speaker_id"] for r in records})
    spk2id = {s: idx for idx, s in enumerate(unique_speakers)}

    processed_samples = []
    f0_hist = np.zeros(15, dtype=int)
    dur_hist = np.zeros(15, dtype=int)
    split_counts = defaultdict(int)

    for utt in raw_utterances:
        ph_ids = []
        tone_ids = []
        f0_labels = []
        dur_labels = []
        valid_mask = []

        for it in utt["items"]:
            ph_ids.append(ph2id.get(it["phoneme"], ph2id["<unk>"]))
            tone_ids.append(int(it["tone_id"]))
            if it["is_pause"]:
                f0_labels.append(0)
                dur_labels.append(0)
                valid_mask.append(0)
            else:
                f0_lbl = quantize_f0(it["norm_f0"], f0_centers)
                dur_thresh = per_phoneme_dur_thresholds.get(it["phoneme"], global_dur_thresholds)
                dur_lbl = quantize_duration(it["duration"], dur_thresh)
                f0_labels.append(f0_lbl)
                dur_labels.append(dur_lbl)
                valid_mask.append(1)
                if utt["split"] == "train":
                    f0_hist[f0_lbl - 1] += 1
                    dur_hist[dur_lbl - 1] += 1

        split_counts[utt["split"]] += 1
        processed_samples.append({
            "sentence_id": utt["sentence_id"],
            "triplet_id": utt["triplet_id"],
            "split": utt["split"],
            "phoneme_ids": ph_ids,
            "tone_ids": tone_ids,
            "f0_labels": f0_labels,
            "dur_labels": dur_labels,
            "valid_mask": valid_mask,
            "act_id": DIALOGUE_ACT_MAP.get(utt["dialogue_act"], 0),
            "speaker_id": spk2id[utt["speaker_id"]],
            "is_augmented": utt["is_augmented"],
        })

    # Lưu dữ liệu và artifacts phân cụm
    dataset_bundle = {
        "samples": processed_samples,
        "ph2id": ph2id,
        "id2ph": id2ph,
        "spk2id": spk2id,
        "act_map": DIALOGUE_ACT_MAP,
        "f0_centers": f0_centers,
        "per_phoneme_dur_thresholds": per_phoneme_dur_thresholds,
        "global_dur_thresholds": global_dur_thresholds,
        "speaker_stats": speaker_stats,
        "split_info": {
            "seed": seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "split_counts": dict(split_counts),
            "grouped_by_triplet": True,
            "train_only_fit": True,
        },
    }

    out_pt = os.path.join(output_dir, "prosody_dataset.pt")
    torch.save(dataset_bundle, out_pt)

    with open(os.path.join(output_dir, "clustering_artifacts.pkl"), "wb") as f:
        pickle.dump({
            "f0_centers": f0_centers,
            "per_phoneme_dur_thresholds": per_phoneme_dur_thresholds,
            "global_dur_thresholds": global_dur_thresholds,
            "speaker_stats": speaker_stats,
        }, f)

    print("\n" + "=" * 60)
    print("HOÀN TẤT TRÍCH XUẤT & RỜI RẠC HÓA DỮ LIỆU NGỮ ĐIỆU (CHỐNG RÒ RỈ):")
    print(f"- Tổng số mẫu: {len(processed_samples)} | Phân chia theo triplet: {dict(split_counts)}")
    print(f"- Kích thước từ điển âm vị: {len(ph2id)} phonemes | Số người nói: {len(spk2id)}")
    print(f"- Phân bố 15 cụm F0 (tập train):       {f0_hist.tolist()}")
    print(f"- Phân bố 15 cụm Duration (tập train): {dur_hist.tolist()}")
    print(f"- Đã lưu dataset huấn luyện tại: {out_pt}")
    print("=" * 60)
    return out_pt


def run_pipeline_verification():
    """
    Tạo dữ liệu kiểm thử tạm (WAV + TextGrid khớp với câu từ recording_script_sample.csv)
    để xác minh toàn bộ luồng: TextGrid Parser -> Augmentation -> 15-Cluster Quantization -> .pt
    """
    print("[*] Chạy chế độ kiểm thử toàn trình (--verify_pipeline) không cần thu âm trước...")
    sr = 22050
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "recording_script_sample.csv")

    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            if idx >= 15:  # Lấy 5 bộ ba đầu (15 câu) để kiểm thử đầy đủ train/val/test
                break
            rows.append(r)

    with tempfile.TemporaryDirectory() as tmpdir:
        records = []
        rng = np.random.default_rng(42)

        for r in rows:
            phs, tones = text_to_phoneme_sequence(r["text"])
            act = r["type"].strip().lower()
            # Tạo sóng sin điều biến F0 giả lập đúng ngữ điệu câu hỏi / xác nhận / nhắc lại
            y_parts = []
            intervals = []
            cur_t = 0.0
            n_ph = len(phs)

            for i, (ph, t_id) in enumerate(zip(phs, tones)):
                dur = 0.06 if ph == "pau" else float(rng.uniform(0.055, 0.115))
                if act == "question" and i >= int(n_ph * 0.7):
                    dur *= 1.2
                elif act == "repetition" and i <= int(n_ph * 0.35):
                    dur *= 1.25

                n_samp = int(dur * sr)
                t_arr = np.linspace(0, dur, n_samp, endpoint=False)
                if ph == "pau":
                    seg = np.zeros(n_samp, dtype=np.float32)
                else:
                    base_f0 = 185.0 + t_id * 8.0
                    if act == "question" and i >= int(n_ph * 0.7):
                        base_f0 *= 1.28
                    elif act == "confirmation" and i >= int(n_ph * 0.7):
                        base_f0 *= 0.85
                    elif act == "repetition" and i <= int(n_ph * 0.35):
                        base_f0 *= 1.32
                    seg = (0.4 * np.sin(2 * np.pi * base_f0 * t_arr)).astype(np.float32)

                y_parts.append(seg)
                lbl = "sil" if ph == "pau" else f"{ph}_{t_id}"
                intervals.append((lbl, cur_t, cur_t + dur))
                cur_t += dur

            y_full = np.concatenate(y_parts)
            wav_p = os.path.join(tmpdir, f"{r['sentence_id']}.wav")
            tg_p = os.path.join(tmpdir, f"{r['sentence_id']}.TextGrid")
            sf.write(wav_p, y_full, sr)
            write_synthetic_textgrid(tg_p, intervals)

            records.append({
                "sentence_id": r["sentence_id"],
                "triplet_id": r.get("triplet_id", ""),
                "dialogue_act": act,
                "speaker_id": "spk_demo",
                "wav_path": wav_p,
                "tg_path": tg_p,
                "text": r["text"],
            })

        out_dir = os.path.join(base_dir, "data", "processed_verify")
        build_dataset_from_records(records, output_dir=out_dir, full_augment=False, sr=sr)


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu TextGrid & Rời rạc hóa ngữ điệu 15 cụm")
    parser.add_argument("--wav_dir", type=str, default="./data/wavs_clean", help="Thư mục audio WAV sạch")
    parser.add_argument("--textgrid_dir", type=str, default="./data/textgrids", help="Thư mục chứa file .TextGrid từ MFA")
    parser.add_argument("--metadata_csv", type=str, default="./recording_script_sample.csv", help="File CSV kịch bản có cột sentence_id, type, text")
    parser.add_argument("--output_dir", type=str, default="./data/processed", help="Thư mục lưu dataset .pt")
    parser.add_argument("--speaker_id", type=str, default="spk_main", help="Mã người nói mặc định nếu CSV không có cột speaker_id")
    parser.add_argument("--augment", action="store_true", help="Bật full 12 phép Data Augmentation theo Paper.pdf")
    parser.add_argument("--verify_pipeline", action="store_true", help="Chạy kiểm thử pipeline với TextGrid/Audio giả lập")
    parser.add_argument("--seed", type=int, default=42, help="Seed chia tập train/val/test theo triplet")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Tỷ lệ tập validation theo triplet")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Tỷ lệ tập test theo triplet")
    args = parser.parse_args()

    if args.verify_pipeline:
        run_pipeline_verification()
        return

    if not os.path.exists(args.metadata_csv):
        print(f"[!] Không tìm thấy file metadata CSV: {args.metadata_csv}")
        return

    records = []
    with open(args.metadata_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = r["sentence_id"].strip()
            wav_p = os.path.join(args.wav_dir, f"{sid}.wav")
            tg_p = os.path.join(args.textgrid_dir, f"{sid}.TextGrid")
            if os.path.exists(wav_p) and os.path.exists(tg_p):
                records.append({
                    "sentence_id": sid,
                    "triplet_id": r.get("triplet_id", "").strip(),
                    "split": r.get("split", "").strip(),
                    "dialogue_act": r["type"].strip().lower(),
                    "speaker_id": r.get("speaker_id", args.speaker_id).strip() or args.speaker_id,
                    "wav_path": wav_p,
                    "tg_path": tg_p,
                    "text": r["text"],
                })

    if not records:
        print(f"[!] Không tìm thấy cặp (.wav, .TextGrid) khớp nào trong {args.wav_dir} và {args.textgrid_dir}.")
        print("Gợi ý: Bạn có thể chạy 'python prepare_prosody_dataset.py --verify_pipeline' để kiểm thử luồng xử lý ngay.")
        return

    build_dataset_from_records(
        records,
        output_dir=args.output_dir,
        full_augment=args.augment,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )


if __name__ == "__main__":
    main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Giai đoạn A: Khóa và ghi nhận phiên bản bộ dữ liệu hiện tại (Manifest + SHA-256 + Triplet Split)
- Không ghi đè hay chỉnh sửa raw_wavs, wavs_clean, metadata_elevenlabs.csv
- Xác minh khớp 1-1 giữa metadata, MP3 gốc và WAV đã chuẩn hóa
- Tạo data/dataset_manifest.csv và data/dataset_manifest.json
"""

import os
import csv
import json
import hashlib
import argparse
from datetime import datetime
from collections import Counter
import numpy as np
import soundfile as sf


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_triplet_splits(triplet_ids: list, seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15) -> dict:
    """Chia train/val/test cố định theo triplet_id gốc (không bao giờ tách rời Q/C/R hay các giọng của cùng 1 triplet)."""
    unique_trips = sorted(set(triplet_ids))
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(unique_trips))

    n_total = len(shuffled)
    n_test = max(1, int(round(n_total * test_ratio))) if test_ratio > 0 and n_total >= 5 else 0
    n_val = max(1, int(round(n_total * val_ratio))) if val_ratio > 0 and n_total >= 3 else 0
    n_train = n_total - n_val - n_test

    split_map = {}
    for tid in shuffled[:n_train]:
        split_map[tid] = "train"
    for tid in shuffled[n_train:n_train + n_val]:
        split_map[tid] = "val"
    for tid in shuffled[n_train + n_val:]:
        split_map[tid] = "test"
    return split_map


def build_manifest(base_dir: str, seed: int = 42):
    data_dir = os.path.join(base_dir, "data")
    meta_csv = os.path.join(data_dir, "metadata_elevenlabs.csv")
    raw_dir = os.path.join(data_dir, "raw_wavs")
    clean_dir = os.path.join(data_dir, "wavs_clean")

    if not os.path.exists(meta_csv):
        raise FileNotFoundError(f"Không tìm thấy metadata: {meta_csv}")

    with open(meta_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # Kiểm tra trùng sentence_id
    sids = [r["sentence_id"].strip() for r in rows]
    dup_sids = [sid for sid, cnt in Counter(sids).items() if cnt > 1]
    if dup_sids:
        raise ValueError(f"Phát hiện sentence_id trùng lặp: {dup_sids}")

    split_map = assign_triplet_splits([r["triplet_id"].strip() for r in rows], seed=seed)

    manifest_rows = []
    missing_mp3 = []
    missing_wav = []
    spk_act_counter = Counter()
    split_counter = Counter()
    total_wav_dur = 0.0

    for r in rows:
        sid = r["sentence_id"].strip()
        tid = r["triplet_id"].strip()
        act = r["type"].strip().lower()
        spk = r["speaker_id"].strip()
        txt = r["text"].strip()
        mp3_name = r["audio_file"].strip()
        wav_name = f"{sid}.wav"

        mp3_path = os.path.join(raw_dir, mp3_name)
        wav_path = os.path.join(clean_dir, wav_name)

        if not os.path.exists(mp3_path):
            missing_mp3.append(mp3_name)
        if not os.path.exists(wav_path):
            missing_wav.append(wav_name)

        mp3_size = os.path.getsize(mp3_path) if os.path.exists(mp3_path) else 0
        mp3_sha = sha256_file(mp3_path) if os.path.exists(mp3_path) else ""

        wav_size = os.path.getsize(wav_path) if os.path.exists(wav_path) else 0
        wav_sha = sha256_file(wav_path) if os.path.exists(wav_path) else ""
        if os.path.exists(wav_path):
            info = sf.info(wav_path)
            sr = info.samplerate
            ch = info.channels
            dur = round(float(info.duration), 4)
            total_wav_dur += float(info.duration)
        else:
            sr, ch, dur = 0, 0, 0.0

        split_name = split_map[tid]
        spk_act_counter[(spk, act)] += 1
        split_counter[split_name] += 1

        manifest_rows.append({
            "sentence_id": sid,
            "triplet_id": tid,
            "speaker_id": spk,
            "type": act,
            "split": split_name,
            "text": txt,
            "mp3_file": mp3_name,
            "mp3_bytes": mp3_size,
            "mp3_sha256": mp3_sha,
            "wav_file": wav_name,
            "wav_bytes": wav_size,
            "wav_sha256": wav_sha,
            "sample_rate": sr,
            "channels": ch,
            "duration_sec": dur,
            "source": "ElevenLabs Web UI (Vietnamese, el_nam/el_nu)",
        })

    # Kiểm tra file dư không nằm trong metadata
    expected_mp3s = {r["mp3_file"] for r in manifest_rows}
    expected_wavs = {r["wav_file"] for r in manifest_rows}
    extra_mp3s = sorted(set(os.listdir(raw_dir)) - expected_mp3s) if os.path.exists(raw_dir) else []
    extra_wavs = sorted(set(os.listdir(clean_dir)) - expected_wavs) if os.path.exists(clean_dir) else []

    manifest_csv = os.path.join(data_dir, "dataset_manifest.csv")
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "locked_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": "v1.0_elevenlabs_162",
        "total_records": len(manifest_rows),
        "total_duration_min": round(total_wav_dur / 60.0, 2),
        "unique_triplets": len(split_map),
        "split_seed": seed,
        "split_counts_utterances": dict(split_counter),
        "split_triplets": {
            sp: sorted([t for t, s in split_map.items() if s == sp])
            for sp in ["train", "val", "test"]
        },
        "speaker_act_balance": {f"{k[0]}_{k[1]}": v for k, v in sorted(spk_act_counter.items())},
        "integrity_checks": {
            "duplicate_sentence_ids": dup_sids,
            "missing_mp3_files": missing_mp3,
            "missing_wav_files": missing_wav,
            "extra_mp3_files": extra_mp3s,
            "extra_wav_files": extra_wavs,
            "is_valid": not (dup_sids or missing_mp3 or missing_wav or extra_mp3s or extra_wavs),
        },
        "records": manifest_rows,
    }

    manifest_json = os.path.join(data_dir, "dataset_manifest.json")
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("ĐÃ KHÓA & XÁC MINH BỘ DỮ LIỆU (GIAI ĐOẠN A):")
    print(f"- Tổng bản ghi hợp lệ: {len(manifest_rows)} ({summary['total_duration_min']} phút)")
    print(f"- Cân bằng (speaker x act): {summary['speaker_act_balance']}")
    print(f"- Chia tập theo triplet_id (seed={seed}): {dict(split_counter)}")
    print(f"- Kiểm tra toàn vẹn 1-1: {'HỢP LỆ 100%' if summary['integrity_checks']['is_valid'] else 'CÓ LỖI'}")
    print(f"- Manifest CSV:  {manifest_csv}")
    print(f"- Manifest JSON: {manifest_json}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khóa manifest bộ dữ liệu ElevenLabs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_manifest(os.path.dirname(os.path.abspath(__file__)), seed=args.seed)

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Căn chỉnh Thời gian Âm vị Tự động bằng Mô hình Âm học Tiếng Việt Wav2Vec2 CTC + Viterbi
(Acoustic Forced Alignment -> Praat .TextGrid)

Quy trình:
1. Tải mô hình âm học tiếng Việt 'nguyenvulebinh/wav2vec2-base-vietnamese-250h'.
2. Tính ma trận xác suất log-posterior (log_probs) theo từng frame ~20 ms trên audio 16 kHz.
3. Chạy thuật toán quy hoạch động Viterbi CTC Forced Alignment theo văn bản gốc.
4. Ánh xạ ranh giới ký tự CTC sang chuỗi âm vị + thanh điệu tiếng Việt (vietnamese_g2p.py).
5. Xuất file .TextGrid chuẩn Praat (2 tiers: 'words' và 'phones') cho prepare_prosody_dataset.py.
"""

import os
import re
import csv
import unicodedata
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import librosa
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

from vietnamese_g2p import syllable_to_phonemes, strip_tone, ONSETS, DIPHTHONGS, CODAS

# Ánh xạ từ ngoại lai sang cách phát âm thực tế trong audio để CTC bắt chính xác
LOANWORD_MAP = {
    "fastspeech": ["phát", "pít"],
    "file": ["phai"],
    "web": ["oép"],
    "demo": ["đê", "mô"],
    "gpu": ["ji", "pi", "u"],
    "mos": ["mót"],
    "slide": ["sơ", "lai"],
    "micro": ["mi", "rô"],
}


def normalize_words_for_alignment(text: str):
    """
    Tách văn bản thành danh sách các âm tiết/từ cần căn chỉnh:
    Trả về list tuple: (display_word, align_syllable)
    """
    text = unicodedata.normalize("NFC", text.strip())
    raw_tokens = re.findall(r"[a-zA-ZÀ-ỹ0-9]+", text)
    items = []
    for tok in raw_tokens:
        low = tok.lower()
        if low in LOANWORD_MAP:
            for syl in LOANWORD_MAP[low]:
                items.append((tok, syl))
        else:
            items.append((tok, low))
    return items


def viterbi_ctc_align(log_probs: np.ndarray, token_ids: list, blank_id: int):
    """
    Thuật toán Viterbi Forced Alignment trên lưới trạng thái CTC (2L + 1 trạng thái).
    log_probs: shape (T, V)
    token_ids: danh sách mã ký tự độ dài L (gồm ký tự và word delimiter '|')
    Trả về danh sách khoảng frame [(frame_start, frame_end), ...] cho từng token trong token_ids.
    """
    T = log_probs.shape[0]
    L = len(token_ids)
    if L == 0 or T == 0:
        return []

    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int64)
    states[1::2] = np.array(token_ids, dtype=np.int64)

    neg_inf = -1e9
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int16)

    dp[0, 0] = log_probs[0, blank_id]
    if S > 1:
        dp[0, 1] = log_probs[0, states[1]]

    # Vectorized transitions qua từng frame t
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if states[s] != blank_id and states[s] != states[s - 2]:
            can_skip[s] = True

    idx_all = np.arange(S)
    for t in range(1, T):
        emit = log_probs[t, states]  # (S,)

        # Ứng viên 0: ở lại s
        best_prev_score = dp[t - 1].copy()
        best_prev_idx = idx_all.copy()

        # Ứng viên 1: chuyển từ s - 1
        prev_s1 = dp[t - 1, :-1]
        better_1 = prev_s1 > best_prev_score[1:]
        best_prev_score[1:][better_1] = prev_s1[better_1]
        best_prev_idx[1:][better_1] = idx_all[:-1][better_1]

        # Ứng viên 2: nhảy qua blank từ s - 2
        prev_s2 = dp[t - 1, :-2]
        mask_2 = can_skip[2:] & (prev_s2 > best_prev_score[2:])
        best_prev_score[2:][mask_2] = prev_s2[mask_2]
        best_prev_idx[2:][mask_2] = idx_all[:-2][mask_2]

        dp[t] = best_prev_score + emit
        back[t] = best_prev_idx

    # Truy vết ngược từ trạng thái cuối (S-1 hoặc S-2)
    cur_s = S - 1 if (S < 2 or dp[T - 1, S - 1] >= dp[T - 1, S - 2]) else S - 2
    path = np.zeros(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = cur_s
        if t > 0:
            cur_s = int(back[t, cur_s])

    # Gom khoảng frame cho từng token (chỉ số lẻ s = 2*k + 1)
    # Nếu một token bị lướt qua rất nhanh, lấy khung gần nhất
    spans = []
    for k in range(L):
        target_s = 2 * k + 1
        frames = np.where(path == target_s)[0]
        if len(frames) > 0:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
        else:
            # Fallback nội suy từ trạng thái lân cận
            near = np.where(path >= target_s)[0]
            f_idx = int(near[0]) if len(near) > 0 else T - 1
            spans.append((f_idx, min(T, f_idx + 1)))
    return spans


def split_word_into_phoneme_spans(align_syl: str, char_spans: list, t_word_start: float, t_word_end: float, frame_dur: float):
    """
    Ánh xạ các khoảng frame ở cấp độ ký tự CTC của 1 âm tiết sang các âm vị (phoneme_tone_label, xmin, xmax).
    """
    ph_tones = syllable_to_phonemes(align_syl)
    if not ph_tones:
        return []

    n_ph = len(ph_tones)
    total_dur = max(t_word_end - t_word_start, n_ph * 0.015)

    # Tính số ký tự tương ứng cho mỗi âm vị trong âm tiết
    base_syl, _ = strip_tone(align_syl)
    char_counts = []
    if base_syl == "gi" and n_ph == 2:
        char_counts = [1, 1]
    else:
        for idx, (ph, _) in enumerate(ph_tones):
            if ph == "w_med":
                char_counts.append(1)
            elif ph.endswith("_end"):
                char_counts.append(len(ph[:-4]))
            else:
                char_counts.append(len(ph))

    # Nếu tổng ký tự khớp với số char_spans CTC -> dùng trực tiếp mốc thời gian thực của CTC!
    if sum(char_counts) == len(char_spans) and len(char_spans) > 0:
        boundaries = [t_word_start]
        c_pos = 0
        for cnt in char_counts[:-1]:
            c_end_idx = min(len(char_spans) - 1, c_pos + max(1, cnt) - 1)
            next_c_idx = min(len(char_spans) - 1, c_end_idx + 1)
            mid_frame = 0.5 * (char_spans[c_end_idx][1] + char_spans[next_c_idx][0])
            t_b = mid_frame * frame_dur
            t_b = max(boundaries[-1] + 0.012, min(t_b, t_word_end - 0.012 * (n_ph - len(boundaries))))
            boundaries.append(t_b)
            c_pos += max(1, cnt)
        boundaries.append(t_word_end)
    else:
        # Chia tỷ lệ theo độ dài ký tự nếu gặp trường hợp đặc biệt
        weights = np.array(char_counts, dtype=float)
        weights = weights / max(weights.sum(), 1.0)
        boundaries = [t_word_start]
        acc = t_word_start
        for w in weights[:-1]:
            acc += w * total_dur
            boundaries.append(acc)
        boundaries.append(t_word_end)

    intervals = []
    for i, (ph, tone_id) in enumerate(ph_tones):
        lbl = f"{ph}_{tone_id}"
        intervals.append((lbl, boundaries[i], boundaries[i + 1]))
    return intervals


def write_two_tier_textgrid(tg_path: str, total_dur: float, word_intervals: list, phone_intervals: list):
    """Ghi file Praat .TextGrid chuẩn Long format với 2 tiers ('words' và 'phones')."""
    os.makedirs(os.path.dirname(tg_path), exist_ok=True)
    with open(tg_path, "w", encoding="utf-8") as f:
        f.write('File type = "ooTextFile"\n')
        f.write('Object class = "TextGrid"\n\n')
        f.write('xmin = 0\n')
        f.write(f'xmax = {total_dur:.6f}\n')
        f.write('tiers? <exists>\n')
        f.write('size = 2\n')
        f.write('item []:\n')

        for tier_idx, (tier_name, ivs) in enumerate([("words", word_intervals), ("phones", phone_intervals)], start=1):
            f.write(f'    item [{tier_idx}]:\n')
            f.write('        class = "IntervalTier"\n')
            f.write(f'        name = "{tier_name}"\n')
            f.write('        xmin = 0\n')
            f.write(f'        xmax = {total_dur:.6f}\n')
            f.write(f'        intervals: size = {len(ivs)}\n')
            for idx, (lbl, t0, t1) in enumerate(ivs, start=1):
                f.write(f'        intervals [{idx}]:\n')
                f.write(f'            xmin = {t0:.6f}\n')
                f.write(f'            xmax = {t1:.6f}\n')
                f.write(f'            text = "{lbl}"\n')


def align_single_file(wav_path: str, text: str, tg_out_path: str, processor, model, vocab: dict, blank_id: int, delim_id: int):
    y_16k, _ = librosa.load(wav_path, sr=16000, mono=True)
    total_dur = len(y_16k) / 16000.0

    inp = processor(y_16k, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = model(inp.input_values).logits[0]  # (T, V)
        log_probs = F.log_softmax(logits, dim=-1).cpu().numpy()

    T = log_probs.shape[0]
    frame_dur = total_dur / max(T, 1)

    word_items = normalize_words_for_alignment(text)
    token_ids = []
    word_char_slices = []

    for w_idx, (disp_w, align_syl) in enumerate(word_items):
        if w_idx > 0:
            token_ids.append(delim_id)
        start_tok = len(token_ids)
        for ch in align_syl:
            if ch in vocab:
                token_ids.append(vocab[ch])
        end_tok = len(token_ids)
        if end_tok > start_tok:
            word_char_slices.append((disp_w, align_syl, start_tok, end_tok))

    spans = viterbi_ctc_align(log_probs, token_ids, blank_id=blank_id)

    # Xây dựng word_intervals và phone_intervals liên tục từ 0 -> total_dur
    word_intervals = []
    phone_intervals = []
    cur_t = 0.0

    for idx, (disp_w, align_syl, s_tok, e_tok) in enumerate(word_char_slices):
        char_spans = spans[s_tok:e_tok]
        t_w_start = max(cur_t, char_spans[0][0] * frame_dur)
        t_w_end = max(t_w_start + 0.02, char_spans[-1][1] * frame_dur)

        # Kiểm tra giới hạn với từ kế tiếp để tránh chồng lấn
        if idx + 1 < len(word_char_slices):
            next_s = word_char_slices[idx + 1][2]
            t_next_start = spans[next_s][0] * frame_dur
            if t_w_end > t_next_start:
                mid = max(t_w_start + 0.02, 0.5 * (t_w_end + t_next_start))
                t_w_end = min(mid, total_dur)
        else:
            t_w_end = min(t_w_end, total_dur)

        # Xử lý khoảng lặng trước từ
        gap = t_w_start - cur_t
        if gap >= 0.035:
            word_intervals.append(("", cur_t, t_w_start))
            phone_intervals.append(("sil", cur_t, t_w_start))
        elif gap > 0 and word_intervals:
            # Mở rộng nhẹ ranh giới từ trước để nối khít
            prev_lbl, prev_t0, _ = word_intervals[-1]
            word_intervals[-1] = (prev_lbl, prev_t0, t_w_start)
            if phone_intervals:
                p_lbl, p_t0, _ = phone_intervals[-1]
                phone_intervals[-1] = (p_lbl, p_t0, t_w_start)
        elif gap > 0:
            t_w_start = cur_t

        word_intervals.append((disp_w, t_w_start, t_w_end))
        ph_ivs = split_word_into_phoneme_spans(align_syl, char_spans, t_w_start, t_w_end, frame_dur)
        phone_intervals.extend(ph_ivs)
        cur_t = t_w_end

    # Khoảng lặng cuối câu
    if total_dur - cur_t >= 0.02:
        word_intervals.append(("", cur_t, total_dur))
        phone_intervals.append(("sil", cur_t, total_dur))
    elif word_intervals:
        lbl, t0, _ = word_intervals[-1]
        word_intervals[-1] = (lbl, t0, total_dur)
        if phone_intervals:
            pl, pt0, _ = phone_intervals[-1]
            phone_intervals[-1] = (pl, pt0, total_dur)

    write_two_tier_textgrid(tg_out_path, total_dur, word_intervals, phone_intervals)
    return len(word_intervals), len(phone_intervals)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Vietnamese Wav2Vec2 CTC Forced Alignment -> TextGrid")
    parser.add_argument("--wav_dir", type=str, default=os.path.join(base_dir, "data", "wavs_clean"))
    parser.add_argument("--meta_csv", type=str, default=os.path.join(base_dir, "data", "metadata_elevenlabs.csv"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(base_dir, "data", "textgrids"))
    parser.add_argument("--model_name", type=str, default="nguyenvulebinh/wav2vec2-base-vietnamese-250h")
    args = parser.parse_args()

    with open(args.meta_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print(f"[*] Tải mô hình âm học CTC: {args.model_name}...")
    processor = Wav2Vec2Processor.from_pretrained(args.model_name)
    model = Wav2Vec2ForCTC.from_pretrained(args.model_name)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    blank_id = processor.tokenizer.pad_token_id
    delim_id = vocab[processor.tokenizer.word_delimiter_token]

    os.makedirs(args.out_dir, exist_ok=True)
    aligned = 0
    total_phones = 0

    for r in tqdm(rows, desc="Căn chỉnh CTC -> TextGrid"):
        sid = r["sentence_id"].strip()
        wav_p = os.path.join(args.wav_dir, f"{sid}.wav")
        tg_p = os.path.join(args.out_dir, f"{sid}.TextGrid")
        if not os.path.exists(wav_p):
            print(f"[!] Thiếu file WAV: {wav_p}")
            continue
        _, n_ph = align_single_file(wav_p, r["text"], tg_p, processor, model, vocab, blank_id, delim_id)
        aligned += 1
        total_phones += n_ph

    print(f"\n[*] Hoàn tất căn chỉnh: {aligned}/{len(rows)} file .TextGrid lưu tại {args.out_dir}")
    print(f"[*] Tổng số khoảng âm vị (kể cả sil): {total_phones}")


if __name__ == "__main__":
    main()


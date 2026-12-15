#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Công cụ tạo bộ khảo sát nghe mù (Blind Listening Survey) và gộp kết quả chấm MOS / Perception.
- Chế độ create: Sao chép & đổi tên ngẫu nhiên 15 file EVAL_01..05 (Q/C/R) thành SAMPLE_01..15.wav
  vào evaluation/blind_survey/audio/, tạo phiếu chấm trống (không lộ nhãn) và lưu bảng đáp án riêng.
- Chế độ merge: Gộp 1 hoặc nhiều phiếu đã điền từ người nghe, tự ghép lại nhãn gốc true_act
  vào evaluation/survey_listening_sheet.csv để chạy evaluate.py --mode survey.
"""

import os
import csv
import shutil
import random
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
AUDIO_SRC_DIR = os.path.join(EVAL_DIR, "audio_samples")
BASE_SHEET_CSV = os.path.join(EVAL_DIR, "survey_listening_sheet.csv")
BLIND_DIR = os.path.join(EVAL_DIR, "blind_survey")
BLIND_AUDIO_DIR = os.path.join(BLIND_DIR, "audio")
BLIND_SHEET_CSV = os.path.join(BLIND_DIR, "blind_sheet_for_listeners.csv")
BLIND_GUIDE_TXT = os.path.join(BLIND_DIR, "HUONG_DAN_NGHE_KHAO_SAT.txt")
ANSWER_KEY_CSV = os.path.join(EVAL_DIR, "blind_answer_key.csv")


def create_blind_survey(seed: int = 2026):
    if not os.path.exists(BASE_SHEET_CSV):
        raise FileNotFoundError(f"Không tìm thấy {BASE_SHEET_CSV}. Hãy chạy evaluate.py --mode triplet_acoustics trước.")

    with open(BASE_SHEET_CSV, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # Lọc danh sách duy nhất 15 mẫu gốc (phòng trường hợp survey_listening_sheet.csv đã có nhiều người)
    unique_rows = []
    seen = set()
    for r in rows:
        af = r["audio_file"].strip()
        if af and af not in seen:
            seen.add(af)
            unique_rows.append(r)

    rng = random.Random(seed)
    shuffled = unique_rows.copy()
    rng.shuffle(shuffled)

    os.makedirs(BLIND_AUDIO_DIR, exist_ok=True)
    # Dọn các file SAMPLE_*.wav cũ nếu có
    for fn in os.listdir(BLIND_AUDIO_DIR):
        if fn.startswith("SAMPLE_") and fn.endswith(".wav"):
            os.remove(os.path.join(BLIND_AUDIO_DIR, fn))

    listener_rows = []
    key_rows = []
    for idx, r in enumerate(shuffled, start=1):
        sample_id = f"SAMPLE_{idx:02d}"
        blind_wav = f"{sample_id}.wav"
        src_wav = os.path.join(AUDIO_SRC_DIR, r["audio_file"].strip())
        dst_wav = os.path.join(BLIND_AUDIO_DIR, blind_wav)
        if not os.path.exists(src_wav):
            raise FileNotFoundError(f"Thiếu file nguồn: {src_wav}")
        shutil.copy2(src_wav, dst_wav)

        listener_rows.append({
            "sample_id": sample_id,
            "audio_file": blind_wav,
            "text": r["text"].strip(),
            "listener_name": "",
            "perceived_act": "",
            "mos_naturalness_1_to_5": "",
            "mos_clarity_1_to_5": "",
        })
        key_rows.append({
            "sample_id": sample_id,
            "blind_audio_file": blind_wav,
            "orig_audio_file": r["audio_file"].strip(),
            "sentence_id": r["sentence_id"].strip(),
            "text": r["text"].strip(),
            "true_act": r["true_act"].strip().lower(),
        })

    # Ghi UTF-8 with BOM (utf-8-sig) để mở bằng Excel trên Windows không bị lỗi font tiếng Việt
    with open(BLIND_SHEET_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(listener_rows[0].keys()))
        writer.writeheader()
        writer.writerows(listener_rows)

    with open(ANSWER_KEY_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        writer.writeheader()
        writer.writerows(key_rows)

    guide_text = """HƯỚNG DẪN NGHE KHẢO SÁT NGỮ ĐIỆU TIẾNG VIỆT (BLIND TEST)
======================================================

Cảm ơn bạn đã hỗ trợ đánh giá cho đồ án môn Xử lý Âm thanh và Tiếng nói!

1. Cách thực hiện:
   - Mở thư mục `audio/` và nghe lần lượt 15 file từ SAMPLE_01.wav đến SAMPLE_15.wav (nên đeo tai nghe).
   - Mở file `blind_sheet_for_listeners.csv` (bằng Excel hoặc Google Sheets) và điền 4 cột trống:
     * listener_name          : Tên hoặc viết tắt của bạn (ví dụ: Minh, Lan...).
     * perceived_act          : Ngữ điệu bạn CẢM NHẬN ĐƯỢC từ giọng đọc (chỉ điền đúng 1 trong 3 từ):
         - question      (Câu hỏi: cảm giác lên giọng ở cuối câu, hỏi kiểm chứng)
         - confirmation  (Câu xác nhận: hạ giọng dứt khoát ở cuối câu, khẳng định chắc chắn)
         - repetition    (Câu nhắc lại: đẩy cao giọng nhấn mạnh ở cụm đầu câu, có ngắt nhịp nhẹ giữa câu)
     * mos_naturalness_1_to_5 : Độ tự nhiên của giọng & ngữ điệu (1 = rất máy móc ... 5 = rất tự nhiên như người thật).
     * mos_clarity_1_to_5     : Độ rõ chữ, sạch tiếng (1 = mờ/rè ... 5 = rất rõ ràng, sắc nét).

2. Lưu ý:
   - Hãy chấm hoàn toàn dựa trên NGỮ ĐIỆU (lên/xuống giọng, nhấn nhá) bạn nghe được.
   - Sau khi điền xong 15 dòng, lưu file CSV và gửi lại cho chủ nhóm để tổng hợp.
"""
    with open(BLIND_GUIDE_TXT, "w", encoding="utf-8") as f:
        f.write(guide_text)

    print(f"[*] Đã tạo bộ khảo sát nghe mù gồm {len(shuffled)} file tại: {BLIND_DIR}")
    print(f"    - Thư mục audio gửi người nghe : {BLIND_AUDIO_DIR}")
    print(f"    - Phiếu chấm gửi người nghe    : {BLIND_SHEET_CSV}")
    print(f"    - Hướng dẫn cho người nghe     : {BLIND_GUIDE_TXT}")
    print(f"    - Bảng ghép đáp án (GIỮ RIÊNG) : {ANSWER_KEY_CSV}")


def merge_blind_responses(input_csvs: list[str], output_csv: str):
    if not os.path.exists(ANSWER_KEY_CSV):
        raise FileNotFoundError(f"Không tìm thấy bảng đáp án {ANSWER_KEY_CSV}.")

    key_map = {}
    with open(ANSWER_KEY_CSV, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key_map[r["sample_id"].strip().upper()] = r

    merged = []
    skipped = 0
    for path in input_csvs:
        with open(path, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sid = r.get("sample_id", "").strip().upper()
                p_act = r.get("perceived_act", "").strip().lower()
                mos_nat = r.get("mos_naturalness_1_to_5", "").strip()
                mos_clr = r.get("mos_clarity_1_to_5", "").strip()
                if sid not in key_map or not p_act or not mos_nat:
                    skipped += 1
                    continue
                k = key_map[sid]
                merged.append({
                    "audio_file": k["orig_audio_file"],
                    "sentence_id": k["sentence_id"],
                    "text": k["text"],
                    "true_act": k["true_act"],
                    "perceived_act": p_act,
                    "mos_naturalness_1_to_5": mos_nat,
                    "mos_clarity_1_to_5": mos_clr,
                })

    if not merged:
        print("[!] Không có dòng hợp lệ nào (cần điền đủ sample_id, perceived_act và mos_naturalness_1_to_5).")
        return

    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        writer.writeheader()
        writer.writerows(merged)

    print(f"[*] Đã gộp thành công {len(merged)} lượt đánh giá (bỏ qua {skipped} dòng trống) vào: {output_csv}")
    print("[*] Bước tiếp theo: chạy 'python -X utf8 evaluate.py --mode survey --survey_csv ./evaluation/survey_listening_sheet.csv'")


def main():
    parser = argparse.ArgumentParser(description="Tạo bộ nghe mù & gộp kết quả khảo sát MOS/Perception")
    parser.add_argument("--mode", choices=["create", "merge"], default="create")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--inputs", nargs="+", help="Danh sách file CSV phản hồi của người nghe (cho --mode merge)")
    parser.add_argument("--output_csv", type=str, default=BASE_SHEET_CSV)
    args = parser.parse_args()

    if args.mode == "create":
        create_blind_survey(seed=args.seed)
    else:
        if not args.inputs:
            print("[!] Vui lòng truyền --inputs <file1.csv> [file2.csv ...] khi chạy --mode merge.")
            return
        merge_blind_responses(args.inputs, args.output_csv)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tiền xử lý và chuẩn hóa dữ liệu âm thanh cho Hệ thống TTS Hội thoại
Đề tài: Phân biệt Câu hỏi, Câu xác nhận và Câu nhắc lại
Học phần: Xử lý Âm thanh và Tiếng nói
"""

import os
import argparse
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

def process_single_audio(
    input_path: str,
    output_path: str,
    target_sr: int = 22050,
    top_db_trim: float = 25.0,
    target_peak_db: float = -3.0,
    padding_ms: int = 50
):
    """
    Chuẩn hóa 1 file âm thanh:
    1. Đọc audio và đưa về mono, resample về target_sr (22050 Hz)
    2. Cắt bỏ khoảng lặng thừa ở đầu và cuối (trim silence)
    3. Thêm đệm khoảng lặng ngắn (50ms) ở 2 đầu để MFA không bị cắt mất âm đầu/cuối
    4. Chuẩn hóa biên độ âm lượng (Peak Normalization)
    5. Kiểm tra chất lượng (clipping, duration)
    """
    # 1. Tải audio
    y, sr = librosa.load(input_path, sr=target_sr, mono=True)
    orig_duration = len(y) / sr

    # Kiểm tra audio rỗng
    if len(y) == 0:
        return False, f"File rỗng: {input_path}"

    # 2. Cắt khoảng lặng đầu và cuối
    trimmed, index = librosa.effects.trim(y, top_db=top_db_trim)
    if len(trimmed) == 0:
        return False, f"File chỉ chứa khoảng lặng: {input_path}"

    # 3. Thêm padding 50ms ở 2 đầu
    pad_samples = int(target_sr * (padding_ms / 1000.0))
    padded = np.pad(trimmed, (pad_samples, pad_samples), mode='constant')

    # 4. Chuẩn hóa biên độ (Peak Normalization về target_peak_db, mặc định -3 dBFS)
    peak = np.max(np.abs(padded))
    if peak > 0:
        target_linear = 10.0 ** (target_peak_db / 20.0)
        normalized = padded * (target_linear / peak)
    else:
        normalized = padded

    # Kiểm tra clipping
    is_clipping = np.sum(np.abs(normalized) >= 0.999) > 0
    clean_duration = len(normalized) / target_sr

    # 5. Lưu file WAV 16-bit PCM
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, normalized, target_sr, subtype='PCM_16')

    info = {
        "orig_duration": orig_duration,
        "clean_duration": clean_duration,
        "clipping": is_clipping,
    }
    return True, info

def main():
    parser = argparse.ArgumentParser(description="Chuẩn hóa âm thanh cho Conversational TTS")
    parser.add_argument("--input_dir", type=str, default="./data/raw_wavs", help="Thư mục chứa audio gốc")
    parser.add_argument("--output_dir", type=str, default="./data/wavs_clean", help="Thư mục xuất audio sạch")
    parser.add_argument("--target_sr", type=int, default=22050, help="Tần số lấy mẫu mục tiêu (22050 hoặc 24000)")
    parser.add_argument("--trim_db", type=float, default=25.0, help="Ngưỡng cắt khoảng lặng dB")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"[!] Thư mục đầu vào không tồn tại: {args.input_dir}")
        print("Tạo thư mục mẫu data/raw_wavs...")
        os.makedirs(args.input_dir, exist_ok=True)
        return

    valid_extensions = (".wav", ".m4a", ".mp3", ".flac", ".ogg")
    files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(valid_extensions)]

    if not files:
        print(f"[!] Không tìm thấy file âm thanh nào trong {args.input_dir}")
        print(f"Hỗ trợ các định dạng: {valid_extensions}")
        return

    print(f"[*] Tìm thấy {len(files)} files âm thanh cần chuẩn hóa...")
    print(f"[*] Thông số: SR={args.target_sr}Hz, TrimDB={args.trim_db}dB, TargetPeak=-3dBFS\n")

    os.makedirs(args.output_dir, exist_ok=True)
    success_count = 0
    total_clean_duration = 0.0
    clipping_warnings = []

    for filename in tqdm(files, desc="Đang chuẩn hóa"):
        in_path = os.path.join(args.input_dir, filename)
        base_name = os.path.splitext(filename)[0]
        out_path = os.path.join(args.output_dir, f"{base_name}.wav")

        success, res = process_single_audio(
            in_path, out_path,
            target_sr=args.target_sr,
            top_db_trim=args.trim_db
        )

        if success:
            success_count += 1
            total_clean_duration += res["clean_duration"]
            if res["clipping"]:
                clipping_warnings.append(filename)
        else:
            print(f"\n[Cảnh báo] Lỗi xử lý {filename}: {res}")

    print("\n" + "="*50)
    print("HOÀN TẤT CHUẨN HÓA ÂM THANH:")
    print(f"- Số file xử lý thành công: {success_count}/{len(files)}")
    print(f"- Tổng thời lượng âm thanh sau xử lý: {total_clean_duration / 60.0:.2f} phút")
    print(f"- Thời lượng trung bình mỗi câu: {total_clean_duration / max(1, success_count):.2f} giây")
    if clipping_warnings:
        print(f"- [Cảnh báo Clipping] Có {len(clipping_warnings)} files đạt ngưỡng quá tải biên độ.")
    print(f"- Thư mục audio sạch sẵn sàng cho MFA: {args.output_dir}")
    print("="*50)

if __name__ == "__main__":
    main()


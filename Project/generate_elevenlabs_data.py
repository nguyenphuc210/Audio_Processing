#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script tự động sinh dữ liệu giọng đọc tiếng Việt qua ElevenLabs REST API
Đọc kịch bản bộ ba từ recording_script_sample.csv, tinh chỉnh voice_settings theo từng loại câu
(Question / Confirmation / Repetition), lưu file .mp3 vào data/raw_wavs/ và xuất metadata CSV
sẵn sàng cho preprocess_audio.py -> MFA -> prepare_prosody_dataset.py.

Yêu cầu bảo mật: Thiết lập biến môi trường ELEVENLABS_API_KEY trước khi chạy:
  PowerShell: $env:ELEVENLABS_API_KEY="sk_..."
"""

import os
import re
import sys
import csv
import time
import argparse
import requests
from tqdm import tqdm

# Đảm bảo in tiếng Việt trên Windows PowerShell không bị lỗi encoding
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"

# Tinh chỉnh biểu cảm theo từng ngữ cảnh hội thoại để tạo độ phân tách F0 rõ hơn
ACT_VOICE_SETTINGS = {
    "question": {
        "stability": 0.35,
        "similarity_boost": 0.75,
        "style": 0.35,
        "use_speaker_boost": True,
    },
    "confirmation": {
        "stability": 0.55,
        "similarity_boost": 0.80,
        "style": 0.15,
        "use_speaker_boost": True,
    },
    "repetition": {
        "stability": 0.30,
        "similarity_boost": 0.75,
        "style": 0.45,
        "use_speaker_boost": True,
    },
}


def get_api_key(required: bool = True) -> str:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip().strip('"').strip("'")
    if required and not key:
        print("[!] Chưa thiết lập biến môi trường ELEVENLABS_API_KEY.")
        print("Hãy chạy lệnh sau trong PowerShell (không dán key vào khung chat):")
        print('  $env:ELEVENLABS_API_KEY="your_elevenlabs_api_key"')
        raise SystemExit(1)
    return key


def _format_api_error(resp: requests.Response) -> str:
    try:
        data = resp.json()
        detail = data.get("detail", data)
        if isinstance(detail, dict):
            msg = detail.get("message", "")
            status = detail.get("status", detail.get("code", ""))
            return f"HTTP {resp.status_code} ({status}): {msg or resp.text}"
        return f"HTTP {resp.status_code}: {detail}"
    except Exception:
        return f"HTTP {resp.status_code}: {resp.text}"


def check_subscription_quota(api_key: str, strict: bool = False):
    """Kiểm tra hạn mức ký tự còn lại trên tài khoản ElevenLabs (có fallback /v1/user)."""
    headers = {"xi-api-key": api_key, "Accept": "application/json"}
    for endpoint in ["/user/subscription", "/user"]:
        resp = requests.get(f"{ELEVENLABS_BASE_URL}{endpoint}", headers=headers, timeout=20)
        if resp.status_code == 200:
            raw = resp.json()
            data = raw.get("subscription", raw) if endpoint == "/user" else raw
            used = data.get("character_count", 0)
            limit = data.get("character_limit", 0)
            remaining = max(0, limit - used)
            tier = data.get("tier", "unknown")
            print(f"[*] Tài khoản ElevenLabs ({tier}): Đã dùng {used:,} / {limit:,} ký tự (Còn lại: {remaining:,} ký tự)")
            return remaining

    err_msg = _format_api_error(resp)
    print(f"[!] Không thể kiểm tra quota từ API ({err_msg}).")
    if "missing_permissions" in err_msg.lower() or resp.status_code in (400, 403):
        print("    -> Gợi ý: API Key của bạn có thể là Scoped/Restricted key chưa bật quyền 'User: Read',")
        print("       hoặc endpoint /user/subscription bị hạn chế. Bạn vẫn có thể chạy --list_voices hoặc sinh TTS trực tiếp.")
    if strict:
        raise SystemExit(1)
    return None


def list_available_voices(api_key: str):
    """Liệt kê danh sách giọng đọc có sẵn trong tài khoản ElevenLabs."""
    resp = requests.get(
        f"{ELEVENLABS_BASE_URL}/voices",
        headers={"xi-api-key": api_key, "Accept": "application/json"},
        timeout=20,
    )
    if resp.status_code != 200:
        print(f"[!] Lỗi khi lấy danh sách giọng đọc: {_format_api_error(resp)}")
        raise SystemExit(1)
    voices = resp.json().get("voices", [])
    print(f"\n[*] Tìm thấy {len(voices)} giọng đọc trong tài khoản của bạn:")
    print("-" * 85)
    print(f"{'Voice Name':28s} | {'Voice ID':24s} | {'Category':12s} | {'Labels'}")
    print("-" * 85)
    for v in voices:
        labels = v.get("labels", {})
        lbl_str = ", ".join(f"{k}={val}" for k, val in labels.items())
        print(f"{v.get('name', '')[:27]:28s} | {v.get('voice_id', ''):24s} | {v.get('category', ''):12s} | {lbl_str}")
    print("-" * 85)
    print("Gợi ý: Nếu chưa có giọng tiếng Việt bản địa, hãy vào Voice Library trên web ElevenLabs,")
    print("lọc Language = Vietnamese rồi nhấn 'Add to My Voices' trước khi chạy lại --list_voices.\n")


def format_text_for_tts(text: str, act_type: str, enhance_repetition_pause: bool) -> str:
    """Điều hướng nhẹ dấu ngắt nghỉ cho câu nhắc lại để TTS nhấn trọng âm rõ hơn."""
    txt = text.strip()
    if enhance_repetition_pause and act_type == "repetition":
        # Chèn dấu '...' sau dấu hỏi giữa câu (chỉ thay ở lần xuất hiện đầu tiên nếu còn vế sau)
        txt = re.sub(r"\?\s+(?=\S)", "? ... ", txt, count=1)
    return txt


def synthesize_one_sentence(
    api_key: str,
    voice_id: str,
    text: str,
    model_id: str,
    voice_settings: dict,
    out_mp3_path: str,
    max_retries: int = 4,
):
    """Gọi ElevenLabs TTS API với cơ chế retry khi gặp rate limit (HTTP 429)."""
    url = f"{ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": voice_settings,
    }

    for attempt in range(max_retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            os.makedirs(os.path.dirname(out_mp3_path), exist_ok=True)
            with open(out_mp3_path, "wb") as f:
                f.write(resp.content)
            return True
        if resp.status_code == 429:
            wait_sec = 2.0 * (attempt + 1)
            time.sleep(wait_sec)
            continue
        if resp.status_code in (401, 402):
            raise RuntimeError(f"Lỗi xác thực hoặc hết hạn mức ký tự (HTTP {resp.status_code}): {resp.text}")
        if attempt == max_retries - 1:
            raise RuntimeError(f"Lỗi API (HTTP {resp.status_code}): {resp.text}")
        time.sleep(1.5)
    return False


def update_metadata_csv(meta_csv_path: str, new_records: list):
    """Ghi/cập nhật file metadata_elevenlabs.csv không trùng lặp sentence_id."""
    existing = {}
    fieldnames = ["triplet_id", "sentence_id", "type", "text", "speaker_id", "audio_file"]
    if os.path.exists(meta_csv_path):
        with open(meta_csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["sentence_id"]] = row

    for r in new_records:
        existing[r["sentence_id"]] = r

    os.makedirs(os.path.dirname(meta_csv_path), exist_ok=True)
    with open(meta_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sid in sorted(existing.keys()):
            writer.writerow(existing[sid])


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Sinh dữ liệu giọng đọc tiếng Việt qua ElevenLabs API")
    parser.add_argument("--script_csv", type=str, default=os.path.join(base_dir, "recording_script_sample.csv"), help="File CSV kịch bản")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_dir, "data", "raw_wavs"), help="Thư mục lưu file .mp3")
    parser.add_argument("--meta_out", type=str, default=os.path.join(base_dir, "data", "metadata_elevenlabs.csv"), help="File metadata tổng hợp cho multi-speaker")
    parser.add_argument("--voice_id", type=str, default="", help="Voice ID từ ElevenLabs (--list_voices để xem)")
    parser.add_argument("--speaker_id", type=str, default="el_spk1", help="Mã người nói (vd: el_nam, el_nu)")
    parser.add_argument("--model_id", type=str, default="eleven_multilingual_v2", help="Model ID trên ElevenLabs")
    parser.add_argument("--start", type=int, default=0, help="Chỉ số câu bắt đầu (0-based)")
    parser.add_argument("--limit", type=int, default=90, help="Số câu cần tạo (mặc định 90 câu = 30 bộ ba = ~4.645 ký tự)")
    parser.add_argument("--delay", type=float, default=0.4, help="Thời gian nghỉ giữa các request (giây)")
    parser.add_argument("--no_speaker_prefix", action="store_true", help="Lưu tên gốc TRIP_xxx_Q.mp3 thay vì {speaker_id}_TRIP_xxx_Q.mp3")
    parser.add_argument("--enhance_repetition_pause", action="store_true", help="Thêm ngắt nghỉ '...' nhẹ cho câu nhắc lại")
    parser.add_argument("--list_voices", action="store_true", help="Liệt kê các giọng đọc trong tài khoản rồi thoát")
    parser.add_argument("--check_quota", action="store_true", help="Kiểm tra ký tự còn lại trong tài khoản rồi thoát")
    parser.add_argument("--dry_run", action="store_true", help="Chỉ tính số câu và số ký tự cần dùng, không gọi API sinh audio")
    parser.add_argument("--skip_quota_check", action="store_true", help="Bỏ qua bước kiểm tra quota trước khi sinh audio")
    args = parser.parse_args()

    if args.list_voices:
        api_key = get_api_key(required=True)
        list_available_voices(api_key)
        return

    if args.check_quota:
        api_key = get_api_key(required=True)
        check_subscription_quota(api_key, strict=True)
        return

    if not os.path.exists(args.script_csv):
        print(f"[!] Không tìm thấy file kịch bản: {args.script_csv}")
        raise SystemExit(1)

    with open(args.script_csv, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    selected_rows = all_rows[args.start : args.start + args.limit]
    if not selected_rows:
        print("[!] Không có câu nào trong phạm vi --start và --limit đã chọn.")
        return

    pending_tasks = []
    skipped_count = 0
    total_chars = 0
    meta_records = []

    for row in selected_rows:
        orig_sid = row["sentence_id"].strip()
        act_type = row["type"].strip().lower()
        raw_text = row["text"].strip()
        tts_text = format_text_for_tts(raw_text, act_type, args.enhance_repetition_pause)

        out_sid = orig_sid if args.no_speaker_prefix else f"{args.speaker_id}_{orig_sid}"
        out_name = f"{out_sid}.mp3"
        out_path = os.path.join(args.output_dir, out_name)

        meta_records.append({
            "triplet_id": row["triplet_id"].strip(),
            "sentence_id": out_sid,
            "type": act_type,
            "text": raw_text,
            "speaker_id": args.speaker_id,
            "audio_file": out_name,
        })

        if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            skipped_count += 1
        else:
            total_chars += len(tts_text)
            pending_tasks.append((out_sid, act_type, tts_text, out_path))

    print("\n" + "=" * 60)
    print("KẾ HOẠCH SINH DỮ LIỆU ELEVENLABS:")
    print(f"- Kịch bản nguồn: {args.script_csv}")
    print(f"- Phạm vi: câu {args.start} -> {args.start + len(selected_rows) - 1} ({len(selected_rows)} câu)")
    print(f"- Người nói (speaker_id): {args.speaker_id}")
    print(f"- Đã tồn tại (bỏ qua): {skipped_count} file")
    print(f"- Cần gọi API sinh mới: {len(pending_tasks)} file (~{total_chars:,} ký tự)")
    print(f"- Thư mục đích: {args.output_dir}")
    print("=" * 60)

    if args.dry_run:
        print("[*] Chế độ --dry_run: Dừng lại trước khi gọi API.")
        return

    if not pending_tasks:
        update_metadata_csv(args.meta_out, meta_records)
        print(f"[*] Tất cả file đã tồn tại. Đã cập nhật metadata: {args.meta_out}")
        return

    api_key = get_api_key(required=True)
    args.voice_id = args.voice_id.strip().strip("<>").strip()
    if not args.voice_id:
        print("[!] Bạn chưa truyền --voice_id. Hãy chạy lệnh sau để xem danh sách Voice ID:")
        print("    python generate_elevenlabs_data.py --list_voices")
        raise SystemExit(1)

    if not args.skip_quota_check:
        remaining = check_subscription_quota(api_key, strict=False)
        if remaining is not None and remaining < total_chars:
            print(f"[Cảnh báo] Quota còn lại ({remaining:,}) nhỏ hơn tổng ký tự cần sinh ({total_chars:,}).")
            print("Bạn có thể giảm --limit xuống trước khi chạy.")

    os.makedirs(args.output_dir, exist_ok=True)
    success = 0
    for out_sid, act_type, tts_text, out_path in tqdm(pending_tasks, desc=f"Sinh audio ({args.speaker_id})"):
        settings = ACT_VOICE_SETTINGS.get(act_type, ACT_VOICE_SETTINGS["confirmation"])
        try:
            synthesize_one_sentence(
                api_key=api_key,
                voice_id=args.voice_id,
                text=tts_text,
                model_id=args.model_id,
                voice_settings=settings,
                out_mp3_path=out_path,
            )
            success += 1
            time.sleep(args.delay)
        except Exception as e:
            print(f"\n[!] Dừng tại {out_sid}: {e}")
            break

    # Chỉ ghi vào metadata những câu thực sự đã có file .mp3 trên đĩa
    valid_meta_records = [
        r for r in meta_records
        if os.path.exists(os.path.join(args.output_dir, r["audio_file"]))
        and os.path.getsize(os.path.join(args.output_dir, r["audio_file"])) > 1024
    ]
    if valid_meta_records:
        update_metadata_csv(args.meta_out, valid_meta_records)
        print(f"[*] Đã cập nhật file metadata đa người nói ({len(valid_meta_records)} câu): {args.meta_out}")
    print(f"\n[*] Đã sinh thành công {success}/{len(pending_tasks)} file mới vào: {args.output_dir}")
    if success > 0:
        print("[*] Bước tiếp theo: chạy 'python preprocess_audio.py --input_dir ./data/raw_wavs --output_dir ./data/wavs_clean'")


if __name__ == "__main__":
    main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Module chuyển đổi Văn bản sang Âm vị & Thanh điệu Tiếng Việt (Vietnamese G2P + Tone)
Phân tách mỗi âm tiết tiếng Việt thành chuỗi âm vị (Phụ âm đầu, Âm đệm/Chính, Âm cuối)
kèm nhãn thanh điệu (0: Ngang, 1: Huyền, 2: Sắc, 3: Hỏi, 4: Ngã, 5: Nặng).
"""

import re
import unicodedata

# Bảng ánh xạ nguyên âm có dấu -> (nguyên âm gốc không dấu thanh, mã thanh điệu 0..5)
TONE_CHAR_MAP = {
    # Ngang (0)
    'a': ('a', 0), 'ă': ('ă', 0), 'â': ('â', 0), 'e': ('e', 0), 'ê': ('ê', 0),
    'i': ('i', 0), 'o': ('o', 0), 'ô': ('ô', 0), 'ơ': ('ơ', 0), 'u': ('u', 0),
    'ư': ('ư', 0), 'y': ('y', 0),
    # Huyền (1)
    'à': ('a', 1), 'ằ': ('ă', 1), 'ầ': ('â', 1), 'è': ('e', 1), 'ề': ('ê', 1),
    'ì': ('i', 1), 'ò': ('o', 1), 'ồ': ('ô', 1), 'ờ': ('ơ', 1), 'ù': ('u', 1),
    'ừ': ('ư', 1), 'ỳ': ('y', 1),
    # Sắc (2)
    'á': ('a', 2), 'ắ': ('ă', 2), 'ấ': ('â', 2), 'é': ('e', 2), 'ế': ('ê', 2),
    'í': ('i', 2), 'ó': ('o', 2), 'ố': ('ô', 2), 'ớ': ('ơ', 2), 'ú': ('u', 2),
    'ứ': ('ư', 2), 'ý': ('y', 2),
    # Hỏi (3)
    'ả': ('a', 3), 'ẳ': ('ă', 3), 'ẩ': ('â', 3), 'ẻ': ('e', 3), 'ể': ('ê', 3),
    'ỉ': ('i', 3), 'ỏ': ('o', 3), 'ổ': ('ô', 3), 'ở': ('ơ', 3), 'ủ': ('u', 3),
    'ử': ('ư', 3), 'ỷ': ('y', 3),
    # Ngã (4)
    'ã': ('a', 4), 'ẵ': ('ă', 4), 'ẫ': ('â', 4), 'ẽ': ('e', 4), 'ễ': ('ê', 4),
    'ĩ': ('i', 4), 'õ': ('o', 4), 'ỗ': ('ô', 4), 'ỡ': ('ơ', 4), 'ũ': ('u', 4),
    'ữ': ('ư', 4), 'ỹ': ('y', 4),
    # Nặng (5)
    'ạ': ('a', 5), 'ặ': ('ă', 5), 'ậ': ('â', 5), 'ẹ': ('e', 5), 'ệ': ('ê', 5),
    'ị': ('i', 5), 'ọ': ('o', 5), 'ộ': ('ô', 5), 'ợ': ('ơ', 5), 'ụ': ('u', 5),
    'ự': ('ư', 5), 'ỵ': ('y', 5),
}

TONE_NAMES = {
    0: "ngang",
    1: "huyền",
    2: "sắc",
    3: "hỏi",
    4: "ngã",
    5: "nặng",
    6: "pause",
}

ONSETS = [
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x"
]

CODAS = ["ch", "ng", "nh", "c", "m", "n", "p", "t", "i", "y", "o", "u"]

DIPHTHONGS = ["iê", "yê", "uô", "ươ", "ia", "ua", "ưa"]

SPECIAL_TOKENS = ["<pad>", "<unk>", "sil", "sp", "pau"]

# Tập âm vị tiếng Việt chuẩn để khởi tạo từ điển mặc định (Phoneme Vocabulary)
DEFAULT_PHONEMES = SPECIAL_TOKENS + [
    # Phụ âm đầu
    "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh", "l", "m",
    "n", "ng", "ngh", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr", "v", "x",
    # Âm đệm
    "w_med",
    # Nguyên âm đơn & đôi
    "a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "y",
    "iê", "yê", "uô", "ươ", "ia", "ua", "ưa",
    # Âm cuối
    "c_end", "ch_end", "m_end", "n_end", "ng_end", "nh_end", "p_end", "t_end",
    "i_end", "y_end", "o_end", "u_end",
]


def build_phoneme_vocab(extra_phonemes=None):
    """Tạo bảng ánh xạ phoneme <-> id cố định."""
    vocab = list(DEFAULT_PHONEMES)
    if extra_phonemes:
        for ph in extra_phonemes:
            if ph not in vocab:
                vocab.append(ph)
    ph2id = {ph: i for i, ph in enumerate(vocab)}
    id2ph = {i: ph for i, ph in enumerate(vocab)}
    return ph2id, id2ph


def strip_tone(syllable: str):
    """Tách nhãn thanh điệu (0..5) và trả về âm tiết đã bỏ dấu thanh (giữ dấu mũ/râu)."""
    syllable = unicodedata.normalize("NFC", syllable.lower().strip())
    tone_id = 0
    chars = []
    for ch in syllable:
        if ch in TONE_CHAR_MAP:
            base_ch, t_id = TONE_CHAR_MAP[ch]
            if t_id != 0:
                tone_id = t_id
            chars.append(base_ch)
        else:
            chars.append(ch)
    return "".join(chars), tone_id


def syllable_to_phonemes(syllable: str):
    """
    Phân rã 1 âm tiết tiếng Việt thành danh sách (phoneme, tone_id).
    Ví dụ: 'tiếng' -> [('t', 2), ('iê', 2), ('ng_end', 2)]
    """
    clean_syl, tone_id = strip_tone(syllable)
    if not clean_syl:
        return []

    phonemes = []
    rest = clean_syl

    # 1. Tách phụ âm đầu
    onset = ""
    # Trường hợp đặc biệt "gì" -> onset="gi", nucleus="i"
    if rest == "gi":
        onset = "gi"
        rest = "i"
    else:
        for on in ONSETS:
            if rest.startswith(on):
                # Tránh tách 'gi' ở các từ như 'gì' đã xử lý, hoặc 'qu'
                onset = on
                rest = rest[len(on):]
                break

    if onset:
        phonemes.append(onset)

    if not rest:
        return [(ph, tone_id) for ph in phonemes]

    # 2. Kiểm tra âm đệm tiếng Việt chuẩn chính tả:
    # - 'o' chỉ là âm đệm trước 'a', 'ă', 'e' (hoa, hoặc, khỏe); không phải trong 'oi' (nói)
    # - 'u' chỉ là âm đệm trước 'â', 'ê', 'ơ', 'y' (tuần, thuê, huơ, thủy); không phải trong 'ui' (vui)
    is_o_medial = (rest[0] == "o" and len(rest) >= 2 and rest[1] in ("a", "ă", "e"))
    is_u_medial = (rest[0] == "u" and len(rest) >= 2 and rest[1] in ("â", "ê", "ơ", "y"))
    if is_o_medial or is_u_medial:
        phonemes.append("w_med")
        rest = rest[1:]

    # 3. Tách nguyên âm chính (đôi hoặc đơn) và âm cuối
    nucleus = ""
    coda = ""
    for diph in DIPHTHONGS:
        if rest.startswith(diph):
            nucleus = diph
            coda = rest[len(diph):]
            break

    if not nucleus:
        nucleus = rest[0]
        coda = rest[1:]

    phonemes.append(nucleus)

    if coda:
        # Chuẩn hóa âm cuối
        if coda in CODAS:
            phonemes.append(f"{coda}_end")
        else:
            # Nếu vẫn còn ký tự (vd từ ngoại lai), tách từng ký tự
            for ch in coda:
                phonemes.append(f"{ch}_end" if ch in CODAS else ch)

    return [(ph, tone_id) for ph in phonemes]


def text_to_phoneme_sequence(text: str):
    """
    Chuyển cả câu tiếng Việt sang chuỗi âm vị và chuỗi thanh điệu tương ứng.
    Trả về: (phoneme_list, tone_list)
    """
    text = unicodedata.normalize("NFC", text.strip())
    # Giữ dấu câu ngắt nghỉ như token 'pau'
    tokens = re.findall(r"[a-zA-ZÀ-ỹ]+|[.,!?;:—\-]", text)

    phonemes = []
    tones = []

    for tok in tokens:
        if tok in ".,!?;:—-":
            if phonemes and phonemes[-1] != "pau":
                phonemes.append("pau")
                tones.append(6)
        else:
            syl_ph = syllable_to_phonemes(tok)
            for ph, t_id in syl_ph:
                phonemes.append(ph)
                tones.append(t_id)

    # Bỏ pau ở cuối cùng nếu muốn hoặc giữ lại ranh giới kết câu
    return phonemes, tones


if __name__ == "__main__":
    sample = "Bạn vừa nộp bài tập lớn môn xử lý tiếng nói rồi à?"
    phs, ts = text_to_phoneme_sequence(sample)
    print("Văn bản:", sample)
    print(f"Tổng số âm vị: {len(phs)}")
    print("Chuỗi âm vị & thanh điệu:")
    print(list(zip(phs, [TONE_NAMES[t] for t in ts])))

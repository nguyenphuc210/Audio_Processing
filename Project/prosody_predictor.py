#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Mô hình Dự đoán Ngữ điệu Hội thoại (Conversational Prosody Predictor)
Kế thừa kiến trúc từ bài báo Samsung AI (Paper.pdf - Mục 2.4 & 3.3):
- Phoneme Encoder (kèm Tone Embedding cho thanh điệu tiếng Việt)
- Dialogue Act Embedding (Question / Confirmation / Repetition) + Speaker Embedding (64-dim)
- Hai nhánh 2-layer Bidirectional LSTM (hidden_size=128 mỗi chiều) dự đoán F0 và Duration
- Hàm mất mát Ordinal Regression Loss (Sigmoid + Binary Cross-Entropy theo Cheng et al. [60])
"""

import os
import re
import csv
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from vietnamese_g2p import (
    build_phoneme_vocab,
    text_to_phoneme_sequence,
)
from create_data_manifest import assign_triplet_splits

ACT_NAMES = {0: "question", 1: "confirmation", 2: "repetition"}
ACT_NAME_TO_ID = {"question": 0, "confirmation": 1, "repetition": 2}


class ProsodyDataset(Dataset):
    """PyTorch Dataset đọc dữ liệu từ prosody_dataset.pt."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "phoneme_ids": torch.tensor(s["phoneme_ids"], dtype=torch.long),
            "tone_ids": torch.tensor(s["tone_ids"], dtype=torch.long),
            "f0_labels": torch.tensor(s["f0_labels"], dtype=torch.long),
            "dur_labels": torch.tensor(s["dur_labels"], dtype=torch.long),
            "valid_mask": torch.tensor(s["valid_mask"], dtype=torch.float32),
            "act_id": torch.tensor(s["act_id"], dtype=torch.long),
            "speaker_id": torch.tensor(s["speaker_id"], dtype=torch.long),
        }


def collate_prosody_batch(batch):
    """Đệm chuỗi (padding) theo độ dài lớn nhất trong batch."""
    max_len = max(item["phoneme_ids"].size(0) for item in batch)
    bsz = len(batch)

    ph_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    tone_ids = torch.full((bsz, max_len), 6, dtype=torch.long)  # 6 = pause/pad tone
    f0_labels = torch.zeros((bsz, max_len), dtype=torch.long)
    dur_labels = torch.zeros((bsz, max_len), dtype=torch.long)
    valid_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    lengths = torch.zeros(bsz, dtype=torch.long)
    act_ids = torch.zeros(bsz, dtype=torch.long)
    spk_ids = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        L = item["phoneme_ids"].size(0)
        ph_ids[i, :L] = item["phoneme_ids"]
        tone_ids[i, :L] = item["tone_ids"]
        f0_labels[i, :L] = item["f0_labels"]
        dur_labels[i, :L] = item["dur_labels"]
        valid_mask[i, :L] = item["valid_mask"]
        lengths[i] = L
        act_ids[i] = item["act_id"]
        spk_ids[i] = item["speaker_id"]

    return {
        "phoneme_ids": ph_ids,
        "tone_ids": tone_ids,
        "f0_labels": f0_labels,
        "dur_labels": dur_labels,
        "valid_mask": valid_mask,
        "lengths": lengths,
        "act_ids": act_ids,
        "speaker_ids": spk_ids,
    }


class PhonemeTextEncoder(nn.Module):
    """
    Bộ mã hóa ngữ âm kết hợp Âm vị (Phoneme) và Thanh điệu Tiếng Việt (6 thanh + pause).
    Có thể đóng băng trọng số (freeze) sau bước huấn luyện Acoustic Model theo Paper.pdf.
    """

    def __init__(self, vocab_size: int, ph_dim: int = 128, tone_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.ph_emb = nn.Embedding(vocab_size, ph_dim, padding_idx=0)
        self.tone_emb = nn.Embedding(7, tone_dim)

        in_dim = ph_dim + tone_dim
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Dropout(0.15),
        )
        self.lstm = nn.LSTM(
            hidden_dim * 2,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = hidden_dim * 2  # 256

    def forward(self, phoneme_ids: torch.Tensor, tone_ids: torch.Tensor):
        x = torch.cat([self.ph_emb(phoneme_ids), self.tone_emb(tone_ids)], dim=-1)  # (B, T, ph+tone)
        x = self.conv_block(x.transpose(1, 2)).transpose(1, 2)  # (B, T, 256)
        enc_out, _ = self.lstm(x)  # (B, T, 256)
        return enc_out


class ConversationalProsodyPredictor(nn.Module):
    """
    Kiến trúc Prosody Predictor theo Paper.pdf (Mục 2.4 & 3.3):
    - Đầu vào mỗi âm vị: Encoder Output (256) + Dialogue Act Emb (64) + Speaker Emb (64).
    - 2 nhánh độc lập gồm 2 lớp Bi-LSTM (hidden_size=128 mỗi chiều -> 256) + Linear Projection.
    - Đầu ra: (num_clusters - 1) = 14 logits cho mô hình hồi quy thứ tự (Ordinal Regression).
    """

    def __init__(
        self,
        vocab_size: int,
        num_speakers: int = 8,
        num_acts: int = 3,
        num_clusters: int = 15,
        spk_dim: int = 64,
        act_dim: int = 64,
        lstm_hidden: int = 128,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.num_thresholds = num_clusters - 1  # 14 ngưỡng cho 15 nhãn (1..15)

        self.encoder = PhonemeTextEncoder(vocab_size=vocab_size)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.act_emb = nn.Embedding(num_acts, act_dim)
        self.spk_emb = nn.Embedding(max(1, num_speakers), spk_dim)

        pred_in_dim = self.encoder.out_dim + act_dim + spk_dim  # 256 + 64 + 64 = 384

        # Nhánh 1: Dự đoán chuỗi nhãn F0 (2-layer Bi-LSTM 128-dim)
        self.f0_lstm = nn.LSTM(
            pred_in_dim, lstm_hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2
        )
        self.f0_head = nn.Linear(lstm_hidden * 2, self.num_thresholds)

        # Nhánh 2: Dự đoán chuỗi nhãn Duration (2-layer Bi-LSTM 128-dim)
        self.dur_lstm = nn.LSTM(
            pred_in_dim, lstm_hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2
        )
        self.dur_head = nn.Linear(lstm_hidden * 2, self.num_thresholds)

    def forward(self, phoneme_ids: torch.Tensor, tone_ids: torch.Tensor, act_ids: torch.Tensor, speaker_ids: torch.Tensor):
        B, T = phoneme_ids.shape
        enc_out = self.encoder(phoneme_ids, tone_ids)  # (B, T, 256)

        act_vec = self.act_emb(act_ids).unsqueeze(1).expand(B, T, -1)       # (B, T, 64)
        spk_vec = self.spk_emb(speaker_ids).unsqueeze(1).expand(B, T, -1)   # (B, T, 64)

        feat = torch.cat([enc_out, act_vec, spk_vec], dim=-1)  # (B, T, 384)

        f0_hidden, _ = self.f0_lstm(feat)
        dur_hidden, _ = self.dur_lstm(feat)

        f0_logits = self.f0_head(f0_hidden)     # (B, T, 14)
        dur_logits = self.dur_head(dur_hidden)  # (B, T, 14)
        return f0_logits, dur_logits


class OrdinalRegressionLoss(nn.Module):
    """
    Hàm mất mát Ordinal Regression theo Paper.pdf (Mục 2.4, Hình 3, Cheng et al. [60]):
    Chuyển nhãn rời rạc y in [1..15] thành vector nhị phân tích lũy độ dài 14:
      y=1  -> [0, 0, ..., 0]
      y=5  -> [1, 1, 1, 1, 0, ..., 0]
      y=15 -> [1, 1, ..., 1]
    Tính Binary Cross-Entropy với Logits (Sigmoid) chỉ trên các vị trí âm vị hợp lệ (valid_mask).
    """

    def __init__(self, num_clusters: int = 15):
        super().__init__()
        self.num_thresholds = num_clusters - 1

    def encode_ordinal_targets(self, labels: torch.Tensor) -> torch.Tensor:
        # labels: (B, T) giá trị trong [0..15], với 0 là pause/padding
        thresholds = torch.arange(1, self.num_thresholds + 1, device=labels.device).view(1, 1, -1)
        # Ngưỡng k (1..14) bật 1 nếu label > k (tức label >= k+1)
        targets = (labels.unsqueeze(-1) > thresholds).float()
        return targets

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        targets = self.encode_ordinal_targets(labels)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # (B, T, 14)
        mask = valid_mask.unsqueeze(-1)
        denom = mask.sum() * self.num_thresholds + 1e-8
        return (bce * mask).sum() / denom


def decode_ordinal_logits(logits: torch.Tensor) -> torch.Tensor:
    """Giải mã xác suất Sigmoid ngưỡng [0..1] về nhãn rời rạc [1..15]."""
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).sum(dim=-1) + 1
    return torch.clamp(preds, min=1, max=logits.size(-1) + 1)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, valid_mask: torch.Tensor):
    """Tính MAE, Exact Accuracy và Within-1 Cluster Accuracy trên các âm vị hợp lệ."""
    preds = decode_ordinal_logits(logits)
    mask_bool = valid_mask > 0.5
    if mask_bool.sum() == 0:
        return 0.0, 0.0, 0.0
    diff = torch.abs(preds[mask_bool] - labels[mask_bool]).float()
    mae = float(diff.mean().item())
    exact_acc = float((diff == 0).float().mean().item())
    within1_acc = float((diff <= 1).float().mean().item())
    return mae, exact_acc, within1_acc


def build_synthetic_vietnamese_dataset(csv_path: str, num_repeats: int = 6):
    """
    Tạo tập dữ liệu giả lập có cấu trúc ngữ điệu chuẩn tiếng Việt từ kịch bản Triplets
    (dùng để kiểm chứng khả năng học phân biệt Câu hỏi - Xác nhận - Nhắc lại khi chưa thu âm xong).
    """
    ph2id, id2ph = build_phoneme_vocab()
    rng = np.random.default_rng(42)

    base_rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            base_rows = list(csv.DictReader(f))
    else:
        base_rows = [
            {"triplet_id": "S1", "sentence_id": "S1_Q", "type": "question", "text": "Hôm nay bạn đi học về rồi à?"},
            {"triplet_id": "S1", "sentence_id": "S1_C", "type": "confirmation", "text": "Hôm nay tôi đi học về rồi đấy."},
            {"triplet_id": "S1", "sentence_id": "S1_R", "type": "repetition", "text": "Đi học về rồi á? Sớm thế?"},
        ]

    def _get_tid(row):
        if row.get("triplet_id"):
            return row["triplet_id"].strip()
        m = re.search(r"(TRIP_\d+)", row.get("sentence_id", ""), re.IGNORECASE)
        return m.group(1).upper() if m else row["sentence_id"].rsplit("_", 1)[0]

    split_map = assign_triplet_splits([_get_tid(r) for r in base_rows], seed=42, val_ratio=0.15, test_ratio=0.15)

    # Độ lệch cụm F0 theo 6 thanh điệu tiếng Việt (ngang, huyền, sắc, hỏi, ngã, nặng)
    tone_f0_offset = {0: 0.0, 1: -2.0, 2: +2.5, 3: -1.5, 4: +1.8, 5: -2.5, 6: 0.0}

    samples = []
    for rep in range(num_repeats):
        spk_id = rep % 2  # Giả lập 2 người nói
        for r in base_rows:
            act_str = r["type"].strip().lower()
            act_id = ACT_NAME_TO_ID.get(act_str, 0)
            phs, tones = text_to_phoneme_sequence(r["text"])
            n = len(phs)
            if n == 0:
                continue

            ph_ids, f0_labels, dur_labels, valid_mask = [], [], [], []
            for i, (ph, t_id) in enumerate(zip(phs, tones)):
                ph_ids.append(ph2id.get(ph, ph2id["<unk>"]))
                if ph == "pau":
                    f0_labels.append(0)
                    dur_labels.append(0)
                    valid_mask.append(0)
                    continue

                pos = i / max(1, n - 1)
                base_f0 = 8.0 + tone_f0_offset.get(t_id, 0.0)
                base_dur = 7.5 + (1.5 if "_" not in ph and len(ph) >= 2 else 0.0)

                # Quy luật ngữ điệu hội thoại rõ nét:
                if act_str == "question":
                    if pos >= 0.70:
                        base_f0 += 4.5 * ((pos - 0.65) / 0.35)
                        base_dur += 2.5
                elif act_str == "confirmation":
                    if pos >= 0.70:
                        base_f0 -= 3.5 * ((pos - 0.65) / 0.35)
                        base_dur -= 1.5
                elif act_str == "repetition":
                    if pos <= 0.40:
                        base_f0 += 4.2
                        base_dur += 3.0
                    elif pos >= 0.75:
                        base_f0 += 1.5

                f0_lbl = int(np.clip(round(base_f0 + rng.normal(0, 0.45)), 1, 15))
                dur_lbl = int(np.clip(round(base_dur + rng.normal(0, 0.6)), 1, 15))

                f0_labels.append(f0_lbl)
                dur_labels.append(dur_lbl)
                valid_mask.append(1)

            tid = _get_tid(r)
            samples.append({
                "sentence_id": f"{r['sentence_id']}_rep{rep}",
                "triplet_id": tid,
                "split": split_map.get(tid, "train"),
                "phoneme_ids": ph_ids,
                "tone_ids": tones,
                "f0_labels": f0_labels,
                "dur_labels": dur_labels,
                "valid_mask": valid_mask,
                "act_id": act_id,
                "speaker_id": spk_id,
            })

    return {
        "samples": samples,
        "ph2id": ph2id,
        "id2ph": id2ph,
        "spk2id": {"spk_0": 0, "spk_1": 1},
    }


def _extract_triplet_key(sample: dict) -> str:
    if sample.get("triplet_id"):
        return str(sample["triplet_id"]).strip()
    sid = sample.get("sentence_id", "")
    m = re.search(r"(TRIP_\d+)", sid, re.IGNORECASE)
    return m.group(1).upper() if m else sid


def _split_samples_by_triplet(samples: list, seed: int = 42):
    """
    Chia train / val / test theo triplet_id gốc (chống rò rỉ giữa các bản augmentation và các giọng).
    Nếu dataset đã có sẵn trường 'split' từ prepare_prosody_dataset.py thì ưu tiên dùng trực tiếp.
    """
    if all(s.get("split") in ("train", "val", "test") for s in samples):
        train_s = [s for s in samples if s["split"] == "train"]
        val_s = [s for s in samples if s["split"] == "val"]
        test_s = [s for s in samples if s["split"] == "test"]
    else:
        split_map = assign_triplet_splits([_extract_triplet_key(s) for s in samples], seed=seed)
        train_s, val_s, test_s = [], [], []
        for s in samples:
            sp = split_map[_extract_triplet_key(s)]
            if sp == "train":
                train_s.append(s)
            elif sp == "val":
                val_s.append(s)
            else:
                test_s.append(s)

    # Bảo vệ: không dùng mẫu augmented trong val/test nếu tồn tại
    val_clean = [s for s in val_s if not s.get("is_augmented", False)]
    test_clean = [s for s in test_s if not s.get("is_augmented", False)]
    val_s = val_clean if val_clean else val_s
    test_s = test_clean if test_clean else test_s

    if not val_s:
        val_s = train_s[:max(1, len(train_s) // 5)]
    return train_s, val_s, test_s


def _evaluate_loader(model, loader, criterion, device):
    """Đánh giá model trên 1 DataLoader (val hoặc test)."""
    model.eval()
    total_loss = 0.0
    f0_maes, dur_maes, f0_exacts, dur_exacts, f0_w1s, dur_w1s = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            ph = batch["phoneme_ids"].to(device)
            tn = batch["tone_ids"].to(device)
            f0_lbl = batch["f0_labels"].to(device)
            dur_lbl = batch["dur_labels"].to(device)
            mask = batch["valid_mask"].to(device)
            act = batch["act_ids"].to(device)
            spk = batch["speaker_ids"].to(device)

            f0_logits, dur_logits = model(ph, tn, act, spk)
            loss = criterion(f0_logits, f0_lbl, mask) + criterion(dur_logits, dur_lbl, mask)
            total_loss += float(loss.item())

            m_f0, e_f0, w1_f0 = compute_metrics(f0_logits, f0_lbl, mask)
            m_dur, e_dur, w1_dur = compute_metrics(dur_logits, dur_lbl, mask)
            f0_maes.append(m_f0); f0_exacts.append(e_f0); f0_w1s.append(w1_f0)
            dur_maes.append(m_dur); dur_exacts.append(e_dur); dur_w1s.append(w1_dur)

    return {
        "loss": total_loss / max(1, len(loader)),
        "f0_mae": float(np.mean(f0_maes)),
        "f0_exact_pct": float(np.mean(f0_exacts)) * 100.0,
        "f0_w1_pct": float(np.mean(f0_w1s)) * 100.0,
        "dur_mae": float(np.mean(dur_maes)),
        "dur_exact_pct": float(np.mean(dur_exacts)) * 100.0,
        "dur_w1_pct": float(np.mean(dur_w1s)) * 100.0,
    }


def train_and_evaluate(
    dataset_bundle: dict,
    ckpt_dir: str,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 1e-3,
    freeze_encoder: bool = False,
    seed: int = 42,
):
    """Huấn luyện Prosody Predictor với chia tập theo triplet chống rò rỉ và đánh giá trên held-out test."""
    torch.manual_seed(seed)
    samples = dataset_bundle["samples"]
    ph2id = dataset_bundle["ph2id"]
    spk2id = dataset_bundle["spk2id"]

    train_samples, val_samples, test_samples = _split_samples_by_triplet(samples, seed=seed)

    train_loader = DataLoader(ProsodyDataset(train_samples), batch_size=batch_size, shuffle=True, collate_fn=collate_prosody_batch)
    val_loader = DataLoader(ProsodyDataset(val_samples), batch_size=batch_size, shuffle=False, collate_fn=collate_prosody_batch)
    test_loader = DataLoader(ProsodyDataset(test_samples), batch_size=batch_size, shuffle=False, collate_fn=collate_prosody_batch) if test_samples else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConversationalProsodyPredictor(
        vocab_size=len(ph2id),
        num_speakers=max(2, len(spk2id)),
        num_acts=3,
        num_clusters=15,
        freeze_encoder=freeze_encoder,
    ).to(device)

    criterion = OrdinalRegressionLoss(num_clusters=15)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-6)

    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "prosody_predictor_best.pt")
    best_val_loss = float("inf")
    best_val_metrics = None

    split_config = {
        "seed": seed,
        "grouped_by_triplet": True,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "test_count": len(test_samples),
        "train_triplets": sorted({_extract_triplet_key(s) for s in train_samples}),
        "val_triplets": sorted({_extract_triplet_key(s) for s in val_samples}),
        "test_triplets": sorted({_extract_triplet_key(s) for s in test_samples}),
    }

    print(
        f"[*] Huấn luyện trên {device} (Chia theo triplet, không rò rỉ) | "
        f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)} | Epochs: {epochs}"
    )
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            ph = batch["phoneme_ids"].to(device)
            tn = batch["tone_ids"].to(device)
            f0_lbl = batch["f0_labels"].to(device)
            dur_lbl = batch["dur_labels"].to(device)
            mask = batch["valid_mask"].to(device)
            act = batch["act_ids"].to(device)
            spk = batch["speaker_ids"].to(device)

            f0_logits, dur_logits = model(ph, tn, act, spk)
            loss = criterion(f0_logits, f0_lbl, mask) + criterion(dur_logits, dur_lbl, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item())

        tr_loss /= max(1, len(train_loader))
        val_m = _evaluate_loader(model, val_loader, criterion, device)

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_val_metrics = val_m
            torch.save({
                "model_state": model.state_dict(),
                "ph2id": ph2id,
                "id2ph": dataset_bundle["id2ph"],
                "spk2id": spk2id,
                "val_loss": best_val_loss,
                "val_metrics": best_val_metrics,
                "split_config": split_config,
            }, best_ckpt)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {val_m['loss']:.4f} | "
                f"F0 MAE: {val_m['f0_mae']:.2f} (Acc+-1: {val_m['f0_w1_pct']:.1f}%) | "
                f"Dur MAE: {val_m['dur_mae']:.2f} (Acc+-1: {val_m['dur_w1_pct']:.1f}%)"
            )

    # Đánh giá trên tập Test giữ lại (Held-out Test Set) bằng checkpoint tốt nhất
    if test_loader is not None and os.path.exists(best_ckpt):
        ckpt_loaded = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_loaded["model_state"])
        test_m = _evaluate_loader(model, test_loader, criterion, device)
        ckpt_loaded["test_metrics"] = test_m
        torch.save(ckpt_loaded, best_ckpt)
        print(
            f"[*] HELD-OUT TEST ({len(test_samples)} mẫu) | Loss: {test_m['loss']:.4f} | "
            f"F0 MAE: {test_m['f0_mae']:.2f} (Exact: {test_m['f0_exact_pct']:.1f}%, Acc+-1: {test_m['f0_w1_pct']:.1f}%) | "
            f"Dur MAE: {test_m['dur_mae']:.2f} (Exact: {test_m['dur_exact_pct']:.1f}%, Acc+-1: {test_m['dur_w1_pct']:.1f}%)"
        )

    print(f"[*] Hoàn tất huấn luyện trong {time.perf_counter() - t_start:.2f}s. Best checkpoint: {best_ckpt}")
    return best_ckpt


def infer_prosody(ckpt_path: str, text: str, act_name: str = "all", speaker_idx: int = 0):
    """Dự đoán chuỗi nhãn rời rạc F0 & Duration (1..15) cho câu văn bản tiếng Việt."""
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

    phs, tones = text_to_phoneme_sequence(text)
    ph_ids = torch.tensor([[ph2id.get(p, ph2id["<unk>"]) for p in phs]], dtype=torch.long)
    tone_ids = torch.tensor([tones], dtype=torch.long)
    spk_id = torch.tensor([min(speaker_idx, max(0, len(spk2id) - 1))], dtype=torch.long)

    acts_to_run = ["question", "confirmation", "repetition"] if act_name == "all" else [act_name]
    print(f"\n[Suy luận Ngữ điệu] Văn bản: \"{text}\"")
    print(f"Chuỗi âm vị ({len(phs)}): {phs}")

    results = {}
    with torch.no_grad():
        for act in acts_to_run:
            act_tensor = torch.tensor([ACT_NAME_TO_ID[act]], dtype=torch.long)
            f0_logits, dur_logits = model(ph_ids, tone_ids, act_tensor, spk_id)
            f0_pred = decode_ordinal_logits(f0_logits)[0].tolist()
            dur_pred = decode_ordinal_logits(dur_logits)[0].tolist()

            # Gắn 0 tại vị trí pause
            f0_clean = [0 if p == "pau" else v for p, v in zip(phs, f0_pred)]
            dur_clean = [0 if p == "pau" else v for p, v in zip(phs, dur_pred)]
            results[act] = {"f0": f0_clean, "dur": dur_clean}

            non_pause_f0 = [v for p, v in zip(phs, f0_clean) if p != "pau"]
            head_f0 = np.mean(non_pause_f0[:max(1, int(len(non_pause_f0) * 0.4))])
            tail_f0 = np.mean(non_pause_f0[int(len(non_pause_f0) * 0.7):])
            print(f"  - {act.upper():12s} | F0 (1..15): {f0_clean} | TB đầu: {head_f0:.1f} | TB đuôi: {tail_f0:.1f}")
            print(f"    {'':12s} | Dur(1..15): {dur_clean}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện và Suy luận Mô hình Prosody Predictor (Ordinal Regression)")
    parser.add_argument("--mode", type=str, default="synthetic_benchmark", choices=["train", "infer", "synthetic_benchmark"])
    parser.add_argument("--data_path", type=str, default="./data/processed/prosody_dataset.pt", help="Đường dẫn prosody_dataset.pt")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints", help="Thư mục lưu checkpoint")
    parser.add_argument("--ckpt_path", type=str, default="./checkpoints/prosody_predictor_best.pt", help="Checkpoint để suy luận")
    parser.add_argument("--text", type=str, default="Hôm nay bạn đi học về rồi à?", help="Văn bản tiếng Việt cho chế độ infer")
    parser.add_argument("--act", type=str, default="all", choices=["all", "question", "confirmation", "repetition"])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--freeze_encoder", action="store_true", help="Đóng băng Phoneme Encoder (như bước 2b trong Paper.pdf)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    if args.mode == "synthetic_benchmark":
        csv_path = os.path.join(base_dir, "recording_script_sample.csv")
        print("[*] Khởi tạo tập dữ liệu ngữ điệu tiếng Việt giả lập từ recording_script_sample.csv...")
        bundle = build_synthetic_vietnamese_dataset(csv_path, num_repeats=6)
        ckpt_path = train_and_evaluate(
            bundle, ckpt_dir=os.path.join(base_dir, "checkpoints"),
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, freeze_encoder=args.freeze_encoder
        )
        infer_prosody(ckpt_path, "Hôm nay bạn đi học về rồi à", act_name="all")

    elif args.mode == "train":
        if not os.path.exists(args.data_path):
            print(f"[!] Không tìm thấy dataset tại: {args.data_path}")
            return
        bundle = torch.load(args.data_path, map_location="cpu", weights_only=False)
        train_and_evaluate(
            bundle, ckpt_dir=args.ckpt_dir,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, freeze_encoder=args.freeze_encoder
        )

    elif args.mode == "infer":
        if not os.path.exists(args.ckpt_path):
            print(f"[!] Không tìm thấy checkpoint tại: {args.ckpt_path}")
            return
        infer_prosody(args.ckpt_path, args.text, act_name=args.act)


if __name__ == "__main__":
    main()


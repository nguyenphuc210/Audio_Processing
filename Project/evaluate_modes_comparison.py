#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
So sanh dinh luong 3 che do tren CUNG MOT waveform nen hop le (controlled ablation):
- Doc dung 5 cap (sentence_id, text) tu evaluation/triplet_metrics.csv (act == 'neutral').
- Tai dung file evaluation/audio_samples/{sentence_id}_neutral.wav (KHONG fallback sang file bat ky).
- So sanh:
  1. neutral (base waveform goc)
  2. rule_based (Praat TD-PSOLA voi luat Q/C/R co dinh)
  3. predictor_driven (Praat TD-PSOLA dieu khien truc tiep tu 15 cum F0 & Duration cua ProsodyPredictor)
- Luu day du base_wav_path va text thuc te vao evaluation/modes_comparison_results.json va modes_comparison_table.csv.
"""

import csv
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf

from app_demo import (
    apply_prosody_transformation,
    apply_predictor_driven_td_psola,
    extract_f0_and_metrics,
    trim_and_pad_audio,
)

PROJECT_DIR = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_DIR / "evaluation"
AUDIO_SAMPLES_DIR = EVAL_DIR / "audio_samples"
TRIPLET_METRICS_CSV = EVAL_DIR / "triplet_metrics.csv"


def load_eval_pairs():
    if not TRIPLET_METRICS_CSV.exists():
        raise FileNotFoundError(f"Missing {TRIPLET_METRICS_CSV}")
    pairs = []
    seen = set()
    with TRIPLET_METRICS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["act"] == "neutral" and row["sentence_id"] not in seen:
                seen.add(row["sentence_id"])
                pairs.append((row["sentence_id"], row["text"]))
    if not pairs:
        raise ValueError("No neutral evaluation pairs found in triplet_metrics.csv")
    return pairs


def main():
    eval_pairs = load_eval_pairs()
    rows = []
    summary = {
        mode: {act: {"delta_head": [], "delta_tail": [], "rtf": []} for act in ("question", "confirmation", "repetition")}
        for mode in ("rule_based", "predictor_driven")
    }

    for eid, text in eval_pairs:
        base_wav_path = AUDIO_SAMPLES_DIR / f"{eid}_neutral.wav"
        if not base_wav_path.exists():
            raise FileNotFoundError(f"Required neutral base waveform not found: {base_wav_path}")

        y_base, sr = sf.read(str(base_wav_path))
        y_base = trim_and_pad_audio(np.asarray(y_base, dtype=np.float32), sr)
        m_base = extract_f0_and_metrics(y_base, sr)
        base_stats = (m_base["mu_log"], m_base["sigma_log"])

        for act in ("question", "confirmation", "repetition"):
            # Mode 1: rule_based
            t0 = time.perf_counter()
            y_rule, _ = apply_prosody_transformation(y_base, sr, sentence_type=act)
            t_rule = time.perf_counter() - t0
            m_rule = extract_f0_and_metrics(y_rule, sr, base_stats=base_stats)
            dh_rule = m_rule["head_f0"] - m_base["head_f0"]
            dt_rule = m_rule["tail_f0"] - m_base["tail_f0"]
            rtf_rule = t_rule / max(m_rule["duration"], 1e-4)

            summary["rule_based"][act]["delta_head"].append(dh_rule)
            summary["rule_based"][act]["delta_tail"].append(dt_rule)
            summary["rule_based"][act]["rtf"].append(rtf_rule)

            # Mode 2: predictor_driven
            t1 = time.perf_counter()
            y_pred, _ = apply_predictor_driven_td_psola(
                y_base, sr, text=text, sentence_type=act, voice_id="vieneu:Hải Đăng"
            )
            t_pred = time.perf_counter() - t1
            m_pred = extract_f0_and_metrics(y_pred, sr, base_stats=base_stats)
            dh_pred = m_pred["head_f0"] - m_base["head_f0"]
            dt_pred = m_pred["tail_f0"] - m_base["tail_f0"]
            rtf_pred = t_pred / max(m_pred["duration"], 1e-4)

            summary["predictor_driven"][act]["delta_head"].append(dh_pred)
            summary["predictor_driven"][act]["delta_tail"].append(dt_pred)
            summary["predictor_driven"][act]["rtf"].append(rtf_pred)

            rows.append({
                "eval_id": eid,
                "text": text,
                "base_wav_path": str(base_wav_path.relative_to(PROJECT_DIR)).replace("\\", "/"),
                "act": act,
                "base_head_hz": round(m_base["head_f0"], 2),
                "base_tail_hz": round(m_base["tail_f0"], 2),
                "rule_delta_head_hz": round(dh_rule, 2),
                "rule_delta_tail_hz": round(dt_rule, 2),
                "rule_rtf": round(rtf_rule, 4),
                "pred_delta_head_hz": round(dh_pred, 2),
                "pred_delta_tail_hz": round(dt_pred, 2),
                "pred_rtf": round(rtf_pred, 4),
            })

    agg = {}
    for mode in ("rule_based", "predictor_driven"):
        agg[mode] = {}
        for act in ("question", "confirmation", "repetition"):
            agg[mode][act] = {
                "mean_delta_head_hz": round(float(np.mean(summary[mode][act]["delta_head"])), 2),
                "mean_delta_tail_hz": round(float(np.mean(summary[mode][act]["delta_tail"])), 2),
                "mean_rtf": round(float(np.mean(summary[mode][act]["rtf"])), 4),
            }

    out_json = EVAL_DIR / "modes_comparison_results.json"
    out_csv = EVAL_DIR / "modes_comparison_table.csv"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"num_sentences": len(eval_pairs), "summary": agg, "details": rows}, f, ensure_ascii=False, indent=2)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== VALIDATED 3-MODE COMPARISON SUMMARY (5 MATCHED BASE WAVEFORMS) ===")
    for eid, text in eval_pairs:
        r0 = next(r for r in rows if r["eval_id"] == eid)
        print(f"  {eid}: base_head={r0['base_head_hz']} Hz, base_tail={r0['base_tail_hz']} Hz | {r0['base_wav_path']} | {text}")
    for mode in ("rule_based", "predictor_driven"):
        print(f"Mode: {mode}")
        for act in ("question", "confirmation", "repetition"):
            s = agg[mode][act]
            print(f"  {act:13s}: dHead={s['mean_delta_head_hz']:+6.2f} Hz | dTail={s['mean_delta_tail_hz']:+6.2f} Hz | RTF={s['mean_rtf']:.4f}")
    print(f"Saved: {out_json} and {out_csv}")


if __name__ == "__main__":
    main()

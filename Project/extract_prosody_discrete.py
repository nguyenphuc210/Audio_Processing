#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Trích xuất và rời rạc hóa đặc trưng ngữ điệu (F0 & Duration) ở cấp độ âm vị
Kế thừa phương pháp từ bài báo Samsung AI (Nikolaos Ellinas et al. - Paper.pdf)
Đề tài: Phân biệt Câu hỏi, Xác nhận, Nhắc lại
"""

import os
import numpy as np
import librosa
from sklearn.cluster import KMeans
import pickle

def extract_continuous_f0(audio_path, sr=22050, hop_length=256, fmin=50, fmax=550):
    """
    Trích xuất F0 frame-level và thực hiện nội suy tuyến tính ở các vùng vô thanh (unvoiced).
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length)

    # Chuyển sang log-F0
    nonzero_idx = np.where(voiced_flag & (f0 > 0))[0]
    if len(nonzero_idx) == 0:
        # Trường hợp không bắt được F0 (âm vô thanh hoàn toàn)
        log_f0 = np.full_like(f0, np.log(150.0))
    else:
        log_f0 = np.zeros_like(f0)
        log_f0[nonzero_idx] = np.log(f0[nonzero_idx])
        # Nội suy tuyến tính qua vùng unvoiced
        all_indices = np.arange(len(f0))
        log_f0 = np.interp(all_indices, nonzero_idx, log_f0[nonzero_idx])

    frame_duration = hop_length / sr
    return log_f0, frame_duration

def calculate_speaker_f0_stats(file_paths, sr=22050):
    """
    Tính mean và std của log-F0 theo từng người nói để thực hiện Z-Score Normalization.
    """
    all_log_f0 = []
    for fp in file_paths:
        log_f0, _ = extract_continuous_f0(fp, sr=sr)
        all_log_f0.append(log_f0)
    concatenated = np.concatenate(all_log_f0)
    mu = float(np.mean(concatenated))
    sigma = float(np.std(concatenated))
    return mu, sigma

def fit_f0_kmeans(normalized_f0_values, num_clusters=15):
    """
    Huấn luyện K-Means 15 cụm cho F0 chuẩn hóa (z-score normalized F0).
    Sắp xếp các tâm cụm theo thứ tự tăng dần (1 đến 15).
    """
    X = np.array(normalized_f0_values).reshape(-1, 1)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10).fit(X)
    
    # Sắp xếp các centroid tăng dần để nhãn có tính thứ tự ordinal (1: rất trầm -> 15: rất bổng)
    order = np.argsort(kmeans.cluster_centers_.squeeze())
    sorted_centers = kmeans.cluster_centers_[order]
    
    return sorted_centers

def quantize_f0(norm_val, sorted_centers):
    """
    Gán giá trị F0 chuẩn hóa vào nhãn từ 1 đến 15 (1-based index).
    """
    diffs = np.abs(sorted_centers - norm_val)
    cluster_idx = int(np.argmin(diffs)) + 1  # 1 to 15
    return cluster_idx

def balanced_duration_clustering(durations, num_clusters=15):
    """
    Phân cụm cân bằng thời lượng (Balanced Clustering):
    Sắp xếp các giá trị thời lượng và chia đều thành 15 phần bằng nhau (quantile-based).
    """
    quantiles = np.linspace(0, 100, num_clusters + 1)
    thresholds = np.percentile(durations, quantiles)
    return thresholds

def quantize_duration(dur, thresholds):
    """
    Gán nhãn duration từ 1 đến 15 dựa trên các ngưỡng quantile cân bằng.
    """
    # thresholds có 16 phần tử, chia thành 15 khoảng
    label = np.digitize(dur, thresholds[1:-1]) + 1
    return int(np.clip(label, 1, 15))

if __name__ == "__main__":
    print("Module Trích xuất & Rời rạc hóa Ngữ điệu (F0 & Duration 15 cụm).")
    print("Sẵn sàng tích hợp vào pipeline dữ liệu sau khi hoàn tất bước MFA.")


# BÁO CÁO ĐỒ ÁN CUỐI KỲ MÔN XỬ LÝ ÂM THANH VÀ TIẾNG NÓI

**Đề tài:** Tổng hợp Tiếng nói Hội thoại Tiếng Việt trong Ngữ cảnh Phân biệt Câu hỏi, Câu xác nhận và Câu nhắc lại  
*(Conversational Text-to-Speech: Contextual Disambiguation of Questions, Confirmations, and Repetitions)*

---

## CHƯƠNG 1. ĐẶT VẤN ĐỀ & MỤC TIÊU NGHIÊN CỨU

### 1.1. Bối cảnh và Động lực
Các hệ thống tổng hợp tiếng nói (Text-to-Speech — TTS) truyền thống thường chỉ ánh xạ trực tiếp văn bản thành âm thanh với ngữ điệu "trung bình" (neutral/average prosody). Trong giao tiếp hội thoại tự nhiên, **cùng một nội dung từ vựng** có thể mang các mục đích giao tiếp (Dialogue Acts) khác nhau hoàn toàn dựa vào đường cong cao độ ($F_0$), trường độ âm vị (duration) và khoảng ngắt nghỉ:
1. **Câu hỏi (Question):** Yêu cầu thông tin hoặc kiểm chứng $\rightarrow$ Cao độ nâng lên ở vùng đuôi câu (Boundary Rise) kết hợp giãn nhẹ âm tiết cuối.
2. **Câu xác nhận (Confirmation):** Khẳng định chắc chắn thông tin $\rightarrow$ Cao độ hạ thấp dứt khoát ở cuối câu (Falling Boundary), nhịp độ ổn định và gọn.
3. **Câu nhắc lại (Repetition / Echo):** Lặp lại từ khóa để làm rõ hoặc biểu thị ngạc nhiên $\rightarrow$ Nhấn mạnh trọng âm cao độ cục bộ (Focal Pitch Accent) ở cụm từ khóa trọng tâm kèm khoảng nghỉ vi mô.

### 1.2. Mục tiêu Đề tài
1. Xây dựng quy trình xử lý văn bản sang âm vị & thanh điệu tiếng Việt (`vietnamese_g2p.py`).
2. Triển khai cơ chế rời rạc hóa ngữ điệu ($F_0$ và Duration thành $15$ cụm) và mô hình học sâu `ConversationalProsodyPredictor` sử dụng **Ordinal Regression Loss**.
3. Xây dựng hệ thống tổng hợp & điều khiển ngữ điệu trực tiếp (Web Demo Gradio & Backend API FastAPI) kèm công cụ đánh giá định lượng/định tính hoàn chỉnh.

---

## CHƯƠNG 2. CƠ SỞ KHOA HỌC & CÁC CÔNG TRÌNH LIÊN QUAN

Đồ án kế thừa và tổng hợp từ 3 công trình nghiên cứu nền tảng:

1. **Rời rạc hóa ngữ điệu ở cấp độ âm vị (Samsung AI — Ellinas et al., `Paper.pdf`):**
   * Trích xuất giá trị $\log F_0$ trung bình trên từng âm vị dựa vào căn chỉnh thời gian (Forced Alignment `.TextGrid`).
   * Chuẩn hóa Z-score theo từng người nói: $z_i = \frac{\log F_{0,i} - \mu_{\text{spk}}}{\sigma_{\text{spk}}}$ nhằm loại bỏ khác biệt âm vực nam/nữ.
   * Phân cụm $K$-Means thành **$15$ nhãn cao độ rời rạc** (từ $1$ đến $15$) và áp dụng **Balanced Clustering** (chia quantile đều) riêng cho từng lớp âm vị thành **$15$ nhãn thời lượng**.
   * Sử dụng **Data Augmentation** (Pitch Shifting $\pm 2, \pm 4, \pm 6$ semitones; Tempo Scaling $0.7\times \dots 1.3\times$) để lấp đầy các cụm biên.
   * Huấn luyện mô-đun **Prosody Predictor** gồm 2 nhánh 2-layer Bidirectional LSTM ($128$ chiều mỗi hướng) bằng hàm mất mát **Ordinal Regression Loss** (Sigmoid + Binary Cross-Entropy trên vector nhị phân tích lũy $14$ ngưỡng).

2. **Điều khiển ngữ điệu trực quan cho cùng một văn bản (Apple — Raitio et al., `2009.06775v1.pdf`):**
   * Cho phép điều chỉnh các chiều ngữ điệu có ý nghĩa trực quan (Pitch, Pitch Range, Phone Duration) trên cùng một câu chữ để tạo đa dạng phong cách hội thoại.

3. **Lý thuyết phân tách đặc trưng (NUS/SUTD — Zhou et al., `1-s2.0-S0167639321001308-main.pdf`):**
   * Phân tách nội dung ngôn ngữ (Linguistic Content), danh tính người nói (Speaker Identity) và phong cách/ngữ điệu (Prosody Style).

### Thách thức đặc thù của Tiếng Việt (Ngôn ngữ Thanh điệu)
Mỗi âm tiết tiếng Việt mang sẵn 1 trong 6 thanh điệu (*ngang, huyền, sắc, hỏi, ngã, nặng*) quyết định đường cong $F_0$ nội tại của âm tiết đó. Do vậy, hệ thống được thiết kế để:
* Tách nhãn thanh điệu (`0`–`5`) thành **Tone Embedding** riêng trong `PhonemeTextEncoder`.
* Kết hợp biến đổi ngữ điệu câu ở cấp độ cụm từ (Boundary rise/fall và Focal pitch accent) dựa trên ranh giới cực tiểu năng lượng RMS để không cắt ngang nguyên âm làm biến dạng thanh điệu.

---

## CHƯƠNG 3. THIẾT KẾ & KIẾN TRÚC HỆ THỐNG

```mermaid
flowchart LR
    Text["Văn bản Tiếng Việt"] --> G2P["Vietnamese G2P + 6 Thanh điệu"]
    G2P --> Enc["PhonemeTextEncoder"]
    Act["Dialogue Act Emb (64d)"] --> PP["Prosody Predictor (2x Bi-LSTM 128d)"]
    Spk["Speaker Emb (64d)"] --> PP
    Enc --> PP
    PP --> Ord["Ordinal Regression Head (14 ngưỡng -> 1..15)"]

    Text --> BaseTTS["Neural TTS Base Audio"]
    BaseTTS --> RMS["Acoustic Boundary Snapping (RMS Valley)"]
    RMS --> DSP["Progressive Prosody Transformation"]
    DSP --> Out["WAV Output + F0 Contour + Mel-Spectrogram"]
```

### Các mô-đun đã cài đặt trong mã nguồn
* **`vietnamese_g2p.py`:** Phân tách âm tiết tiếng Việt thành phụ âm đầu, âm đệm (`w_med`), nguyên âm đơn/đôi, âm cuối (`*_end`) và mã thanh điệu (`0..6`), đạt độ phủ `62` âm vị từ bộ kịch bản chuẩn.
* **`preprocess_audio.py` & `create_data_manifest.py`:** Chuẩn hóa WAV $22.050\text{ Hz}$ Mono (`PCM_16`), kiểm tra toàn vẹn 1–1 bằng SHA-256 và chia tập `train/val/test` theo `triplet_id` gốc.
* **`align_vietnamese_ctc.py`:** Căn chỉnh thời gian tự động bằng mô hình âm học tiếng Việt `nguyenvulebinh/wav2vec2-base-vietnamese-250h` kết hợp Viterbi CTC Forced Alignment, xuất `.TextGrid` 2 tiers (`words`, `phones`).
* **`prepare_prosody_dataset.py` & `extract_prosody_discrete.py`:** Đọc `.TextGrid`, tăng cường dữ liệu chỉ trên tập `train` (12 phép Pitch/Tempo theo `Paper.pdf`), khớp Z-score + K-Means `15` cụm $F_0$ + Balanced Duration Clustering chỉ trên `train` để chống rò rỉ dữ liệu.
* **`prosody_predictor.py`:** Cài đặt `ConversationalProsodyPredictor` (2 nhánh 2-layer Bi-LSTM `128`-dim) và `OrdinalRegressionLoss` ($14$ ngưỡng Sigmoid).
* **`app_demo.py`, `api_server.py` & `frontend/`:** Giao diện Gradio 2 Tab, REST API FastAPI (hỗ trợ CORS và `/api/v1/tts-triplet`), và giao diện Web HTML/CSS/JS thuần chuẩn deploy Vercel.

---

## CHƯƠNG 4. THỰC NGHIỆM & KẾT QUẢ

### 4.1. Bộ Dữ liệu Kịch bản & Dữ liệu Âm thanh Đa người nói
1. **Bộ kịch bản chuẩn (`recording_script_sample.csv`):** Gồm **60 bộ ba (180 câu)** cân bằng (`60` Hỏi / `60` Xác nhận / `60` Nhắc lại), phủ đủ 6 thanh điệu: Ngang (`1.859`), Sắc (`1.476`), Huyền (`1.262`), Nặng (`981`), Hỏi (`517`), Ngã (`262`).
2. **Tập âm thanh Đa người nói (`data/wavs_clean/` + `data/dataset_manifest.json`):**
   * Quy mô: **`162` file WAV** (`7.87` phút, trung bình `2.91 s`/câu) từ 2 giọng đọc **`el_nam`** (`81` file) và **`el_nu`** (`81` file), tương ứng `54` bộ ba đầy đủ (`54` Q / `54` C / `54` R).
   * Kiểm tra toàn vẹn & sửa lỗi: Rà soát bằng mô hình ASR tiếng Việt phát hiện và hoán đổi khắc phục chuẩn xác `12` cặp (`24` file) thuộc `el_nu` bị đặt tráo tên, đạt `0/162` file lệch nội dung.
   * Phân tích $F_0$ thực đo trên `162` file: `el_nam` (`C` đuôi `142.1 Hz`, `Q` đuôi `156.6 Hz`, `R` đuôi `170.0 Hz`, Range `170.7 Hz`); `el_nu` (`C` đuôi `237.8 Hz`, `Q` đuôi `262.4 Hz`, `R` trung bình `279.5 Hz`, đuôi `280.5 Hz`).
   * **Căn chỉnh & Rời rạc hóa (`data/processed/prosody_dataset.pt`):** Căn chỉnh `162` file `.TextGrid` (`7,203` khoảng âm vị). Chia theo `triplet_id` gốc không rò rỉ: **`Train`: `1,482` mẫu** (sau 12 phép Data Augmentation) | **`Val`: `24` mẫu gốc** | **`Test`: `24` mẫu gốc**. Từ điển gồm `65` âm vị; phân bố Balanced Duration đạt `3,052–3,247` mẫu mỗi cụm trên cả 15 cụm.

### 4.2. Kết quả Huấn luyện & Đánh giá `ProsodyPredictor` trên Dữ liệu Thật
Huấn luyện `ConversationalProsodyPredictor` trong `25` epochs trên CPU (`874.46 s`, `batch_size=32`, `lr=1e-3`):

| Tập đánh giá (Chia theo Triplet, không rò rỉ) | Loss | $F_0$ MAE (15 cụm) | $F_0$ Exact Acc | $F_0$ Acc ($\pm 1$ cụm) | Duration MAE | Dur Acc ($\pm 1$ cụm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (`24` mẫu gốc, Epoch 15)** | `0.6588` | `1.25` | — | `68.1%` | `2.75` | `35.2%` |
| **Held-out Test (`24` mẫu chưa từng thấy)** | `0.6860` | **`1.265`** | `29.09%` | **`66.36%`** | `2.974` | `35.06%` |

*(Ghi chú đối chiếu: Ở bài kiểm thử kỹ thuật trên dữ liệu quy luật giả lập `synthetic_benchmark` trước đó, mô hình đạt `F0 MAE = 0.37`, `Acc ±1 = 99.2%`. Kết quả `Acc ±1 = 66.36%` trên tập Held-out Test thật phản ánh đúng độ biến thiên tự nhiên của giọng nói đa người nói trên 15 cụm liên tiếp.)*

### 4.3. Kết quả Đánh giá Tổng hợp & Đối chiếu Âm học (`evaluate.py`)
1. **Phân tách ngữ điệu theo vùng câu trên hệ thống tổng hợp (5 câu test $\times$ 4 chế độ = 20 mẫu):**

| Ngữ cảnh Hội thoại | $\Delta F_0$ Vùng đầu (0–40%) | $\Delta F_0$ Vùng đuôi (70–100%) | Ý nghĩa Âm học |
| :--- | :---: | :---: | :--- |
| **❓ Câu hỏi (Question)** | `-0.00 Hz` | **`+33.40 Hz`** | Giữ nguyên đầu câu, nâng mạnh cao độ cuối câu |
| **✅ Câu xác nhận (Confirmation)** | `-0.11 Hz` | **`-23.96 Hz`** | Hạ dốc cao độ phần kết câu, dứt khoát |
| **🔄 Câu nhắc lại (Repetition)** | **`+56.83 Hz`** | `+21.10 Hz` | Đẩy cao độ trọng tâm đầu câu, ngắt nghỉ nhấn mạnh |

* **DSP Mean RTF:** `0.015` (nhanh hơn thời gian thực $> 65$ lần).
* Hình minh họa xuất tự động trong `evaluation/figures/`: `fig1_triplet_f0_profiles.png` và `fig2_predictor_cluster_comparison.png`.

2. **Đối chiếu với Audio Tham chiếu Tập Held-out Test (`evaluate.py --mode reference_compare`):**
   * Đối chiếu `19` cặp file hoàn chỉnh giữa giọng tổng hợp hệ thống và giọng tham chiếu ElevenLabs (`reference_compare_results.json`, bỏ qua 5 câu do lỗi kết nối TTS engine tạm thời):
     * **Mean Raw $F_0$ RMSE:** `44.82 Hz` *(bao gồm độ lệch âm vực tự nhiên giữa giọng gốc Edge TTS và giọng ElevenLabs)*
     * **Mean Contour RMSE (sau căn chỉnh trung bình người nói):** **`3.35` semitones**
     * **Mean GPE ($>20\%$):** `34.41%` | **Mean VDE:** `22.49%`

3. **Khảo sát Chủ quan Người nghe (`evaluate.py --mode survey`):** *(Chờ thu thập phiếu đánh giá)*
   * Điểm tự nhiên MOS (thang 1–5) & Ma trận nhầm lẫn phân loại 3 loại câu sẽ được xuất tự động qua `python evaluate.py --mode survey --survey_csv ./evaluation/survey_listening_sheet.csv` sau khi người nghe hoàn thành bảng chấm điểm.

---

## CHƯƠNG 5. KẾT LUẬN & HƯỚNG PHÁT TRIỂN

### 5.1. Kết luận
Hệ thống đã hoàn thiện từ khâu xây dựng tập dữ liệu đa người nói (`162` câu đã kiểm định bằng ASR và khóa manifest), căn chỉnh thời gian âm vị bằng Wav2Vec2 CTC, rời rạc hóa 15 cụm $F_0$/Duration chống rò rỉ dữ liệu, huấn luyện thành công mạng PyTorch `ConversationalProsodyPredictor` bằng Ordinal Regression Loss (`F0 Acc ±1 = 66.36%` trên tập Held-out Test), cho đến ứng dụng Web Demo/API sẵn sàng triển khai Vercel.

### 5.2. Hướng phát triển
* Thu thập đủ phản hồi khảo sát người nghe trên `evaluation/survey_listening_sheet.csv` để hoàn thiện bảng MOS & Confusion Matrix.
* Tích hợp trực tiếp chuỗi nhãn $F_0$/Duration từ `ProsodyPredictor` làm đầu vào điều khiển cho Acoustic Model FastSpeech 2 + HiFi-GAN tiếng Việt (hoặc điều biến DSP trực tiếp theo dãy cụm dự đoán).


# BÁO CÁO ĐỒ ÁN CUỐI KỲ MÔN XỬ LÝ ÂM THANH VÀ TIẾNG NÓI

**Đề tài:** Tổng hợp Tiếng nói Hội thoại Tiếng Việt trong Ngữ cảnh Phân biệt **Câu hỏi (Question)**, **Câu xác nhận (Confirmation)** và **Câu nhắc lại (Repetition)**  
*(Conversational Vietnamese Text-to-Speech: Contextual Disambiguation of Questions, Confirmations, and Repetitions)*

---

## GIỚI THIỆU / MỞ ĐẦU

Trong kỷ nguyên trợ lý ảo và tác tử hội thoại (Conversational AI), chất lượng của một hệ thống Tổng hợp Tiếng nói (Text-to-Speech — TTS) không còn dừng lại ở mức đọc rõ chữ hay phát âm đúng chính tả, mà đòi hỏi khả năng truyền đạt **ý định giao tiếp (Dialogue Act)** và **ngữ điệu hội thoại tự nhiên (Conversational Prosody)**.

Cùng một nội dung văn bản tiếng Việt như *"Chiều nay nhóm mình họp lúc năm giờ"*, khi đặt vào các tình huống hội thoại khác nhau sẽ mang sắc thái hoàn toàn khác biệt:
- **Câu hỏi (Question):** Hỏi lại để kiểm chứng thông tin (*"Họp lúc 5 giờ hả?"*).
- **Câu xác nhận (Confirmation):** Khẳng định chắc chắn thông tin (*"Đúng rồi, họp lúc 5 giờ nhé."*).
- **Câu nhắc lại (Repetition / Echo):** Nhấn mạnh cụm từ khóa trọng tâm để nhắc lại hoặc bày tỏ ngạc nhiên.

Báo cáo này trình bày toàn bộ quá trình nghiên cứu, thiết kế, cài đặt và thử nghiệm một hệ thống **Conversational Vietnamese TTS** hoàn chỉnh, kết hợp giữa mô hình học sâu dự đoán ngữ điệu rời rạc (**Prosody Predictor** theo định hướng Samsung AI) và bộ điều biến ngữ điệu miền thời gian **Praat TD-PSOLA** trên nền giọng chuẩn Bắc **VieNeu-TTS v3 Turbo**, đi kèm giao diện Web Demo tương tác và quy trình đánh giá khách quan lẫn chủ quan.

---

## CHƯƠNG 1. CƠ SỞ LÝ THUYẾT

### 1.1. Đặt vấn đề: Tại sao thực hiện đề tài?

1. **Hạn chế của TTS đọc tin tức (Neutral/Broadcast TTS) & Ánh xạ nhiều–nhiều trong hội thoại:** Các hệ thống TTS phổ thông thường tối ưu cho văn bản đọc tin tức nên tạo ra đường cong cao độ ($F_0$) và nhịp điệu trung bình. Theo Huang, Acero & Hon (*Spoken Language Processing*, Mục 14.3.7 tr. 695 & Mục 17.2.2 tr. 843–844), mối quan hệ giữa hình thức câu chữ (*linguistic form*) và hành vi giao tiếp (*Dialog/Speech Act*) là **ánh xạ nhiều–nhiều (many-to-many mapping)**: cùng một câu chữ có thể đảm nhiệm chức năng hỏi kiểm chứng, xác nhận hay nhắc lại trong tiến trình **Grounding** (thiết lập nền hiểu chung giữa các bên hội thoại). Nếu TTS thiếu ngữ điệu giao tiếp (*Communicative Prosody*, Mục 17.1.3 tr. 840), giọng đọc sẽ trở nên đơn điệu và dễ gây hiểu nhầm ý định giao tiếp.
2. **Thách thức đặc thù của tiếng Việt (Ngôn ngữ thanh điệu):** Khác với tiếng Anh, mỗi âm tiết tiếng Việt mang sẵn 1 trong **6 thanh điệu** (*ngang, huyền, sắc, hỏi, ngã, nặng*) quyết định hình dạng đường cong $F_0$ nội tại. Nếu thay đổi cao độ thô bạo hoặc cắt ghép sai ranh giới âm tiết sẽ làm biến dạng thanh điệu (ví dụ chữ *"giờ"* thanh huyền bị kéo thành *"giớ"* thanh sắc) hoặc gây méo tiếng.
3. **Nhu cầu trực quan hóa và kiểm soát được ngữ điệu:** Người dùng và nhà nghiên cứu cần một công cụ vừa cho phép **so sánh trực tiếp** cùng một câu ở các ngữ cảnh hội thoại khác nhau, vừa cho phép **kiểm soát** trực quan các tham số âm học (cao độ, tốc độ, biên độ ngữ điệu).

### 1.2. Các kiến thức và công trình nền tảng áp dụng

Đề tài tổng hợp các kiến thức cốt lõi của môn **Xử lý Âm thanh và Tiếng nói** cùng 3 công trình nghiên cứu nền tảng:

1. **Phân tích tín hiệu tiếng nói & trích xuất đặc trưng âm học:**
   - **Tần số cơ bản ($F_0$) bằng thuật toán pYIN** (`librosa.pyin`): ước lượng đường cong cao độ và mặt nạ hữu thanh/vô thanh (Voiced/Unvoiced).
   - **Năng lượng ngắn hạn RMS (Root Mean Square Energy):** dò cực tiểu năng lượng (*RMS valley*) để xác định ranh giới tự nhiên giữa các âm tiết/cụm từ (*Acoustic Boundary Snapping*), tránh cắt ngang nguyên âm.
   - **Phổ Mel-Spectrogram & chuẩn hóa mức biên độ (`-3 dBFS`).**
2. **Biến đổi ngữ điệu miền thời gian TD-PSOLA (Time-Domain Pitch-Synchronous Overlap-Add):**
   - Theo *Spoken Language Processing* (Mục 16.4.2, tr. 802), các phương pháp OLA/SOLA chỉ thay đổi được trường độ mà không chỉnh được cao độ, trong khi **PSOLA** đặt cửa sổ Hanning đồng bộ theo đúng chu kỳ xung thanh quản (*pitch epochs*) giúp biến đổi đồng thời **cao độ và thời lượng** mà vẫn bảo toàn cấu trúc phổ/formant.
   - Bên cạnh đó, Mục 16.4.10 (tr. 812, Hình 16.15) chỉ rõ hiện tượng **lệch pha (Phase mismatches)** khi ghép nối các đoạn sóng cắt rời khác pha. Áp dụng **Praat TD-PSOLA** (`Manipulation` → `PitchTier` & `DurationTier` → `Overlap-Add`) trong một lượt liên tục giúp loại bỏ hoàn toàn hiện tượng *nhòe/loãng âm cuối câu* gặp phải ở STFT Phase Vocoder.
3. **Ngữ điệu ký hiệu học (Symbolic Prosody), Nhấn trọng âm & Rời rạc hóa ngữ điệu (Huang et al., Ch. 15; Ellinas et al., Samsung AI — `Paper.pdf`):**
   - Trong kiến trúc sinh ngữ điệu cổ điển (*Spoken Language Processing*, Mục 15.2 & Mục 15.4.6 tr. 747 về hệ thống ký hiệu ToBI/PROSPA), ngữ điệu được biểu diễn qua tầng ký hiệu rời rạc (xu hướng toàn câu, trọng âm từ, hình dáng đuôi câu) trước khi sinh đường cong $F_0$ liên tục; đồng thời cơ chế nhấn mạnh (*Emphasis*, Mục 15.7 tr. 771) dựa trên sự tương phản giữa nâng cao độ/trường độ vùng trọng tâm và giảm nhấn vùng xung quanh.
   - Kế thừa định hướng Samsung AI (`Paper.pdf`), đồ án tự động hóa tầng *Symbolic Prosody* bằng cách trích xuất $\log F_0$ trung bình ở cấp độ âm vị từ `.TextGrid`, chuẩn hóa **Z-score theo từng người nói** ($z_i = \frac{\log F_{0,i} - \mu_{\text{spk}}}{\sigma_{\text{spk}}}$), phân cụm **$K$-Means thành 15 cụm $F_0$** (`1..15`) và **Balanced Clustering** theo từng âm vị thành **15 cụm Duration** (`1..15`).
   - Áp dụng **Data Augmentation** (Pitch Shift $\pm 2, \pm 4, \pm 6$ semitones; Tempo Scaling $0.7\times \dots 1.3\times$) chỉ trên tập huấn luyện để lấp đầy các cụm biên, và huấn luyện **Prosody Predictor** (2 nhánh 2-layer Bi-LSTM `128`-dim) bằng **Ordinal Regression Loss** (14 ngưỡng Sigmoid) bảo toàn thứ tự tự nhiên `1 < 2 < ... < 15`.
4. **Điều khiển ngữ điệu trực quan & phân tách đặc trưng (Raitio et al., Apple — `2009.06775v1.pdf`; Zhou et al., NUS/SUTD — `1-s2.0-S0167639321001308-main.pdf`):**
   - Tách biệt 3 yếu tố: *Nội dung ngôn ngữ (Phoneme + Tone Embedding)*, *Danh tính người nói (Speaker Embedding)* và *Ngữ cảnh hội thoại (Dialogue Act Embedding)*; đồng thời cho phép người dùng điều chỉnh trực tiếp Pitch, Speaking Rate và Pitch Range.
5. **Căn chỉnh thời gian âm vị bằng CTC Forced Alignment:**
   - Sử dụng mô hình âm học tiếng Việt `nguyenvulebinh/wav2vec2-base-vietnamese-250h` kết hợp giải mã Viterbi CTC để sinh file `.TextGrid` 2 tầng (`words`, `phones`) mà không phụ thuộc cài đặt phức tạp của MFA/Conda.

---

## CHƯƠNG 2. GIẢI PHÁP ĐỀ XUẤT

### 2.1. Tổng quan giải pháp lai ghép (Hybrid Neural + TD-PSOLA Architecture)

Do hạn chế về quy mô tập dữ liệu hội thoại tiếng Việt tự thu thập (`162` câu đa người nói), việc huấn luyện một mô hình Acoustic Model + Vocoder đầu-cuối từ đầu sẽ không đạt chất lượng âm thanh tự nhiên. Do đó, nhóm đề xuất **kiến trúc lai ghép 2 nhánh song song**:

1. **Nhánh Học sâu Phân tích & Dự đoán Ngữ điệu (Neural Prosody Branch):**
   - Chuyển văn bản tiếng Việt sang chuỗi âm vị + 6 thanh điệu (`vietnamese_g2p.py`).
   - Đưa vào mạng PyTorch `ConversationalProsodyPredictor` đã huấn luyện trên dữ liệu hội thoại thật (`162` câu sau căn chỉnh CTC + tăng cường tập train) để dự đoán chuỗi 15 cụm $F_0$ và 15 cụm Duration cho từng âm vị theo ngữ cảnh `question` / `confirmation` / `repetition`.
2. **Nhánh Tổng hợp & Điều biến Ngữ điệu Thực thi (Synthesis & TD-PSOLA Branch):**
   - Sinh giọng nền tự nhiên chất lượng cao từ **VieNeu-TTS v3 Turbo** (`48 kHz` ONNX chạy local trên CPU cho các giọng chuẩn Bắc như *Hải Đăng, Phạm Tuyên, Quốc Tuấn, Minh Đức, Ngọc Huyền, Trúc Ly*), kèm hỗ trợ `gTTS` (Nữ Bắc) và `Edge-TTS` (Nam/Nữ miền Nam để đối chiếu vùng miền).
   - Xác định ranh giới cụm từ theo cực tiểu năng lượng RMS (`find_acoustic_split_point`), sau đó áp dụng **một lượt Praat TD-PSOLA duy nhất** với đường cong cao độ nội suy cosine mượt (`_cosine_ease`) đặc thù cho từng ngữ cảnh:
     - **Câu hỏi (`question`):** Giữ ổn định phần đầu, nâng cao độ mượt theo đường cong cosine lên `+2.6 st` ở `30%` cuối câu, giãn nhẹ `1.05x` trong vùng hữu thanh cuối (chừa `45 ms` đệm cuối không giãn để tránh loãng âm).
     - **Câu xác nhận (`confirmation`):** Hạ dốc cao độ mượt `-2.0 st` ở `28%` cuối câu, nén nhẹ `0.95x` tạo kết thúc dứt khoát.
     - **Câu nhắc lại (`repetition`):** Đẩy cao độ cụm trọng tâm `40%` đầu câu lên `+2.6 st` (giãn nhẹ `1.06x`), chèn khoảng nghỉ vi mô `65 ms` tại ranh giới RMS, nửa sau duy trì `+1.0 st`.

### 2.2. Sơ đồ khối tổng thể giải pháp

```mermaid
flowchart LR
    Text["Văn bản Tiếng Việt"] --> G2P["Vietnamese G2P + 6 Thanh điệu"]
    G2P --> Enc["PhonemeTextEncoder"]
    Act["Dialogue Act Emb (64d)"] --> PP["Prosody Predictor (2x Bi-LSTM 128d)"]
    Spk["Speaker Emb (64d)"] --> PP
    Enc --> PP
    PP --> Ord["Ordinal Regression Head (14 ngưỡng -> 1..15)"]

    Text --> BaseTTS["VieNeu-TTS / gTTS / Edge-TTS"]
    BaseTTS --> RMS["Acoustic Boundary Snapping (RMS Valley)"]
    RMS --> DSP["Praat TD-PSOLA Prosody Transformation"]
    DSP --> Out["WAV Output + F0 Contour + Mel-Spectrogram"]
```

---

## CHƯƠNG 3. PHÂN TÍCH, THIẾT KẾ HỆ THỐNG VÀ THỬ NGHIỆM

### 3.1. Xác định Tác nhân (Actors) và User Stories

Hệ thống phục vụ **3 nhóm tác nhân chính**:
1. **Người dùng cuối (`End User` — Giảng viên / Người trải nghiệm demo):** Sử dụng giao diện Web (`http://127.0.0.1:8000`) hoặc Gradio (`http://127.0.0.1:7860`) để tổng hợp, nghe thử và so sánh ngữ điệu.
2. **Kỹ sư ML / Nhóm phát triển (`ML Engineer`):** Vận hành pipeline xử lý dữ liệu, căn chỉnh CTC, huấn luyện `ProsodyPredictor` và chạy đánh giá định lượng.
3. **Người tham gia khảo sát (`Evaluator / Listener`):** Nghe mù bộ mẫu âm thanh (`Blind Listening Test`) để chấm độ phân biệt ngữ cảnh và điểm tự nhiên MOS.

#### Danh sách User Stories (theo mẫu `As a <actor>, I want to <action> so that <constraints>`)

| Mã | User Story (Chuẩn mẫu) | Mục tiêu & Ràng buộc (Tiếng Việt) |
| :--- | :--- | :--- |
| **US-01** | As an **End User**, I want to **enter a Vietnamese sentence and auto-detect its dialogue act** so that **the system suggests whether it is a Question, Confirmation, or Repetition within 200 ms without manual tagging**. | Nhập câu tiếng Việt và tự nhận diện ngữ cảnh câu để hệ thống gợi ý nhanh (Hỏi / Xác nhận / Nhắc lại) mà không cần chọn thủ công. |
| **US-02** | As an **End User**, I want to **synthesize speech by selecting a dialogue act and a Northern/Southern voice** so that **the generated audio preserves Vietnamese tones without tail distortion and plays directly in the browser**. | Chọn ngữ cảnh và giọng đọc (ưu tiên chuẩn Bắc `VieNeu-TTS`) để sinh âm thanh rõ chữ, giữ đúng thanh điệu và không bị loãng âm cuối câu. |
| **US-03** | As an **End User**, I want to **adjust pitch shift, speaking rate, and pitch accent range via sliders** so that **I can fine-tune prosody expressiveness in a single TD-PSOLA pass without audio artifacts**. | Điều chỉnh cao độ, tốc độ và cường độ ngữ điệu bằng thanh trượt mà vẫn xử lý gọn trong 1 lượt TD-PSOLA, không gây méo tiếng. |
| **US-04** | As an **End User**, I want to **compare Neutral, Question, Confirmation, and Repetition side-by-side on the exact same text** so that **I can visually verify F0 contour separation on one overlaid chart and listen to all 4 variants**. | Đối chiếu cùng 1 câu văn bản ở 4 chế độ trên 1 biểu đồ F0 chồng nhau và nghe trực tiếp từng phiên bản. |
| **US-05** | As an **End User**, I want to **inspect the predicted 15-cluster F0/Duration tokens and download the WAV file** so that **I can verify the neural ProsodyPredictor output and save samples for slides/reports**. | Xem chuỗi nhãn cụm `1..15` từ mạng PyTorch `ProsodyPredictor` và tải file WAV về máy. |
| **US-06** | As an **End User**, I want to **check API health status and configure the Backend URL dynamically** so that **the static HTML frontend works seamlessly both locally (port 8000) and when deployed on Vercel**. | Kiểm tra kết nối Backend và thay đổi địa chỉ API linh hoạt giữa chạy cục bộ và deploy Vercel. |
| **US-07** | As an **ML Engineer**, I want to **preprocess recordings, verify 1-to-1 SHA-256 manifests, and run Vietnamese CTC forced alignment** so that **all 162 audio files have verified transcripts and phoneme-level TextGrids without manual annotation**. | Chuẩn hóa audio, kiểm định toàn vẹn manifest và căn chỉnh âm vị tự động cho toàn bộ 162 file mà không cần gán nhãn tay. |
| **US-08** | As an **ML Engineer**, I want to **discretize F0/Duration into 15 clusters and train the ProsodyPredictor with triplet-level splitting** so that **augmented copies never leak across train/val/test splits**. | Rời rạc hóa 15 cụm và huấn luyện mô hình theo nhóm `triplet_id` nhằm chống rò rỉ dữ liệu tuyệt đối. |
| **US-09** | As an **Evaluator**, I want to **listen to shuffled, anonymized audio samples (`SAMPLE_01..15.wav`) and rate perceived act + MOS (1–5)** so that **subjective evaluation is unbiased and automatically compiled into a Confusion Matrix and 95% CI MOS chart**. | Nghe mù các file đã đổi tên ngẫu nhiên để đánh giá khách quan, tự động ghép đáp án và sinh biểu đồ báo cáo. |

---

### 3.2. Biểu đồ Use Case và Đặc tả Use Case cốt lõi

```mermaid
flowchart LR
    EU["Người dùng cuối (End User)"]
    ML["Kỹ sư ML (ML Engineer)"]
    EV["Người khảo sát (Evaluator)"]

    subgraph WebApp["Hệ thống Web Demo & REST API (FastAPI + Frontend)"]
        UC1["UC-01: Nhận diện loại câu tự động"]
        UC2["UC-02: Tổng hợp & Phân tích chi tiết"]
        UC3["UC-03: So sánh Bộ ba Ngữ điệu (Triplet)"]
        UC4["UC-04: Tải WAV & Cấu hình API"]
    end

    subgraph Pipeline["Pipeline Huấn luyện & Đánh giá (Offline)"]
        UC5["UC-05: Tiền xử lý, Manifest & CTC Alignment"]
        UC6["UC-06: Rời rạc hóa 15 cụm & Huấn luyện ProsodyPredictor"]
        UC7["UC-07: Đánh giá Khách quan (Objective Eval)"]
        UC8["UC-08: Khảo sát Nghe mù (Blind MOS & Confusion Matrix)"]
    end

    EU --> UC1
    EU --> UC2
    EU --> UC3
    EU --> UC4

    ML --> UC5
    ML --> UC6
    ML --> UC7
    ML --> UC8
    EV --> UC8
```

#### Đặc tả chi tiết 2 Use Case trung tâm của Web Demo

**1. UC-02: Tổng hợp Tiếng nói & Phân tích Chi tiết (`POST /api/v1/tts`)**
- **Tác nhân:** Người dùng cuối.
- **Tiền điều kiện:** Backend `api_server.py` đang hoạt động và checkpoint `checkpoints/prosody_predictor_best.pt` sẵn sàng.
- **Luồng chính:**
  1. Người dùng nhập câu tiếng Việt, chọn ngữ cảnh (`neutral` / `question` / `confirmation` / `repetition`), chọn giọng đọc (mặc định `Nam Hải Đăng - Chuẩn Bắc`) và tùy chọn thanh trượt (Pitch, Speed, Pitch Range).
  2. Frontend gửi yêu cầu JSON tới `POST /api/v1/tts`.
  3. Backend gọi `fetch_base_tts_audio` (lấy từ cache `_BASE_TTS_CACHE` nếu trùng câu & giọng, hoặc tổng hợp qua `VieNeu-TTS` / `gTTS` / `Edge-TTS`).
  4. Backend gọi Praat TD-PSOLA 1 lượt theo chế độ `prosody_mode` (`apply_prosody_transformation` cho `rule_based` — mặc định trên Web Frontend — hoặc `apply_predictor_driven_td_psola` cho `predictor_driven` nối trực tiếp 15 cụm F0/Duration từ `ProsodyPredictor` vào `PitchTier`/`DurationTier`), trích xuất chỉ số âm học (`extract_f0_and_metrics`), và trả kèm `effective_prosody_mode` cùng kết quả `predict_neural_prosody`.
  5. Backend lưu file WAV vào `demo_outputs/`, mã hóa Base64 và trả JSON gồm audio + đường cong `f0_contour` + chuỗi 15 cụm.
  6. Frontend phát âm thanh, vẽ Waveform (HTML5 Canvas), vẽ đường cong $F_0$ (Chart.js) và hiển thị các thẻ cụm `1..15`.
- **Luồng ngoại lệ:** Nếu câu trống → báo lỗi validation `422`; nếu engine TTS online (`gTTS`/`Edge-TTS`) lỗi mạng sau khi retry → trả mã `502` và thông báo rõ trên Toast.

**2. UC-03: So sánh Bộ ba Ngữ điệu (`POST /api/v1/tts-triplet`)**
- **Tác nhân:** Người dùng cuối.
- **Luồng chính:**
  1. Người dùng nhập 1 câu trung tính, chọn giọng đọc và cường độ ngữ điệu.
  2. Backend gọi `fetch_base_tts_audio` **đúng 1 lần** để lấy giọng gốc trung tính, sau đó áp dụng tuần tự 4 chế độ `neutral`, `question`, `confirmation`, `repetition` qua `Praat TD-PSOLA`.
  3. Backend tính độ lệch $\Delta F_0$ vùng đầu (`delta_head_hz`) và vùng đuôi (`delta_tail_hz`) so với `neutral`, trả về cả 4 file audio và 4 đường cong $F_0$.
  4. Frontend hiển thị 4 trình phát âm thanh độc lập, bảng so sánh số liệu và 1 đồ thị vẽ chồng 4 đường cong $F_0$.

---

### 3.3. Thiết kế Kiến trúc 3 Tầng & Biểu đồ Tuần tự (Sequence Diagram)

Hệ thống được tổ chức theo **kiến trúc 3 tầng tách biệt** (đảm bảo khả năng triển khai tách Frontend lên Vercel và Backend độc lập):
- **Tầng Trình diễn (Presentation Layer):** [frontend/index.html](file:///D:/Year4/XLAT/Project/frontend/index.html), [frontend/app.js](file:///D:/Year4/XLAT/Project/frontend/app.js), [frontend/styles.css](file:///D:/Year4/XLAT/Project/frontend/styles.css) (HTML5 Audio, Canvas Waveform, Chart.js, đồng bộ danh sách giọng động từ `/health`) và giao diện Gradio dự phòng trong [app_demo.py](file:///D:/Year4/XLAT/Project/app_demo.py).
- **Tầng Dịch vụ & Điều phối (Application / API Layer):** [api_server.py](file:///D:/Year4/XLAT/Project/api_server.py) xây dựng bằng FastAPI + Pydantic validation + CORS middleware + StaticFiles serving.
- **Tầng Lõi AI & Xử lý Tín hiệu (AI & DSP Core Layer):**
  - *Base TTS Engine:* `VieNeu-TTS v3 Turbo` (`onnxruntime`, 48 kHz, singleton + `threading.RLock`), `gTTS`, `edge-tts`, kèm bộ đệm `_BASE_TTS_CACHE` (tối đa 32 mục).
  - *DSP Prosody Engine:* `trim_and_pad_audio`, `find_acoustic_split_point` (RMS valley), `_apply_td_psola` (`praat-parselmouth`), `extract_f0_and_metrics` (`librosa.pyin`).
  - *Neural Prosody Predictor:* `vietnamese_g2p.py` + `prosody_predictor.py` (`ConversationalProsodyPredictor` tải từ `checkpoints/prosody_predictor_best.pt`).

#### Biểu đồ tuần tự cho luồng tổng hợp tiếng nói (`POST /api/v1/tts`)

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant UI as Web Frontend (app.js)
    participant API as FastAPI (api_server.py)
    participant TTS as Base TTS (VieNeu/gTTS/Edge)
    participant DSP as Praat TD-PSOLA & pYIN
    participant NN as PyTorch ProsodyPredictor

    User->>UI: Nhập câu, chọn ngữ cảnh & giọng đọc
    UI->>API: POST /api/v1/tts (JSON request)
    API->>TTS: fetch_base_tts_audio(text, voice_id)
    TTS-->>API: Waveform gốc y_raw (22.05 kHz)
    API->>DSP: TD-PSOLA 1-pass (rule_based hoặc predictor_driven)
    DSP-->>API: Waveform y_out + split_times
    API->>DSP: extract_f0_and_metrics(y_out)
    DSP-->>API: F0 contour, Head/Tail F0, 8 acoustic tokens
    API->>NN: predict_neural_prosody(text, act)
    NN-->>API: Phonemes + 15-cluster F0 & Duration tokens
    API-->>UI: 200 OK (audio_base64, metrics, f0_contour, tokens)
    UI-->>User: Phát Audio + Vẽ Waveform & F0 Chart + Hiện nhãn cụm
```

---

### 3.4. Thiết kế Giao diện REST API và Cấu trúc Dữ liệu

#### Bảng đặc tả REST API ([api_server.py](file:///D:/Year4/XLAT/Project/api_server.py))

| Endpoint | Phương thức | Đầu vào chính | Đầu ra chính |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | — | Trang Web UI tĩnh (`frontend/index.html`) |
| `/health` | `GET` | — | Trạng thái server, `neural_prosody_predictor_loaded`, danh sách `available_voices` (`id: 0..8`) |
| `/api/v1/classify-sentence` | `POST` | `{ "text": "..." }` | `sentence_type` (`question`/`confirmation`/`repetition`/`neutral`) + giải thích |
| `/api/v1/tts` | `POST` | `text`, `sentence_type`, `speaker_id (0..8)`, `prosody_mode (rule_based / predictor_driven)`, `speed`, `pitch_shift`, `pitch_range`, `return_base64` | `duration_sec`, `rtf`, `prosody_mode`, `effective_prosody_mode`, `acoustic_metrics`, `f0_contour`, `neural_prosody_prediction`, `wav_filename`, `audio_base64` |
| `/api/v1/tts-triplet` | `POST` | `text`, `speaker_id`, `speed`, `pitch_range`, `return_base64` | Dict `variants` chứa đủ 4 chế độ (`neutral`, `question`, `confirmation`, `repetition`) kèm `delta_head_hz`, `delta_tail_hz` |
| `/api/v1/audio/{filename}` | `GET` | `filename` | File nhị phân `audio/wav` để tải xuống |

#### Thiết kế danh sách giọng đọc tích hợp (`VOICE_MAP` trong [app_demo.py](file:///D:/Year4/XLAT/Project/app_demo.py))
- **4 giọng Nam chuẩn Bắc (`VieNeu-TTS`):** `0: Hải Đăng ⭐`, `1: Phạm Tuyên`, `2: Quốc Tuấn`, `3: Minh Đức (Tin tức)`.
- **3 giọng Nữ chuẩn Bắc:** `4: Ngọc Huyền ⭐ (VieNeu-TTS)`, `5: Trúc Ly (VieNeu-TTS)`, `6: Google TTS (gtts:vi)`.
- **2 giọng Miền Nam (đối chiếu vùng miền):** `7: Nam Minh (vi-VN-NamMinhNeural)`, `8: Hoài My (vi-VN-HoaiMyNeural)`.

#### Cấu trúc dữ liệu cốt lõi
- `data/dataset_manifest.csv` & `.json`: Khóa phiên bản `162` mẫu WAV bằng mã băm SHA-256, lưu `sentence_id`, `triplet_id`, `speaker_id`, `type`, `text`, `duration_sec`, `split` (`train`/`val`/`test`).
- `data/textgrids/*.TextGrid`: `162` tệp căn chỉnh 2 tier (`words`, `phones`) tổng cộng `7,203` khoảng âm vị.
- `data/processed/prosody_dataset.pt`: Gói PyTorch chứa từ điển `ph2id` (`65` âm vị), `spk2id` (`2` người nói), và danh sách mẫu đã gắn nhãn `f0_labels (1..15)` + `dur_labels (1..15)` cùng `clustering_artifacts.pkl`.

---

### 3.5. Thử nghiệm: Kiểm thử Chức năng (Functional & Integration Testing)

Hệ thống đã được kiểm thử tự động qua `FastAPI TestClient`, kiểm thử trực tiếp bằng HTTP (`curl`/`requests`) trên server sống cổng `8000` và kiểm thử nghe trực tiếp trên trình duyệt:

| Mã TC | Kịch bản kiểm thử | Đầu vào / Thao tác | Kết quả kỳ vọng | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-01** | Khởi động Web UI & Health check | `GET /`, `GET /health` | `200 OK`, nạp đủ `9` giọng và `ProsodyPredictor` | `200 OK`, `neural_prosody_predictor_loaded: true`, đủ `9` giọng | **Đạt** |
| **TC-02** | Tổng hợp giọng Nam chuẩn Bắc (`VieNeu-TTS`) | `POST /api/v1/tts` (`sid=0` Hải Đăng, `sid=1` Phạm Tuyên) | `200 OK`, đúng âm sắc Bắc, F0 nam tự nhiên | `sid=0` (`mean_f0=170.94 Hz`), `sid=1` (`mean_f0=101.78 Hz`) | **Đạt** |
| **TC-03** | Tổng hợp giọng Nữ Bắc & Miền Nam | `POST /api/v1/tts` (`sid=4` Ngọc Huyền, `sid=6` gTTS, `sid=7` Nam Minh) | `200 OK`, phân biệt rõ giới tính & vùng miền | `sid=4` (`242.67 Hz`), `sid=6` (`224.71 Hz`), `sid=7` (`141.49 Hz`) | **Đạt** |
| **TC-04** | So sánh Bộ ba Ngữ điệu (TD-PSOLA) | `POST /api/v1/tts-triplet` (`sid=0`, `"Hôm nay bạn đi học về rồi à"`) | Tách rõ F0 4 chế độ, hết loãng âm cuối câu | `neutral` đuôi `119.95 Hz`; `question` `+12.26 Hz`; `confirmation` `-6.81 Hz`; `repetition` đầu `253.44 Hz` | **Đạt** |
| **TC-05** | Điều khiển thanh trượt Pitch/Speed/Range | `POST /api/v1/tts` (`sid=4`, `pitch_shift=+1.0`, `speed=1.1`, `pitch_range=1.1`) | Xử lý trong 1 lượt TD-PSOLA, không lỗi clipping | `200 OK`, `dur=0.783 s`, `tail_f0=222.26 Hz` | **Đạt** |
| **TC-06** | An toàn đa luồng khi gọi đồng thời `VieNeu-TTS` | Gọi liên tiếp nhiều request với `_VIENEU_LOCK` (`threading.RLock`) | Không deadlock, tái sử dụng singleton ONNX | Đã phát hiện & khắc phục deadlock `Lock` → `RLock`, vượt qua toàn bộ test liên tiếp | **Đạt** |
| **TC-07** | Tạo & gộp bộ khảo sát nghe mù | `prepare_blind_survey.py --mode create` | Sinh `15` file `SAMPLE_01..15.wav` + phiếu không lộ nhãn + đáp án riêng | Sinh đủ 15 file, mở Excel không lỗi font tiếng Việt | **Đạt** |
| **TC-08** | Phân tích khảo sát MOS & Confusion Matrix | `evaluate.py --mode survey` trên `survey_listening_sheet.csv` | Tự động xuất `fig3_confusion_matrix_mos.png` | Xuất biểu đồ sắc nét, không đè chữ (`15/15` câu hợp lệ) | **Đạt** |

---

### 3.6. Thử nghiệm: Thực nghiệm Định lượng (Glass-box / Objective Evaluation)

Theo khung đánh giá hệ thống TTS trong *Spoken Language Processing* (Mục 15.8 tr. 771–772 & Mục 16.6 tr. 817), đánh giá định lượng ở mức mô-đun (**Glass-box Evaluation**) cho phép đo tách biệt hiệu năng của bộ dự đoán ngữ điệu `ProsodyPredictor` và chất lượng biến đổi âm học TD-PSOLA.

#### 1. Bộ dữ liệu & Kết quả huấn luyện `ConversationalProsodyPredictor`
- **Tập âm thanh đa người nói (`data/wavs_clean/`):** `162` file WAV (`7.87` phút, trung bình `2.91 s`/câu) từ 2 giọng `el_nam` (`81` file) và `el_nu` (`81` file), tương ứng `54` bộ ba (`54` Q / `54` C / `54` R). Rà soát ASR tiếng Việt khắc phục `12` cặp (`24` file) đặt nhầm tên → `0/162` lỗi nội dung.
- **Chia tập không rò rỉ theo `triplet_id` gốc:** `Train = 1,482` mẫu (sau 12 phép Data Augmentation) | `Val = 24` mẫu gốc | `Test = 24` mẫu gốc.
- **Kết quả huấn luyện (`25` epochs trên CPU, `874.46 s`, `batch_size=32`, `lr=1e-3`):**

| Tập đánh giá (Chia theo Triplet, không rò rỉ) | Loss | $F_0$ MAE (15 cụm) | $F_0$ Exact Acc | $F_0$ Acc ($\pm 1$ cụm) | Duration MAE | Dur Acc ($\pm 1$ cụm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (`24` mẫu gốc, Epoch 15)** | `0.6588` | `1.25` | — | `68.1%` | `2.75` | `35.2%` |
| **Held-out Test (`24` mẫu chưa từng thấy)** | `0.6860` | **`1.265`** | `29.09%` | **`66.36%`** | `2.974` | `35.06%` |

*(Ghi chú: Ở bài kiểm thử kỹ thuật trên dữ liệu quy luật giả lập `synthetic_benchmark`, mô hình đạt `F0 MAE = 0.37`, `Acc ±1 = 99.2%`. Trên tập Held-out Test thật, kết quả `F0 Acc ±1 = 66.36%` cao hơn rõ rệt so với `Duration Acc ±1 = 35.06%`; theo thực nghiệm kinh điển trong Huang et al. Mục 15.8 tr. 772, tổng hợp đường cong cao độ $F_0$ vừa khó hơn vừa có tác động quyết định lớn hơn nhiều tới cảm nhận tự nhiên của người nghe so với trường độ.)*

#### 2. Đánh giá phân tách ngữ điệu theo vùng câu (`evaluate.py --mode triplet_acoustics`)
Thực hiện trên `5` câu kiểm thử (`EVAL_01..EVAL_05`) × `4` chế độ = `20` mẫu với pipeline **VieNeu-TTS (`Hải Đăng`) + Praat TD-PSOLA**:

| Ngữ cảnh Hội thoại | $\Delta F_0$ Vùng đầu (0–40%) | $\Delta F_0$ Vùng đuôi (70–100%) | Ý nghĩa Âm học |
| :--- | :---: | :---: | :--- |
| **❓ Câu hỏi (`question`)** | `-2.62 Hz` | **`+16.81 Hz`** | Nâng cao độ mượt theo đường cong cosine ở cuối câu |
| **✅ Câu xác nhận (`confirmation`)** | `-2.50 Hz` | **`-7.65 Hz`** | Hạ giọng dứt khoát và gọn ở phần kết câu |
| **🔄 Câu nhắc lại (`repetition`)** | **`+26.74 Hz`** | `+9.71 Hz` | Đẩy cao độ trọng tâm đầu câu, ngắt nghỉ vi mô `65 ms` nhấn mạnh |

- **DSP Mean RTF (TD-PSOLA):** `0.0767` (~13× nhanh hơn thời gian thực).
- **Biểu đồ xuất tự động:** `evaluation/figures/fig1_triplet_f0_profiles.png` và `evaluation/figures/fig2_predictor_cluster_comparison.png`.

#### 3. Đối chiếu Audio Tham chiếu Tập Held-out Test (`evaluate.py --mode reference_compare`)
Đối chiếu đầy đủ **`24/24`** cặp file giữa giọng chuẩn Bắc tổng hợp (`Hải Đăng` / `Ngọc Huyền` + `TD-PSOLA`) và giọng tham chiếu ElevenLabs (`evaluation/reference_compare_results.json`):
- **Mean Raw $F_0$ RMSE:** `49.66 Hz` *(bao gồm độ lệch âm vực tự nhiên giữa hai người nói khác nhau)*.
- **Mean Contour RMSE (sau căn chỉnh trung bình người nói):** **`3.31` semitones** *(cải thiện so với `3.35` semitones của bản Phase Vocoder + Edge-TTS cũ dù phủ đủ `24/24` cặp thay vì `19` cặp)*.
- **Mean GPE ($>20\%$):** `37.77%` | **Mean VDE:** **`20.09%`** *(giảm từ `22.49%` xuống `20.09%`, chứng minh TD-PSOLA bảo toàn quyết định hữu thanh/vô thanh tốt hơn Phase Vocoder)*.

---

### 3.7. Thử nghiệm: Đánh giá Chủ quan Người nghe (Black-box / Subjective Evaluation)

Tương ứng với đánh giá hộp đen (**Black-box Evaluation** — đo đồng thời độ rõ chữ *Intelligibility* và độ tự nhiên *Naturalness / MOS*, *Spoken Language Processing*, Mục 16.6 tr. 817–820), hệ thống thiết kế bài kiểm tra đánh giá chủ quan trên `15` mẫu (`EVAL_01..EVAL_05` × 3 ngữ cảnh), đồng thời đóng gói bộ **khảo sát nghe mù (Blind Listening Survey)** gồm `15` file đã xáo trộn & ẩn nhãn (`evaluation/blind_survey/audio/SAMPLE_01..15.wav`) kèm bảng đáp án tách rời (`evaluation/blind_answer_key.csv`) và công cụ gộp tự động (`prepare_blind_survey.py`).

#### Kết quả đánh giá sơ bộ (`evaluation/survey_listening_sheet.csv` — `15` lượt nghe thử nội bộ)

| Ngữ cảnh Hội thoại | Số mẫu | Độ chính xác phân loại | MOS Tự nhiên (1–5) | MOS Độ rõ chữ (1–5) |
| :--- | :---: | :---: | :---: | :---: |
| **❓ Câu hỏi (`question`)** | `5` | `100.0%` (`5/5`) | `4.00 ± 0.00` | `5.00 ± 0.00` |
| **✅ Câu xác nhận (`confirmation`)** | `5` | `100.0%` (`5/5`) | `4.00 ± 0.00` | `5.00 ± 0.00` |
| **🔄 Câu nhắc lại (`repetition`)** | `5` | `100.0%` (`5/5`) | `4.00 ± 0.00` | `4.00 ± 0.00` |
| **Tổng thể (`OVERALL`)** | **`15`** | **`100.0%`** | **`4.00`** | **`4.67`** |

- **Biểu đồ kết quả:** `evaluation/figures/fig3_confusion_matrix_mos.png`.
- **Phân tích hạn chế & mở rộng:** Số liệu trên là kết quả kiểm thử sơ bộ trên 1 người nghe (`N = 1`, nên sai số chuẩn `95% CI = 0.00`). Theo khuyến nghị trong *Spoken Language Processing* (Mục 16.6, tr. 820), đánh giá nghe thử chuẩn cần tối thiểu **5 người nghe độc lập** trở lên để giảm biên sai số (`margin of error`). Nhóm cũng ghi nhận với những câu trần thuật tiếng Việt kết thúc bằng thanh huyền (*"giờ"*, *"rồi"*), hiện tượng giao thoa giữa thanh điệu nội tại và ngữ điệu câu hỏi khiến câu đơn không ngữ cảnh nghe tinh tế hơn câu có tiểu từ nghi vấn; khi thu thập thêm phiếu nghe mù từ nhiều người nghe qua bộ `blind_survey/`, bảng này và hình `fig3` sẽ được cập nhật tự động để có khoảng tin cậy `95% CI` khách quan hơn.

---

## KẾT LUẬN

Đồ án đã hoàn thành toàn bộ quy trình nghiên cứu và xây dựng hệ thống **Tổng hợp Tiếng nói Hội thoại Tiếng Việt phân biệt Câu hỏi, Câu xác nhận và Câu nhắc lại**:
1. Xây dựng và kiểm định toàn vẹn bộ dữ liệu hội thoại tiếng Việt đa người nói (`162` câu WAV, `0/162` lỗi ASR, `162` file `.TextGrid` qua Wav2Vec2 CTC) và pipeline rời rạc hóa 15 cụm chống rò rỉ dữ liệu.
2. Huấn luyện thành công mô hình học sâu PyTorch `ConversationalProsodyPredictor` bằng `OrdinalRegressionLoss` trên dữ liệu thật (`F0 MAE = 1.265`, `Acc ±1 = 66.36%` trên tập Held-out Test).
3. Khắc phục triệt để 2 vấn đề thực tế quan trọng qua quá trình thử nghiệm: thay giọng nền sang **VieNeu-TTS v3 Turbo** chuẩn Bắc và thay STFT Phase Vocoder bằng **Praat TD-PSOLA** giúp hết hẳn hiện tượng loãng/nhòe âm cuối câu (`VDE` giảm từ `22.49%` xuống `20.09%`, `MOS Độ rõ = 4.67/5`).
4. Hoàn thiện ứng dụng Web Demo trực quan (HTML/CSS/JS + FastAPI + Gradio) cùng bộ công cụ đánh giá định lượng và khảo sát nghe mù sẵn sàng mở rộng.

**Hướng phát triển tiếp theo:** Mở rộng quy mô khảo sát nghe mù đa người nghe (`N >= 10`) và tích hợp trực tiếp chuỗi nhãn $F_0$/Duration từ `ProsodyPredictor` vào kiến trúc Acoustic Model đầu-cuối (FastSpeech 2 / VITS tiếng Việt) để tổng hợp ngữ điệu trực tiếp trong không gian đặc trưng âm học.

---

## TÀI LIỆU THAM KHẢO (TLTK)

1. X. Huang, A. Acero, and H.-W. Hon, *"Spoken Language Processing: A Guide to Theory, Algorithm, and System Development"*, Prentice Hall PTR, 2001 (Chapters 14, 15, 16, 17).
2. N. Ellinas, G. Vamvoukakis, K. Markopoulos, A. Chalamandaris, P. Tsiakoulis, and S. Raptis, *"High Quality Streaming Speech Synthesis with Low, Sentence-Length-Independent Latency"* / *Discrete Phoneme-Level Prosody Control with Ordinal Regression*, Samsung AI Research (`Paper.pdf`).
3. T. Raitio, R. Rasipuram, and D. Castellani, *"Controllable Neural Text-to-Speech Synthesis Using Intuitive Prosodic Features"*, Apple Inc., arXiv:2009.06775v1, 2020 (`2009.06775v1.pdf`).
4. K. Zhou, B. Sisman, R. Liu, and H. Li, *"Emotional Voice Conversion: Theory, Databases and ESD"*, Speech Communication, Elsevier, 2022 (`1-s2.0-S0167639321001308-main.pdf`).
5. P. Boersma and D. Weenink, *"Praat: doing phonetics by computer"* & Y. Jadoul et al., *"Introducing Parselmouth: A Python interface to Praat"*, Journal of Phonetics, vol. 71, pp. 1–15, 2018.
6. `pnnbao-ump/VieNeu-TTS-v3-Turbo` — Vietnamese 48 kHz Neural Text-to-Speech ONNX Engine, Hugging Face / PyPI (`vieneu`).
7. `nguyenvulebinh/wav2vec2-base-vietnamese-250h` — Vietnamese Pre-trained Wav2Vec2 Acoustic Model for CTC Forced Alignment, Hugging Face.
8. B. McFee et al., *"librosa: Audio and Music Signal Analysis in Python"*, Proc. SciPy, 2015.

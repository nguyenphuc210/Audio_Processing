# Kế hoạch triển khai tiếp để hoàn thành dự án

Cập nhật: 14/12/2026

## 1. Trạng thái hiện tại

### Đã hoàn thành

- Tạo và tập hợp **162 file MP3** trong `data\raw_wavs`.
- Tiền xử lý thành **162 file WAV mono, 22.05 kHz** trong `data\wavs_clean`; đã kiểm tra đủ file, không rỗng và đúng định dạng.
- Cập nhật `data\metadata_elevenlabs.csv` đủ **162 dòng**. Mỗi giọng (`el_nam`, `el_nu`) có 27 câu cho từng loại `question`, `confirmation`, `repetition`.
- Giữ lại 72 file của đợt mở rộng trong `data\raw_wavs_v4_staging` để đối chiếu.

### Còn thiếu

- MFA (Montreal Forced Aligner) chưa được cài; hiện chưa có thư mục TextGrid hoặc dataset `.pt` được tạo từ audio thật.
- Chưa huấn luyện và đánh giá mô hình trên dữ liệu thật.
- Chưa hoàn tất kiểm thử demo/API và cập nhật kết quả thực nghiệm cuối cùng vào báo cáo.

## 2. Các giai đoạn triển khai

### Giai đoạn A — Khóa và ghi nhận phiên bản dữ liệu

1. Giữ nguyên `raw_wavs`, `wavs_clean` và metadata hiện tại; không ghi đè bộ dữ liệu gốc.
2. Tạo manifest có tên file, kích thước, mã băm, giọng, triplet, loại câu và thông tin nguồn tạo (Eleven v4, Vietnamese, tên giọng, Stability/Similarity).
3. Kiểm tra lại rằng mỗi dòng metadata có MP3 và WAV tương ứng, không trùng `sentence_id`, và các nhóm vẫn cân bằng.

**Đầu ra:** manifest và bản dữ liệu đã khóa để làm mốc cho các lần xử lý sau.

### Giai đoạn B — Cài MFA và căn chỉnh tiếng Việt

> **Đang chờ quyết định cài đặt:** MFA/Conda hiện chưa có trên máy. Người dùng đã chọn dừng việc cài MFA ở lượt trước; chỉ tiếp tục giai đoạn này khi có yêu cầu/đồng ý.

1. Cài MFA trong môi trường Conda riêng, không cài vào Python dự án hiện tại.
2. Tải acoustic model và pronunciation dictionary tiếng Việt tương thích; chọn phương ngữ phù hợp với giọng dữ liệu. Kiểm tra model/dictionary chính xác trong catalog MFA trước khi dùng.
3. Tạo corpus cho MFA: mỗi WAV có transcript UTF-8 cùng tên; transcript lấy từ `text` trong `metadata_elevenlabs.csv`. Giữ tên theo `sentence_id`, ví dụ `el_nam_TRIP_016_R.wav`.
4. Chạy thử căn chỉnh một số câu đại diện ở cả hai giọng và ba loại câu. Kiểm tra lỗi từ ngoài từ điển (OOV), tier âm vị và độ khớp ranh giới trước khi căn chỉnh toàn bộ.
5. Căn chỉnh đủ 162 câu và lưu kết quả vào `data\textgrids`.
6. Kiểm tra đủ 162 TextGrid, mỗi file ứng với đúng một WAV; nghe/đối chiếu thủ công một tập mẫu và xử lý các lỗi căn chỉnh đáng kể.

**Đầu ra:** 162 TextGrid hợp lệ, tier âm vị dùng được với pipeline của dự án.

Tài liệu tham khảo:
- [Hướng dẫn cài MFA](https://montreal-forced-aligner.readthedocs.io/en/latest/installation.html)
- [Acoustic model tiếng Việt](https://mfa-models.readthedocs.io/en/latest/acoustic/Vietnamese/index.html)
- [Pronunciation dictionary tiếng Việt](https://mfa-models.readthedocs.io/en/latest/dictionary/Vietnamese/index.html)

### Giai đoạn C — Tạo dataset ngữ điệu

1. Dùng metadata ElevenLabs vì `sentence_id` của nó khớp với tên WAV đã xử lý. Không dùng mặc định `recording_script_sample.csv` cho lệnh này: các ID trong kịch bản không có tiền tố giọng như tên file audio.
2. Chạy từ thư mục `Project`:

   ```powershell
   python -X utf8 .\prepare_prosody_dataset.py `
     --wav_dir .\data\wavs_clean `
     --textgrid_dir .\data\textgrids `
     --metadata_csv .\data\metadata_elevenlabs.csv `
     --output_dir .\data\processed `
     --augment
   ```

3. Kiểm tra `data\processed\prosody_dataset.pt` và `clustering_artifacts.pkl`; ghi nhận số câu gốc/tăng cường, số âm vị, số người nói và phân bố cụm F0/Duration.
4. Không tự tạo TextGrid giả cho audio thật. Nếu pipeline chỉ chạy được với dữ liệu kiểm thử, ghi rõ đó là kiểm thử kỹ thuật, không phải kết quả huấn luyện trên dữ liệu thật.

**Đầu ra:** `prosody_dataset.pt` tạo từ audio thật và các TextGrid đã kiểm tra.

### Giai đoạn D — Sửa cách chia tập và huấn luyện

Trước khi dùng kết quả validation để kết luận, cần xem lại `train_and_evaluate` trong `prosody_predictor.py`: hiện tại chia ngẫu nhiên các mẫu sau tăng cường. Các phiên bản tăng cường từ cùng câu có thể rơi vào cả train và validation, làm kết quả validation lạc quan.

1. Chia train/validation/test theo **triplet gốc**, trước khi tăng cường; giữ mọi giọng và biến thể của cùng triplet trong một phần duy nhất.
2. Với đánh giá nghiêm ngặt hơn, chỉ khớp các ngưỡng phân cụm/chuẩn hóa trên train rồi áp dụng cho validation/test; không để dữ liệu test tham gia xây dựng ngưỡng.
3. Cố định seed và lưu cấu hình chia tập cùng checkpoint.
4. Sau khi cập nhật chia tập, huấn luyện:

   ```powershell
   python -X utf8 .\prosody_predictor.py `
     --mode train `
     --data_path .\data\processed\prosody_dataset.pt `
     --ckpt_dir .\checkpoints `
     --epochs 50 `
     --batch_size 16 `
     --lr 0.001
   ```

5. Ghi nhận loss, MAE và độ chính xác trong ±1 cụm trên tập validation/test; so sánh với baseline và kiểm tra dự đoán cho cả ba dialogue act.

**Đầu ra:** checkpoint được huấn luyện trên dữ liệu thật cùng số liệu đánh giá có chia tập đáng tin cậy.

### Giai đoạn E — Kiểm thử hệ thống và đánh giá người nghe

1. Chạy suy luận cho cùng một câu ở cả ba sắc thái:

   ```powershell
   python -X utf8 .\prosody_predictor.py `
     --mode infer `
     --ckpt_path .\checkpoints\prosody_predictor_best.pt `
     --text "Hôm nay bạn đi học về rồi à?" `
     --act all
   ```

2. Kiểm thử `app_demo.py` và `api_server.py` bằng checkpoint mới; xác nhận demo/API không dùng nhầm checkpoint tổng hợp hoặc dữ liệu giả lập.
3. Tạo các cặp âm thanh tổng hợp và tham chiếu có cùng tên file trước khi chạy `evaluate.py --mode reference_compare`.
4. Hoàn tất `evaluation\survey_listening_sheet.csv` bằng phản hồi người nghe rồi chạy `evaluate.py --mode survey`.
5. Báo cáo rõ số mẫu, cách chia tập, cấu hình MFA, kết quả định lượng và kết quả khảo sát; không trình bày kết quả synthetic benchmark như kết quả trên audio thật.

**Đầu ra:** demo/API kiểm thử được, bảng đánh giá khách quan/chủ quan và số liệu cuối cùng cho báo cáo.

## 3. Điều kiện xem dự án hoàn tất

- [ ] Có manifest và metadata nhất quán cho 162 MP3/WAV.
- [ ] Có 162 TextGrid được căn chỉnh và kiểm tra chất lượng.
- [ ] Có `prosody_dataset.pt` được tạo từ dữ liệu thật.
- [ ] Chia train/validation/test theo triplet, tránh rò rỉ giữa các biến thể tăng cường.
- [ ] Có checkpoint và kết quả đánh giá trên tập giữ lại.
- [ ] Demo/API chạy với checkpoint phù hợp.
- [ ] Báo cáo phân biệt rõ kết quả kiểm thử tổng hợp và kết quả thực nghiệm trên dữ liệu thật.


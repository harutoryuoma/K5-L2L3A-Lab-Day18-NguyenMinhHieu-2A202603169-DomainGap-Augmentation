# Báo cáo Day 18

Mã số: 2A202603169  
Link fork GitHub: https://github.com/harutoryuoma/K5-L2L3A-Lab-Day18-NguyenMinhHieu-2A202603169-DomainGap-Augmentation  
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU (device 0).

## 1. Dữ liệu và rà nhãn

Bộ dữ liệu gồm 30 ảnh thật dùng để train, 24 ảnh thật để so sánh cấu hình, 448 ảnh synthetic và 24 ảnh test synthetic. Hai lớp được sử dụng là `car` và `person`. Sau khi rà, số box trên ảnh thật thay đổi như sau (đối chiếu XML cuối với nhãn gán sẵn trong hai trang offline, áp dụng ngưỡng diện tích của lab):

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Car cuối | Person cuối | Tổng cuối |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 137 | 0 | 0 | 6 | 108 | 29 | 137 |
| real_train | 148 | 0 | 2 | 29 | 137 | 13 | 150 |
| Tổng | 285 | 0 | 2 | 35 | 245 | 42 | 287 |

Các lỗi nổi bật là box nhận nhầm nắp ca-pô của xe gắn camera thành `car`, ví dụ `r019.jpg`, `r030.jpg` và `r047.jpg`. Ở `r058.jpg`, có hai box `person` được bổ sung, đồng thời một box `car` nhỏ chồng lên box khác bị loại. Đây là trường hợp cần phân biệt hai vật thể riêng với nhãn trùng; chỉ dựa vào IoU không đủ để kết luận, cần xem nội dung ảnh. Một trường hợp khác cần lưu ý là `r031.jpg`, có box sai đối tượng theo quy tắc chỉ gán ô tô hợp lệ và người đi bộ hoặc đứng.

Minh chứng: [test_labels.jpg](results/test_labels.jpg), [train_labels.jpg](results/train_labels.jpg).

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.6 | 59.6 | 43.6 | 72.8 |
| synth_only | 31.8 | 38.0 | 25.5 | 95.5 |

Domain gap được tính từ `synth_only`: 95.5 - 31.8 = 63.7 điểm AP50. Model học bằng ảnh mô phỏng đạt AP50 cao trên test synthetic nhưng giảm mạnh trên ảnh thật. So với `real_only`, `synth_only` thấp hơn 19.8 điểm AP50 thật. Ở ảnh `r028.jpg`, nhiều ô tô và người đi bộ bị bỏ sót; các dự đoán trong `synth_only_pred.json` đều có confidence dưới 0.25. Ảnh thật có bóng cây, mật độ giao thông cao và nhiều vật thể che khuất nhau; cảnh mô phỏng có bố cục và kết cấu khác. Đây là những nguyên nhân có thể góp phần tạo ra domain gap, chưa phải kết luận nhân quả.

Minh chứng: [synth_only_misses.jpg](results/synth_only_misses.jpg).

## 3. Quá trình thử nghiệm

Tất cả lượt train sử dụng cùng protocol 2, seed 0, 400 iterations, imgsz 480, freeze 10 và hash nhãn `7c63d84e3f67`. Hai baseline được giữ nguyên. Các kết quả dưới đây lấy trực tiếp từ JSON trong `results/`.

- **thu1 — Trộn 200 ảnh synthetic.** Giả thuyết: bổ sung dữ liệu mô phỏng giúp tăng độ đa dạng của mẫu huấn luyện. Cấu hình gồm 30 ảnh thật và 200 ảnh synthetic, không bật augmentation. AP50 thật đạt 56.7, tăng 5.1 điểm so với real_only. AP50 car tăng từ 59.6 lên 69.2, còn person tăng nhẹ từ 43.6 lên 44.2. Tiếp theo, giảm số ảnh synthetic để kiểm tra ảnh hưởng của tỷ lệ trộn.
- **thu2 — Trộn 100 ảnh synthetic.** Giả thuyết: giảm tỷ lệ ảnh mô phỏng có thể hạn chế domain gap. Giữ 30 ảnh thật, giảm synthetic từ 200 xuống 100. AP50 thật giảm 7.5 điểm so với thu1, còn 49.2; AP50 person giảm xuống 34.2. Kết quả không ủng hộ giả thuyết trong cấu hình này. Tiếp theo, giữ nguyên số ảnh và thử augmentation hình học đơn giản.
- **thu3 — Lật ngang.** Bật `fliplr: 0.5` trên cấu hình thu2. Giả thuyết: lật ảnh giúp tăng đa dạng hướng xuất hiện của vật thể. AP50 thật tăng từ 49.2 lên 53.0, AP50 person tăng từ 34.2 lên 43.6, nhưng car giảm từ 64.3 xuống 62.5. Lật ngang giúp cải thiện AP50 tổng thể trong phép so sánh này. Tiếp theo, thử giảm khác biệt màu sắc bằng augmentation offline.
- **thu4 — Histogram Matching.** Giữ lật ngang và tạo một bản sao biến đổi màu cho mỗi ảnh synthetic đã chọn (`copies: 1`, `apply_to: synth`, `style: hist`). Tổng tập train gồm 30 ảnh thật, 100 ảnh synthetic gốc và 100 ảnh augmented. Giả thuyết: điều chỉnh phân bố màu giúp thu hẹp khác biệt thị giác. AP50 thật đạt 52.5, giảm 0.5 điểm so với thu3; recall tăng từ 49.6 lên 54.7 nhưng precision giảm từ 77.3 xuống 71.4. Trong `thu4_augmented.jpg`, một số cảnh đêm sau biến đổi bị tăng sáng mạnh, xuất hiện vùng màu xanh và nhiễu rõ hơn. Phép biến đổi màu không đổi hình học; đối chiếu 100 file nhãn của bản sao cho thấy tọa độ YOLO giữ nguyên so với nhãn nguồn. Vì kết quả tổng thể không cải thiện, bước tiếp theo là thử lọc dữ liệu thay vì tiếp tục thêm bản sao.
- **thu5 — Lọc synthetic theo thời điểm.** Giả thuyết: ưu tiên ảnh synthetic ban ngày phù hợp hơn với 30 ảnh train thật ban ngày. Tập synthetic ban đầu có 112 ảnh ngày trời quang, 112 ảnh ngày mưa, 112 ảnh đêm sương và 112 ảnh đêm mưa. Danh sách `experiments/synth_exclude.txt` gồm 224 ID ảnh đêm; còn 224 ảnh ngày. Lượt train thành công dùng bộ lọc `night: 0` và chọn 200 ảnh trong tập còn lại, trộn với 30 ảnh thật, không augmentation. Đối chiếu manifest `datasets/thu5/train.txt` cho thấy đủ 200 ID synthetic khác nhau và không có ID thuộc danh sách loại. AP50 thật đạt 56.5, thấp hơn thu1 0.2 điểm nhưng cao hơn real_only 4.9 điểm. AP50 person đạt 47.9, cao nhất trong các lượt, còn car giảm từ 69.2 xuống 65.2 so với thu1. Lọc ban đêm có lợi cho AP50 person trong phép so sánh này, nhưng không cải thiện AP50 tổng thể. Do đó giữ thu1 làm cấu hình chính nếu ưu tiên AP50 thật.

Minh chứng augmentation và batch: [thu3_batch.jpg](results/thu3_batch.jpg), [thu4_augmented.jpg](results/thu4_augmented.jpg), [thu4_batch.jpg](results/thu4_batch.jpg), [thu5_batch.jpg](results/thu5_batch.jpg). Danh sách lọc: [synth_exclude.txt](experiments/synth_exclude.txt).

## 4. Kết quả và kết luận

Bảng kết quả (tái lập từ JSON theo định dạng của `python scripts/lab.py compare`):

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.6 | 59.6 | 43.6 | 51.1 | 76.1 | 72.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.8 | 38.0 | 25.5 | 24.8 | 81.0 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.7 | 69.2 | 44.2 | 53.3 | 83.0 | 99.8 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 56.5 | 65.2 | 47.9 | 52.6 | 72.7 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.0 | 62.5 | 43.6 | 49.6 | 77.3 | 97.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 52.5 | 65.0 | 40.0 | 54.7 | 71.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.2 | 64.3 | 34.2 | 51.1 | 80.5 | 100.0 |

Cấu hình được chọn là `thu1` với 30 ảnh thật, 200 ảnh synthetic, không bổ sung augmentation, 400 iterations, imgsz 480 và freeze 10. AP50 thật đạt 56.7, cao hơn baseline real_only 5.1 điểm AP50 (khoảng 9.9% tương đối). `thu5` đạt 56.5, gần với thu1, đồng thời có AP50 person cao hơn 3.7 điểm; đây là phương án đáng cân nhắc nếu ưu tiên người đi bộ. Tuy nhiên, precision tổng của thu5 thấp hơn thu1 (72.7 so với 83.0).

Kết quả cho thấy việc kết hợp dữ liệu thật và dữ liệu mô phỏng có thể cải thiện AP50 trên tập thật, nhưng không phải mọi augmentation hoặc phương án lọc đều làm chỉ số tổng thể tăng. Hạn chế là các cấu hình được lựa chọn trên cùng 24 ảnh test thật và chỉ chạy với một seed, vì vậy chênh lệch nhỏ như 0.2 điểm giữa thu1 và thu5 có thể không ổn định. Chưa thể khẳng định cấu hình thu1 tốt nhất trên tập chấm độc lập. Cần đánh giá trên dữ liệu giữ riêng và nhiều seed nếu có điều kiện, không dùng ảnh test để train hay lấy màu tham chiếu.

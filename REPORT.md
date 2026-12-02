# Báo cáo Day 18

Mã số: 2A202604038
Link fork GitHub: https://github.com/Hungcui/K5-L2L3-Lab-Day18-NguyenQuocHung-04038-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (Tesla T4 GPU, 15 GB VRAM, chạy qua google-colab-cli)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels` cho thấy nhiều sai lệch trong bộ nhãn gán sẵn bằng YOLO26x:
- Tập `test_real` (24 ảnh, sau rà còn `104 car`, `34 person`): **giữ nguyên `127`**, **chỉnh `9`**, **thêm `2`**, **xóa `7`** (tổng cộng thay đổi trên 9 ảnh).
- Tập `real_train` (30 ảnh, sau rà còn `136 car`, `13 person`): **giữ nguyên `142`**, **chỉnh `2`**, **thêm `5`**, **xóa `33`** (tổng cộng thay đổi trên 19 ảnh).

Các lỗi thường gặp ở nhãn gán sẵn là nhận nhầm nắp ca-pô/bóng phản chiếu trên kính lái ở đáy khung hình thành `car` (như `r019.jpg`, `r030.jpg`, `r045.jpg`), gán trùng 2 box lên cùng một xe (`r032.jpg`), hoặc bỏ sót người/xe nhỏ ở xa và xe bị che một phần (`r011.jpg` thiếu `person`, `r057.jpg` thiếu `car`). Một trường hợp khó quyết định là các xe ở rất xa quanh ngưỡng `12×12 px` (chẳng hạn ô tô gần đường chân trời khoảng `13×10 px`) và người đi bộ dáng mảnh có chiều rộng chỉ `7–9 px` nhưng chiều cao `> 20 px`: với người đi bộ nhìn rõ dáng đứng vẫn giữ box sát phần nhìn thấy, còn vật mờ cả hai chiều dưới `~12 px` thì loại bỏ để giữ tiêu chuẩn nhất quán. Ngoài ra, tập `real_train` có `136` nhãn `car` nhưng chỉ có `13` nhãn `person`, cho thấy dữ liệu người đi bộ trên ảnh thật rất thiếu.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.8 | 61.3 | 44.2 | 87.6 |
| synth_only | 34.2 | 40.5 | 27.9 | 95.5 |

Mô hình `synth_only` đạt tới `95.5` AP50 trên 24 ảnh mô phỏng (`test_synth`), nhưng khi đánh giá trên 24 ảnh thật (`test_real`) chỉ còn `34.2` (`Recall = 25.4%`), tạo ra độ chênh domain gap lên tới **`61.3` điểm AP50**. Quan sát `results/synth_only_misses.jpg`, `synth_only` bỏ sót phần lớn đối tượng thực tế: ở `r028.jpg` mô hình không phát hiện được cả chiếc xe bán tải trắng lớn ở góc phải lẫn toàn bộ hàng xe đậu và người đi bộ; ở `r015.jpg` bỏ sót chiếc bán tải trước mặt cùng người đi bộ bên vỉa hè trái; ở `r020.jpg` bỏ sót xe van trắng và đầu xe con góc phải.

Khác biệt lớn nhất giữa hai miền là tập mô phỏng CARLA (`data/synth.csv`, `448` ảnh) có ánh sáng/kết cấu đồ họa phẳng, nhiều ảnh xe buýt xoay ngang không xuất hiện trong `test_real`, đồng thời có tới `224/448` ảnh ban đêm, `224/448` ảnh mưa và `112/448` ảnh sương (chỉ `112` ảnh ban ngày trời quang), trong khi toàn bộ ảnh thật là camera hành trình ban ngày tại Mỹ có độ tương phản nắng bóng râm mạnh và bóng kính lái. Trong khi đó `real_only` đạt `52.8` AP50 nhưng yếu rõ ở lớp `person` (`44.2`) do chỉ có `13` nhãn người trong `real_train`.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt `thu1`–`thu10` đều chạy trên Colab T4 GPU với `seed=0`, thay đổi từng yếu tố để cô lập tác động:

1. **`thu1` (`30 thật + 200 synth`, `400 bước`, `imgsz=480`, `freeze=10`):** Giả thuyết rằng bổ sung `200` ảnh CARLA vào `real_only` sẽ cải thiện khả năng tổng quát. Kết quả `AP50 thật` tăng từ `52.8` → `57.8` (`car: 68.2`, `person: 47.3`), nhưng tỷ lệ `200` synth át `30` ảnh thật khiến lớp `person` mới tăng nhẹ. Quyết định: giảm lượng synth xuống `100`.
2. **`thu2` (`30 thật + 100 synth`):** Giả thuyết giảm synth còn `100` sẽ giúp dữ liệu bớt lệch miền mô phỏng. Kết quả `AP50 thật` tăng lên `59.0`, đặc biệt `person` nhảy từ `47.3` → `54.5`. Quyết định: giữ tỷ lệ `30+100` để đo riêng augmentation đơn giản.
3. **`thu3` (`thu2` + augmentation đơn giản `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`, `translate=0.1`, `scale=0.3`):** Giả thuyết biến đổi màu sắc và hình học nhẹ sẽ giúp giảm học vẹt `30` ảnh thật. Kết quả nhảy vọt lên **`66.0`** (`car: 72.5`, `person: 59.6`, `Recall: 58.7%`). Soát `results/thu3_batch.jpg` thấy các box vẫn ôm sát xe và người sau khi lật/thu phóng; ở `results/thu3_misses.jpg` các vật lớn đều bắt trúng, chủ yếu còn sót người và xe kích thước nhỏ ở xa. Quyết định: thử lọc điều kiện ảnh synth cho giống ban ngày thực tế.
4. **`thu4` (`thu3` + lọc `synth` `night=0, rain=0, fog=0`, giữ `100/112` ảnh ban ngày quang):** Giả thuyết loại bỏ ảnh đêm/mưa/sương sẽ giảm nhiễu miền. Kết quả đạt `63.9`, thấp hơn `thu3` (`66.0`). Nguyên nhân là bộ `100` ảnh chưa lọc ở `thu3` mang lại dải tương phản ánh sáng đa dạng hơn giúp mô hình chống nhiễu bóng râm trên ảnh thật tốt hơn. Quyết định: quay lại dùng `100` ảnh synth tổng hợp (`night/rain/fog` hỗn hợp).
5. **`thu5` (`thu4` + augmentation nâng cao `mosaic=0.8` và `offline`: `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_person=2`, `paste_car=2`):** Giả thuyết dùng `FDA` và dán thêm vật thể nhỏ sẽ kéo ảnh synth gần ảnh thật hơn. Kết quả tụt xuống `61.3`. Quan sát `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` thấy hai lỗi rõ: (a) `FDA` thay biên độ tần số thấp của kính lái/trời ảnh thật vào ảnh CARLA tạo các **vệt loang màu xanh–vàng kiểu cầu vồng** gắt trên mặt đường và thân xe buýt; (b) sinh thêm `100` bản sao synth làm tổng tập train thành `30+100+100`, khiến ảnh thật bị loãng chỉ còn ~13%. Quyết định: bỏ `FDA`, quay lại nhánh `thu3` và tăng lặp ảnh thật.
6. **`thu6` (`thu3` + tăng `real=3`, tức `90 thật + 100 synth`):** Giả thuyết cân bằng lại tỷ lệ thật/mô phỏng sẽ cải thiện thêm. Kết quả tăng nhẹ từ `66.0` → **`66.7`** (`person: 61.5`). Quyết định: nâng độ phân giải đầu vào `imgsz` từ `480` lên `640` để giải quyết các vật nhỏ còn sót trong `thu3_misses.jpg`.
7. **`thu7` (`thu6` + `imgsz=640`, giữ `freeze=10`, `400 bước`):** Giả thuyết ảnh `640` giữ rõ chi tiết xe/người ở xa mà vẫn giữ đặc trưng COCO của backbone (`freeze=10`). Kết quả đạt bước nhảy lớn nhất lên **`77.9` AP50 thật** (`car: 76.6`, `person: 79.3`, `Recall: 67.4%`, `Precision: 84.5%`). Xem `results/thu7_batch.jpg` xác nhận box sạch và rõ nét; xem `results/thu7_misses.jpg` cho thấy hầu hết người đi bộ trên vỉa hè và băng qua đường ở `r028.jpg`, `r020.jpg`, `r015.jpg` đều được phát hiện. Quyết định: thử mở khóa backbone (`freeze=0`) và tăng bước train xem có cải thiện thêm không.
8. **`thu8` (`thu7` + `freeze=0`, `iterations=800`):** Giả thuyết tinh chỉnh toàn bộ mạng lâu hơn sẽ giúp thích nghi sâu hơn. Kết quả tụt về `66.4` (`person` rơi từ `79.3` → `58.0`), chứng tỏ khi chỉ có `30` ảnh thật gốc, việc rã đông toàn bộ backbone cùng `800` bước làm mô hình quá khớp (overfit) vào bối cảnh của `30` ảnh train và đánh mất đặc trưng tổng quát của pretrain COCO.
9. **`thu9` (`thu8` + `mosaic=0.5` và `offline`: `copies=1`, `apply_to="real"`, `paste_person=2`, `brightness=0.2`, `contrast=0.2`, `blur=0.8`):** Giả thuyết dán thêm `person` lên ảnh thật và trộn `mosaic` sẽ cứu lớp `person`. Kết quả đạt `60.9` (`person: 50.5`). Kiểm `results/thu9_augmented.jpg` thấy các người CARLA dán lên ảnh đường thật giữ được dáng nhưng màu cam/sáng tách biệt rõ với vùng tối mặt đường, cộng với nền `thu8` (`freeze=0, 800 bước`) đang bị overfit nên không vượt được `thu7`.
10. **`thu10` (`real=4`, `synth=100`, `mosaic=0.5`, `offline`: `copies=1`, `apply_to="synth"`, `style="hist"`, `paste_person=2`, `800 bước`, `imgsz=640`, `freeze=0`):** Giả thuyết thay `FDA` bằng `histogram_match` (`style="hist"`) trên `synth` sẽ đỡ loang màu. Kết quả đạt `62.2`. Quan sát `results/thu10_augmented.jpg` cho thấy `style="hist"` vẫn kéo gắt dải sáng khiến cảnh đêm/sương mù CARLA ngả xanh tím và chói trắng mặt đường ướt, đồng thời vài vị trí dán người đứng đè sát thân xe buýt. Do đó nhánh đơn giản giữ `freeze=10` với `imgsz=640` (`thu7`) cho hiệu quả ổn định và vượt trội nhất.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

Bảng tổng hợp kết quả từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.8 | 61.3 | 44.2 | 53.6 | 77.9 | 87.6 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.2 | 40.5 | 27.9 | 25.4 | 83.3 | 95.5 |
| thu7 | 90+100+0 | 400 | 640 | 10 | 77.9 | 76.6 | 79.3 | 67.4 | 84.5 | 99.9 |
| thu6 | 90+100+0 | 400 | 480 | 10 | 66.7 | 71.9 | 61.5 | 59.4 | 80.4 | 100.0 |
| thu8 | 90+100+0 | 800 | 640 | 0 | 66.4 | 74.8 | 58.0 | 66.7 | 80.7 | 98.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 66.0 | 72.5 | 59.6 | 58.7 | 77.1 | 99.7 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 63.9 | 69.1 | 58.8 | 55.8 | 80.2 | 99.8 |
| thu10 | 120+100+100 | 800 | 640 | 0 | 62.2 | 67.4 | 57.0 | 57.2 | 79.8 | 98.1 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 61.3 | 65.5 | 57.1 | 56.5 | 76.5 | 99.8 |
| thu9 | 90+100+30 | 800 | 640 | 0 | 60.9 | 71.2 | 50.5 | 55.1 | 84.4 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 59.0 | 63.4 | 54.5 | 50.7 | 80.5 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.8 | 68.2 | 47.3 | 52.2 | 86.7 | 99.8 |

**Cấu hình đã chọn:** **`thu7`** (`experiments/thu7.json`: `real=3`, `synth.count=100`, `augment` gồm `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`, `translate=0.1`, `scale=0.3`, `iterations=400`, `imgsz=640`, `freeze=10`). So với baseline **`real_only`** (`52.8`), `thu7` đạt **`77.9` AP50 trên ảnh thật**, tăng **`+25.1` điểm AP50** (trong đó `car` tăng từ `61.3` → `76.6`, `person` tăng mạnh từ `44.2` → `79.3`, `Recall` tăng từ `53.6%` → `67.4%` và `Precision` tăng từ `77.9%` → `84.5%`). Thành công này đến từ việc cân bằng tỷ lệ thật/mô phỏng (`90` vs `100`), giữ `freeze=10` để bảo toàn đặc trưng tổng quát của backbone COCO khi ảnh thật ít, đồng thời tăng `imgsz=640` kèm augmentation hình học–màu sắc vừa phải.

**Giới hạn của bằng chứng:** Việc so sánh cả 12 lượt trên cùng một tập **`test_real` chỉ gồm 24 ảnh** (được gán nhãn theo góc nhìn chủ quan ban đầu và giữ cố định `seed=0`) dễ dẫn tới hiện tượng **quá khớp gián tiếp vào tập validation/test** (adaptive overfitting / selection bias): cấu hình thắng trên 24 ảnh này có thể hưởng lợi phần nào từ cách lấy mẫu 100 ảnh synth ở `seed=0` hoặc phân bố cụ thể của `test_real`, vì vậy mức cải thiện thực tế cần được kiểm chứng lại trên tập ảnh chấm độc lập (held-out test set) với bối cảnh và ánh sáng đa dạng hơn.


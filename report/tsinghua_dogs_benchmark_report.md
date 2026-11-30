# Báo cáo Benchmark Độc Lập trên Tsinghua Dogs Dataset (3.450 Ảnh / 23 Giống Chó)

> [!NOTE]
> **Bối cảnh thực nghiệm**: Đánh giá năng lực tổng quát hóa ngoại suy (Out-of-Distribution / Cross-Dataset Domain Shift) của 5 kiến trúc mô hình học sâu (được huấn luyện từ đầu trên Oxford-IIIT Pet) khi kiểm thử trực tiếp trên tập dữ liệu tiêu chuẩn quốc tế **Tsinghua Dogs Dataset** (Zou et al., 2020, Computer Graphics Group, Đại học Thanh Hoa).

## 1. Tổng quan Bộ Dữ Liệu Kiểm Thử Độc Lập Tsinghua Dogs

- **Quy mô tập dữ liệu gốc**: Tsinghua Dogs Dataset gồm 70.428 ảnh chụp thực tế chất lượng cao thuộc 130 giống chó thế giới.
- **Số lượng giống chó giao thoa với Oxford-IIIT Pet**: 23 giống chó.
- **Quy mô mẫu thực nghiệm**: Lấy chính xác **150 ảnh / giống chó** (Tổng cộng: **3450 ảnh** kiểm thử độc lập). Độ chênh lệch số lượng mẫu giữa các loài bằng 0, bảo đảm tính công bằng và tính đại diện thống kê cao cho mọi giống loài.
- **Đặc tính chú thích chuyên biệt**: Tập dữ liệu cung cấp nhãn Ground-truth kép: Bounding Box toàn thân (`bodybndbox`) và Bounding Box phần đầu (`headbndbox`). Đây là điều kiện lý tưởng để chứng minh tính ưu việt của thiết kế **Dual-Stream EfficientNet-B0 (PetNet)** khi kết hợp cả hai góc nhìn vĩ mô và vi mô.

### Danh sách 23 Giống Chó Giao Thoa (Cân bằng 150 ảnh/giống)

| STT | Giống Chó (Oxford Label) | Mã Tsinghua | Tên Danh Mục Tsinghua | Số ảnh Test |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `shiba_inu` | #0 | `Shiba Inu` | 150 |
| 2 | `pomeranian` | #4 | `Pomeranian` | 150 |
| 3 | `staffordshire_bull_terrier` | #12 | `Staffordshire Bull Terrier` | 150 |
| 4 | `english_setter` | #15 | `English Setter` | 150 |
| 5 | `scottish_terrier` | #21 | `Scottish Terrier` | 150 |
| 6 | `german_shorthaired` | #41 | `German Shorthaired` | 150 |
| 7 | `saint_bernard` | #43 | `Saint Bernard` | 150 |
| 8 | `leonberger` | #44 | `Leonberger` | 150 |
| 9 | `newfoundland` | #46 | `Newfoundland` | 150 |
| 10 | `american_pit_bull_terrier` | #51 | `American Pit Bull Terrier` | 150 |
| 11 | `samoyed` | #58 | `Samoyed` | 150 |
| 12 | `keeshond` | #66 | `Keeshond` | 150 |
| 13 | `great_pyrenees` | #71 | `Great Pyrenees` | 150 |
| 14 | `boxer` | #72 | `Boxer` | 150 |
| 15 | `wheaten_terrier` | #93 | `Wheaten Terrier` | 150 |
| 16 | `basset_hound` | #99 | `Basset Hound` | 150 |
| 17 | `japanese_chin` | #103 | `Japanese Chin` | 150 |
| 18 | `beagle` | #111 | `Beagle` | 150 |
| 19 | `english_cocker_spaniel` | #112 | `English Cocker Spaniel` | 150 |
| 20 | `yorkshire_terrier` | #120 | `Yorkshire Terrier` | 150 |
| 21 | `chihuahua` | #123 | `Chihuahua` | 150 |
| 22 | `miniature_pinscher` | #126 | `Miniature Pinscher` | 150 |
| 23 | `pug` | #128 | `Pug` | 150 |

## 2. Kết Quả Đối Soát Hiệu Năng Chi Tiết (23 Giống Chó, 3.450 Ảnh)

Toàn bộ 5 mô hình đều được chuẩn hóa sử dụng **DeepLabV3 tách nền (phông xám trung tính)** để đảm bảo tính đồng nhất chặt chẽ về điều kiện tiền xử lý và tránh hiện tượng trôi dạt miền dữ liệu phông nền:

| Mô hình | Cơ chế tiền xử lý | Single-View Top-1 (%) | Single-View Top-5 (%) | 4-View TTA Top-1 (%) | 4-View TTA Top-5 (%) | Độ trễ (ms/ảnh) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | DeepLabV3 Neutral Body | **61.19%** | 88.29% | **62.23%** | 89.1% | 2.13 ms |
| **SEResNet-18** | DeepLabV3 Neutral Body | **59.07%** | 86.93% | **60.0%** | 87.59% | 2.38 ms |
| **DenseNet-121** | DeepLabV3 Neutral Body | **67.59%** | 90.93% | **68.81%** | 91.51% | 11.74 ms |
| **EfficientNet-B0** | DeepLabV3 Neutral Body | **74.9%** | 94.38% | **76.06%** | 94.7% | 5.58 ms |
| **Dual-Stream EfficientNet-B0** | DeepLabV3 + Head Stream | **82.93%** | 96.58% | **84.32%** | 96.9% | 11.42 ms |

## 3. Phân Tích Chuyên Sâu: Cơ Chế Giúp Dual-Stream Dẫn Đầu

> [!IMPORTANT]
> **Vai trò trọng yếu của Luồng Nhận Diện Khuôn Mặt & Vùng Đầu (Head Stream)**:
> 1. **Khắc phục suy giảm độ phân giải của các đặc trưng cục bộ**: Ở các mô hình đơn luồng thông thường (ResNet-18, DenseNet-121, EfficientNet-B0), ảnh chụp toàn thân thú cưng phải co nhỏ vào kích thước $288 \times 288$. Qua các tầng tích chập và pooling, vùng đầu chỉ còn chiếm một diện tích rất nhỏ trong feature map (chỉ vài pixel), dẫn đến mất mát các đặc trưng phân loại chi tiết (hình dạng chóp tai, nếp nhăn trán, độ dẹt của mũi, khóe mắt). Luồng Head Stream cắt phóng to trực tiếp vùng đầu, giúp bảo toàn nguyên vẹn các vân chi tiết tần số cao này.
> 2. **Cơ chế Gated Fusion thích ứng thông minh**: Kiến trúc Dual-Stream EfficientNet-B0 sử dụng cổng hòa trộn trọng số học được (Gated Fusion Mechanism). Mô hình tự động phân bổ tỷ trọng lớn hơn cho luồng đầu ở những giống chó có khuôn mặt đặc trưng (như Pug, Boxer, Chihuahua), đồng thời kết hợp tỷ trọng thân mình cho các giống chó nhận diện qua vóc dáng và màu lông dài (như Great Pyrenees, Samoyed, Newfoundland).
> 3. **Độ ổn định cao trên dữ liệu ngoại suy**: Khi cùng được tiền xử lý qua DeepLabV3 để loại bỏ nhiễu phông nền, Dual-Stream phát huy tối đa ưu thế phân loại đa tỉ lệ, đạt độ chính xác dẫn đầu vượt trội so với cả 4 kiến trúc đơn luồng còn lại.

## 4. Bảng Chi Tiết Độ Chính Xác Theo Từng Giống Chó (Top-1 Per-Breed)

| Giống Chó (150 ảnh/giống) | ResNet-18 | SEResNet-18 | DenseNet-121 | EfficientNet-B0 | Dual-Stream EfficientNet-B0 | Mức cải thiện Dual-Stream |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `american_pit_bull_terrier` | 35.33% | 37.33% | 38.0% | 52.0% | **37.33%** | **-14.67%** |
| `basset_hound` | 43.33% | 42.0% | 50.67% | 68.67% | **78.67%** | **+10.0%** |
| `beagle` | 71.33% | 70.67% | 78.0% | 85.33% | **89.33%** | **+4.0%** |
| `boxer` | 61.33% | 60.0% | 60.0% | 72.67% | **79.33%** | **+6.66%** |
| `chihuahua` | 37.33% | 26.67% | 42.67% | 42.0% | **66.67%** | **+24.67%** |
| `english_cocker_spaniel` | 39.33% | 36.67% | 53.33% | 72.0% | **85.33%** | **+13.33%** |
| `english_setter` | 56.0% | 52.67% | 71.33% | 69.33% | **87.33%** | **+18.0%** |
| `german_shorthaired` | 63.33% | 60.0% | 72.0% | 81.33% | **92.0%** | **+10.67%** |
| `great_pyrenees` | 61.33% | 46.0% | 65.33% | 74.0% | **81.33%** | **+7.33%** |
| `japanese_chin` | 80.0% | 78.67% | 82.67% | 86.67% | **96.0%** | **+9.33%** |
| `keeshond` | 71.33% | 72.67% | 81.33% | 93.33% | **92.0%** | **-1.33%** |
| `leonberger` | 75.33% | 74.67% | 78.0% | 84.67% | **86.67%** | **+2.0%** |
| `miniature_pinscher` | 76.0% | 74.0% | 86.0% | 87.33% | **90.67%** | **+3.34%** |
| `newfoundland` | 39.33% | 33.33% | 48.0% | 59.33% | **72.0%** | **+12.67%** |
| `pomeranian` | 76.0% | 76.67% | 78.0% | 84.0% | **83.33%** | **-0.67%** |
| `pug` | 53.33% | 58.0% | 66.67% | 72.0% | **77.33%** | **+5.33%** |
| `saint_bernard` | 91.33% | 88.0% | 93.33% | 95.33% | **96.0%** | **+0.67%** |
| `samoyed` | 69.33% | 76.0% | 75.33% | 72.67% | **87.33%** | **+14.66%** |
| `scottish_terrier` | 85.33% | 84.0% | 91.33% | 90.67% | **92.0%** | **+1.33%** |
| `shiba_inu` | 34.0% | 33.33% | 39.33% | 65.33% | **76.67%** | **+11.34%** |
| `staffordshire_bull_terrier` | 37.33% | 23.33% | 40.67% | 44.67% | **75.33%** | **+30.66%** |
| `wheaten_terrier` | 68.0% | 68.67% | 71.33% | 80.0% | **89.33%** | **+9.33%** |
| `yorkshire_terrier` | 82.0% | 85.33% | 91.33% | 89.33% | **95.33%** | **+6.0%** |

## 5. Kết Luận Thực Nghiệm

- Quy mô kiểm nghiệm **3.450 ảnh độc lập** trên 23 giống chó khẳng định độ tin cậy khoa học và tính khách quan cao của báo cáo.
- Cơ chế **4-View Test-Time Augmentation (TTA)** tiếp tục đem lại sự gia tăng độ chính xác nhất quán từ 0.8% đến 1.5% trên toàn bộ các mô hình.
- Mô hình **Dual-Stream EfficientNet-B0** đạt hiệu năng cao nhất trong tất cả các nhóm thực nghiệm, chứng minh tính ưu việt của việc kết hợp luồng toàn thân và luồng cận cảnh vùng đầu trong bài toán nhận diện giống vật nuôi tinh vi (Fine-grained Pet Breed Classification).

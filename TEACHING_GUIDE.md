# 📚 Tài liệu giảng dạy - SimSwap Face Swap Demo

Tài liệu này dành cho giảng viên sử dụng demo này trong giảng dạy về Deep Learning và Computer Vision.

---

## 🎯 Mục tiêu học tập

Sau khi hoàn thành bài lab, học viên sẽ:

1. ✅ Hiểu cách hoạt động của Face Detection và Face Recognition
2. ✅ Nắm được khái niệm Face Embedding (vector đặc trưng)
3. ✅ Hiểu kiến trúc GAN (Generative Adversarial Network)
4. ✅ Biết cách sử dụng pretrained model cho Face Swapping
5. ✅ Hiểu quy trình hoàn chỉnh của một hệ thống Deepfake

---

## 📖 Kế hoạch bài giảng (3 buổi)

### Buổi 1: Face Detection và Face Embedding (90 phút)

#### Phần 1: Lý thuyết (45 phút)

**1.1. Giới thiệu Face Detection**
- Face Detection là gì?
- Các phương pháp: Viola-Jones, HOG, CNN-based
- InsightFace framework

**1.2. Face Recognition và Embedding**
- Sự khác biệt giữa Detection và Recognition
- Face Embedding: Vector đặc trưng 512 chiều
- ArcFace loss function

**Slide đề xuất:**
```
Slide 1: Face Detection vs Face Recognition
Slide 2: Face Embedding - Biểu diễn khuôn mặt thành vector
Slide 3: ArcFace Architecture
Slide 4: Ứng dụng thực tế
```

#### Phần 2: Thực hành (45 phút)

**Lab 1.1: Phát hiện khuôn mặt**

```python
# File: lab1_face_detection.py

from src.utils.face_detector import FaceDetector
import cv2

# Khởi tạo detector
detector = FaceDetector(ctx_id=-1)

# Đọc ảnh
img = cv2.imread('data/source/test.jpg')

# Phát hiện mặt
faces = detector.detect_faces(img)

print(f"Số khuôn mặt: {len(faces)}")

# Vẽ bounding box
result = detector.draw_faces(img, save_path='output/detected.jpg')
```

**Bài tập cho học viên:**
1. Thử với nhiều ảnh khác nhau
2. Đếm số người trong ảnh nhóm
3. Tìm khuôn mặt lớn nhất

**Lab 1.2: Trích xuất Face Embedding**

```python
# File: lab1_embedding.py

from src.utils.face_detector import FaceDetector
import cv2
import numpy as np

detector = FaceDetector(ctx_id=-1)

# Ảnh người A
img_a = cv2.imread('data/source/person_a.jpg')
embedding_a = detector.get_face_embedding(img_a)

# Ảnh người B
img_b = cv2.imread('data/source/person_b.jpg')
embedding_b = detector.get_face_embedding(img_b)

# Tính độ tương đồng (cosine similarity)
similarity = np.dot(embedding_a, embedding_b)

print(f"Độ tương đồng: {similarity:.4f}")
# Nếu > 0.5: Có thể là cùng người
# Nếu < 0.3: Khác người
```

**Bài tập:**
1. So sánh 2 ảnh của cùng 1 người → similarity cao
2. So sánh 2 ảnh của 2 người khác → similarity thấp
3. Giải thích tại sao cosine similarity phù hợp

---

### Buổi 2: Kiến trúc GAN và SimSwap (90 phút)

#### Phần 1: Lý thuyết (45 phút)

**2.1. Giới thiệu GAN**
- Generator và Discriminator
- Adversarial Training
- Ứng dụng: tạo ảnh, style transfer, face swap

**2.2. Kiến trúc SimSwap**
- Encoder-Decoder architecture
- ID Injection: Cách nhúng identity vào latent space
- Residual Blocks
- Instance Normalization

**Slide đề xuất:**
```
Slide 1: GAN - Ý tưởng cơ bản
Slide 2: Generator Architecture
Slide 3: SimSwap Pipeline
Slide 4: Residual Network
Slide 5: So sánh các phương pháp Face Swap
```

#### Phần 2: Thực hành (45 phút)

**Lab 2.1: Hiểu kiến trúc SimSwap**

```python
# File: lab2_model_architecture.py

from src.models.simswap_model import SimSwapGenerator
import torch

# Khởi tạo model
model = SimSwapGenerator(
    input_nc=3,
    output_nc=3,
    ngf=64,
    n_blocks=9
)

# Đếm số parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Tổng số parameters: {total_params:,}")

# Test forward pass
dummy_img = torch.randn(1, 3, 256, 256)
dummy_embedding = torch.randn(1, 512)

output = model(dummy_img, dummy_embedding)
print(f"Input shape: {dummy_img.shape}")
print(f"Output shape: {output.shape}")
```

**Bài tập:**
1. Tính số parameters của từng layer
2. Vẽ sơ đồ kiến trúc
3. Giải thích vai trò của Residual Blocks

**Lab 2.2: Visualize Feature Maps**

```python
# File: lab2_visualize_features.py

import torch
import matplotlib.pyplot as plt

# ... (Code để visualize intermediate features)
# Học viên tự hoàn thiện
```

---

### Buổi 3: Face Swapping hoàn chỉnh (90 phút)

#### Phần 1: Lý thuyết (30 phút)

**3.1. Quy trình Face Swapping**
- Preprocessing: Resize, Normalize
- Face Swap với SimSwap
- Postprocessing: Denormalize, Blending

**3.2. Vấn đề đạo đức và pháp lý**
- Deepfake và rủi ro
- Sử dụng có trách nhiệm
- Phát hiện Deepfake

**Slide đề xuất:**
```
Slide 1: Pipeline hoàn chỉnh
Slide 2: Preprocessing techniques
Slide 3: Postprocessing và blending
Slide 4: Ethics of Deepfake
Slide 5: Detecting Deepfakes
```

#### Phần 2: Thực hành (60 phút)

**Lab 3.1: Face Swapping cơ bản**

```python
# Chạy demo chính
python swap_demo.py --source data/source/face.jpg --target data/target/body.jpg
```

**Lab 3.2: Tối ưu chất lượng**

Bài tập:
1. Thử với nhiều ảnh khác nhau
2. So sánh kết quả CPU vs GPU
3. Đo thời gian inference

**Lab 3.3: Mở rộng - Swap nhiều mặt**

```python
# File: lab3_multi_face_swap.py

# TODO: Học viên tự viết code để swap tất cả mặt trong ảnh
# Gợi ý:
# 1. Detect tất cả faces
# 2. Loop qua từng face
# 3. Crop và swap từng face
# 4. Paste lại vào ảnh gốc
```

---

## 🧪 Bài tập về nhà

### Bài tập 1: Face Recognition System (Khó: ⭐⭐)

**Yêu cầu:**
Xây dựng hệ thống nhận dạng khuôn mặt đơn giản:
1. Lưu embedding của 5 người vào database
2. Nhập ảnh mới, tìm người giống nhất trong database
3. Hiển thị tên người và độ tương đồng

**Deliverable:**
- Code Python
- Test với ít nhất 10 ảnh
- Báo cáo accuracy

### Bài tập 2: Video Face Swap (Khó: ⭐⭐⭐)

**Yêu cầu:**
Mở rộng demo để swap face trong video:
1. Tách video thành frames
2. Swap face cho từng frame
3. Ghép lại thành video

**Gợi ý:**
- Dùng OpenCV để xử lý video
- Tối ưu: Chỉ detect face 1 lần, track trong các frame sau

**Deliverable:**
- Code Python
- Demo video (5-10 giây)
- Đo FPS (frames per second)

### Bài tập 3: Improve Quality (Khó: ⭐⭐⭐⭐)

**Yêu cầu:**
Cải thiện chất lượng face swap bằng postprocessing:
1. Face blending: Làm mịn ranh giới giữa mặt và thân
2. Color matching: Điều chỉnh màu da cho tự nhiên
3. Sharpening: Tăng độ sắc nét

**Deliverable:**
- Code Python với các hàm postprocessing
- So sánh before/after
- Báo cáo kỹ thuật

---

## 📊 Tiêu chí đánh giá

### Lab thực hành (40%)

- Hoàn thành đúng các bước: 20%
- Code chạy được, không lỗi: 10%
- Hiểu và giải thích được code: 10%

### Bài tập về nhà (40%)

- Bài 1 (Face Recognition): 10%
- Bài 2 (Video Swap): 15%
- Bài 3 (Improve Quality): 15%

### Trình bày và thảo luận (20%)

- Trình bày kết quả: 10%
- Trả lời câu hỏi: 10%

---

## 🔗 Tài nguyên bổ sung

### Videos

1. **Face Recognition explained**
   - https://www.youtube.com/watch?v=xxx (thay bằng link thật)

2. **GAN Tutorial**
   - https://www.youtube.com/watch?v=xxx

3. **SimSwap Paper Walkthrough**
   - https://www.youtube.com/watch?v=xxx

### Papers nên đọc

1. **ArcFace** - Deng et al., CVPR 2019
2. **SimSwap** - Chen et al., ACM MM 2021
3. **FaceNet** - Schroff et al., CVPR 2015

### Datasets

1. **CelebA** - Dataset khuôn mặt nổi tiếng
   - http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

2. **VGGFace2** - Dataset face recognition
   - http://www.robots.ox.ac.uk/~vgg/data/vgg_face2/

---

## 💡 Tips cho giảng viên

### Chuẩn bị trước lớp

1. **Test toàn bộ code** trên máy của bạn
2. **Chuẩn bị ảnh demo** chất lượng tốt (rõ mặt, ánh sáng đẹp)
3. **Tải sẵn pretrained weights** để không mất thời gian lúc demo
4. **Chuẩn bị backup plan** nếu mất mạng (slide, video demo có sẵn)

### Trong lớp

1. **Demo trực tiếp** thay vì chỉ nói → học viên thấy rõ hơn
2. **Khuyến khích thử nghiệm** - để học viên tự chọn ảnh
3. **Giải thích lỗi** - khi gặp lỗi, giải thích nguyên nhân và cách fix
4. **Discussion** - Thảo luận về ethics sau khi demo thành công

### Câu hỏi thảo luận gợi ý

1. "Deepfake có thể gây ra những vấn đề gì cho xã hội?"
2. "Làm thế nào để phát hiện ảnh/video Deepfake?"
3. "Ứng dụng tích cực của face swapping là gì?"
4. "Tại sao cần embedding thay vì dùng trực tiếp ảnh?"

---

## 📞 Hỗ trợ

Nếu gặp vấn đề khi giảng dạy:

- Tạo issue trên GitHub
- Email: support@example.com

---

**Chúc bạn giảng dạy hiệu quả! 🎓**

*Tài liệu này được cập nhật liên tục. Vui lòng kiểm tra phiên bản mới nhất.*

# 🎭 SimSwap Face Swap Demo

**Demo Face Swapping chất lượng cao sử dụng SimSwap**

Dự án này cung cấp một demo hoàn chỉnh để thực hiện **face swapping** (ghép mặt) giữa 2 ảnh với chất lượng cao, sử dụng mô hình **SimSwap** - một trong những mô hình deepfake hiện đại nhất.

---

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Tính năng](#-tính-năng)
- [Cài đặt](#-cài-đặt)
- [Sử dụng](#-sử-dụng)
- [Cấu trúc project](#-cấu-trúc-project)
- [Giải thích kỹ thuật](#-giải-thích-kỹ-thuật)
- [Câu hỏi thường gặp](#-câu-hỏi-thường-gặp)
- [Tài liệu tham khảo](#-tài-liệu-tham-khảo)

---

## 🎯 Giới thiệu

**SimSwap** là một mô hình face swapping dựa trên GAN (Generative Adversarial Network), cho phép:

- ✅ Ghép mặt từ ảnh A sang ảnh B
- ✅ Không cần huấn luyện (sử dụng pretrained weights)
- ✅ Chất lượng cao, giống thật
- ✅ Chạy được trên CPU (nhưng GPU nhanh hơn)

**Ứng dụng:**
- Học tập về Deep Learning và Computer Vision
- Hiểu cách hoạt động của Deepfake
- Tạo ảnh vui cho mục đích giải trí

⚠️ **Lưu ý đạo đức:** Công nghệ này chỉ nên dùng cho mục đích học tập và giải trí hợp pháp. KHÔNG sử dụng để tạo nội dung giả mạo, lừa đảo hoặc vi phạm quyền riêng tư.

---

## ✨ Tính năng

- 🎨 **Face Swapping chất lượng cao** với SimSwap GAN
- 🤖 **Face Detection tự động** với InsightFace
- 🧠 **Face Embedding** sử dụng ArcFace (512-D vector)
- 💻 **Hỗ trợ CPU và GPU**
- 📦 **Code dễ hiểu** với comment tiếng Việt đầy đủ
- 🚀 **Dễ sử dụng** - chỉ cần 1 dòng lệnh

---

## 🔧 Cài đặt

### Yêu cầu hệ thống

- **Python:** 3.8 hoặc 3.9 (khuyến nghị)
- **OS:** Windows, Linux, hoặc macOS
- **RAM:** Tối thiểu 4GB (8GB khuyến nghị)
- **GPU (Optional):** NVIDIA GPU với CUDA hỗ trợ

### Bước 1: Clone repository

```bash
git clone https://github.com/yourusername/simswap-demo.git
cd simswap-demo
```

### Bước 2: Tạo môi trường ảo (khuyến nghị)

```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt virtual environment
# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate
```

### Bước 3: Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**Lưu ý:** Quá trình cài đặt có thể mất 5-10 phút tùy vào tốc độ mạng.

### Bước 4: Tải pretrained weights

**Cách 1: Tự động (khuyến nghị)**

Chạy script tải weights:

```bash
python download_weights.py
```

Script sẽ hướng dẫn bạn tải các file cần thiết.

**Cách 2: Tải thủ công**

1. Truy cập: https://github.com/neuralchen/SimSwap/releases
2. Tải file: `simswap_224_latest.pth` (hoặc `checkpoints.zip`)
3. Đặt vào thư mục `weights/`

Cấu trúc thư mục sau khi tải:

```
simswap-demo/
├── weights/
│   └── simswap_official.pth  (hoặc simswap_224_latest.pth)
```

---

## 🚀 Sử dụng

### Sử dụng cơ bản

1. **Chuẩn bị ảnh:**
   - Đặt ảnh nguồn (mặt bạn muốn ghép) vào: `data/source/`
   - Đặt ảnh đích (ảnh cần thay mặt) vào: `data/target/`

2. **Chạy demo:**

```bash
python swap_demo.py --source data/source/face1.jpg --target data/target/body1.jpg --output output/result.jpg
```

3. **Xem kết quả:**
   - Ảnh kết quả sẽ được lưu tại: `output/result.jpg`

### Các tùy chọn nâng cao

```bash
# Sử dụng GPU (nhanh hơn)
python swap_demo.py --source face.jpg --target body.jpg --gpu

# Chỉ định checkpoint cụ thể
python swap_demo.py --checkpoint weights/custom_model.pth --source face.jpg --target body.jpg

# Xem tất cả tùy chọn
python swap_demo.py --help
```

### Demo nhanh với ảnh có sẵn

```bash
# Sử dụng ảnh mặc định (nếu đã chuẩn bị)
python swap_demo.py
```

---

## 📁 Cấu trúc project

```
simswap-demo/
│
├── src/                          # Source code chính
│   ├── models/                   # Các mô hình deep learning
│   │   ├── __init__.py
│   │   └── simswap_model.py      # SimSwap Generator model
│   │
│   └── utils/                    # Các tiện ích
│       ├── __init__.py
│       └── face_detector.py      # Face detection & embedding
│
├── data/                         # Dữ liệu
│   ├── source/                   # Ảnh nguồn (mặt cần ghép)
│   └── target/                   # Ảnh đích (ảnh cần thay mặt)
│
├── weights/                      # Pretrained weights
│   └── simswap_official.pth      # SimSwap model weights
│
├── output/                       # Kết quả đầu ra
│
├── config/                       # File cấu hình (nếu có)
│
├── swap_demo.py                  # Script chính để chạy demo
├── download_weights.py           # Script tải pretrained weights
├── requirements.txt              # Python dependencies
├── README.md                     # File này
└── .gitignore                    # Git ignore file
```

---

## 🧠 Giải thích kỹ thuật

### Quy trình Face Swapping

```
┌─────────────────┐
│  Ảnh nguồn (A)  │ ──► Face Detector ──► ArcFace ──► Embedding (512-D)
└─────────────────┘                                          │
                                                             │
                                                             ▼
                                                   ┌─────────────────┐
                                                   │  SimSwap GAN    │
                                                   │   Generator     │
                                                   └─────────────────┘
                                                             │
┌─────────────────┐                                         │
│  Ảnh đích (B)   │ ───────────────────────────────────────►│
└─────────────────┘                                         │
                                                             ▼
                                                   ┌─────────────────┐
                                                   │ Ảnh kết quả (C) │
                                                   │  (Mặt A, thân B)│
                                                   └─────────────────┘
```

### Các thành phần chính

#### 1. Face Detector (InsightFace)

**Chức năng:**
- Phát hiện khuôn mặt trong ảnh
- Xác định vị trí: bounding box, keypoints (mắt, mũi, miệng)

**Code:**
```python
from src.utils.face_detector import FaceDetector

detector = FaceDetector(ctx_id=-1)  # -1 = CPU, 0 = GPU
faces = detector.detect_faces(image)
```

#### 2. Face Embedding (ArcFace)

**Chức năng:**
- Trích xuất **identity vector** (512 chiều) đại diện cho khuôn mặt
- Vector này chứa đặc trưng nhận dạng của người đó

**Kỹ thuật:**
- Sử dụng ArcFace loss (Additive Angular Margin Loss)
- Output: normalized vector (L2 norm = 1)

**Code:**
```python
embedding = detector.get_face_embedding(source_image)
# embedding.shape = (512,)
```

#### 3. SimSwap Generator (GAN)

**Kiến trúc:**

```
Input: (Target Image, Source Embedding)
│
├─► Encoder (Downsampling)
│     • Conv layers
│     • Instance Normalization
│     • ReLU activation
│     ▼ (256, 64, 64)
│
├─► ID Injection
│     • Inject source embedding vào latent space
│     • Kết hợp với target features
│     ▼ (256, 64, 64)
│
├─► Residual Blocks (9 blocks)
│     • Xử lý và transform features
│     ▼ (256, 64, 64)
│
└─► Decoder (Upsampling)
      • ConvTranspose layers
      • Tạo lại ảnh với mặt đã swap
      ▼ (3, 256, 256)

Output: Swapped Face Image
```

**Code:**
```python
from src.models.simswap_model import SimSwapModel

model = SimSwapModel(checkpoint_path='weights/simswap.pth', device='cpu')
swapped = model.swap_face(source_embedding, target_image)
```

### Tại sao SimSwap hiệu quả?

1. **Không cần huấn luyện mỗi lần:**
   - Model đã được pretrained trên hàng triệu khuôn mặt
   - Chỉ cần embedding của mặt nguồn → swap ngay

2. **Bảo toàn chi tiết:**
   - Residual blocks giữ lại texture và lighting của ảnh đích
   - Chỉ thay đổi identity (mặt người)

3. **Chất lượng cao:**
   - GAN-based → tạo ảnh realistic
   - Instance Normalization → ổn định màu sắc

---

## ❓ Câu hỏi thường gặp

### 1. **Tại sao không tìm thấy khuôn mặt?**

**Nguyên nhân:**
- Ảnh mờ, tối, hoặc khuôn mặt quay nghiêng quá nhiều
- Khuôn mặt quá nhỏ trong ảnh

**Giải pháp:**
- Sử dụng ảnh có khuôn mặt rõ ràng, nhìn thẳng
- Ảnh có độ phân giải tối thiểu 256x256 pixels

### 2. **Demo chạy chậm trên CPU?**

**Bình thường:**
- CPU: ~10-30 giây/ảnh
- GPU: ~1-3 giây/ảnh

**Tăng tốc:**
- Sử dụng GPU: thêm flag `--gpu`
- Cài PyTorch với CUDA support

### 3. **Kết quả không giống thật?**

**Nguyên nhân:**
- Chưa load pretrained weights (đang dùng random weights)
- Ảnh nguồn và đích có góc nhìn/ánh sáng quá khác biệt

**Giải pháp:**
- Đảm bảo đã tải và load đúng pretrained weights
- Chọn ảnh nguồn và đích có điều kiện tương đồng

### 4. **Lỗi Out of Memory (OOM)?**

**Giải pháp:**
- Giảm resolution ảnh xuống 512x512 hoặc nhỏ hơn
- Chạy trên CPU thay vì GPU (nếu GPU RAM không đủ)

### 5. **Có thể swap nhiều mặt cùng lúc không?**

**Hiện tại:**
- Demo này chỉ swap mặt lớn nhất trong ảnh

**Mở rộng:**
- Bạn có thể modify code để detect và swap tất cả mặt
- Xem function `detect_faces()` trong `face_detector.py`

---

## 🎓 Sử dụng cho giảng dạy

### Đề xuất bài giảng

**Bài 1: Giới thiệu Face Recognition & Embedding**
- Giải thích Face Detection
- ArcFace và embedding vectors
- Demo: `src/utils/face_detector.py`

**Bài 2: Kiến trúc GAN**
- Generator và Discriminator
- Residual Networks
- Demo: `src/models/simswap_model.py`

**Bài 3: Face Swapping Pipeline**
- Workflow hoàn chỉnh
- Preprocessing và Postprocessing
- Demo: `swap_demo.py`

### Bài tập cho học viên

1. **Bài tập 1:** Viết code để swap nhiều mặt trong 1 ảnh
2. **Bài tập 2:** Thêm tính năng blend ảnh để kết quả tự nhiên hơn
3. **Bài tập 3:** Tạo video face swap (swap từng frame)

---

## 📚 Tài liệu tham khảo

### Papers

1. **SimSwap**
   - Paper: "SimSwap: An Efficient Framework For High Fidelity Face Swapping"
   - Link: https://arxiv.org/abs/2106.06340

2. **ArcFace**
   - Paper: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
   - Link: https://arxiv.org/abs/1801.07698

3. **InsightFace**
   - GitHub: https://github.com/deepinsight/insightface

### Repositories

- **SimSwap Official:** https://github.com/neuralchen/SimSwap
- **InsightFace:** https://github.com/deepinsight/insightface

### Tutorials

- PyTorch Documentation: https://pytorch.org/docs/
- Computer Vision with Deep Learning: https://cs231n.stanford.edu/

---

## 📝 License

Project này được tạo ra cho mục đích **học tập và nghiên cứu**.

- SimSwap model: Tuân theo license của [SimSwap official repo](https://github.com/neuralchen/SimSwap)
- InsightFace: MIT License

**Disclaimer:** Tác giả không chịu trách nhiệm về việc sử dụng sai mục đích công nghệ này.

---

## 🤝 Đóng góp

Nếu bạn muốn đóng góp cho project:

1. Fork repository
2. Tạo branch mới: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Tạo Pull Request

---

## 📧 Liên hệ

Nếu có câu hỏi hoặc gặp vấn đề, vui lòng:

- Tạo issue trên GitHub
- Email: your.email@example.com

---

## 🎉 Kết luận

Chúc bạn học tập vui vẻ với SimSwap Face Swap Demo!

**Happy Face Swapping! 🎭**

---

*Created with ❤️ for educational purposes*

*Last updated: 2024*

# 💻 Hướng dẫn cài đặt trên Windows

Hướng dẫn chi tiết từng bước cài đặt SimSwap Face Swap Demo trên Windows.

---

## 📋 Yêu cầu

- Windows 10 hoặc Windows 11
- Python 3.8 hoặc 3.9 (không dùng Python 3.10+)
- Khoảng 3GB dung lượng trống
- Kết nối Internet

---

## Bước 1: Cài đặt Python

### 1.1. Kiểm tra Python hiện có

Mở **Command Prompt** (cmd) hoặc **PowerShell** và gõ:

```bash
python --version
```

Nếu hiện `Python 3.8.x` hoặc `Python 3.9.x` → Bỏ qua bước này

### 1.2. Tải Python (nếu chưa có)

1. Truy cập: https://www.python.org/downloads/
2. Tải **Python 3.9.13** (khuyến nghị)
3. Chạy file cài đặt
4. **QUAN TRỌNG:** Tick vào ô **"Add Python to PATH"**
5. Click **Install Now**

### 1.3. Kiểm tra lại

```bash
python --version
pip --version
```

Phải hiện phiên bản Python và pip.

---

## Bước 2: Clone Repository

### Cách 1: Dùng Git (khuyến nghị)

**2.1. Cài Git:**
- Tải từ: https://git-scm.com/download/win
- Cài đặt với cấu hình mặc định

**2.2. Clone repository:**

```bash
git clone https://github.com/yourusername/simswap-demo.git
cd simswap-demo
```

### Cách 2: Tải ZIP

1. Vào GitHub repository
2. Click **Code** → **Download ZIP**
3. Giải nén vào thư mục bạn muốn
4. Mở cmd tại thư mục đó

---

## Bước 3: Tạo Virtual Environment (Khuyến nghị)

Virtual environment giúp tránh xung đột thư viện.

```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt (Windows cmd)
venv\Scripts\activate.bat

# Kích hoạt (Windows PowerShell)
venv\Scripts\Activate.ps1
```

**Lưu ý PowerShell:**
Nếu gặp lỗi "execution policy", chạy:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Sau khi kích hoạt, bạn sẽ thấy `(venv)` ở đầu dòng lệnh.

---

## Bước 4: Cài đặt Dependencies

### 4.1. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4.2. Cài đặt PyTorch (CPU version)

**Dành cho máy KHÔNG có GPU NVIDIA:**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Dành cho máy CÓ GPU NVIDIA:**

Kiểm tra CUDA version:
```bash
nvidia-smi
```

Cài PyTorch với CUDA (ví dụ CUDA 11.8):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 4.3. Cài đặt các thư viện khác

```bash
pip install -r requirements.txt
```

**Lưu ý:** Quá trình này mất 5-10 phút.

### 4.4. Xử lý lỗi thường gặp

**Lỗi: Microsoft Visual C++ required**

Giải pháp:
1. Tải và cài: https://aka.ms/vs/17/release/vc_redist.x64.exe
2. Khởi động lại máy
3. Chạy lại `pip install -r requirements.txt`

**Lỗi: dlib installation failed**

Giải pháp 1 (bỏ qua dlib):
```bash
# Xóa dòng dlib trong requirements.txt
# Hoặc:
pip install -r requirements.txt --no-deps
```

Giải pháp 2 (cài dlib từ wheel):
```bash
pip install https://github.com/sachadee/Dlib/raw/main/dlib-19.22.99-cp39-cp39-win_amd64.whl
```

---

## Bước 5: Tải Pretrained Weights

### 5.1. Chạy script hướng dẫn

```bash
python download_weights.py
```

Script sẽ hiển thị hướng dẫn tải weights.

### 5.2. Tải thủ công

**Cách 1: Từ GitHub**

1. Truy cập: https://github.com/neuralchen/SimSwap/releases
2. Tải file: `simswap_224_latest.pth`
3. Copy vào: `weights\simswap_official.pth`

**Cách 2: Từ Google Drive**

1. Truy cập: https://drive.google.com/drive/folders/1jV6_0FIMPC53FZ2HzZNJZGMe55bbu17R
2. Tải file weights
3. Copy vào thư mục `weights\`

---

## Bước 6: Chuẩn bị ảnh test

1. Tìm 2 ảnh:
   - **Ảnh 1:** Mặt bạn (hoặc bất kỳ ai) → Đặt vào `data\source\face.jpg`
   - **Ảnh 2:** Body/ảnh cần swap → Đặt vào `data\target\body.jpg`

2. Yêu cầu ảnh:
   - Format: JPG hoặc PNG
   - Khuôn mặt rõ ràng, nhìn thẳng
   - Kích thước khuyến nghị: >= 512x512 pixels

---

## Bước 7: Chạy Demo

```bash
python swap_demo.py --source data\source\face.jpg --target data\target\body.jpg --output output\result.jpg
```

**Với GPU:**

```bash
python swap_demo.py --source data\source\face.jpg --target data\target\body.jpg --gpu
```

---

## Bước 8: Xem kết quả

Mở file: `output\result.jpg`

🎉 **Hoàn tất!**

---

## 🐛 Xử lý lỗi

### Lỗi: "No module named 'cv2'"

```bash
pip install opencv-python
```

### Lỗi: "InsightFace download failed"

Nguyên nhân: Mạng chậm hoặc bị chặn

Giải pháp:
1. Dùng VPN
2. Hoặc tải model thủ công:
   - Tải từ: https://github.com/deepinsight/insightface/releases
   - Giải nén vào: `C:\Users\[YourName]\.insightface\models\`

### Lỗi: "CUDA out of memory"

Giải pháp:
```bash
# Chạy trên CPU thay vì GPU
python swap_demo.py --source face.jpg --target body.jpg
```

### Lỗi: "No face detected"

Nguyên nhân: Ảnh không có mặt hoặc mặt không rõ

Giải pháp:
- Dùng ảnh có mặt rõ ràng hơn
- Mặt nhìn thẳng, không bị che

---

## 💡 Tips cho Windows

### Tắt Antivirus tạm thời

Một số antivirus chặn download model:
1. Tắt antivirus
2. Chạy lại script
3. Bật lại antivirus

### Dùng Anaconda (Alternative)

Nếu gặp nhiều vấn đề với pip:

```bash
# Tải Anaconda: https://www.anaconda.com/download
# Tạo môi trường mới:
conda create -n simswap python=3.9
conda activate simswap

# Cài đặt:
conda install pytorch torchvision -c pytorch
pip install -r requirements.txt
```

---

## 📊 Kiểm tra cài đặt

Chạy lệnh sau để kiểm tra:

```bash
python -c "import torch; import cv2; import numpy; print('✓ All dependencies installed successfully!')"
```

Nếu không có lỗi → Cài đặt thành công!

---

## 🎓 Các bước tiếp theo

1. Đọc `QUICKSTART.md` để sử dụng nhanh
2. Đọc `README.md` để hiểu chi tiết
3. Làm các bài lab trong thư mục `examples\`

---

## 📞 Hỗ trợ

Nếu vẫn gặp vấn đề:

1. Đọc kỹ thông báo lỗi
2. Google lỗi đó
3. Tạo issue trên GitHub với:
   - Thông báo lỗi đầy đủ
   - Phiên bản Python (`python --version`)
   - Phiên bản Windows
   - Các bước bạn đã làm

---

**Chúc bạn thành công! 🎭**

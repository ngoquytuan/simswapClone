# 🚀 Hướng dẫn nhanh - SimSwap Face Swap Demo

Hướng dẫn này giúp bạn chạy demo trong 5 phút!

---

## Bước 1: Cài đặt (2 phút)

```bash
# Clone repository (nếu chưa)
git clone https://github.com/yourusername/simswap-demo.git
cd simswap-demo

# Cài đặt dependencies
pip install -r requirements.txt
```

---

## Bước 2: Tải pretrained weights (2 phút)

### Chạy script tải weights:

```bash
python download_weights.py
```

### Hoặc tải thủ công:

1. Truy cập: https://github.com/neuralchen/SimSwap/releases
2. Tải file: `simswap_224_latest.pth`
3. Đặt vào: `weights/simswap_official.pth`

---

## Bước 3: Chuẩn bị ảnh (30 giây)

Đặt ảnh vào:
- **Ảnh nguồn** (mặt bạn muốn ghép): `data/source/face.jpg`
- **Ảnh đích** (ảnh cần thay mặt): `data/target/body.jpg`

**Lưu ý:**
- Ảnh phải có khuôn mặt rõ ràng
- Khuyến nghị: ảnh nhìn thẳng, ánh sáng tốt

---

## Bước 4: Chạy demo! (30 giây)

```bash
python swap_demo.py --source data/source/face.jpg --target data/target/body.jpg --output output/result.jpg
```

**Với GPU (nhanh hơn):**

```bash
python swap_demo.py --source data/source/face.jpg --target data/target/body.jpg --gpu
```

---

## Bước 5: Xem kết quả

Mở file: `output/result.jpg`

🎉 **Hoàn tất!**

---

## Xử lý lỗi thường gặp

### ❌ "Không tìm thấy khuôn mặt"

**Giải pháp:**
- Sử dụng ảnh có mặt rõ ràng hơn
- Đảm bảo mặt nhìn thẳng, không bị che

### ❌ "Out of memory"

**Giải pháp:**
- Giảm kích thước ảnh xuống 512x512
- Chạy trên CPU thay vì GPU

### ❌ "Kết quả không đẹp"

**Nguyên nhân:**
- Chưa load pretrained weights (đang dùng random weights)

**Giải pháp:**
- Đảm bảo đã tải và đặt đúng file weights

---

## Các lệnh hữu ích

```bash
# Xem tất cả tùy chọn
python swap_demo.py --help

# Chỉ định checkpoint cụ thể
python swap_demo.py --checkpoint weights/my_model.pth --source face.jpg --target body.jpg

# Sử dụng GPU
python swap_demo.py --gpu --source face.jpg --target body.jpg
```

---

## Tiếp theo?

Đọc tài liệu đầy đủ tại: [README.md](README.md)

---

**Happy Face Swapping! 🎭**

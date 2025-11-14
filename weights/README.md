# Pretrained Weights

Thư mục này chứa các pretrained weights cho SimSwap model.

## Cách tải weights

### Cách 1: Từ GitHub Releases (Khuyến nghị)

1. Truy cập: https://github.com/neuralchen/SimSwap/releases
2. Tải các file sau:
   - `simswap_224_latest.pth` hoặc
   - `checkpoints.zip` (giải nén và copy file .pth)

### Cách 2: Từ Google Drive

1. Truy cập: https://drive.google.com/drive/folders/1jV6_0FIMPC53FZ2HzZNJZGMe55bbu17R
2. Tải file weights
3. Đặt vào thư mục này

### Cách 3: Sử dụng script tự động

```bash
python download_weights.py
```

## Cấu trúc sau khi tải

```
weights/
├── README.md (file này)
└── simswap_official.pth (hoặc simswap_224_latest.pth)
```

## Kích thước file

- SimSwap weights: ~350MB

## Lưu ý

- File .pth rất lớn nên không được commit lên Git
- Mỗi người cần tự tải về máy local

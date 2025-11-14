"""
Script tự động tải pretrained weights cho SimSwap
=================================================
Script này giúp tải các file weights cần thiết:
1. SimSwap Generator weights
2. ArcFace model weights (để trích xuất face embedding)

Cách sử dụng:
    python download_weights.py

Tác giả: SimSwap Face Swap Demo Team
"""

import os
import sys
import logging
from pathlib import Path

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# URL của pretrained weights
WEIGHTS_URLS = {
    # SimSwap official weights từ Google Drive
    'simswap_official': {
        'url': 'https://drive.google.com/uc?id=1TKhN9kDvJEMPGhjs3dSjhM3MxQTU8Rbh',
        'filename': 'simswap_official.pth',
        'size': '~350MB',
        'description': 'SimSwap Generator pretrained weights (chính thức)'
    },

    # ArcFace model (InsightFace sẽ tự động tải)
    'arcface': {
        'auto_download': True,
        'description': 'ArcFace model (InsightFace sẽ tự động tải khi chạy lần đầu)'
    }
}


def download_file_from_google_drive(file_id, destination):
    """
    Tải file từ Google Drive

    Args:
        file_id (str): ID của file trên Google Drive
        destination (str): Đường dẫn lưu file
    """
    try:
        import gdown
        logger.info(f"Đang tải file vào {destination}...")
        gdown.download(id=file_id, output=destination, quiet=False)
        logger.info("✓ Tải file thành công!")
        return True
    except ImportError:
        logger.error("Lỗi: Chưa cài gdown. Vui lòng cài: pip install gdown")
        return False
    except Exception as e:
        logger.error(f"Lỗi khi tải file: {e}")
        return False


def download_weights():
    """
    Tải tất cả pretrained weights cần thiết
    """
    print("="*70)
    print("  SCRIPT TẢI PRETRAINED WEIGHTS CHO SIMSWAP")
    print("="*70)
    print()

    # Tạo thư mục weights nếu chưa có
    weights_dir = Path("weights")
    weights_dir.mkdir(exist_ok=True)
    logger.info(f"Thư mục weights: {weights_dir.absolute()}")
    print()

    # Hiển thị thông tin các weights cần tải
    print("Danh sách weights cần tải:")
    print("-" * 70)
    for name, info in WEIGHTS_URLS.items():
        if info.get('auto_download'):
            print(f"✓ {name}: {info['description']}")
        else:
            print(f"  {name}:")
            print(f"    • Mô tả: {info['description']}")
            print(f"    • Kích thước: {info['size']}")
            print(f"    • File đích: {info['filename']}")
    print("-" * 70)
    print()

    # Hướng dẫn tải thủ công
    print("="*70)
    print("HƯỚNG DẪN TẢI PRETRAINED WEIGHTS")
    print("="*70)
    print()
    print("Do giới hạn của Google Drive, bạn cần tải weights thủ công:")
    print()
    print("CÁCH 1: Tải từ GitHub Releases (Khuyến nghị)")
    print("-" * 70)
    print("1. Truy cập: https://github.com/neuralchen/SimSwap/releases")
    print("2. Tải các file sau:")
    print("   • simswap_224_latest.pth  (hoặc simswap_official.pth)")
    print("   • arcface_checkpoint.tar  (optional)")
    print("3. Đặt vào thư mục: weights/")
    print()

    print("CÁCH 2: Tải từ Google Drive")
    print("-" * 70)
    print("1. Truy cập link:")
    print("   https://drive.google.com/drive/folders/1jV6_0FIMPC53FZ2HzZNJZGMe55bbu17R")
    print("2. Tải file: checkpoints.zip")
    print("3. Giải nén và copy file .pth vào thư mục weights/")
    print()

    print("CÁCH 3: Sử dụng gdown (Tự động)")
    print("-" * 70)
    print("Chạy lệnh sau:")
    print()
    print("  pip install gdown")
    print("  gdown https://drive.google.com/uc?id=1TKhN9kDvJEMPGhjs3dSjhM3MxQTU8Rbh")
    print("  mv simswap*.pth weights/simswap_official.pth")
    print()

    print("="*70)
    print()

    # Kiểm tra weights hiện có
    print("Kiểm tra weights hiện có:")
    print("-" * 70)

    weights_found = False
    for file_path in weights_dir.glob("*.pth"):
        file_size = file_path.stat().st_size / (1024**2)  # MB
        print(f"✓ Tìm thấy: {file_path.name} ({file_size:.1f} MB)")
        weights_found = True

    if not weights_found:
        print("✗ Chưa có file weights nào")
        print("  Vui lòng tải theo hướng dẫn ở trên")
    print("-" * 70)
    print()

    # Kiểm tra InsightFace models
    print("Kiểm tra InsightFace models:")
    print("-" * 70)
    home = Path.home()
    insightface_dir = home / ".insightface" / "models"

    if insightface_dir.exists():
        models = list(insightface_dir.glob("*"))
        if models:
            print(f"✓ Tìm thấy InsightFace models tại: {insightface_dir}")
            for model in models:
                print(f"  • {model.name}")
        else:
            print(f"✓ Thư mục InsightFace tồn tại: {insightface_dir}")
            print("  (Models sẽ được tải tự động khi chạy lần đầu)")
    else:
        print("✓ InsightFace sẽ tự động tải models khi chạy demo lần đầu")
        print(f"  Models sẽ được lưu tại: {insightface_dir}")
    print("-" * 70)
    print()

    # Kết luận
    print("="*70)
    print("KẾT LUẬN")
    print("="*70)
    if weights_found:
        print("✓ Bạn đã có weights! Có thể chạy demo:")
        print("  python swap_demo.py")
    else:
        print("✗ Cần tải weights trước khi chạy demo")
        print("  Vui lòng làm theo hướng dẫn ở trên")
    print("="*70)
    print()


def main():
    """
    Hàm main
    """
    try:
        download_weights()
    except KeyboardInterrupt:
        print("\n\nĐã hủy bởi người dùng")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Lỗi: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

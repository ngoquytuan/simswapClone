"""
SimSwap Face Swap Demo - Script chính
======================================
Script này thực hiện face swapping giữa 2 ảnh:
- Ảnh nguồn (source): Ảnh chứa khuôn mặt bạn muốn ghép
- Ảnh đích (target): Ảnh bạn muốn thay mặt

Cách sử dụng:
    python swap_demo.py --source data/source/face1.jpg --target data/target/body1.jpg --output output/result.jpg

Hoặc chạy với cấu hình mặc định:
    python swap_demo.py

Tác giả: SimSwap Face Swap Demo Team
Ngày tạo: 2024
"""

import os
import sys
import argparse
import logging
import cv2
import torch
import numpy as np
from pathlib import Path

# Thêm thư mục src vào Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import modules tự viết
from utils.face_detector import FaceDetector
from models.simswap_model import SimSwapModel

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FaceSwapDemo:
    """
    Class chính để thực hiện Face Swap Demo
    ========================================

    Workflow:
    1. Load models (FaceDetector + SimSwap Generator)
    2. Đọc ảnh nguồn và trích xuất face embedding
    3. Đọc ảnh đích
    4. Thực hiện face swapping
    5. Lưu kết quả
    """

    def __init__(self, checkpoint_path=None, use_gpu=False):
        """
        Khởi tạo Face Swap Demo

        Args:
            checkpoint_path (str): Đường dẫn đến pretrained weights của SimSwap
            use_gpu (bool): Có sử dụng GPU không
        """
        logger.info("="*60)
        logger.info("KHỞI TẠO SIMSWAP FACE SWAP DEMO")
        logger.info("="*60)

        # Kiểm tra GPU
        self.device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'
        logger.info(f"Device: {self.device.upper()}")

        if use_gpu and not torch.cuda.is_available():
            logger.warning("GPU không khả dụng, sử dụng CPU thay thế")

        # Bước 1: Khởi tạo Face Detector
        logger.info("\n[1/2] Đang khởi tạo Face Detector...")
        ctx_id = 0 if self.device == 'cuda' else -1
        self.face_detector = FaceDetector(ctx_id=ctx_id)
        logger.info("✓ Face Detector đã sẵn sàng")

        # Bước 2: Khởi tạo SimSwap Model
        logger.info("\n[2/2] Đang khởi tạo SimSwap Model...")
        self.simswap_model = SimSwapModel(
            checkpoint_path=checkpoint_path,
            device=self.device
        )
        logger.info("✓ SimSwap Model đã sẵn sàng")

        logger.info("\n" + "="*60)
        logger.info("HỆ THỐNG ĐÃ SẴN SÀNG!")
        logger.info("="*60 + "\n")

    def swap_face(self, source_path, target_path, output_path):
        """
        Thực hiện face swapping

        Args:
            source_path (str): Đường dẫn ảnh nguồn (chứa mặt cần ghép)
            target_path (str): Đường dẫn ảnh đích (ảnh cần thay mặt)
            output_path (str): Đường dẫn lưu kết quả

        Returns:
            bool: True nếu thành công, False nếu thất bại
        """
        try:
            # ===========================================
            # BƯỚC 1: Đọc và xử lý ảnh nguồn
            # ===========================================
            logger.info(f"[BƯỚC 1] Đọc ảnh nguồn: {source_path}")

            # Kiểm tra file tồn tại
            if not os.path.exists(source_path):
                logger.error(f"Lỗi: Không tìm thấy file {source_path}")
                return False

            # Đọc ảnh
            source_img = cv2.imread(source_path)
            if source_img is None:
                logger.error(f"Lỗi: Không thể đọc ảnh {source_path}")
                return False

            logger.info(f"  ✓ Đã đọc ảnh nguồn: {source_img.shape}")

            # Trích xuất face embedding
            logger.info("  → Đang trích xuất face embedding...")
            source_embedding = self.face_detector.get_face_embedding(source_img)

            if source_embedding is None:
                logger.error("  ✗ Không tìm thấy khuôn mặt trong ảnh nguồn!")
                logger.error("  Vui lòng sử dụng ảnh có khuôn mặt rõ ràng, nhìn thẳng")
                return False

            logger.info(f"  ✓ Đã trích xuất embedding: shape {source_embedding.shape}")

            # ===========================================
            # BƯỚC 2: Đọc và xử lý ảnh đích
            # ===========================================
            logger.info(f"\n[BƯỚC 2] Đọc ảnh đích: {target_path}")

            # Kiểm tra file tồn tại
            if not os.path.exists(target_path):
                logger.error(f"Lỗi: Không tìm thấy file {target_path}")
                return False

            # Đọc ảnh
            target_img = cv2.imread(target_path)
            if target_img is None:
                logger.error(f"Lỗi: Không thể đọc ảnh {target_path}")
                return False

            logger.info(f"  ✓ Đã đọc ảnh đích: {target_img.shape}")

            # ===========================================
            # BƯỚC 3: Thực hiện Face Swapping
            # ===========================================
            logger.info("\n[BƯỚC 3] Đang thực hiện face swapping...")
            logger.info("  ⏳ Vui lòng đợi... (có thể mất vài giây)")

            # Gọi model để swap face
            swapped_img = self.simswap_model.swap_face(source_embedding, target_img)

            logger.info(f"  ✓ Face swapping hoàn tất! Output shape: {swapped_img.shape}")

            # ===========================================
            # BƯỚC 4: Lưu kết quả
            # ===========================================
            logger.info(f"\n[BƯỚC 4] Lưu kết quả: {output_path}")

            # Tạo thư mục output nếu chưa có
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
                logger.info(f"  ✓ Đã tạo thư mục: {output_dir}")

            # Lưu ảnh
            cv2.imwrite(output_path, swapped_img)
            logger.info(f"  ✓ Đã lưu ảnh kết quả: {output_path}")

            # ===========================================
            # HOÀN TẤT
            # ===========================================
            logger.info("\n" + "="*60)
            logger.info("✓✓✓ HOÀN TẤT FACE SWAPPING ✓✓✓")
            logger.info("="*60)
            logger.info(f"Kết quả đã được lưu tại: {output_path}")
            logger.info("="*60 + "\n")

            return True

        except Exception as e:
            logger.error(f"\n✗ Lỗi trong quá trình face swapping: {e}")
            import traceback
            traceback.print_exc()
            return False


def parse_arguments():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(
        description='SimSwap Face Swap Demo - Ghép mặt AI chất lượng cao',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  # Sử dụng ảnh mặc định
  python swap_demo.py

  # Chỉ định ảnh nguồn và đích
  python swap_demo.py --source data/source/my_face.jpg --target data/target/celebrity.jpg

  # Sử dụng GPU và chỉ định checkpoint
  python swap_demo.py --gpu --checkpoint weights/simswap.pth

Lưu ý:
  - Ảnh nguồn: Ảnh chứa khuôn mặt bạn muốn ghép
  - Ảnh đích: Ảnh bạn muốn thay mặt
  - Cần tải pretrained weights và đặt vào thư mục weights/
        """
    )

    parser.add_argument(
        '--source', '-s',
        type=str,
        default='data/source/source.jpg',
        help='Đường dẫn ảnh nguồn (chứa mặt cần ghép)'
    )

    parser.add_argument(
        '--target', '-t',
        type=str,
        default='data/target/target.jpg',
        help='Đường dẫn ảnh đích (ảnh cần thay mặt)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output/swapped.jpg',
        help='Đường dẫn lưu ảnh kết quả'
    )

    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        default='weights/simswap_official.pth',
        help='Đường dẫn file pretrained weights (.pth)'
    )

    parser.add_argument(
        '--gpu',
        action='store_true',
        help='Sử dụng GPU (nếu có)'
    )

    return parser.parse_args()


def main():
    """
    Hàm main
    """
    # Parse arguments
    args = parse_arguments()

    print("\n" + "="*60)
    print("  SIMSWAP FACE SWAP DEMO")
    print("  Ghép mặt AI chất lượng cao")
    print("="*60 + "\n")

    # Hiển thị thông tin
    print("Cấu hình:")
    print(f"  • Ảnh nguồn:  {args.source}")
    print(f"  • Ảnh đích:   {args.target}")
    print(f"  • Ảnh kết quả: {args.output}")
    print(f"  • Checkpoint: {args.checkpoint}")
    print(f"  • Sử dụng GPU: {'Có' if args.gpu else 'Không'}")
    print()

    # Kiểm tra checkpoint (warning nếu không có)
    if not os.path.exists(args.checkpoint):
        logger.warning("="*60)
        logger.warning("⚠️  CẢNH BÁO: Không tìm thấy pretrained weights!")
        logger.warning("="*60)
        logger.warning(f"File không tồn tại: {args.checkpoint}")
        logger.warning("")
        logger.warning("Model sẽ chạy với random weights → Kết quả sẽ KHÔNG chính xác!")
        logger.warning("")
        logger.warning("Để có kết quả tốt, vui lòng:")
        logger.warning("  1. Tải pretrained weights từ:")
        logger.warning("     https://github.com/neuralchen/SimSwap/releases")
        logger.warning("  2. Đặt file .pth vào thư mục weights/")
        logger.warning("="*60 + "\n")

        # Hỏi user có muốn tiếp tục không
        response = input("Bạn có muốn tiếp tục với random weights? (y/n): ")
        if response.lower() != 'y':
            logger.info("Đã hủy. Vui lòng tải weights và thử lại.")
            return

    # Khởi tạo demo
    demo = FaceSwapDemo(
        checkpoint_path=args.checkpoint if os.path.exists(args.checkpoint) else None,
        use_gpu=args.gpu
    )

    # Thực hiện face swapping
    success = demo.swap_face(
        source_path=args.source,
        target_path=args.target,
        output_path=args.output
    )

    # Kết thúc
    if success:
        print("\n🎉 Thành công! Hãy mở file kết quả để xem:")
        print(f"   {args.output}\n")
        sys.exit(0)
    else:
        print("\n❌ Thất bại! Vui lòng kiểm tra lỗi ở trên.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Face Detector Module - Module phát hiện khuôn mặt
=================================================
Module này sử dụng InsightFace để:
1. Phát hiện khuôn mặt trong ảnh
2. Trích xuất embedding vector (512 chiều) đại diện cho khuôn mặt
3. Căn chỉnh (align) khuôn mặt

Tác giả: SimSwap Face Swap Demo
"""

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from typing import Optional, List, Tuple
import logging

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Class phát hiện và xử lý khuôn mặt

    Attributes:
        app (FaceAnalysis): InsightFace app để phát hiện mặt
        det_size (tuple): Kích thước ảnh khi detect (width, height)
        ctx_id (int): Device ID (0 = GPU đầu tiên, -1 = CPU)
    """

    def __init__(self, det_size=(640, 640), ctx_id=-1, model_name='buffalo_l'):
        """
        Khởi tạo Face Detector

        Args:
            det_size (tuple): Kích thước ảnh để detect, mặc định (640, 640)
            ctx_id (int): -1 cho CPU, 0 cho GPU đầu tiên
            model_name (str): Tên model InsightFace ('buffalo_l' khuyến nghị)
        """
        logger.info(f"Đang khởi tạo FaceDetector với model: {model_name}")
        logger.info(f"Device: {'GPU' if ctx_id >= 0 else 'CPU'}")

        # Khởi tạo FaceAnalysis app
        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.det_size = det_size
        self.ctx_id = ctx_id

        logger.info("FaceDetector đã sẵn sàng!")

    def detect_faces(self, img: np.ndarray) -> List:
        """
        Phát hiện tất cả khuôn mặt trong ảnh

        Args:
            img (np.ndarray): Ảnh đầu vào (BGR format từ cv2.imread)

        Returns:
            List: Danh sách các face object, mỗi face chứa:
                  - bbox: bounding box [x1, y1, x2, y2]
                  - kps: keypoints (5 điểm: 2 mắt, mũi, 2 góc miệng)
                  - det_score: confidence score
                  - embedding: face embedding vector 512-D
        """
        # InsightFace cần ảnh RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Phát hiện khuôn mặt
        faces = self.app.get(img_rgb)

        logger.info(f"Đã phát hiện {len(faces)} khuôn mặt trong ảnh")

        return faces

    def get_largest_face(self, img: np.ndarray) -> Optional[object]:
        """
        Lấy khuôn mặt lớn nhất trong ảnh (thường là mặt chính)

        Args:
            img (np.ndarray): Ảnh đầu vào

        Returns:
            Face object hoặc None nếu không tìm thấy mặt
        """
        faces = self.detect_faces(img)

        if len(faces) == 0:
            logger.warning("Không tìm thấy khuôn mặt nào trong ảnh")
            return None

        # Tìm face có diện tích bbox lớn nhất
        largest_face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))

        return largest_face

    def get_face_embedding(self, img: np.ndarray) -> Optional[np.ndarray]:
        """
        Trích xuất embedding vector của khuôn mặt lớn nhất

        Args:
            img (np.ndarray): Ảnh đầu vào

        Returns:
            np.ndarray: Vector embedding 512 chiều (normalized)
                       hoặc None nếu không tìm thấy mặt
        """
        face = self.get_largest_face(img)

        if face is None:
            return None

        # InsightFace trả về normed_embedding (đã normalize L2)
        embedding = face.normed_embedding

        logger.info(f"Đã trích xuất embedding vector, shape: {embedding.shape}")

        return embedding

    def draw_faces(self, img: np.ndarray, save_path: Optional[str] = None) -> np.ndarray:
        """
        Vẽ bounding box và keypoints lên ảnh để visualize

        Args:
            img (np.ndarray): Ảnh đầu vào
            save_path (str, optional): Đường dẫn lưu ảnh kết quả

        Returns:
            np.ndarray: Ảnh đã vẽ bounding box và keypoints
        """
        faces = self.detect_faces(img)
        img_draw = img.copy()

        for face in faces:
            # Vẽ bounding box
            bbox = face.bbox.astype(int)
            cv2.rectangle(img_draw, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

            # Vẽ confidence score
            score_text = f"{face.det_score:.2f}"
            cv2.putText(img_draw, score_text, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Vẽ keypoints (5 điểm)
            if hasattr(face, 'kps'):
                kps = face.kps.astype(int)
                for kp in kps:
                    cv2.circle(img_draw, tuple(kp), 3, (0, 0, 255), -1)

        # Lưu ảnh nếu có đường dẫn
        if save_path:
            cv2.imwrite(save_path, img_draw)
            logger.info(f"Đã lưu ảnh visualize tại: {save_path}")

        return img_draw

    def align_face(self, img: np.ndarray, target_size=(224, 224)) -> Optional[np.ndarray]:
        """
        Căn chỉnh (align) khuôn mặt về kích thước chuẩn

        Args:
            img (np.ndarray): Ảnh đầu vào
            target_size (tuple): Kích thước đầu ra

        Returns:
            np.ndarray: Ảnh khuôn mặt đã được align và resize
        """
        face = self.get_largest_face(img)

        if face is None:
            return None

        # Lấy bounding box
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # Crop khuôn mặt
        face_img = img[y1:y2, x1:x2]

        # Resize về target_size
        face_aligned = cv2.resize(face_img, target_size)

        return face_aligned


# Hàm tiện ích để sử dụng nhanh
def get_face_embedding_from_image(image_path: str, use_gpu: bool = False) -> Optional[np.ndarray]:
    """
    Hàm tiện ích: Đọc ảnh và trích xuất embedding trong 1 lệnh

    Args:
        image_path (str): Đường dẫn đến ảnh
        use_gpu (bool): Có sử dụng GPU không

    Returns:
        np.ndarray: Face embedding vector hoặc None
    """
    # Đọc ảnh
    img = cv2.imread(image_path)
    if img is None:
        logger.error(f"Không thể đọc ảnh tại: {image_path}")
        return None

    # Khởi tạo detector
    ctx_id = 0 if use_gpu else -1
    detector = FaceDetector(ctx_id=ctx_id)

    # Trích xuất embedding
    embedding = detector.get_face_embedding(img)

    return embedding


if __name__ == "__main__":
    # Demo test module
    print("="*60)
    print("DEMO: Face Detector Module")
    print("="*60)

    # Test với ảnh mẫu (bạn cần có ảnh test.jpg)
    test_image_path = "data/source/test.jpg"

    # Khởi tạo detector (CPU mode)
    detector = FaceDetector(ctx_id=-1)

    # Đọc ảnh
    img = cv2.imread(test_image_path)

    if img is not None:
        # Test detect faces
        faces = detector.detect_faces(img)
        print(f"\nSố khuôn mặt phát hiện: {len(faces)}")

        # Test get embedding
        embedding = detector.get_face_embedding(img)
        if embedding is not None:
            print(f"Embedding shape: {embedding.shape}")
            print(f"Embedding norm: {np.linalg.norm(embedding):.4f}")

        # Test draw faces
        img_visualize = detector.draw_faces(img, save_path="output/face_detection_result.jpg")
        print("\nĐã lưu ảnh visualize tại: output/face_detection_result.jpg")
    else:
        print(f"Lỗi: Không tìm thấy ảnh test tại {test_image_path}")
        print("Vui lòng đặt ảnh test.jpg vào thư mục data/source/")

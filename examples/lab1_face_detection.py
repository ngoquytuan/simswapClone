"""
Lab 1: Face Detection và Face Embedding
========================================

Mục tiêu:
1. Học cách phát hiện khuôn mặt trong ảnh
2. Trích xuất face embedding (vector đặc trưng)
3. So sánh độ tương đồng giữa 2 khuôn mặt

Tác giả: SimSwap Face Swap Demo Team
"""

import sys
import os

# Thêm thư mục gốc vào Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import numpy as np
from src.utils.face_detector import FaceDetector


def lab1_detect_face():
    """
    Bài tập 1.1: Phát hiện khuôn mặt trong ảnh
    """
    print("="*60)
    print("LAB 1.1: PHÁT HIỆN KHUÔN MẶT")
    print("="*60)

    # TODO: Khởi tạo Face Detector
    # Gợi ý: detector = FaceDetector(ctx_id=-1)
    detector = FaceDetector(ctx_id=-1)

    # TODO: Đọc ảnh test
    # Gợi ý: img = cv2.imread('../data/source/test.jpg')
    img_path = '../data/source/test.jpg'

    if not os.path.exists(img_path):
        print(f"❌ Lỗi: Không tìm thấy ảnh test tại {img_path}")
        print("Vui lòng đặt ảnh test.jpg vào thư mục data/source/")
        return

    img = cv2.imread(img_path)

    # TODO: Phát hiện khuôn mặt
    # Gợi ý: faces = detector.detect_faces(img)
    faces = detector.detect_faces(img)

    print(f"\n✓ Đã phát hiện {len(faces)} khuôn mặt trong ảnh")

    # TODO: Vẽ bounding box lên ảnh
    # Gợi ý: result = detector.draw_faces(img, save_path='../output/lab1_detected.jpg')
    result = detector.draw_faces(img, save_path='../output/lab1_detected.jpg')

    print("\n✓ Đã lưu ảnh kết quả tại: output/lab1_detected.jpg")
    print("\n" + "="*60 + "\n")


def lab1_face_embedding():
    """
    Bài tập 1.2: Trích xuất Face Embedding
    """
    print("="*60)
    print("LAB 1.2: TRÍCH XUẤT FACE EMBEDDING")
    print("="*60)

    detector = FaceDetector(ctx_id=-1)

    # Đọc ảnh
    img_path = '../data/source/test.jpg'
    if not os.path.exists(img_path):
        print(f"❌ Lỗi: Không tìm thấy ảnh test")
        return

    img = cv2.imread(img_path)

    # TODO: Trích xuất face embedding
    # Gợi ý: embedding = detector.get_face_embedding(img)
    embedding = detector.get_face_embedding(img)

    if embedding is None:
        print("❌ Không tìm thấy khuôn mặt trong ảnh")
        return

    # Hiển thị thông tin embedding
    print(f"\n✓ Đã trích xuất face embedding")
    print(f"  • Shape: {embedding.shape}")
    print(f"  • Data type: {embedding.dtype}")
    print(f"  • L2 norm: {np.linalg.norm(embedding):.6f}")
    print(f"  • Min value: {embedding.min():.6f}")
    print(f"  • Max value: {embedding.max():.6f}")
    print(f"  • Mean value: {embedding.mean():.6f}")

    # Hiển thị 10 giá trị đầu tiên
    print(f"\n  • First 10 values:")
    print(f"    {embedding[:10]}")

    print("\n" + "="*60 + "\n")


def lab1_compare_faces():
    """
    Bài tập 1.3: So sánh độ tương đồng giữa 2 khuôn mặt
    """
    print("="*60)
    print("LAB 1.3: SO SÁNH KHUÔN MẶT")
    print("="*60)

    detector = FaceDetector(ctx_id=-1)

    # Đọc 2 ảnh để so sánh
    img1_path = '../data/source/test.jpg'
    img2_path = '../data/source/test.jpg'  # TODO: Thay bằng ảnh khác

    if not os.path.exists(img1_path):
        print(f"❌ Lỗi: Không tìm thấy ảnh 1")
        return

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    # Trích xuất embedding
    print("\nĐang trích xuất embedding ảnh 1...")
    embedding1 = detector.get_face_embedding(img1)

    print("Đang trích xuất embedding ảnh 2...")
    embedding2 = detector.get_face_embedding(img2)

    if embedding1 is None or embedding2 is None:
        print("❌ Không tìm thấy khuôn mặt trong 1 trong 2 ảnh")
        return

    # TODO: Tính độ tương đồng (cosine similarity)
    # Công thức: similarity = dot(embedding1, embedding2) / (norm(embedding1) * norm(embedding2))
    # Vì embedding đã được normalize (L2 norm = 1), nên: similarity = dot(embedding1, embedding2)
    # Gợi ý: similarity = np.dot(embedding1, embedding2)

    similarity = np.dot(embedding1, embedding2)

    print(f"\n✓ Độ tương đồng (Cosine Similarity): {similarity:.4f}")
    print("\nGiải thích:")
    if similarity > 0.6:
        print("  → Rất có thể là cùng 1 người")
    elif similarity > 0.4:
        print("  → Có thể là cùng 1 người (hoặc 2 người giống nhau)")
    else:
        print("  → Khác người")

    print("\n" + "="*60 + "\n")


def bonus_exercise():
    """
    Bài tập nâng cao: Nhận dạng khuôn mặt trong nhóm ảnh
    """
    print("="*60)
    print("BÀI TẬP NÂNG CAO: NHẬN DẠNG KHUÔN MẶT")
    print("="*60)

    print("\nYêu cầu:")
    print("1. Chuẩn bị 5 ảnh của 5 người khác nhau trong thư mục data/source/")
    print("2. Trích xuất embedding của tất cả")
    print("3. Tạo 'database' chứa embeddings")
    print("4. Nhập 1 ảnh mới, tìm người giống nhất trong database")

    print("\n💡 Gợi ý code:")
    print("""
    # Tạo database
    database = {}
    for person_name in ['alice', 'bob', 'charlie', 'david', 'eve']:
        img = cv2.imread(f'../data/source/{person_name}.jpg')
        embedding = detector.get_face_embedding(img)
        database[person_name] = embedding

    # Tìm kiếm
    query_img = cv2.imread('../data/source/query.jpg')
    query_embedding = detector.get_face_embedding(query_img)

    # So sánh với tất cả trong database
    best_match = None
    best_similarity = -1

    for name, embedding in database.items():
        similarity = np.dot(query_embedding, embedding)
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = name

    print(f"Người giống nhất: {best_match} (similarity: {best_similarity:.4f})")
    """)

    print("\n" + "="*60 + "\n")


def main():
    """
    Hàm main - chạy tất cả các lab
    """
    print("\n" + "🎓"*30)
    print("LAB 1: FACE DETECTION VÀ FACE EMBEDDING")
    print("🎓"*30 + "\n")

    # Chạy các bài tập
    lab1_detect_face()
    lab1_face_embedding()
    lab1_compare_faces()

    # Bài tập nâng cao
    bonus_exercise()

    print("✓ Hoàn thành Lab 1!")
    print("\nBài tập về nhà:")
    print("1. Thử với nhiều ảnh khác nhau")
    print("2. Làm bài tập nâng cao (nhận dạng trong database)")
    print("3. Viết báo cáo về cách hoạt động của Face Embedding\n")


if __name__ == "__main__":
    main()

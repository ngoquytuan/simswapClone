# Changelog

Tất cả thay đổi quan trọng của project sẽ được ghi lại ở đây.

Format dựa trên [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] - 2024-11-14

### Added - Tính năng mới

#### Core Features
- Module Face Detection với InsightFace
- Module Face Embedding với ArcFace (512-D vectors)
- SimSwap Generator model với kiến trúc GAN
- Script demo chính `swap_demo.py` để face swapping
- Script `download_weights.py` hỗ trợ tải pretrained weights

#### Documentation
- README.md: Hướng dẫn đầy đủ về project
- QUICKSTART.md: Hướng dẫn nhanh 5 phút
- TEACHING_GUIDE.md: Tài liệu giảng dạy cho giáo viên
- INSTALL_WINDOWS.md: Hướng dẫn cài đặt chi tiết trên Windows

#### Examples & Labs
- Lab 1: Face Detection và Face Embedding
- Lab 2: Kiến trúc SimSwap Model
- Bài tập về nhà cho học viên

#### Configuration
- File config.yaml cho cấu hình linh hoạt
- File .gitignore đầy đủ
- requirements.txt với tất cả dependencies

#### Code Quality
- Comment tiếng Việt đầy đủ trong toàn bộ code
- Docstrings cho tất cả functions và classes
- Type hints cho parameters
- Logging system hoàn chỉnh

### Changed - Thay đổi

- N/A (phiên bản đầu tiên)

### Fixed - Sửa lỗi

- N/A (phiên bản đầu tiên)

### Security - Bảo mật

- Thêm disclaimer về sử dụng đạo đức trong LICENSE
- Warning về pretrained weights trong README

---

## [Unreleased] - Kế hoạch tương lai

### Planned Features

- [ ] Video face swapping (xử lý từng frame)
- [ ] Multi-face swapping (swap nhiều mặt cùng lúc)
- [ ] Face blending để kết quả tự nhiên hơn
- [ ] Web UI với Gradio/Streamlit
- [ ] REST API cho face swapping
- [ ] Docker container để dễ deploy
- [ ] Pretrained weights optimizer (model quantization)
- [ ] Real-time face swap với webcam

### Improvements

- [ ] Tối ưu tốc độ inference
- [ ] Hỗ trợ batch processing
- [ ] Tăng cường postprocessing (color matching, sharpening)
- [ ] Thêm unit tests
- [ ] CI/CD pipeline
- [ ] Multilingual documentation (English version)

---

## Contributing

Nếu bạn muốn đóng góp, vui lòng:

1. Fork repository
2. Tạo branch mới cho feature
3. Commit changes
4. Tạo Pull Request
5. Update CHANGELOG.md

---

## Version Format

Format version: `MAJOR.MINOR.PATCH`

- **MAJOR:** Breaking changes (không tương thích ngược)
- **MINOR:** Thêm features mới (tương thích ngược)
- **PATCH:** Bug fixes (tương thích ngược)

---

*Last updated: 2024-11-14*

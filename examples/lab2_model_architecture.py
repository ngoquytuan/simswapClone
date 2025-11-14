"""
Lab 2: Kiến trúc SimSwap Model
==============================

Mục tiêu:
1. Hiểu kiến trúc Generator của SimSwap
2. Tính toán số parameters
3. Phân tích forward pass

Tác giả: SimSwap Face Swap Demo Team
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from src.models.simswap_model import SimSwapGenerator, ResBlock


def lab2_understand_resblock():
    """
    Bài tập 2.1: Hiểu Residual Block
    """
    print("="*60)
    print("LAB 2.1: RESIDUAL BLOCK")
    print("="*60)

    # TODO: Khởi tạo ResBlock với 256 channels
    # Gợi ý: res_block = ResBlock(dim=256)
    res_block = ResBlock(dim=256)

    # Tạo input giả
    x = torch.randn(1, 256, 64, 64)  # (batch, channels, height, width)

    # Forward pass
    output = res_block(x)

    print("\nResidual Block:")
    print(f"  • Input shape:  {x.shape}")
    print(f"  • Output shape: {output.shape}")

    # TODO: Đếm số parameters
    # Gợi ý: total_params = sum(p.numel() for p in res_block.parameters())
    total_params = sum(p.numel() for p in res_block.parameters())

    print(f"  • Total parameters: {total_params:,}")

    # Giải thích
    print("\nGiải thích:")
    print("  Residual Block sử dụng skip connection:")
    print("  output = input + Conv(Conv(input))")
    print("  → Giúp gradient flow tốt hơn trong quá trình training")
    print("  → Cho phép train deep network (hàng trăm layers)")

    print("\n" + "="*60 + "\n")


def lab2_generator_architecture():
    """
    Bài tập 2.2: Phân tích kiến trúc Generator
    """
    print("="*60)
    print("LAB 2.2: SIMSWAP GENERATOR ARCHITECTURE")
    print("="*60)

    # TODO: Khởi tạo Generator
    # Gợi ý: generator = SimSwapGenerator(...)
    generator = SimSwapGenerator(
        input_nc=3,      # RGB
        output_nc=3,     # RGB
        ngf=64,          # Base number of filters
        n_blocks=9,      # Số residual blocks
        img_size=256     # Kích thước ảnh
    )

    print("\nGenerator Architecture:")
    print("-" * 60)

    # TODO: Đếm tổng số parameters
    total_params = sum(p.numel() for p in generator.parameters())
    trainable_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)

    print(f"  • Total parameters:     {total_params:,}")
    print(f"  • Trainable parameters: {trainable_params:,}")
    print(f"  • Model size:           {total_params * 4 / (1024**2):.2f} MB (float32)")

    # Phân tích từng phần
    print("\nCác thành phần chính:")

    # Encoder
    encoder_params = sum(p.numel() for p in generator.encoder.parameters())
    print(f"  1. Encoder:          {encoder_params:,} params")

    # ID Injection
    id_params = sum(p.numel() for p in generator.id_injection.parameters())
    print(f"  2. ID Injection:     {id_params:,} params")

    # Residual Blocks
    res_params = sum(p.numel() for p in generator.res_blocks.parameters())
    print(f"  3. Residual Blocks:  {res_params:,} params")

    # Decoder
    decoder_params = sum(p.numel() for p in generator.decoder.parameters())
    print(f"  4. Decoder:          {decoder_params:,} params")

    print("\n" + "="*60 + "\n")


def lab2_forward_pass():
    """
    Bài tập 2.3: Phân tích Forward Pass
    """
    print("="*60)
    print("LAB 2.3: FORWARD PASS")
    print("="*60)

    generator = SimSwapGenerator()

    # Tạo input giả
    batch_size = 2
    target_img = torch.randn(batch_size, 3, 256, 256)  # Ảnh đích
    source_embedding = torch.randn(batch_size, 512)    # Face embedding

    print("\nInput:")
    print(f"  • Target image:      {target_img.shape}")
    print(f"  • Source embedding:  {source_embedding.shape}")

    # TODO: Forward pass
    # Gợi ý: output = generator(target_img, source_embedding)
    with torch.no_grad():
        output = generator(target_img, source_embedding)

    print(f"\nOutput:")
    print(f"  • Swapped image:     {output.shape}")
    print(f"  • Value range:       [{output.min():.4f}, {output.max():.4f}]")

    # Phân tích từng bước
    print("\nQuy trình xử lý:")
    print("  1. Encoder:          (3, 256, 256) → (256, 64, 64)")
    print("  2. ID Injection:     (512,) → (256, 64, 64)")
    print("  3. Combine:          (256, 64, 64) + (256, 64, 64) → (256, 64, 64)")
    print("  4. Residual Blocks:  (256, 64, 64) → (256, 64, 64)")
    print("  5. Decoder:          (256, 64, 64) → (3, 256, 256)")

    print("\n" + "="*60 + "\n")


def lab2_visualize_architecture():
    """
    Bài tập 2.4: Visualize kiến trúc (nâng cao)
    """
    print("="*60)
    print("LAB 2.4: VISUALIZE ARCHITECTURE")
    print("="*60)

    generator = SimSwapGenerator()

    print("\nĐể visualize kiến trúc, bạn có thể:")
    print("\n1. In ra toàn bộ kiến trúc:")
    print("   print(generator)")

    print("\n2. Sử dụng torchsummary:")
    print("   from torchsummary import summary")
    print("   summary(generator, [(3, 256, 256), (512,)])")

    print("\n3. Vẽ computation graph:")
    print("   from torchviz import make_dot")
    print("   dot = make_dot(output, params=dict(generator.named_parameters()))")
    print("   dot.render('generator_graph')")

    print("\n💡 Bài tập:")
    print("   Cài đặt torchsummary và in ra thông tin chi tiết:")
    print("   pip install torchsummary")

    print("\n" + "="*60 + "\n")


def bonus_exercise():
    """
    Bài tập nâng cao: Tính FLOPs
    """
    print("="*60)
    print("BÀI TẬP NÂNG CAO: TÍNH TOÁN FLOPS")
    print("="*60)

    print("\nFLOPs (Floating Point Operations) đo lường độ phức tạp tính toán")
    print("\n💡 Công thức tính FLOPs cho Conv2D:")
    print("   FLOPs = 2 × Cin × Cout × K × K × H × W")
    print("   Trong đó:")
    print("   • Cin:  Input channels")
    print("   • Cout: Output channels")
    print("   • K:    Kernel size")
    print("   • H, W: Output height, width")

    print("\n📝 Bài tập:")
    print("   1. Tính FLOPs cho Encoder")
    print("   2. Tính FLOPs cho Decoder")
    print("   3. Tính tổng FLOPs của toàn bộ Generator")
    print("   4. Ước lượng thời gian inference (với FLOPS của CPU/GPU)")

    print("\n💡 Tool hỗ trợ:")
    print("   pip install ptflops")
    print("   from ptflops import get_model_complexity_info")
    print("   macs, params = get_model_complexity_info(generator, ...)")

    print("\n" + "="*60 + "\n")


def main():
    """
    Hàm main
    """
    print("\n" + "🎓"*30)
    print("LAB 2: KIẾN TRÚC SIMSWAP MODEL")
    print("🎓"*30 + "\n")

    # Chạy các bài tập
    lab2_understand_resblock()
    lab2_generator_architecture()
    lab2_forward_pass()
    lab2_visualize_architecture()

    # Bài tập nâng cao
    bonus_exercise()

    print("✓ Hoàn thành Lab 2!")
    print("\nCâu hỏi ôn tập:")
    print("1. Residual Block hoạt động như thế nào?")
    print("2. Tại sao cần ID Injection layer?")
    print("3. So sánh số parameters của Encoder vs Decoder?")
    print("4. Vai trò của Instance Normalization là gì?\n")


if __name__ == "__main__":
    main()

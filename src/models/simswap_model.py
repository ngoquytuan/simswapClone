"""
SimSwap Model Module - Module mô hình SimSwap
==============================================
Module này chứa:
1. Kiến trúc mạng SimSwap Generator
2. Load pretrained weights
3. Forward pass để thực hiện face swapping

SimSwap sử dụng kiến trúc GAN-based với:
- Generator: Nhận face embedding + target image → tạo swapped face
- ArcFace: Trích xuất identity embedding (512-D vector)

Tác giả: SimSwap Face Swap Demo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import cv2
from PIL import Image
import logging
from typing import Optional, Tuple
import os

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResBlock(nn.Module):
    """
    Residual Block - Khối residual cơ bản trong Generator

    Cấu trúc: Conv → InstanceNorm → ReLU → Conv → InstanceNorm → Add(input)
    """

    def __init__(self, dim, use_bias=False):
        """
        Args:
            dim (int): Số channels
            use_bias (bool): Có sử dụng bias trong Conv không
        """
        super(ResBlock, self).__init__()

        # Khối Conv đầu tiên
        conv_block = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=0, bias=use_bias),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True)
        ]

        # Khối Conv thứ hai
        conv_block += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=0, bias=use_bias),
            nn.InstanceNorm2d(dim)
        ]

        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        """Forward pass với residual connection"""
        out = x + self.conv_block(x)  # Residual connection
        return out


class SimSwapGenerator(nn.Module):
    """
    SimSwap Generator Network
    ========================
    Kiến trúc:
    1. Encoder: Downsampling target image
    2. ID Injection: Inject face embedding vào latent space
    3. Decoder: Upsampling để tạo swapped face

    Input:
        - target_img: Ảnh đích (3, H, W)
        - source_embedding: Face embedding nguồn (512,)

    Output:
        - swapped_img: Ảnh đã swap mặt (3, H, W)
    """

    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9, img_size=256):
        """
        Args:
            input_nc (int): Số channels đầu vào (RGB = 3)
            output_nc (int): Số channels đầu ra (RGB = 3)
            ngf (int): Số filters cơ bản (generator filters)
            n_blocks (int): Số residual blocks
            img_size (int): Kích thước ảnh (256x256)
        """
        super(SimSwapGenerator, self).__init__()

        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf
        self.img_size = img_size

        # ===== ENCODER (Downsampling) =====
        # Conv đầu tiên: 3 → 64 channels
        encoder = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True)
        ]

        # Downsampling: 64 → 128 → 256 channels
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            encoder += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(True)
            ]

        self.encoder = nn.Sequential(*encoder)

        # ===== ID INJECTION LAYER =====
        # Chuyển face embedding (512) thành feature map
        mult = 2 ** n_downsampling  # mult = 4
        self.id_injection = nn.Sequential(
            nn.Linear(512, ngf * mult * 64 * 64),  # 512 → 256*64*64
            nn.ReLU(True)
        )

        # ===== RESIDUAL BLOCKS (Transformation) =====
        # Xử lý feature maps với residual blocks
        res_blocks = []
        for i in range(n_blocks):
            res_blocks += [ResBlock(ngf * mult)]

        self.res_blocks = nn.Sequential(*res_blocks)

        # ===== DECODER (Upsampling) =====
        decoder = []

        # Upsampling: 256 → 128 → 64 channels
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            decoder += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                 kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(int(ngf * mult / 2)),
                nn.ReLU(True)
            ]

        # Conv cuối cùng: 64 → 3 channels
        decoder += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()  # Output [-1, 1]
        ]

        self.decoder = nn.Sequential(*decoder)

        logger.info("SimSwap Generator đã được khởi tạo")

    def forward(self, target_img, source_embedding):
        """
        Forward pass - Thực hiện face swapping

        Args:
            target_img (torch.Tensor): Ảnh đích (B, 3, H, W) - range [-1, 1]
            source_embedding (torch.Tensor): Face embedding nguồn (B, 512)

        Returns:
            torch.Tensor: Ảnh đã swap mặt (B, 3, H, W) - range [-1, 1]
        """
        # Bước 1: Encode target image
        target_features = self.encoder(target_img)  # (B, 256, 64, 64)

        # Bước 2: Inject source identity
        id_features = self.id_injection(source_embedding)  # (B, 256*64*64)
        id_features = id_features.view(-1, self.ngf * 4, 64, 64)  # (B, 256, 64, 64)

        # Bước 3: Kết hợp target features và identity features
        combined_features = target_features + id_features  # Element-wise addition

        # Bước 4: Transform với residual blocks
        transformed_features = self.res_blocks(combined_features)

        # Bước 5: Decode thành ảnh
        swapped_img = self.decoder(transformed_features)  # (B, 3, H, W)

        return swapped_img


class SimSwapModel:
    """
    Wrapper class để sử dụng SimSwap model dễ dàng hơn
    ==================================================
    Class này bao gồm:
    1. Load pretrained weights
    2. Preprocessing ảnh
    3. Postprocessing ảnh
    4. Interface đơn giản để swap face
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = 'cpu'):
        """
        Khởi tạo SimSwap Model

        Args:
            checkpoint_path (str): Đường dẫn đến file weights (.pth)
            device (str): 'cpu' hoặc 'cuda'
        """
        self.device = torch.device(device)
        logger.info(f"Khởi tạo SimSwap Model trên device: {device}")

        # Khởi tạo Generator
        self.generator = SimSwapGenerator(
            input_nc=3,
            output_nc=3,
            ngf=64,
            n_blocks=9,
            img_size=256
        ).to(self.device)

        # Load pretrained weights nếu có
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_weights(checkpoint_path)
        else:
            logger.warning("Không tìm thấy checkpoint, sử dụng random weights")
            logger.warning("Model sẽ không hoạt động đúng! Vui lòng tải pretrained weights")

        # Set về evaluation mode
        self.generator.eval()

        # Transform để preprocess ảnh
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1]
        ])

        logger.info("SimSwap Model đã sẵn sàng!")

    def load_weights(self, checkpoint_path: str):
        """
        Load pretrained weights từ file .pth

        Args:
            checkpoint_path (str): Đường dẫn đến file weights
        """
        logger.info(f"Đang load weights từ: {checkpoint_path}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Load state dict
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                self.generator.load_state_dict(checkpoint['state_dict'])
            else:
                self.generator.load_state_dict(checkpoint)

            logger.info("Load weights thành công!")

        except Exception as e:
            logger.error(f"Lỗi khi load weights: {e}")
            raise

    def preprocess_image(self, img: np.ndarray) -> torch.Tensor:
        """
        Tiền xử lý ảnh: BGR → RGB → Normalize → Tensor

        Args:
            img (np.ndarray): Ảnh từ cv2.imread (BGR format)

        Returns:
            torch.Tensor: Tensor đã normalize (1, 3, 256, 256)
        """
        # Chuyển BGR → RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Chuyển sang PIL Image
        img_pil = Image.fromarray(img_rgb)

        # Apply transform
        img_tensor = self.transform(img_pil)

        # Thêm batch dimension
        img_tensor = img_tensor.unsqueeze(0)  # (1, 3, 256, 256)

        return img_tensor.to(self.device)

    def postprocess_image(self, img_tensor: torch.Tensor) -> np.ndarray:
        """
        Hậu xử lý ảnh: Tensor → Denormalize → NumPy array

        Args:
            img_tensor (torch.Tensor): Tensor output từ model (1, 3, H, W)

        Returns:
            np.ndarray: Ảnh BGR format để cv2.imwrite
        """
        # Loại bỏ batch dimension
        img = img_tensor.squeeze(0)  # (3, H, W)

        # Denormalize: [-1, 1] → [0, 1]
        img = (img + 1) / 2.0

        # Clamp về [0, 1]
        img = torch.clamp(img, 0, 1)

        # Chuyển sang NumPy: (3, H, W) → (H, W, 3)
        img_np = img.permute(1, 2, 0).cpu().numpy()

        # Chuyển [0, 1] → [0, 255]
        img_np = (img_np * 255).astype(np.uint8)

        # Chuyển RGB → BGR
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        return img_bgr

    @torch.no_grad()
    def swap_face(self, source_embedding: np.ndarray, target_img: np.ndarray) -> np.ndarray:
        """
        Thực hiện face swapping

        Args:
            source_embedding (np.ndarray): Face embedding nguồn (512,)
            target_img (np.ndarray): Ảnh đích (BGR format)

        Returns:
            np.ndarray: Ảnh đã swap mặt (BGR format)
        """
        # Preprocess target image
        target_tensor = self.preprocess_image(target_img)

        # Chuyển embedding sang tensor
        embedding_tensor = torch.from_numpy(source_embedding).float().unsqueeze(0).to(self.device)

        # Forward pass
        with torch.no_grad():
            swapped_tensor = self.generator(target_tensor, embedding_tensor)

        # Postprocess
        swapped_img = self.postprocess_image(swapped_tensor)

        return swapped_img


if __name__ == "__main__":
    # Demo test module
    print("="*60)
    print("DEMO: SimSwap Model Module")
    print("="*60)

    # Test khởi tạo model
    model = SimSwapModel(device='cpu')

    print(f"\nSố parameters trong Generator: {sum(p.numel() for p in model.generator.parameters()):,}")

    # Test forward pass với random input
    dummy_img = torch.randn(1, 3, 256, 256)
    dummy_embedding = torch.randn(1, 512)

    output = model.generator(dummy_img, dummy_embedding)
    print(f"\nOutput shape: {output.shape}")
    print(f"Output range: [{output.min():.2f}, {output.max():.2f}]")

    print("\n✓ SimSwap Model hoạt động bình thường!")
    print("\nLưu ý: Để sử dụng thực tế, cần load pretrained weights!")

"""
皱纹检测专用数据增强模块
针对医学图像分割任务优化，特别适用于眼部皱纹检测
"""

import numpy as np
import cv2
import random
import torch
import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter
from PIL import Image
from typing import Tuple, Optional


class WrinkleAugmentation:
    """
    皱纹检测专用数据增强类
    
    设计理念：
    1. 保持图像和mask的同步变换
    2. 针对皮肤纹理特征优化
    3. 增强细节特征的可见性
    4. 模拟真实场景的变化
    """
    
    def __init__(self, 
                 rotation_range: float = 15.0,
                 brightness_range: float = 0.2,
                 contrast_range: float = 0.2,
                 saturation_range: float = 0.2,
                 hue_range: float = 0.1,
                 gamma_range: float = 0.3,
                 noise_std: float = 0.02,
                 elastic_alpha: float = 50.0,
                 elastic_sigma: float = 5.0,
                 blur_kernel_size: int = 3,
                 sharpen_alpha: float = 0.5,
                 apply_prob: float = 0.8):
        """
        初始化数据增强参数
        
        Args:
            rotation_range: 旋转角度范围 (度)
            brightness_range: 亮度调整范围 (±比例)
            contrast_range: 对比度调整范围 (±比例)
            saturation_range: 饱和度调整范围 (±比例)
            hue_range: 色调调整范围 (±比例)
            gamma_range: Gamma校正范围 (±比例)
            noise_std: 高斯噪声标准差
            elastic_alpha: 弹性变形强度
            elastic_sigma: 弹性变形平滑度
            blur_kernel_size: 模糊核大小
            sharpen_alpha: 锐化强度
            apply_prob: 单个增强操作的应用概率
        """
        self.rotation_range = rotation_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.hue_range = hue_range
        self.gamma_range = gamma_range
        self.noise_std = noise_std
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.blur_kernel_size = blur_kernel_size
        self.sharpen_alpha = sharpen_alpha
        self.apply_prob = apply_prob
        
    def elastic_transform(self, image: np.ndarray, mask: np.ndarray, 
                         alpha: float = 50, sigma: float = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        弹性变形 - 模拟皮肤的自然变形
        
        这种变形对皱纹检测特别重要，因为：
        1. 皮肤是柔性材料，会发生弹性变形
        2. 可以增加数据的多样性
        3. 帮助模型学习皱纹的不同形态
        
        Args:
            image: 输入图像 [H, W, C]
            mask: 输入mask [H, W]
            alpha: 变形强度
            sigma: 变形平滑度
            
        Returns:
            变形后的图像和mask
        """
        random_state = np.random.RandomState(None)
        shape = image.shape[:2]
        
        # 生成随机位移场
        dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        
        # 对图像应用变形
        if len(image.shape) == 3:
            transformed_image = np.zeros_like(image)
            for i in range(image.shape[2]):
                transformed_image[:,:,i] = cv2.remap(
                    image[:,:,i].astype(np.float32), 
                    (x + dx).astype(np.float32), 
                    (y + dy).astype(np.float32), 
                    cv2.INTER_LINEAR, 
                    borderMode=cv2.BORDER_REFLECT_101
                )
        else:
            transformed_image = cv2.remap(
                image.astype(np.float32), 
                (x + dx).astype(np.float32), 
                (y + dy).astype(np.float32), 
                cv2.INTER_LINEAR, 
                borderMode=cv2.BORDER_REFLECT_101
            )
        
        # 对mask应用相同变形 (使用最近邻插值保持标签完整性)
        transformed_mask = cv2.remap(
            mask.astype(np.float32), 
            (x + dx).astype(np.float32), 
            (y + dy).astype(np.float32), 
            cv2.INTER_NEAREST, 
            borderMode=cv2.BORDER_REFLECT_101
        )
        
        return transformed_image.astype(image.dtype), transformed_mask.astype(mask.dtype)

    def add_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        """
        添加高斯噪声 - 模拟传感器噪声和图像采集条件
        """
        noise = np.random.normal(0, self.noise_std, image.shape)
        noisy_image = image + noise
        return np.clip(noisy_image, 0, 1)

    def gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Gamma校正 - 调整图像的亮度分布
        对皮肤图像特别有用，可以增强或减弱细节
        """
        return np.power(image, gamma)

    def gaussian_blur(self, image: np.ndarray) -> np.ndarray:
        """高斯模糊 - 模拟对焦不准确的情况"""
        return cv2.GaussianBlur(image, (self.blur_kernel_size, self.blur_kernel_size), 0)

    def unsharp_mask(self, image: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        反锐化掩模 - 增强皱纹边缘
        对皱纹检测特别重要，可以：
        1. 增强细微的皱纹特征
        2. 提高边缘对比度
        3. 帮助模型学习更精细的特征
        """
        blurred = cv2.GaussianBlur(image, (0, 0), 2.0)
        sharpened = cv2.addWeighted(image, 1.0 + alpha, blurred, -alpha, 0)
        return np.clip(sharpened, 0, 1)

    def color_space_augmentation(self, image: np.ndarray) -> np.ndarray:
        """
        颜色空间增强组合
        模拟不同的光照条件和相机设置
        """
        augmented = image.copy()
        
        # 亮度调整
        if random.random() < self.apply_prob:
            brightness_factor = 1 + random.uniform(-self.brightness_range, self.brightness_range)
            augmented = np.clip(augmented * brightness_factor, 0, 1)
        
        # 对比度调整
        if random.random() < self.apply_prob:
            contrast_factor = 1 + random.uniform(-self.contrast_range, self.contrast_range)
            augmented = np.clip((augmented - 0.5) * contrast_factor + 0.5, 0, 1)
        
        # Gamma校正
        if random.random() < self.apply_prob:
            gamma = 1 + random.uniform(-self.gamma_range, self.gamma_range)
            augmented = self.gamma_correction(augmented, gamma)
        
        return augmented

    def geometric_augmentation(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        几何变换组合
        包括旋转、翻转等操作，确保图像和mask同步变换
        """
        aug_image, aug_mask = image.copy(), mask.copy()
        
        # 随机旋转
        if random.random() < self.apply_prob:
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            # 转换为PIL进行旋转
            img_pil = TF.to_pil_image(aug_image)
            mask_pil = TF.to_pil_image(aug_mask)
            
            img_pil = TF.rotate(img_pil, angle, fill=0)
            mask_pil = TF.rotate(mask_pil, angle, fill=0)
            
            aug_image = np.array(img_pil) / 255.0
            aug_mask = np.array(mask_pil)
        
        # TODO  因为考虑方向性问题，这边不做水平和垂直翻转

        # # 随机水平翻转
        # if random.random() < self.apply_prob:
        #     if random.random() < 0.5:
        #         aug_image = np.fliplr(aug_image)
        #         aug_mask = np.fliplr(aug_mask)
        
        # # 随机垂直翻转 (概率较低，因为皱纹有方向性)
        # if random.random() < self.apply_prob:
        #     if random.random() < 0.3:
        #         aug_image = np.flipud(aug_image)
        #         aug_mask = np.flipud(aug_mask)
        
        return aug_image, aug_mask

    def texture_augmentation(self, image: np.ndarray) -> np.ndarray:
        """
        纹理增强组合
        专门针对皮肤纹理特征
        """
        aug_image = image.copy()
        
        # 添加噪声
        if random.random() < self.apply_prob * 0.5:
            aug_image = self.add_gaussian_noise(aug_image)
        
        # 高斯模糊
        if random.random() < self.apply_prob * 0.3:
            aug_image = self.gaussian_blur(aug_image)
        
        # 锐化 (增强皱纹边缘)
        if random.random() < self.apply_prob * 0.4:
            aug_image = self.unsharp_mask(aug_image, self.sharpen_alpha)
        
        return aug_image

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        应用完整的数据增强流水线
        
        Args:
            image: 输入图像，可以是PIL Image或numpy数组
            mask: 输入mask，可以是PIL Image或numpy数组
            
        Returns:
            增强后的图像和mask (numpy数组格式)
        """
        # 确保输入是numpy数组
        if isinstance(image, Image.Image):
            image = np.array(image) / 255.0
        if isinstance(mask, Image.Image):
            mask = np.array(mask)
        
        # 确保数据类型
        image = image.astype(np.float32)
        mask = mask.astype(np.uint8)
        
        # 1. 几何变换 (图像和mask同步)
        if random.random() < self.apply_prob:
            image, mask = self.geometric_augmentation(image, mask)
        
        # 2. 弹性变形 (对皱纹检测特别重要)
        if random.random() < self.apply_prob * 0.7:
            alpha = random.uniform(20, self.elastic_alpha)
            sigma = random.uniform(3, self.elastic_sigma)
            image, mask = self.elastic_transform(image, mask, alpha, sigma)
        
        # 3. 颜色空间变换 (只对图像)
        if random.random() < self.apply_prob:
            image = self.color_space_augmentation(image)
        
        # 4. 纹理增强 (只对图像)
        if random.random() < self.apply_prob:
            image = self.texture_augmentation(image)
        
        # 确保输出范围正确
        image = np.clip(image, 0, 1)
        
        return image, mask


class AugmentationPresets:
    """预设的增强策略"""
    
    @staticmethod
    def light_augmentation():
        """轻度增强 - 适用于数据量较大的情况"""
        return WrinkleAugmentation(
            rotation_range=10,
            brightness_range=0.1,
            contrast_range=0.1,
            saturation_range=0.1,
            gamma_range=0.2,
            noise_std=0.01,
            elastic_alpha=30,
            elastic_sigma=4,
            apply_prob=0.6
        )
    
    @staticmethod
    def medium_augmentation():
        """中度增强 - 推荐的默认设置"""
        return WrinkleAugmentation(
            rotation_range=15,
            brightness_range=0.2,
            contrast_range=0.2,
            saturation_range=0.15,
            gamma_range=0.3,
            noise_std=0.02,
            elastic_alpha=50,
            elastic_sigma=5,
            apply_prob=0.8
        )
    
    @staticmethod
    def heavy_augmentation():
        """强度增强 - 适用于数据量较小的情况"""
        return WrinkleAugmentation(
            rotation_range=20,
            brightness_range=0.3,
            contrast_range=0.3,
            saturation_range=0.25,
            gamma_range=0.4,
            noise_std=0.03,
            elastic_alpha=70,
            elastic_sigma=6,
            apply_prob=0.9
        )
    
    @staticmethod
    def conservative_augmentation():
        """保守增强 - 最小化对原始数据的改变"""
        return WrinkleAugmentation(
            rotation_range=5,
            brightness_range=0.05,
            contrast_range=0.05,
            saturation_range=0.05,
            gamma_range=0.1,
            noise_std=0.005,
            elastic_alpha=20,
            elastic_sigma=3,
            apply_prob=0.5
        )


# def visualize_augmentation(image: np.ndarray, mask: np.ndarray, 
#                           augmentation: WrinkleAugmentation, 
#                           num_samples: int = 4):
#     """
#     可视化数据增强效果
    
#     Args:
#         image: 原始图像
#         mask: 原始mask
#         augmentation: 增强器
#         num_samples: 生成的样本数量
#     """
#     import matplotlib.pyplot as plt
    
#     fig, axes = plt.subplots(2, num_samples + 1, figsize=(15, 6))
    
#     # 显示原始图像
#     axes[0, 0].imshow(image)
#     axes[0, 0].set_title('Original Image')
#     axes[0, 0].axis('off')
    
#     axes[1, 0].imshow(mask, cmap='gray')
#     axes[1, 0].set_title('Original Mask')
#     axes[1, 0].axis('off')
    
#     # 显示增强后的图像
#     for i in range(num_samples):
#         aug_image, aug_mask = augmentation(image.copy(), mask.copy())
        
#         axes[0, i + 1].imshow(aug_image)
#         axes[0, i + 1].set_title(f'Augmented {i + 1}')
#         axes[0, i + 1].axis('off')
        
#         axes[1, i + 1].imshow(aug_mask, cmap='gray')
#         axes[1, i + 1].set_title(f'Augmented Mask {i + 1}')
#         axes[1, i + 1].axis('off')
    
#     plt.tight_layout()
#     plt.show()


# 使用示例
if __name__ == "__main__":
    # 创建不同强度的增强器
    light_aug = AugmentationPresets.light_augmentation()
    medium_aug = AugmentationPresets.medium_augmentation()
    heavy_aug = AugmentationPresets.heavy_augmentation()
    
    # 自定义增强器
    custom_aug = WrinkleAugmentation(
        rotation_range=12,
        brightness_range=0.15,
        elastic_alpha=40,
        apply_prob=0.75
    )
    
    print("数据增强模块已就绪!")
    print("可用的预设:")
    print("- AugmentationPresets.light_augmentation()")
    print("- AugmentationPresets.medium_augmentation()")
    print("- AugmentationPresets.heavy_augmentation()")
    print("- AugmentationPresets.conservative_augmentation()")
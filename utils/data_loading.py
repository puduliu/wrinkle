import logging
import numpy as np
import torch
from PIL import Image
from functools import lru_cache
from functools import partial
from itertools import repeat
from multiprocessing import Pool
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset
from tqdm import tqdm
import random
import albumentations as A
import cv2


def load_image(filename):
    ext = splitext(filename)[1]
    if ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def unique_mask_values(idx, mask_dir, mask_suffix):
    mask_file = list(mask_dir.glob(idx + mask_suffix + '.*'))[0]
    mask = np.asarray(load_image(mask_file))
    if mask.ndim == 2:
        return np.unique(mask)
    elif mask.ndim == 3:
        mask = mask.reshape(-1, mask.shape[-1])
        return np.unique(mask, axis=0)
    else:
        raise ValueError(f'Loaded masks should have 2 or 3 dimensions, found {mask.ndim}')


class BasicDataset(Dataset):
    def __init__(self, images_dir: str, mask_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        self.ids = [splitext(file)[0] for file in listdir(images_dir) if isfile(join(images_dir, file)) and not file.startswith('.')]
        if not self.ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.ids)} examples')
        logging.info('Scanning mask files to determine unique values')
        with Pool() as p:
            unique = list(tqdm(
                p.imap(partial(unique_mask_values, mask_dir=self.mask_dir, mask_suffix=self.mask_suffix), self.ids),
                total=len(self.ids)
            ))

        self.mask_values = list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))
        logging.info(f'Unique mask values: {self.mask_values}')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img = np.asarray(pil_img)

        if is_mask:
            mask = np.zeros((newH, newW), dtype=np.int64)
            for i, v in enumerate(mask_values):
                if img.ndim == 2:
                    mask[img == v] = i
                else:
                    mask[(img == v).all(-1)] = i

            return mask

        else:
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            else:
                img = img.transpose((2, 0, 1))

            if (img > 1).any():
                img = img / 255.0

            return img

    def __getitem__(self, idx):
        name = self.ids[idx]
        mask_file = list(self.mask_dir.glob(name + self.mask_suffix + '.*'))
        img_file = list(self.images_dir.glob(name + '.*'))

        assert len(img_file) == 1, f'Either no image or multiple images found for the ID {name}: {img_file}'
        assert len(mask_file) == 1, f'Either no mask or multiple masks found for the ID {name}: {mask_file}'
        mask = load_image(mask_file[0])
        img = load_image(img_file[0])

        assert img.size == mask.size, \
            f'Image and mask {name} should be the same size, but are {img.size} and {mask.size}'

        img = self.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }


class CarvanaDataset(BasicDataset):
    def __init__(self, images_dir, mask_dir, scale=1):
        super().__init__(images_dir, mask_dir, scale, mask_suffix='_mask')
        
        
from augmentation import WrinkleAugmentation, AugmentationPresets        

class AugmentedBasicDataset(BasicDataset):
    """带数据增强的BasicDataset - 最小修改版本"""
    
    def __init__(self, images_dir, mask_dir, scale=1.0, mask_suffix='', 
                 use_augmentation=True, augment_prob=0.5, augment_strategy='medium',
                 custom_aug_params=None):
        super().__init__(images_dir, mask_dir, scale, mask_suffix)
        self.use_augmentation = use_augmentation
        self.augment_prob = augment_prob
        
        # 创建数据增强器
        if self.use_augmentation:
            self.augmentation = WrinkleAugmentation(
                rotation_range=15,
                brightness_range=0.2,
                contrast_range=0.2,
                elastic_alpha=50,
                apply_prob=0.8
            )
            # self.augmentation = self._create_augmentation(augment_strategy, custom_aug_params)
        else:
            self.augmentation = None
    
    def _create_augmentation(self, strategy, custom_params=None):
        """根据策略创建数据增强器"""
        if strategy == 'light':
            return AugmentationPresets.light_augmentation()
        elif strategy == 'medium':
            return AugmentationPresets.medium_augmentation()
        elif strategy == 'heavy':
            return AugmentationPresets.heavy_augmentation()
        elif strategy == 'conservative':
            return AugmentationPresets.conservative_augmentation()
        elif strategy == 'custom' and custom_params:
            return WrinkleAugmentation(**custom_params)
        else:
            # 默认使用中度增强
            print(f"未知的增强策略 '{strategy}'，使用默认的中度增强")
            return AugmentationPresets.medium_augmentation()
        
    def __getitem__(self, idx):
        # 调用父类方法获取原始数据
        data = super().__getitem__(idx)
        
        # 如果启用增强且满足概率条件，应用数据增强
        if self.augmentation is not None and random.random() < self.augment_prob:
            # 将tensor转回numpy进行增强
            image_np = data['image'].permute(1, 2, 0).numpy()  # [C,H,W] -> [H,W,C]
            mask_np = data['mask'].numpy()
            
            # 应用数据增强
            aug_image, aug_mask = self.augmentation(image_np, mask_np)
            
            # 转回tensor
            data['image'] = torch.from_numpy(aug_image.transpose(2, 0, 1)).float()  # [H,W,C] -> [C,H,W]
            # data['mask'] = torch.from_numpy(aug_mask).long()
            data['mask'] = torch.from_numpy(aug_mask.copy()).long()

        
        return data
    
    


## TODO 只进行图像缩放
class SimpleScaleAugmentation:
    """简单的图像缩放数据增强"""
    
    def __init__(self, scale_range=(0.8, 1.2), target_size=None, prob=0.5):
        """
        Args:
            scale_range: 缩放范围，例如(0.8, 1.2)表示0.8倍到1.2倍
            target_size: 目标尺寸，如果为None则使用原图尺寸
            prob: 应用增强的概率
        """
        self.scale_range = scale_range
        self.target_size = target_size
        self.prob = prob
        
        # 使用albumentations定义变换
        self.transform = A.Compose([
            A.RandomScale(scale_limit=(scale_range[0]-1.0, scale_range[1]-1.0), p=1.0),
            
            ## TODO 不进行填充
            # A.PadIfNeeded(min_height=target_size[0] if target_size else 512, 
            #              min_width=target_size[1] if target_size else 512, 
            #              border_mode=cv2.BORDER_REFLECT, p=1.0),
            # A.CenterCrop(height=target_size[0] if target_size else 512, 
            #             width=target_size[1] if target_size else 512, p=1.0),
        ])
    
    def __call__(self, image, mask):
        """
        对图像和mask应用相同的缩放变换
        
        Args:
            image: numpy数组，形状为(H, W, C)
            mask: numpy数组，形状为(H, W)
        
        Returns:
            augmented_image, augmented_mask
        """
        if random.random() > self.prob:
            return image, mask
        
        # 确保输入是numpy数组
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()
        
        # 应用变换
        transformed = self.transform(image=image, mask=mask)
        
        return transformed['image'], transformed['mask']
    
class SimpleAugDataset(BasicDataset):
    """带简单缩放增强的BasicDataset - 仿照AugmentedBasicDataset模式"""
    
    def __init__(self, images_dir, mask_dir, scale=1.0, mask_suffix='', 
                 use_augmentation=True, augment_prob=0.5, 
                 scale_range=(0.8, 1.2), target_size=None,
                 augmentation_method='albumentations'):
        """
        Args:
            images_dir: 图像目录
            mask_dir: 标注目录  
            scale: 图像缩放比例
            mask_suffix: 标注文件后缀
            use_augmentation: 是否使用数据增强
            augment_prob: 增强概率
            scale_range: 缩放范围，例如(0.8, 1.2)
            target_size: 目标尺寸，如果为None则从数据中推断
            augmentation_method: 增强方法 'albumentations' 或 'pytorch'
        """
        super().__init__(images_dir, mask_dir, scale, mask_suffix)
        self.use_augmentation = use_augmentation
        self.augment_prob = augment_prob
        self.scale_range = scale_range
        self.augmentation_method = augmentation_method
        
        # 推断目标尺寸
        if target_size is None:
            # 从第一个样本推断尺寸
            sample_data = super().__getitem__(0)
            sample_image = sample_data['image']
            self.target_size = (sample_image.shape[1], sample_image.shape[2])  # (H, W)
        else:
            self.target_size = target_size
        
        # 创建数据增强器
        if self.use_augmentation:
            if augmentation_method == 'albumentations':
                self.augmentation = SimpleScaleAugmentation(
                    scale_range=scale_range,
                    target_size=self.target_size,
                    prob=1.0  # 在这里设为1.0，概率控制在__getitem__中
                )
            else:
                self.augmentation = TorchScaleAugmentation(
                    scale_range=scale_range,
                    prob=1.0
                )
            
            print(f"SimpleAugDataset初始化完成:")
            print(f"  - 增强方法: {augmentation_method}")
            print(f"  - 缩放范围: {scale_range}")
            print(f"  - 目标尺寸: {self.target_size}")
            print(f"  - 增强概率: {augment_prob}")
        else:
            self.augmentation = None
            print("SimpleAugDataset初始化完成: 未启用数据增强")
    
    def __getitem__(self, idx):
        """获取数据项，可能包含数据增强"""
        # 调用父类方法获取原始数据
        data = super().__getitem__(idx)
        
        # 如果启用增强且满足概率条件，应用数据增强
        if self.augmentation is not None and random.random() < self.augment_prob:
            try:
                if self.augmentation_method == 'albumentations':
                    # 转换为numpy格式进行增强
                    image_np = data['image'].permute(1, 2, 0).numpy()  # [C,H,W] -> [H,W,C]
                    mask_np = data['mask'].numpy()
                    
                    # 确保图像值在正确范围内
                    if image_np.max() <= 1.0:
                        image_np = (image_np * 255).astype(np.uint8)
                    
                    # 应用数据增强
                    aug_image, aug_mask = self.augmentation(image_np, mask_np)
                    
                    # 转回正确格式和tensor
                    if aug_image.max() > 1.0:
                        aug_image = aug_image.astype(np.float32) / 255.0
                    
                    data['image'] = torch.from_numpy(aug_image.transpose(2, 0, 1)).float()
                    data['mask'] = torch.from_numpy(aug_mask.copy()).long()
                
                else:  # pytorch方法
                    # 直接在tensor上操作
                    aug_image, aug_mask = self.augmentation(data['image'], data['mask'])
                    data['image'] = aug_image
                    data['mask'] = aug_mask
                    
            except Exception as e:
                # 如果增强失败，使用原始数据
                print(f"数据增强失败 (idx={idx}): {e}, 使用原始数据")
                pass
        
        return data
    
    
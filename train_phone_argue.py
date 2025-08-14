import argparse
import logging
import os
import random
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import wandb
from evaluate import evaluate
from unet import UNet
from utils.data_loading import BasicDataset, CarvanaDataset, AugmentedBasicDataset, SimpleAugDataset
from utils.dice_score import dice_loss





# 数据路径配置


# region = 'left_eye_rec'
# region = 'right_eye_rec'
region = 'left_cheek_rec'
# region = 'right_cheek_rec'

dir_img_train = Path(f'/home/s4129/lpd/wrinkle/datasets/pic/train/{region}')
dir_mask_train = Path(f'/home/s4129/lpd/wrinkle/datasets/mask/train/{region}')

dir_img_test = Path(f'/home/s4129/lpd/wrinkle/datasets/pic/test/{region}')
dir_mask_test = Path(f'/home/s4129/lpd/wrinkle/datasets/mask/test/{region}')

dir_checkpoint = Path('./checkpoints/')

os.environ["WANDB_MODE"] = "offline"


class WrinkleDetectionConfig:
    """皱纹检测专用配置类"""

    def __init__(self):
        # 训练参数（针对不平衡数据优化）
        # self.MAX_WEIGHT_RATIO = 10.0  # 皱纹像素权重上限
        self.MAX_WEIGHT_RATIO = 20.0  # 皱纹像素权重上限
        # self.MAX_WEIGHT_RATIO = 50.0  # 皱纹像素权重上限
        self.MIN_WEIGHT_RATIO = 2.0  # 皱纹像素权重下限
        self.DICE_WEIGHT = 1.5  # Dice损失权重


class WrinkleFocalLoss(nn.Module):
    """
    Focal Loss - 专门处理极不平衡数据
    特别适合皱纹检测这种前景像素极少的场景
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)

        # 计算alpha权重
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # 计算focal权重
        focal_weight = alpha_t * (1 - pt) ** self.gamma

        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def calculate_white_pixel_ratio(image):
    """
    计算图像中白色像素的比例
    Args:
        image: 输入的mask张量
    Returns:
        white_ratio: 白色像素比例 (0-1之间)
    """
    white_pixel_value = 1
    white_pixels = (image == white_pixel_value).sum().item()
    total_pixels = torch.numel(image)
    white_ratio = white_pixels / total_pixels

    return round(white_ratio, 3)


def calculate_wrinkle_weights(true_masks, config):
    """
    专门为皱纹检测计算类权重

    Args:
        true_masks: 真实mask张量
        config: 配置对象

    Returns:
        pos_weight: 正样本权重（皱纹像素）
        class_distribution: 类别分布信息
    """
    # 计算皱纹像素比例
    wrinkle_pixels = (true_masks == 1).sum().item()
    total_pixels = torch.numel(true_masks)
    wrinkle_ratio = wrinkle_pixels / total_pixels
    background_ratio = 1 - wrinkle_ratio

    if wrinkle_ratio == 0:
        pos_weight = config.MAX_WEIGHT_RATIO
    else:
        # 计算权重比例，但限制在合理范围内
        raw_ratio = background_ratio / wrinkle_ratio # 背景比例除以皱纹像素
        pos_weight = max(config.MIN_WEIGHT_RATIO, min(config.MAX_WEIGHT_RATIO, raw_ratio))

    class_distribution = {
        'wrinkle_ratio': wrinkle_ratio,
        'background_ratio': background_ratio,
        'pos_weight': pos_weight,
        'total_pixels': total_pixels,
        'wrinkle_pixels': wrinkle_pixels
    }

    return pos_weight, class_distribution


def create_criterion(n_classes, pos_weight, device, use_focal=False):
    """
    创建损失函数
    Args:
        n_classes: 类别数量
        pos_weight: 正样本权重
        device: 计算设备
        use_focal: 是否使用Focal Loss
    Returns:
        criterion: 损失函数
    """
    if n_classes == 1:
        if use_focal:
            return WrinkleFocalLoss(alpha=0.25, gamma=2.0) # WrinkleFocalLoss 没有使用 pos_weight
        else:
            pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        # 多分类情况
        weights = torch.tensor([1.0, pos_weight], dtype=torch.float32).to(device)
        return nn.CrossEntropyLoss(weight=weights)


def compute_combined_loss(pred_masks, true_masks, model, device, config, use_dynamic_weights=True, use_focal=False):
    if use_dynamic_weights:
        pos_weight, class_dist = calculate_wrinkle_weights(true_masks, config)
    else:
        pos_weight = 1.0
        class_dist = {'wrinkle_ratio': 0.1, 'pos_weight': 1.0}  # 默认值

    # 创建损失函数
    criterion = create_criterion(model.n_classes, pos_weight, device, use_focal) # TODO 使用use_focal的话，MAX_WEIGHT_RATIO应该不会起作用

    if model.n_classes == 1:
        # 二分类损失
        ce_loss = criterion(pred_masks.squeeze(1), true_masks.float())

        # Dice损失
        pred_sigmoid = torch.sigmoid(pred_masks.squeeze(1))
        dice_loss_val = dice_loss(pred_sigmoid, true_masks.float(), multiclass=False)

        # 组合损失
        total_loss = ce_loss + config.DICE_WEIGHT * dice_loss_val

        loss_components = {
            'ce_loss': ce_loss.item(),
            'dice_loss': dice_loss_val.item(),
            'total_loss': total_loss.item(),
            'pos_weight': pos_weight,
            'wrinkle_ratio': class_dist['wrinkle_ratio']
        }
    else:
        # 多分类损失
        ce_loss = criterion(pred_masks, true_masks)
        dice_loss_val = dice_loss(
            F.softmax(pred_masks, dim=1).float(),
            F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float(),
            multiclass=True
        )

        total_loss = ce_loss + config.DICE_WEIGHT * dice_loss_val

        loss_components = {
            'ce_loss': ce_loss.item(),
            'dice_loss': dice_loss_val.item(),
            'total_loss': total_loss.item(),
            'pos_weight': pos_weight,
            'wrinkle_ratio': class_dist['wrinkle_ratio']
        }

    return total_loss, loss_components


def train_model(
        model,
        device,
        epochs: int = 5,
        batch_size: int = 1,
        learning_rate: float = 1e-5,
        val_percent: float = 0.1,
        save_checkpoint: bool = True,
        img_scale: float = 0.5,
        amp: bool = False,
        weight_decay: float = 1e-6,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
        use_dynamic_weights: bool = True, # focal的时候用不到，根据像素比例计算损失的时候可以用到
        use_augmentation: bool = True,
        augment_prob: float = 0.5,       # 新增参数
        use_focal_loss: bool = False,
):
    # 创建配置
    config = WrinkleDetectionConfig()
    print("---------------------------use_augmentation = ", use_augmentation)
    # 1. 数据增强
    if use_augmentation:
        # 使用带增强的数据集
        train_set = SimpleAugDataset(
            dir_img_train, dir_mask_train, img_scale, # img_scale范围为[0.8,1.2], 概率为0.5
            use_augmentation=True, augment_prob=augment_prob
        )
    else:
        # 使用原来的数据集
        train_set = BasicDataset(dir_img_train, dir_mask_train, img_scale)


    test_set = BasicDataset(dir_img_test, dir_mask_test, img_scale)
        

    # 3. 创建数据加载器
    loader_args = dict(batch_size=batch_size, num_workers=min(os.cpu_count(), 8), pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    # val_loader = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)


    logging.info(f'''开始皱纹检测训练:
        训练轮数:        {epochs}
        批次大小:        {batch_size}
        学习率:          {learning_rate}
        保存检查点:      {save_checkpoint}
        设备:            {device.type}
        图像缩放:        {img_scale}
        混合精度:        {amp}
        动态权重:        {use_dynamic_weights}
        Focal Loss:      {use_focal_loss}
        最大权重比例:    {config.MAX_WEIGHT_RATIO}
        Dice损失权重:    {config.DICE_WEIGHT}
    ''')

    # 4. 设置优化器、学习率调度器等
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999)
    )
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=8, factor=0.5, verbose=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=8, factor=0.5)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)

    global_step = 0
    best_dice = 0.0

    # 5. 开始训练
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_ce_loss = 0
        epoch_dice_loss = 0
        skipped_images = 0 

        with tqdm(total=len(train_set), desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch['image'], batch['mask']

                # 🔥 关键修复1: 添加空白样本跳过逻辑
                wrinkle_pixels = (true_masks == 1).sum().item()
                total_pixels = torch.numel(true_masks)
                wrinkle_ratio = wrinkle_pixels / total_pixels
                
                if wrinkle_ratio < 0.001:  # 跳过几乎没有皱纹像素的样本
                    # print(f"[Warning] 皱纹像素比例过低 ({wrinkle_ratio:.4f}), 跳过此batch")
                    skipped_images += batch_size
                    pbar.update(batch_size)
                    continue

                # 验证输入通道数
                assert images.shape[1] == model.n_channels, \
                    f'网络定义为{model.n_channels}个输入通道，但加载的图像有{images.shape[1]}个通道'

                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
                    masks_pred = model(images)

                    # 🔥 关键修复2: 简化权重计算，防止异常值
                    try:
                        loss, loss_components = compute_combined_loss(
                            masks_pred, true_masks, model, device, config,
                            use_dynamic_weights, use_focal_loss
                        )
                    except Exception as e:
                        print(f"[Error] 损失计算失败: {e}, 跳过此batch")
                        continue

                # 🔥 关键修复3: 检查损失值是否有效
                if not torch.isfinite(loss):
                    print(f"[Warning] 检测到无效损失值: {loss.item()}, 跳过此batch")
                    continue

                # 反向传播
                optimizer.zero_grad(set_to_none=True)
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                grad_scaler.step(optimizer)
                grad_scaler.update()

                # 累积损失统计
                epoch_loss += loss.item()
                epoch_ce_loss += loss_components['ce_loss']
                epoch_dice_loss += loss_components['dice_loss']
                
                pbar.update(batch_size) # TODO 更新进度条
                
        print(f"Epoch {epoch} 完成，共跳过图像数量: {skipped_images}")
        # Epoch结束时保存检查点
        if save_checkpoint and epoch % 100 == 0:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            state_dict = model.state_dict()
            state_dict['mask_values'] = train_set.mask_values
            if use_focal_loss:
                torch.save(state_dict, str(dir_checkpoint / f'epoch_{epoch}_{region}_focal_{use_focal_loss}_argue.pth'))
            else:
                torch.save(state_dict, str(dir_checkpoint / f'epoch_{epoch}_{region}_{config.MAX_WEIGHT_RATIO}_argue.pth'))
            # torch.save(state_dict, str(dir_checkpoint / f'checkpoint_epoch_{epoch}_{region}_argue.pth'))
            logging.info(f'Epoch {epoch} 检查点已保存!')

        # 记录epoch统计信息
        avg_epoch_loss = epoch_loss / len(train_loader)
        avg_ce_loss = epoch_ce_loss / len(train_loader)
        avg_dice_loss = epoch_dice_loss / len(train_loader)

        logging.info(f'''Epoch {epoch} 完成:
            平均总损失:    {avg_epoch_loss:.4f}
            平均CE损失:    {avg_ce_loss:.4f}
            平均Dice损失:  {avg_dice_loss:.4f}
            当前学习率:    {optimizer.param_groups[0]['lr']:.2e}
        ''')

def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=1, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=1e-3,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=1, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=1, help='Number of classes')

    parser.add_argument('--augmentation', action='store_true', default=True, help='Use data augmentation')
    parser.add_argument('--augment-prob', type=float, default=0.8, help='Probability of applying augmentation')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'使用设备 {device}')

    # 检查数据目录
    if not dir_img_train.exists():
        logging.error(f'图像目录不存在: {dir_img_train}')
        sys.exit(1)
    if not dir_mask_train.exists():
        logging.error(f'标注目录不存在: {dir_mask_train}')
        sys.exit(1)

    # 创建检查点目录
    dir_checkpoint.mkdir(parents=True, exist_ok=True)

    # 创建模型
    model = UNet(n_channels=3, n_classes=1, bilinear=False)
    model = model.to(memory_format=torch.channels_last)

    logging.info(f'网络结构:\n'
                 f'\t{model.n_channels} 输入通道\n'
                 f'\t{model.n_classes} 输出通道 (类别)\n'
                 f'\t{"双线性" if model.bilinear else "转置卷积"} 上采样')

    model.to(device=device)

    train_model(
        model=model,
        epochs=100,
        batch_size=1,
        learning_rate=1e-3, # 1e-5 -》 1e-3
        device=device,
        img_scale=args.scale,
        val_percent=args.val / 100,
        amp=args.amp, # 默认不开启
        use_augmentation=args.augmentation,
        augment_prob=0.5, # 增强概率
        use_focal_loss = True #是否使用focal损失，用于正负样本极端不平衡的情况
    )


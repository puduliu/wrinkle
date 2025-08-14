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
from utils.data_loading import BasicDataset
from utils.dice_score import dice_loss

# 数据路径配置
region = 'left_eye_rec'
# region = 'right_eye_rec'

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

    # pos_weight 是用来 给正样本（皱纹像素）额外加权 的参数。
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
            return WrinkleFocalLoss(alpha=0.25, gamma=2.0)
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
    criterion = create_criterion(model.n_classes, pos_weight, device, use_focal)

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


def save_checkpoint(model, optimizer, scheduler, grad_scaler, epoch, best_dice, train_set, 
                   config, use_focal_loss, region, filepath):
    """
    保存完整的训练检查点
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'grad_scaler_state_dict': grad_scaler.state_dict(),
        'best_dice': best_dice,
        'mask_values': train_set.mask_values,
        'config': {
            'MAX_WEIGHT_RATIO': config.MAX_WEIGHT_RATIO,
            'MIN_WEIGHT_RATIO': config.MIN_WEIGHT_RATIO,
            'DICE_WEIGHT': config.DICE_WEIGHT
        },
        'use_focal_loss': use_focal_loss,
        'region': region
    }
    
    torch.save(checkpoint, filepath)
    logging.info(f'检查点已保存到: {filepath}')


def load_checkpoint(filepath, model, optimizer=None, scheduler=None, grad_scaler=None, device='cpu'):
    """
    加载训练检查点
    
    Args:
        filepath: 检查点文件路径
        model: 模型实例
        optimizer: 优化器实例 (可选)
        scheduler: 学习率调度器实例 (可选)
        grad_scaler: 梯度缩放器实例 (可选)
        device: 设备
    
    Returns:
        start_epoch: 开始训练的epoch
        best_dice: 最佳dice分数
        config: 配置信息
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"检查点文件不存在: {filepath}")
    
    logging.info(f'从检查点恢复训练: {filepath}')
    checkpoint = torch.load(filepath, map_location=device)
    
    # 加载模型状态
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logging.info('优化器状态已恢复')
    
    # 加载学习率调度器状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logging.info('学习率调度器状态已恢复')
    
    # 加载梯度缩放器状态
    if grad_scaler is not None and 'grad_scaler_state_dict' in checkpoint:
        grad_scaler.load_state_dict(checkpoint['grad_scaler_state_dict'])
        logging.info('梯度缩放器状态已恢复')
    
    start_epoch = checkpoint.get('epoch', 0) + 1  # 从下一个epoch开始
    best_dice = checkpoint.get('best_dice', 0.0)
    
    # 恢复配置
    config_dict = checkpoint.get('config', {})
    config = WrinkleDetectionConfig()
    if config_dict:
        config.MAX_WEIGHT_RATIO = config_dict.get('MAX_WEIGHT_RATIO', config.MAX_WEIGHT_RATIO)
        config.MIN_WEIGHT_RATIO = config_dict.get('MIN_WEIGHT_RATIO', config.MIN_WEIGHT_RATIO)
        config.DICE_WEIGHT = config_dict.get('DICE_WEIGHT', config.DICE_WEIGHT)
    
    logging.info(f'训练将从第 {start_epoch} 轮开始恢复')
    logging.info(f'当前最佳Dice分数: {best_dice:.4f}')
    
    return start_epoch, best_dice, config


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
        use_dynamic_weights: bool = True,
        use_focal_loss: bool = False,
        load_checkpoint_path: str = None,
):
    # 创建配置
    config = WrinkleDetectionConfig()

    # 1. 创建训练数据集

    train_set = BasicDataset(dir_img_train, dir_mask_train, img_scale)

    # 1. 创建测试数据集

    test_set = BasicDataset(dir_img_test, dir_mask_test, img_scale)
        
    # 3. 创建数据加载器
    loader_args = dict(batch_size=batch_size, num_workers=min(os.cpu_count(), 8), pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)

    # 4. 设置优化器、学习率调度器等
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999)
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=8, factor=0.5)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)

    # 初始化训练参数
    start_epoch = 1
    best_dice = 0.0
    global_step = 0

    # 🔥 新增：检查是否需要从检查点恢复训练
    if load_checkpoint_path and os.path.exists(load_checkpoint_path):
        try:
            start_epoch, best_dice, config = load_checkpoint(
                load_checkpoint_path, model, optimizer, scheduler, grad_scaler, device
            )
            logging.info(f'成功从检查点恢复训练，开始epoch: {start_epoch}')
        except Exception as e:
            logging.error(f'加载检查点失败: {e}')
            logging.info('将从头开始训练')
            start_epoch = 1
            best_dice = 0.0
    elif load_checkpoint_path:
        logging.warning(f'指定的检查点文件不存在: {load_checkpoint_path}')
        logging.info('将从头开始训练')

    logging.info(f'''开始皱纹检测训练:
        训练轮数:        {epochs}
        开始轮数:        {start_epoch}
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
        检查点路径:      {load_checkpoint_path}
        当前最佳Dice:    {best_dice:.4f}
    ''')

    # 5. 开始训练
    for epoch in range(start_epoch, epochs + 1):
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
                
                pbar.update(batch_size)
                global_step += 1
                
        print(f"Epoch {epoch} 完成，共跳过图像数量: {skipped_images}")
        
        # 🔥 新增：定期保存检查点（每50个epoch）
        if save_checkpoint and epoch % 50 == 0:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            if use_focal_loss:
                checkpoint_filename = f'checkpoint_epoch_{epoch}_{region}_focal.pth'
            else:
                checkpoint_filename = f'checkpoint_epoch_{epoch}_{region}_{config.MAX_WEIGHT_RATIO}.pth'
            
            checkpoint_path = dir_checkpoint / checkpoint_filename
            save_checkpoint(
                model, optimizer, scheduler, grad_scaler, epoch, best_dice, 
                train_set, config, use_focal_loss, region, checkpoint_path
            )

        # # 🔥 新增：保存最新检查点（每个epoch都保存，便于随时恢复）
        # if save_checkpoint:
        #     Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
        #     latest_checkpoint_path = dir_checkpoint / f'latest_checkpoint_{region}.pth'
        #     save_checkpoint(
        #         model, optimizer, scheduler, grad_scaler, epoch, best_dice, 
        #         train_set, config, use_focal_loss, region, latest_checkpoint_path
        #     )

        # 记录epoch统计信息
        avg_epoch_loss = epoch_loss / len(train_loader) if len(train_loader) > 0 else 0
        avg_ce_loss = epoch_ce_loss / len(train_loader) if len(train_loader) > 0 else 0
        avg_dice_loss = epoch_dice_loss / len(train_loader) if len(train_loader) > 0 else 0

        logging.info(f'''Epoch {epoch} 完成:
            平均总损失:    {avg_epoch_loss:.4f}
            平均CE损失:    {avg_ce_loss:.4f}
            平均Dice损失:  {avg_dice_loss:.4f}
            当前学习率:    {optimizer.param_groups[0]['lr']:.2e}
            全局步数:      {global_step}
        ''')

        # 学习率调度
        # scheduler.step(avg_epoch_loss)  # 如果要基于loss调度的话


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=1, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=1e-5,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=None, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=1, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=1, help='Number of classes')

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

    # 🔥 新增：检查是否有最新检查点可以自动恢复
    auto_resume_path = dir_checkpoint / f'latest_checkpoint_{region}.pth'
    load_path = args.load if args.load else (auto_resume_path if auto_resume_path.exists() else None)
    
    if load_path and os.path.exists(load_path):
        logging.info(f'发现检查点文件，将尝试恢复训练: {load_path}')
    elif args.load:
        logging.warning(f'指定的检查点文件不存在: {args.load}')

    train_model(
        model=model,
        epochs=50,
        batch_size=1,
        learning_rate=args.lr,
        device=device,
        img_scale=args.scale,
        val_percent=args.val / 100,
        amp=args.amp,
        use_focal_loss=True,
        load_checkpoint_path=load_path  # 🔥 新增参数
    )
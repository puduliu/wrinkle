import os
import cv2
import numpy as np
from pathlib import Path
import argparse


# TODO 新的皱纹指标设计

# def wrinkle_specific_metrics(pred, target):
#     # 传统指标
#     dice = dice_score(pred, target)
#     iou = jaccard_score(pred, target)
    
#     # 皱纹专用指标
#     # 连通性指标：检测的皱纹是否连续
#     connectivity = connectivity_score(pred, target)
    
#     # 长度召回率：检测到的皱纹长度占真实皱纹长度的比例
#     length_recall = skeleton_length_recall(pred, target)
    
#     # 假阳性惩罚：避免过度预测
#     precision_penalty = precision_with_distance_tolerance(pred, target, tolerance=3)
    
#     return {
#         'dice': dice, 'iou': iou, 
#         'connectivity': connectivity,
#         'length_recall': length_recall,
#         'precision_penalty': precision_penalty
#     }
    

def calculate_metrics(pred, gt):
    """
    计算分割指标
    pred: 预测图像 (0或255)
    gt: 真实标注 (0或255)
    """
    # 转换为二值图像 (0和1)
    pred_binary = (pred > 127).astype(np.uint8)
    gt_binary = (gt > 127).astype(np.uint8)

    # 计算混淆矩阵
    tp = np.sum((pred_binary == 1) & (gt_binary == 1))
    fp = np.sum((pred_binary == 1) & (gt_binary == 0))
    fn = np.sum((pred_binary == 0) & (gt_binary == 1))
    tn = np.sum((pred_binary == 0) & (gt_binary == 0))

    # 避免除零
    eps = 1e-8

    # 计算指标
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    return {
        'dice': dice,
        'iou': iou,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


def evaluate_folders(pred_folder, gt_folder, filename):
    """
    评估两个文件夹中对应的图像
    """
    pred_folder = Path(pred_folder)
    gt_folder = Path(gt_folder)

    # 获取所有图像文件
    pred_files = list(pred_folder.glob('*.jpg')) + list(pred_folder.glob('*.png')) + list(pred_folder.glob('*.bmp'))

    if len(pred_files) == 0:
        print(f"错误: {pred_folder} 中没有找到图像文件")
        return

    print(f"找到 {len(pred_files)} 张预测图像")

    all_metrics = []
    processed_count = 0

    for pred_file in pred_files:
        # 寻找对应的GT文件
        gt_file = gt_folder / pred_file.name

        if not gt_file.exists():
            # 尝试不同扩展名
            gt_file_jpg = gt_folder / (pred_file.stem + '.jpg')
            gt_file_png = gt_folder / (pred_file.stem + '.png')

            if gt_file_jpg.exists():
                gt_file = gt_file_jpg
            elif gt_file_png.exists():
                gt_file = gt_file_png
            else:
                print(f"警告: 找不到对应的GT文件 {pred_file.name}")
                continue

        # 读取图像
        pred_img = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
        gt_img = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)

        if pred_img is None:
            print(f"警告: 无法读取预测图像 {pred_file}")
            continue

        if gt_img is None:
            print(f"警告: 无法读取GT图像 {gt_file}")
            continue

        # 检查图像尺寸
        if pred_img.shape != gt_img.shape:
            print(f"警告: 图像尺寸不匹配 {pred_file.name}: {pred_img.shape} vs {gt_img.shape}")
            # 调整预测图像尺寸
            pred_img = cv2.resize(pred_img, (gt_img.shape[1], gt_img.shape[0]))

        # 计算指标
        metrics = calculate_metrics(pred_img, gt_img)
        metrics['filename'] = pred_file.name
        all_metrics.append(metrics)

        processed_count += 1
        if processed_count % 10 == 0:
            print(f"已处理 {processed_count}/{len(pred_files)} 张图像")

    if len(all_metrics) == 0:
        print("错误: 没有成功处理任何图像")
        return

    # 计算平均指标
    print(f"\n成功处理 {len(all_metrics)} 张图像")
    print("=" * 50)
    print("皱纹分割评估结果")
    print("=" * 50)

    avg_dice = np.mean([m['dice'] for m in all_metrics])
    avg_iou = np.mean([m['iou'] for m in all_metrics])
    avg_precision = np.mean([m['precision'] for m in all_metrics])
    avg_recall = np.mean([m['recall'] for m in all_metrics])
    avg_f1 = np.mean([m['f1'] for m in all_metrics])

    print(f"Dice系数:    {avg_dice:.4f}")
    print(f"IoU:         {avg_iou:.4f}")
    print(f"精确率:      {avg_precision:.4f}")
    print(f"召回率:      {avg_recall:.4f}")
    print(f"F1分数:      {avg_f1:.4f}")

    # 统计信息
    total_tp = sum([m['tp'] for m in all_metrics])
    total_fp = sum([m['fp'] for m in all_metrics])
    total_fn = sum([m['fn'] for m in all_metrics])
    total_tn = sum([m['tn'] for m in all_metrics])

    print(f"\n统计信息:")
    print(f"总像素数:    {total_tp + total_fp + total_fn + total_tn}")
    print(f"皱纹像素:    {total_tp + total_fn}")
    print(f"背景像素:    {total_fp + total_tn}")
    print(f"正确检测:    {total_tp}")
    print(f"错误检测:    {total_fp}")
    print(f"漏检:        {total_fn}")

    # 性能评价
    print(f"\n性能评价:")
    if avg_dice >= 0.7:
        print("🌟 优秀 - Dice ≥ 0.7")
    elif avg_dice >= 0.5:
        print("👍 良好 - Dice ≥ 0.5")
    elif avg_dice >= 0.3:
        print("📈 一般 - Dice ≥ 0.3")
    else:
        print("❌ 较差 - Dice < 0.3")

    # 保存详细结果
    save_detailed_results(all_metrics, avg_dice, avg_iou, avg_precision, avg_recall, avg_f1, filename)

    return {
        'avg_dice': avg_dice,
        'avg_iou': avg_iou,
        'avg_precision': avg_precision,
        'avg_recall': avg_recall,
        'avg_f1': avg_f1,
        'details': all_metrics
    }


def save_detailed_results(all_metrics, avg_dice, avg_iou, avg_precision, avg_recall, avg_f1, filename):
    """保存详细结果到文件"""
    with open(filename, 'a', encoding='utf-8') as f:
        f.write("皱纹分割评估详细结果\n")
        f.write("=" * 50 + "\n\n")

        f.write("平均指标:\n")
        f.write(f"Dice系数: {avg_dice:.4f}\n")
        f.write(f"IoU:      {avg_iou:.4f}\n")
        f.write(f"精确率:   {avg_precision:.4f}\n")
        f.write(f"召回率:   {avg_recall:.4f}\n")
        f.write(f"F1分数:   {avg_f1:.4f}\n\n")

        # f.write("逐图像结果:\n")
        # f.write("-" * 80 + "\n")
        # f.write(f"{'文件名':<30} {'Dice':<8} {'IoU':<8} {'精确率':<8} {'召回率':<8} {'F1':<8}\n")
        # f.write("-" * 80 + "\n")

        # for m in all_metrics:
        #     f.write(f"{m['filename']:<30} {m['dice']:<8.4f} {m['iou']:<8.4f} "
        #             f"{m['precision']:<8.4f} {m['recall']:<8.4f} {m['f1']:<8.4f}\n")

    print(f"\n详细结果已保存到: evaluation_results.txt")


def main():
    parser = argparse.ArgumentParser(description='皱纹分割评估工具')
    parser.add_argument('--pred', required=True, help='预测结果文件夹路径')
    parser.add_argument('--gt', required=True, help='真实标注文件夹路径')

    args = parser.parse_args()

    if not os.path.exists(args.pred):
        print(f"错误: 预测文件夹不存在 {args.pred}")
        return

    if not os.path.exists(args.gt):
        print(f"错误: GT文件夹不存在 {args.gt}")
        return

    print(f"预测文件夹: {args.pred}")
    print(f"GT文件夹: {args.gt}")
    print()

    # 开始评估
    results = evaluate_folders(args.pred, args.gt)


if __name__ == "__main__":
    # 如果直接运行，可以在这里修改路径

    # evaluate_folders("/home/lpd/lpd/solex/wrinkle/output_mask", "/home/lpd/lpd/solex/wrinkle/outside_data_GT_mask_out")
    
    use_focal = True
    weight = 50.0
    argue = True
    
    # region = 'left_eye_rec'
    # region = 'right_eye_rec'

    # region = 'left_cheek_rec'
    region = 'right_cheek_rec'

    if argue:
        filename = f"evaluation_results_argue_{region}_focal.txt"
        evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_focal_argue", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)            
    else:
        if use_focal:
            filename = f"evaluation_results_{region}_focal.txt"
            evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_focal", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)      
        else:   
            filename = f"evaluation_results_weight_{weight}_{region}.txt"
            evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_{weight}", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)
                
    # if use_focal:
    #     filename = f"evaluation_results_use_focal_{use_focal}.txt"
    #     evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_focal", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)
    # else:
    #     if argue:
    #         filename = f"evaluation_results_argue.txt"
    #         evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_argue", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)            
    #     else:
    #         filename = f"evaluation_results_weight_{weight}.txt"
    #         evaluate_folders(f"/home/s4129/lpd/wrinkle/output/mask/{region}_{weight}", f"/home/s4129/lpd/wrinkle/datasets/mask/test/{region}", filename)
    
    
    # main()






# | 名称                  | 含义                 | 数学条件                      |
# | ------------------- | ------------------ | ------------------------- |
# | TP (True Positive)  | 真阳性，预测为皱纹且GT也标注为皱纹 | `(pred == 1) & (gt == 1)` |
# | FP (False Positive) | 假阳性，预测为皱纹但GT是背景    | `(pred == 1) & (gt == 0)` |
# | FN (False Negative) | 假阴性，预测为背景但GT是皱纹    | `(pred == 0) & (gt == 1)` |
# | TN (True Negative)  | 真阴性，预测为背景且GT也是背景   | `(pred == 0) & (gt == 0)` |


# | 指标                            | 公式                                              | 意义                            |
# | ----------------------------- | ----------------------------------------------- | ----------------------------- |
# | Dice系数                        | `2 * TP / (2*TP + FP + FN)`                     | 衡量「预测和GT」的重叠程度，常用于医学图像分割      |
# | IoU (Intersection over Union) | `TP / (TP + FP + FN)`                           | 预测和GT的交集与并集之比                 |
# | Precision (精确率)               | `TP / (TP + FP)`                                | 模型预测的正类中，有多少是真正的正类            |
# | Recall (召回率)                  | `TP / (TP + FN)`                                | GT的正类中，有多少被模型成功检测到            |
# | F1分数                          | `2 * Precision * Recall / (Precision + Recall)` | 综合考虑 Precision 和 Recall 的调和平均 |




# TODO 计算机标注， 加粗的情况下，在公开数据集30张明显皱纹指标
# Dice系数:    0.3727
# IoU:         0.2343
# 精确率:      0.2965
# 召回率:      0.5927
# F1分数:      0.3727


# TODO 人工标注， 未加粗的情况下，在公开数据集30张明显皱纹指标
# Dice系数:    0.3014
# IoU:         0.1796
# 精确率:      0.2719
# 召回率:      0.3657
# F1分数:      0.3014







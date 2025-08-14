import os
import cv2
import numpy as np

def convert_gray_threshold(input_folder, output_folder, threshold=128):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + '.bmp')

            # 读取为灰度图
            img_gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

            if img_gray is None:
                print(f"无法读取图像: {filename}")
                continue

            # 阈值处理：大于等于 threshold 设为 1，其余为 0
            # _, binary_mask = cv2.threshold(img_gray, threshold, 1, cv2.THRESH_BINARY)

            _, binary_mask = cv2.threshold(img_gray, threshold, 1, cv2.THRESH_BINARY_INV)
            # 保存为 0/255 二值图像以便可视化
            cv2.imwrite(output_path, binary_mask * 255)

            print(f"Processed and saved: {output_path}")

# 使用示例
# convert_gray_threshold(
#     input_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label/法令纹',
#     output_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp/法令纹',
#     threshold=240  # 可根据你红色区域灰度亮度调整
# )

convert_gray_threshold(
    input_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label/框下纹',
    output_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp/框下纹',
    threshold=240  # 可根据你红色区域灰度亮度调整
)

import os
import cv2


def resize_images_in_folder(input_folder, output_folder, scale=0.2):
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)

    # 支持的图像格式
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(image_extensions):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            try:
                # 使用OpenCV读取图像
                img = cv2.imread(input_path)

                # 检查图像是否成功读取
                if img is None:
                    print(f"无法读取图像: {filename}")
                    continue

                # 获取原始图像尺寸
                height, width = img.shape[:2]

                # 计算新尺寸
                new_width = int(width * scale)
                new_height = int(height * scale)

                # 使用OpenCV缩放图像 (INTER_CUBIC对应PIL的BICUBIC)
                # resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
                resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)

                # 保存缩放后的图像
                success = cv2.imwrite(output_path, resized_img)

                if success:
                    print(f"Resized and saved to: {output_path}")
                else:
                    print(f"保存失败: {output_path}")

            except Exception as e:
                print(f"处理 {filename} 时出错: {e}")
                continue


# 使用示例
if __name__ == "__main__":
    # resize_images_in_folder(
    #     input_folder='/home/lpd/lpd/solex_data/solex_data/new_idx',
    #     output_folder='/home/lpd/lpd/solex_data/solex_data/new_idx_432x768',
    #     scale=0.2
    # )

    resize_images_in_folder(
        input_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp/框下纹',
        output_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_432x768/框下纹',
        scale=0.2
    )

    # resize_images_in_folder(
    #     input_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp/法令纹',
    #     output_folder='/home/lpd/lpd/solex_data/solex_data/wrinkle_label_432x768/法令纹',
    #     scale=0.2
    # )
import os
from PIL import Image

def resize_images_in_folder(input_folder, output_folder, scale=0.2):
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)

    # 遍历输入文件夹中的所有图像文件
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            img = Image.open(input_path).convert("L")
            new_size = (int(img.width * scale), int(img.height * scale))
            resized_img = img.resize(new_size, Image.BILINEAR)
            resized_img.save(output_path)
            print(f"Resized and saved to: {output_path}")
            # try:
            #     img = Image.open(input_path)
            #     new_size = (int(img.width * scale), int(img.height * scale))
            #     resized_img = img.resize(new_size, Image.BICUBIC)
            #     resized_img.save(output_path)
            #     print(f"Resized and saved to: {output_path}")
            # except Exception as e:
            #     print(f"Failed to process {input_path}: {e}")


# 🧪 使用示例：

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

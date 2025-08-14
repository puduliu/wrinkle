import os

def rename_images_by_suffix(folder):
    os.makedirs(folder, exist_ok=True)
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
            name_part, ext = os.path.splitext(filename)

            if '----' in name_part:
                suffix = name_part.split('----')[-1]
                new_name = f"{suffix}{ext}"
                old_path = os.path.join(folder, filename)
                new_path = os.path.join(folder, new_name)

                os.rename(old_path, new_path)
                print(f"✅ Renamed: {filename} → {new_name}")
            else:
                print(f"⚠️ 跳过未匹配文件名（无 '----'）：{filename}")

if __name__ == "__main__":
    target_folder = "/home/lpd/lpd/solex_data/solex_data/new_idx"  # ← 修改为你的文件夹路径
    rename_images_by_suffix(target_folder)

import logging
import os

import cv2
import numpy as np
import torch
from PIL import Image

from faceKeyPoints import keypoints_new
import glob

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # in_folder = "/home/lpd/lpd/solex_data/solex_data/test"
    # in_folder_label = "/home/lpd/lpd/solex_data/solex_data/test_label"
    # out_folder = "/home/lpd/lpd/solex_data/solex_data/test_output"
    # out_folder_label = "/home/lpd/lpd/solex_data/solex_data/test_output_label"

    in_folder = "/home/lpd/lpd/solex_data/solex_data/new_idx"
    in_folder_label = "/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp"
    out_folder = "/home/lpd/lpd/solex_data/solex_data/new_idx_output"
    out_folder_label = "/home/lpd/lpd/solex_data/solex_data/wrinkle_label_bmp_output"

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #初始化人脸关键点检测predictor
    keypoints_predictor=keypoints_new.FaceKeyPoint("../faceKeyPoints/model/face_keypoints.onnx",
                                                   "./faceKeyPoints/model/scrfd_2.5g_bnkps_shape320x320.onnx",
                                                   "./faceKeyPoints/model/tri_index.npy")

    for filename in os.listdir(in_folder):
        if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.jpeg'): # Adjust file extensions as needed
            logging.info(f'Predicting image {filename} ...')
            img = Image.open(os.path.join(in_folder, filename)).convert("RGB")
            image_mat = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            image_mat_show=image_mat.copy()

            faceKeyPoints, _ = keypoints_predictor.detect(image_mat)
            #获取得到人脸额头、左右眼袋、左右脸颊区域mask
            region_mask,region_cnts=keypoints_predictor.generateMask(image_mat, faceKeyPoints)
            # print("-------------------------------------region_cnts = ", region_cnts)
            # print("-------------------------------------region_mask = ", region_mask)
            #绘制人脸预设区域,分别是T区、左右眼袋区域、左右脸颊区域
            cv2.drawContours(image_mat_show, region_cnts, 0, (0, 255, 255), 2)
            cv2.drawContours(image_mat_show, region_cnts, 1, (0, 0, 255), 2)
            cv2.drawContours(image_mat_show, region_cnts, 2, (0, 0, 255), 2)
            cv2.drawContours(image_mat_show, region_cnts, 3, (255, 0, 255), 2)
            cv2.drawContours(image_mat_show, region_cnts, 4, (255, 0, 255), 2)

            # 区域标签和对应的 index
            region_names = ['t_zone', 'left_eye', 'right_eye', 'left_cheek', 'right_cheek']

            for idx, region_name in enumerate(region_names):
                contour = region_cnts[idx]

                # 1. 创建 mask
                mask = np.zeros(image_mat.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

                # 2. 提取区域
                region_patch = cv2.bitwise_and(image_mat, image_mat, mask=mask)

                # 3. 裁剪 tight box
                x, y, w, h = cv2.boundingRect(contour)
                region_crop = region_patch[y:y + h, x:x + w]

                # 4. 构建保存路径
                save_dir = os.path.join(out_folder, region_name)
                os.makedirs(save_dir, exist_ok=True)

                save_path = os.path.join(save_dir, filename)
                cv2.imwrite(save_path, region_crop)
                print(f"Saved: {save_path}")

                # 匹配标签图（不限制扩展名）
                basename = os.path.splitext(filename)[0]
                label_pattern = os.path.join(in_folder_label, basename + '.*')
                label_matches = glob.glob(label_pattern)

                if label_matches:
                    label_img_path = label_matches[0]  # 默认选择第一个匹配的文件
                    label_img = cv2.imread(label_img_path, cv2.IMREAD_GRAYSCALE)

                    if label_img is None:
                        print(f"[Warning] Failed to read label image: {label_img_path}")
                        continue

                    label_masked = cv2.bitwise_and(label_img, label_img, mask=mask)
                    label_crop = label_masked[y:y + h, x:x + w]

                    save_dir_label = os.path.join(out_folder_label, region_name)
                    os.makedirs(save_dir_label, exist_ok=True)
                    save_path_label = os.path.join(save_dir_label, filename)
                    cv2.imwrite(save_path_label, label_crop)
                    print(f"Saved label patch: {save_path_label}")
                else:
                    print(f"[Warning] No matching label found for {filename}")

                # ---------------------------------------------
                # 🔁 同样操作标签图（灰度图或单通道）
                # label_img_path = os.path.join(in_folder_label, filename)
                # if os.path.exists(label_img_path):
                #     label_img = cv2.imread(label_img_path, cv2.IMREAD_GRAYSCALE)
                #     label_masked = cv2.bitwise_and(label_img, label_img, mask=mask)
                #     label_crop = label_masked[y:y + h, x:x + w]
                #
                #     save_dir_label = os.path.join(out_folder_label, region_name)
                #     os.makedirs(save_dir_label, exist_ok=True)
                #     save_path_label = os.path.join(save_dir_label, filename)
                #     cv2.imwrite(save_path_label, label_crop)
                #     print(f"Saved label: {save_path_label}")
                # else:
                #     print(f"[Warning] Label file not found: {label_img_path}")



import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.data_loading import BasicDataset
from unet import UNet
import cv2
# from faceKeyPoints import keypoints_new

def predict_img(net,
                full_img,
                device,
                scale_factor=1,
                out_threshold=0.5):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()
        output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode='bilinear')
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    return mask[0].long().squeeze().numpy()

#./checkpoints/checkpoint_epoch_5.pth',


def get_output_filenames(args):
    def _generate_name(fn):
        return f'{os.path.splitext(fn)[0]}_OUT.png'

    return args.output or list(map(_generate_name, args.input))


def mask_to_image(mask: np.ndarray, mask_values):
    if isinstance(mask_values[0], list):
        out = np.zeros((mask.shape[-2], mask.shape[-1], len(mask_values[0])), dtype=np.uint8)
    elif mask_values == [0, 1]:
        out = np.zeros((mask.shape[-2], mask.shape[-1]), dtype=bool)
    else:
        out = np.zeros((mask.shape[-2], mask.shape[-1]), dtype=np.uint8)

    if mask.ndim == 3:
        mask = np.argmax(mask, axis=0)

    for i, v in enumerate(mask_values):
        out[mask == i] = v

    return Image.fromarray(out)


def overlay_mask_on_image(image, mask):
    # 将mask转换为二值图像，白色表示皱纹区域
    binary_mask = (mask > 0.5).astype(np.uint8)

    # 将原图像和mask都转换为numpy数组
    image_np = np.array(image)
    binary_mask_np = np.array(binary_mask)

    # 检查形状一致性
    if binary_mask_np.shape != image_np.shape[:2]:
        raise ValueError(f"Shape mismatch: mask shape {binary_mask_np.shape}, image shape {image_np.shape[:2]}")

    # 创建一个三通道的overlay
    overlay = image_np.copy()
    overlay[binary_mask_np == 1] = [128, 0, 128]  # 使用紫色表示皱纹区域

    return Image.fromarray(overlay)

# region = 'left_eye_rec'
# region = 'right_eye_rec'

region = 'left_cheek_rec'
# region = 'right_cheek_rec'

if __name__ == '__main__':
    use_focal = True
    weight = 20.0
    argue = True
    # in_folder = "/home/s4129/lpd/wrinkle/datasets/pictures/left_eye"
    # out_folder = "/home/s4129/lpd/wrinkle/output/pictures/left_eye"
    in_folder = f"/home/s4129/lpd/wrinkle/datasets/pic/test/{region}"
    if use_focal:
        if argue:
            out_folder = f"/home/s4129/lpd/wrinkle/output/pictures/{region}_focal_argue"
            out_folder_mask = f"/home/s4129/lpd/wrinkle/output/mask/{region}_focal_argue"
        else:
            out_folder = f"/home/s4129/lpd/wrinkle/output/pictures/{region}_focal"
            out_folder_mask = f"/home/s4129/lpd/wrinkle/output/mask/{region}_focal"
    else:
        if argue:
            out_folder = f"/home/s4129/lpd/wrinkle/output/pictures/{region}_argue"
            out_folder_mask = f"/home/s4129/lpd/wrinkle/output/mask/{region}_argue"            
        else:
            out_folder = f"/home/s4129/lpd/wrinkle/output/pictures/{region}_{weight}"
            out_folder_mask = f"/home/s4129/lpd/wrinkle/output/mask/{region}_{weight}"
    print ("----------------------in_folder = ", in_folder)
    print ("----------------------out_folder = ", out_folder)
    print ("----------------------out_folder_mask = ", out_folder_mask)
    os.makedirs(out_folder, exist_ok=True)
    os.makedirs(out_folder_mask, exist_ok=True)
    net = UNet(n_channels=3, n_classes=1, bilinear=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    net.to(device=device)
    if use_focal:
        if argue:
            state_dict = torch.load(f"./checkpoints/epoch_100_{region}_focal_True_argue.pth", map_location=device)
        else:
            state_dict = torch.load(f"./checkpoints/epoch_50_{region}_focal_{use_focal}.pth", map_location=device)
    else:
        if argue:
            state_dict = torch.load(f"./checkpoints/checkpoint_epoch_50_{region}_argue.pth", map_location=device)
        else:
            state_dict = torch.load(f"./checkpoints/checkpoint_epoch_50_{region}_{weight}.pth", map_location=device)
    mask_values = state_dict.pop('mask_values', [0, 1])
    net.load_state_dict(state_dict)

    logging.info('Model loaded!')

    #初始化人脸关键点检测predictor
    # keypoints_predictor=keypoints_new.FaceKeyPoint("./faceKeyPoints/model/face_keypoints.onnx",
    #                                                "./faceKeyPoints/model/scrfd_2.5g_bnkps_shape320x320.onnx",
    #                                                "./faceKeyPoints/model/tri_index.npy")

    for filename in os.listdir(in_folder):
        if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.jpeg'): # Adjust file extensions as needed
            logging.info(f'Predicting image {filename} ...')
            img = Image.open(os.path.join(in_folder, filename)).convert("RGB")
            image_mat = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            image_mat_show=image_mat.copy()

            mask = predict_img(net=net,
                               full_img=img,
                               device=device)
            print("--------------------mask.shape = ", mask.shape)
            
            
            # 同时输出mask 用于计算指标
            mask_binary = (mask != 0).astype(np.uint8) * 255
            mask_filename = os.path.join(out_folder_mask, f"{os.path.splitext(filename)[0]}.bmp")
            cv2.imwrite(mask_filename, mask_binary)  # 保存为bmp格式的掩码图

            #绘制皱纹
            image_mat_show[mask!=0]=(255, 0, 0)

            # 保存皱纹在原图片
            save_filename = os.path.join(out_folder, f"{filename}")
            cv2.imwrite(save_filename, image_mat_show)




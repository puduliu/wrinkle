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
from utils.utils import plot_img_and_mask
import cv2
from faceKeyPoints import keypoints_new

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
def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='./model_4.5_2.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    # parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input images', required=True)
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input images')

    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Filenames of output images')

    parser.add_argument('--inputfolder', '-if', metavar='INPUTFOLDER', nargs='?', help='path of input images')
    parser.add_argument('--outputfolder', '-of', metavar='OUTPUTFOLDER', nargs='?', help='path of output images')

    parser.add_argument('--viz', '-v', action='store_true',
                        help='Visualize the images as they are processed')
    parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output masks')
    parser.add_argument('--mask-threshold', '-t', type=float, default=0.5,
                        help='Minimum probability value to consider a mask pixel white')
    parser.add_argument('--scale', '-s', type=float, default=0.5,
                        help='Scale factor for the input images')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')

    return parser.parse_args()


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


if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    print(args.inputfolder)
    print(args.outputfolder)

    in_folder = args.inputfolder
    out_folder = args.outputfolder
    output_mask_folder = "/home/lpd/lpd/solex/wrinkle/output_mask"
    print(f"----in folder type: {type(in_folder)}")
    print(f"----out folder type: {type(out_folder)}")

    net = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Loading model {args.model}')
    logging.info(f'Using device {device}')

    net.to(device=device)
    state_dict = torch.load(args.model, map_location=device)
    mask_values = state_dict.pop('mask_values', [0, 1])
    net.load_state_dict(state_dict)

    logging.info('Model loaded!')

    #初始化人脸关键点检测predictor
    keypoints_predictor=keypoints_new.FaceKeyPoint("./faceKeyPoints/model/face_keypoints.onnx",
                                                   "./faceKeyPoints/model/scrfd_2.5g_bnkps_shape320x320.onnx",
                                                   "./faceKeyPoints/model/tri_index.npy")

    for filename in os.listdir(in_folder):
        if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.jpeg'): # Adjust file extensions as needed
            logging.info(f'Predicting image {filename} ...')
            img = Image.open(os.path.join(in_folder, filename)).convert("RGB")
            image_mat = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            image_mat_show=image_mat.copy()

            mask = predict_img(net=net,
                               full_img=img,
                               scale_factor=args.scale,
                               out_threshold=args.mask_threshold,
                               device=device)
            print("--------------------mask.shape = ", mask.shape)
            if not args.no_save:
                # out_filename = os.path.join(out_folder, filename)
                # result = mask_to_image(mask, mask_values)
                # result.save(out_filename)
                # logging.info(f'Mask saved to {out_filename}')
                #
                # # 将mask白色像素叠加在原图像上
                # overlay = overlay_mask_on_image(img, mask)
                # overlay_filename = os.path.join(out_folder, f"overlay_{filename}")
                # overlay.save(overlay_filename)
                # logging.info(f'Overlay saved to {overlay_filename}')


                faceKeyPoints, _ = keypoints_predictor.detect(image_mat)
                #获取得到人脸额头、左右眼袋、左右脸颊区域mask
                region_mask,region_cnts=keypoints_predictor.generateMask(image_mat, faceKeyPoints)

                #按照阈值0.5获取皱纹mask
                mask_mat=np.array(mask,np.float32)
                _,mask_mat=cv2.threshold(mask_mat,0.5,255,cv2.THRESH_BINARY)
                #调整回uint8格式
                mask_mat=mask_mat.astype(np.uint8)
                #过滤掉不在区域内的皱纹
                result_mat=cv2.bitwise_and(mask_mat,region_mask)

                out_mask_filename = os.path.join(output_mask_folder, f"{filename}")
                cv2.imwrite(out_mask_filename, result_mat)
                #绘制皱纹
                image_mat_show[result_mat!=0]=(255, 0, 0)

                #绘制人脸预设区域,分别是T区、左右眼袋区域、左右脸颊区域
                # cv2.drawContours(image_mat_show, region_cnts, 0, (0, 255, 255), 2)
                # cv2.drawContours(image_mat_show, region_cnts, 1, (0, 0, 255), 2)
                # cv2.drawContours(image_mat_show, region_cnts, 2, (0, 0, 255), 2)
                # cv2.drawContours(image_mat_show, region_cnts, 3, (255, 0, 255), 2)
                # cv2.drawContours(image_mat_show, region_cnts, 4, (255, 0, 255), 2)

                # 保存皱纹在原图片
                # save_filename = os.path.join(out_folder, f"overlay_{filename}")
                # cv2.imwrite(save_filename, image_mat_show)




            # if args.viz:
            #     logging.info(f'Visualizing results for image {filename}, close to continue...')
            #     # plot_img_and_mask(img, mask)
            #
            #     cv2.namedWindow("img",cv2.WINDOW_NORMAL)
            #     cv2.imshow("img",image_mat_show)
            #     cv2.waitKey(0)

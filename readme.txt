

# 执行皱纹预测,手机拍照的图像建议缩放为1024*1024去预测，预测结束后再scale回去
python predict.py -if ./phone_test/select -of ./select -c 1  #输入输出路径可自行修改




变动说明：
增加使用cv库
1.新增faceKeyPoints模块用于人脸检测和人脸关键点检测
2.predict.py中增加人脸区域限制用来抑制超出指定范围皱纹
3./output 文件夹中包含外部数据和内部数据测试结果
4.phone_test/inside_data/全脸图片 文件夹中新增内部使用的全脸数据


使用方法上没有变动:
python predict.py -if ./phone_test/select -of ./select  -c 1 -v

python predict.py -if ./phone_test/select -of ./select  -c 1 -v



----------------------------------------------------
2025-06-15
1、皱纹处理、标注后读取皱纹、传统算法的皱纹检测代码
2、减小模型大小，去除上采样下采样层数(这个不重要，精度为先)
python predict.py -if /home/lpd/lpd/solex/wrinkle/phone_test/outside_data -of /home/lpd/lpd/solex/wrinkle/output_mask  -c 1


2025-07-16
1、按照区域训练，全部区域一起训练 或者 单个区域单独训练
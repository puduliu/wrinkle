1、帮我把皱纹分割的训练代码整体成一个精炼的技术文档，比如网络框架、损失函数、训练策略、评估指标等。只给出use_focal_loss = True，use_augmentation=True时的方案,其它情况的损失函数不要给出

2、并且给出实验结果 left_eye_rec、right_eye_rec、left_cheek_rec、right_cheek_rec四个区域

left_eye_rec：

平均指标:

Dice系数: 0.3776

IoU:      0.2430

精确率:   0.4110

召回率:   0.4061

F1分数:   0.3776

left_cheek_rec平均指标:

Dice系数: 0.1140

IoU:      0.0649

精确率:   0.1947

召回率:   0.0912

F1分数:   0.1140

right_cheek_rec平均指标:

Dice系数: 0.0651

IoU:      0.0376

精确率:   0.0904

召回率:   0.0691

F1分数:   0.0651

right_eye_rec指标:

Dice系数: 0.3036

IoU:      0.1920

精确率:   0.4016

召回率:   0.2853

F1分数:   0.3036

3、同时要包含训练数据集样本
测试集样本数量：
left cheek 14
right cheek 14
left eye 50
right eye 50

训练数据集样本数量：
left cheek 120
right cheek 120

left eye 308
right eye 309

4、同时要给出准确率不高的原因和需求：比如训练样本和测试样本缺乏。皱纹的数据标注太过主观、不精准和全面；皱纹像素和背景像素的补平衡；模型优化；


5、插入图像实例，没有路径就先给出假的路径我自行修改
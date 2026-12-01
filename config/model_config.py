# 训练超参数
TRAIN_PARAMS = {
    "model_name": "U-Net",     # 初始选定模型
    "in_channels": 4,          # 输入波段数 (对应遥感影像4波段)
    "num_classes": 6,          # 类别总数 (0-5)
    "batch_size": 16,          # 数量16
    "learning_rate": 0.001,     # 初始学习率
    "epochs": 16,             # 训练轮数
    "device": "cuda"           # 使用显卡训练
}

# 权重保存路径
WEIGHT_PATH = r"E:\\城市建设用地\\model_weights\\unet_best_model.pth"
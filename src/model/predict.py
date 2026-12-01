#小测验。用于在训练中途快速读取一个小切片进行预测，并在弹窗中对比“原始图/标签图/预测图”，方便你肉眼评估训练效果。
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import rasterio  # 替换掉 osgeo.gdal

# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, TRAIN_PARAMS, WEIGHT_PATH, COLOR_MAP
from src.model.unet_model import UNet

def predict_single_patch():
    """
    测试函数：随机读取一个验证集切片 (.npz) 进行预测，并显示结果
    不需要 GDAL，纯 NumPy 操作
    """
    # 1. 准备模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备进行推理: {device}")
    
    model = UNet(n_channels=TRAIN_PARAMS["in_channels"], n_classes=TRAIN_PARAMS["num_classes"])
    
    # 加载权重
    if os.path.exists(WEIGHT_PATH):
        # map_location 确保在只有 CPU 的机器上也能加载 GPU 训练的权重
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
        print(f"成功加载模型权重: {WEIGHT_PATH}")
    else:
        print(f"错误：找不到权重文件 {WEIGHT_PATH}")
        print("请先运行 train.py 至少 1 个 epoch (或等待自动保存)。")
        return

    model.to(device)
    model.eval() # 切换到评估模式

    # 2. 读取一个切片文件 (这里我们找第一季度的验证集)
    val_dir = os.path.join(DATA_PATHS["npz_patches"], "2025_Q1", "val")
    
    if not os.path.exists(val_dir):
        print(f"错误：验证集目录不存在 {val_dir}")
        return

    # 获取目录下所有 npz 文件
    npz_files = [f for f in os.listdir(val_dir) if f.endswith('.npz')]
    if not npz_files:
        print("验证集中没有文件！请检查数据预处理步骤。")
        return
    
    # 随机选一张，或者指定一张 (这里默认拿第一张)
    test_file = os.path.join(val_dir, npz_files[0])
    print(f"正在预测切片: {npz_files[0]}")
    
    data = np.load(test_file)
    image = data['image'] # (4, 256, 256) Normalized 0-1
    label = data['label'] # (256, 256)

    # 3. 预处理
    # 转为 Tensor 并增加 Batch 维度: (1, 4, 256, 256)
    img_tensor = torch.from_numpy(image).float().unsqueeze(0).to(device)

    # 4. 推理
    with torch.no_grad():
        output = model(img_tensor) # 输出 (1, 6, 256, 256)
        # 取最大概率的索引作为预测类别
        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy() # (256, 256)

    # 5. 可视化对比
    visualize_result(image, label, pred)

def visualize_result(image, label, pred):
    """
    可视化函数：将 原始影像(RGB)、真实标签、预测结果 画在一起
    """
    # --- 原始影像处理 ---
    # 选取前3个波段 (R, G, B) 并调整维度顺序 (C, H, W) -> (H, W, C)
    rgb_img = image[:3, :, :].transpose(1, 2, 0)
    
    # 简单的亮度增强 (因为遥感影像归一化后通常看起来很暗)
    # 将 0-1 的值放大，并截断到 0-1 之间
    rgb_img = np.clip(rgb_img * 4.0, 0, 1) 

    # --- 标签上色 ---
    def colorize(mask):
        h, w = mask.shape
        # 创建一个 RGB 空画布
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        # 根据 COLOR_MAP 填色
        for cls_id, color in COLOR_MAP.items():
            # 注意：mask == cls_id 会生成布尔矩阵
            color_mask[mask == cls_id] = color
        return color_mask

    label_color = colorize(label)
    pred_color = colorize(pred)

    # --- 绘图 ---
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Satellite Image (RGB)")
    plt.imshow(rgb_img)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth (Label)")
    plt.imshow(label_color)
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Model Prediction")
    plt.imshow(pred_color)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    predict_single_patch()
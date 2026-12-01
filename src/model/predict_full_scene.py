#加载训练好的模型，对 1.8GB 的全幅西安市卫星图进行无缝拼接推理，并输出一张完整的、带有真实地理坐标的分类预测图（_pred.tif）
import os
import sys
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, TRAIN_PARAMS, WEIGHT_PATH
from src.model.unet_model import UNet

def predict_large_image(season_name):
    # 1. 准备路径
    input_path = os.path.join(DATA_PATHS["raw_tif"], f"{season_name}.tif")
    output_dir = os.path.join(DATA_PATHS["results"], "prediction_tif")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = os.path.join(output_dir, f"{season_name}_pred.tif")

    print(f"正在处理全幅影像: {input_path}")

    # 2. 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 使用 config 中的参数初始化模型
    model = UNet(n_channels=TRAIN_PARAMS["in_channels"], n_classes=TRAIN_PARAMS["num_classes"])
    
    if os.path.exists(WEIGHT_PATH):
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
        print("模型权重加载成功！")
    else:
        print("错误：找不到权重文件，请先运行 train.py")
        return
    
    model.to(device)
    model.eval()

    # 3. 滑窗预测
    patch_size = 256  # 模型接受的固定输入大小
    
    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        img_width = src.width    # 20043
        img_height = src.height  # 11300
        
        # 更新 metadata: 单波段, uint8格式 (0-5分类值)
        meta.update({
            'count': 1,
            'dtype': 'uint8',
            'nodata': 0
        })

        with rasterio.open(output_path, 'w', **meta) as dst:
            
            # 使用 tqdm 显示总进度
            # 计算总块数用于进度条
            total_blocks = ((img_width // patch_size) + 1) * ((img_height // patch_size) + 1)
            
            with tqdm(total=total_blocks, desc="全图预测中") as pbar:
                # 遍历列 (x)
                for x in range(0, img_width, patch_size):
                    # 遍历行 (y)
                    for y in range(0, img_height, patch_size):
                        
                        # --- 核心修复：动态计算实际窗口大小 ---
                        # 如果是在中间，width就是256
                        # 如果到了右边缘，width就是剩余的像素 (比如 20043 % 256)
                        actual_w = min(patch_size, img_width - x)
                        actual_h = min(patch_size, img_height - y)
                        
                        # 定义这个“缩水”后的窗口，用于读取和写入
                        window = Window(x, y, actual_w, actual_h)
                        
                        # 读取影像 
                        img_patch = src.read(window=window)
                        
                        # --- 数据填充 (Padding) ---
                        pad_img = np.zeros((4, patch_size, patch_size), dtype=np.float32)
                        pad_img[:, :actual_h, :actual_w] = img_patch
                        
                        # 归一化 + 转 Tensor
                        tensor_img = torch.from_numpy(pad_img).float() / 65535.0
                        tensor_img = tensor_img.unsqueeze(0).to(device) # (1, 4, 256, 256)

                        # --- 预测 ---
                        with torch.no_grad():
                            output = model(tensor_img)
                            # 取最大概率类别 (256, 256)
                            pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

                        # --- 结果裁切 (Crop) ---
                        # 模型吐出来的是 256x256，只要左上角那块真实区域
                        valid_pred = pred[:actual_h, :actual_w].astype(np.uint8)
                        
                        # --- 写入 ---
                        #window 的大小和 valid_pred 的大小匹配
                        dst.write(valid_pred, 1, window=window)
                        
                        pbar.update(1)

    print(f"\n成功！全图预测结果已保存至: {output_path}")

#if __name__ == "__main__":
#    # 预测 2025年第一季度
#    predict_large_image("2025_Q1")
# 修改 src/model/predict_full_scene.py 的底部
if __name__ == "__main__":
    seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
    for s in seasons:
        # 只有当对应的原始TIF存在时才跑
        if os.path.exists(os.path.join(DATA_PATHS["raw_tif"], f"{s}.tif")):
            predict_large_image(s)
        else:
            print(f"跳过 {s} (文件不存在)")
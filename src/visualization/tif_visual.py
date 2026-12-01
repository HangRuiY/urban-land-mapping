#将模型吐出来的黑色“分类索引TIF”，按照配置文件中的 RGB 颜色映射表，渲染成高清的彩色全景 PNG 图片。
import os
import sys
import numpy as np
import rasterio
from PIL import Image
from tqdm import tqdm

# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, COLOR_MAP

def visualize_prediction(season_name):
    """
    将单波段的分类结果 TIF 转换为彩色的 PNG 图片用于展示
    """
    # 输入路径 (刚才生成的黑色 TIF)
    input_path = os.path.join(DATA_PATHS["results"], "prediction_tif", f"{season_name}_pred.tif")
    # 输出路径
    output_dir = os.path.join(DATA_PATHS["results"], "visualization")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = os.path.join(output_dir, f"{season_name}_vis.png")

    if not os.path.exists(input_path):
        print(f"错误：找不到预测结果 {input_path}")
        return

    print(f"正在渲染彩色地图: {season_name} ...")

    # 使用 rasterio 读取数据
    with rasterio.open(input_path) as src:
        # 读取第一个波段
        pred_data = src.read(1)
        height, width = pred_data.shape

    # 创建 RGB 画布 (H, W, 3)
    rgb_image = np.zeros((height, width, 3), dtype=np.uint8)

    # 填色 (根据 COLOR_MAP)
    # COLOR_MAP = {0: (0,0,0), 1: (255,0,0), ...}
    print("正在映射颜色...")
    for cls_id, color in tqdm(COLOR_MAP.items(), desc="Processing Classes"):
        # 将所有等于当前类别ID的像素，赋值为对应的 RGB 颜色
        # mask 是一个布尔矩阵
        mask = (pred_data == cls_id)
        rgb_image[mask] = color

    # 保存为图片
    print(f"正在保存图片: {output_path}")
    img = Image.fromarray(rgb_image)
    
    # 这一步可能会比较慢，因为图片很大，建议保存为 PNG
    # 如果提示图片过大报错，可以加 img.save(..., optimization=True)
    img.save(output_path)
    
    print("可视化完成！")

if __name__ == "__main__":
    # 自动批量处理所有季度
    seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
    
    for s in seasons:
        # 检查预测结果是否存在，存在才生成可视化
        pred_path = os.path.join(DATA_PATHS["results"], "prediction_tif", f"{s}_pred.tif")
        if os.path.exists(pred_path):
            visualize_prediction(s)
        else:
            print(f"跳过 {s}: 尚未生成预测 TIF 文件")
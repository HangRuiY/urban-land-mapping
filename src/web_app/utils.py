#封装了各种繁琐的路径读取函数，以及极为关键的“级联删除”逻辑（彻底清理原始数据及其衍生文件）
import os
import sys
import pandas as pd
import numpy as np
import shutil
import glob # 需要用到 glob 来匹配相关文件

import rasterio
from rasterio.windows import Window
from rasterio.warp import transform  # [新增] 专门用来转换坐标系的工具
from PIL import Image
# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS

# --- 路径获取函数 ---
def get_visualization_path(season):
    return os.path.join(DATA_PATHS["results"], "visualization", f"{season}_vis.png")

def get_change_map_path(start_season, end_season):
    return os.path.join(DATA_PATHS["results"], "change_maps", f"change_{start_season}_vs_{end_season}.png")

def get_stats_chart_path():
    return os.path.join(DATA_PATHS["results"], "stats", "trend_chart.png")

def get_stats_csv_path():
    return os.path.join(DATA_PATHS["results"], "stats", "area_stats.csv")

def get_raw_tif_path(filename):
    return os.path.join(DATA_PATHS["raw_tif"], filename)

# --- 数据管理功能 (需求2) ---
def save_uploaded_file(uploaded_file):
    """保存用户上传的 TIF 影像"""
    save_path = os.path.join(DATA_PATHS["raw_tif"], uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return save_path

def list_raw_files():
    """列出已有影像"""
    if os.path.exists(DATA_PATHS["raw_tif"]):
        return os.listdir(DATA_PATHS["raw_tif"])
    return []

def delete_season_data(filename):
    """
    彻底删除选定的影像及其所有的衍生结果（预测图、可视化图、变化监测图及报表记录）
    """
    season = filename.replace('.tif', '')
    
    # 1. 删除原始影像 (raw_tif)
    raw_path = os.path.join(DATA_PATHS["raw_tif"], filename)
    if os.path.exists(raw_path):
        os.remove(raw_path)
        
    # 2. 删除预测结果 (prediction_tif)
    pred_path = os.path.join(DATA_PATHS["results"], "prediction_tif", f"{season}_pred.tif")
    if os.path.exists(pred_path):
        os.remove(pred_path)
        
    # 3. 删除彩色可视化地图 (visualization)
    vis_path = os.path.join(DATA_PATHS["results"], "visualization", f"{season}_vis.png")
    if os.path.exists(vis_path):
        os.remove(vis_path)
        
    # 4. 删除相关的变化监测图 (change_maps)
    import glob
    change_maps_dir = os.path.join(DATA_PATHS["results"], "change_maps")
    if os.path.exists(change_maps_dir):
        related_change_maps = glob.glob(os.path.join(change_maps_dir, f"*{season}*.png"))
        for cmap in related_change_maps:
            os.remove(cmap)

    # ---------------------------------------------------------
    # 5. 增加清理 change_report.csv 账本里的幽灵记录
    # ---------------------------------------------------------
    change_csv_path = os.path.join(DATA_PATHS["results"], "stats", "change_report.csv")
    if os.path.exists(change_csv_path):
        try:
            df = pd.read_csv(change_csv_path)
            # 找出 Period 列中不包含被删除季度 (season) 的行，保留下来
            df_cleaned = df[~df['Period'].str.contains(season)]
            # 重新覆盖保存这个干净的表格
            df_cleaned.to_csv(change_csv_path, index=False)
        except Exception as e:
            print(f"清理 change_report.csv 失败: {e}")
            
    return True

# --- 统计读取 ---
def load_stats_data():
    csv_path = get_stats_csv_path()
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

#读取包含变化率的详细监测报表
def load_change_report_data():
    csv_path = os.path.join(DATA_PATHS["results"], "stats", "change_report.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

def latlon_to_pixel(season, lon, lat):
    """
    将地理经纬度(WGS84) 准确转换为 TIF 原生投影体系下的像素坐标 (X, Y)
    """
    tif_path = os.path.join(DATA_PATHS["raw_tif"], f"{season}.tif")
    if not os.path.exists(tif_path):
        return None, None
    
    with rasterio.open(tif_path) as src:
        try:
            # 1. 获取目标影像的真实坐标系 (比如 EPSG:32649)
            dst_crs = src.crs
            
            # 2. 将输入的经纬度 (EPSG:4326) 转换为目标影像的原生坐标 (米)
            # transform(源坐标系, 目标坐标系, [经度列表], [纬度列表])
            xs, ys = transform('EPSG:4326', dst_crs, [lon], [lat])
            
            # 3. 使用转换后的米制坐标去查询像素行列号
            row, col = src.index(xs[0], ys[0])
            
            # 增加安全检查，防止输入坐标彻底飞出西安市范围
            if col < 0 or row < 0 or col >= src.width or row >= src.height:
                print(f"坐标超出影像范围: 像素 X={col}, Y={row}")
                return None, None
                
            return col, row
        except Exception as e:
            print(f"坐标转换报错: {e}")
            return None, None

def get_roi_crop(season, x_start, y_start, crop_size=512):
    """
    从原始 TIF 中提取局部 RGB 图像用于对比
    """
    tif_path = os.path.join(DATA_PATHS["raw_tif"], f"{season}.tif")
    if not os.path.exists(tif_path):
        return None
    
    with rasterio.open(tif_path) as src:
        # 确保坐标不超出边界
        x_start = max(0, min(x_start, src.width - crop_size))
        y_start = max(0, min(y_start, src.height - crop_size))
        
        window = Window(x_start, y_start, crop_size, crop_size)
        # 读取 RGB 波段 (1, 2, 3)
        data = src.read([1, 2, 3], window=window)
        
        # 增强显示效果
        data = data.astype(np.float32) / 65535.0
        data = np.clip(data * 4.0, 0, 1) # 4倍增强亮度
        
        img_array = (data.transpose(1, 2, 0) * 255).astype(np.uint8)
        return Image.fromarray(img_array)
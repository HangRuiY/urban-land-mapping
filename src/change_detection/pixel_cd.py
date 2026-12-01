#对任意两个季度的预测结果进行像素级（Pixel-by-pixel）比对。精准提取出“非建设用地转为建设用地”的扩张区域
#绘制红蓝变化图，并将具体的增减面积（km²）及变化率写入 CSV 报表。
import os
import sys
import numpy as np
import rasterio
from PIL import Image
import pandas as pd
from tqdm import tqdm

# 引用项目根目录，为了导入 config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS

def detect_change(season_start, season_end):
    """
    对比两个季度的预测结果，提取变化信息并计算变化率
    """
    # 1. 构造文件路径
    path1 = os.path.join(DATA_PATHS["results"], "prediction_tif", f"{season_start}_pred.tif")
    path2 = os.path.join(DATA_PATHS["results"], "prediction_tif", f"{season_end}_pred.tif")
    
    # 检查文件是否存在
    if not os.path.exists(path1) or not os.path.exists(path2):
        print(f"跳过对比: 找不到 {season_start} 或 {season_end} 的预测文件。")
        return

    print(f"正在分析变化: {season_start} -> {season_end} ...")

    # 2. 读取数据
    with rasterio.open(path1) as src1, rasterio.open(path2) as src2:
        # 读取第一波段 (分类ID)
        d1 = src1.read(1)
        d2 = src2.read(1)
        
        height, width = d1.shape

    # 3. 核心逻辑：定义“变化”
    BUILT_UP_ID = 1 
    
    # 场景 A: 城市扩张 (Expansion) -> 前期不是建筑，后期是建筑
    expansion_mask = (d1 != BUILT_UP_ID) & (d2 == BUILT_UP_ID)
    
    # 场景 B: 建筑减少 (Reduction) -> 前期是建筑，后期不是 (拆迁/复绿)
    reduction_mask = (d1 == BUILT_UP_ID) & (d2 != BUILT_UP_ID)

    # 4. 统计面积与变化率
    pixel_area_m2 = 10 * 10 
    
    exp_pixels = np.sum(expansion_mask)
    red_pixels = np.sum(reduction_mask)
    
    exp_area_km2 = (exp_pixels * pixel_area_m2) / 1_000_000 # 换算成平方公里
    red_area_km2 = (red_pixels * pixel_area_m2) / 1_000_000
    
    # 【核心新增】计算前期建设用地总面积
    start_total_pixels = np.sum(d1 == BUILT_UP_ID)
    start_total_area = (start_total_pixels * pixel_area_m2) / 1_000_000
    
    # 【核心新增】计算净变化与变化率 (Net Change Rate)
    net_change_km2 = exp_area_km2 - red_area_km2
    if start_total_area > 0:
        change_rate = (net_change_km2 / start_total_area) * 100
    else:
        change_rate = 0.0
    
    # 丰富打印信息，答辩演示时终端输出也更专业
    print(f"  - 前期建设用地: {start_total_area:.4f} km²")
    print(f"  - 新增建设用地: {exp_area_km2:.4f} km² ({exp_pixels} 像素)")
    print(f"  - 减少建设用地: {red_area_km2:.4f} km² ({red_pixels} 像素)")
    print(f"  - 净变化面积  : {net_change_km2:.4f} km²")
    print(f"  - 变化率      : {change_rate:.2f}%")
    
    # 5. 保存统计数据到 CSV
    stats_dir = os.path.join(DATA_PATHS["results"], "stats")
    if not os.path.exists(stats_dir):
        os.makedirs(stats_dir)
    
    csv_path = os.path.join(stats_dir, "change_report.csv")
    
    # 构造 DataFrame (加入净变化和变化率字段)
    df_new = pd.DataFrame({
        "Period": [f"{season_start}-{season_end}"],
        "Start_Season": [season_start],
        "End_Season": [season_end],
        "Expansion_km2": [round(exp_area_km2, 4)],
        "Reduction_km2": [round(red_area_km2, 4)],
        "Net_Change_km2": [round(net_change_km2, 4)],
        "Change_Rate_%": [round(change_rate, 2)]
    })
    
    # 如果文件存在就追加(append)，不存在就新建(write)
    if os.path.exists(csv_path):
        df_new.to_csv(csv_path, mode='a', header=False, index=False)
    else:
        df_new.to_csv(csv_path, mode='w', header=True, index=False)

    # 6. 生成可视化图 (Change Map)
    vis_img = np.zeros((height, width, 4), dtype=np.uint8)
    
    # 红色 (255, 0, 0) 高亮扩张区域
    vis_img[expansion_mask] = [255, 0, 0, 255] 
    
    # 蓝色 (0, 0, 255) 高亮减少区域
    vis_img[reduction_mask] = [0, 0, 255, 255]
    
    out_vis_dir = os.path.join(DATA_PATHS["results"], "change_maps")
    if not os.path.exists(out_vis_dir):
        os.makedirs(out_vis_dir)
    
    vis_path = os.path.join(out_vis_dir, f"change_{season_start}_vs_{season_end}.png")
    
    print(f"  - 正在保存可视化图...")
    Image.fromarray(vis_img).save(vis_path)
    print(f"  - 已保存: {vis_path}\n")

if __name__ == "__main__":
    pairs = [
        ("2025_Q1", "2025_Q2"),
        ("2025_Q2", "2025_Q3"),
        ("2025_Q3", "2025_Q4")
    ]
    
    stats_csv = os.path.join(DATA_PATHS["results"], "stats", "change_report.csv")
    if os.path.exists(stats_csv):
        os.remove(stats_csv)
        print("已清理旧的统计报表。")

    print("=== 开始批量变化检测 ===")
    for s_start, s_end in pairs:
        detect_change(s_start, s_end)
    print("=== 全部完成 ===")
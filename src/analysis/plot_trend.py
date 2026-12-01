#读取所有季度的分类结果，计算总面积，并利用 Seaborn/Matplotlib 绘制出直观的面积变化趋势折线图。
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import rasterio
import numpy as np

# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS

def calculate_total_area_per_season():
    """
    计算所有已预测季度的‘建设用地’(Class ID=1) 总面积
    """
    pred_dir = os.path.join(DATA_PATHS["results"], "prediction_tif")
    if not os.path.exists(pred_dir):
        print("未找到预测结果目录。")
        return pd.DataFrame()

    # 动态获取所有季度的名称，并排序
    seasons = [f.replace('_pred.tif', '') for f in os.listdir(pred_dir) if f.endswith('_pred.tif')]
    seasons.sort()

    results = []
    print("正在计算各季度建设用地总量...")
    
    BUILT_UP_ID = 1

    for s in seasons:
        # ... 这里的读取和计算逻辑和你原来的一模一样，保持不变 ...
        tif_path = os.path.join(pred_dir, f"{s}_pred.tif")
        with rasterio.open(tif_path) as src:
            data = src.read(1)
            built_up_pixels = np.sum(data == BUILT_UP_ID)
            area_km2 = (built_up_pixels * 100) / 1_000_000
            results.append({"Season": s, "Area_km2": area_km2})
            print(f"  - {s}: {area_km2:.2f} km²")

    return pd.DataFrame(results)

def plot_chart(df):
    """
    绘制并保存折线图
    """
    if df.empty:
        print("数据为空，无法绘图。")
        return

    # 设置 Seaborn 画图风格
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    
    # 绘制折线图
    # x轴: 季度, y轴: 面积
    sns.lineplot(data=df, x="Season", y="Area_km2", marker='o', linewidth=2.5, color='firebrick')
    
    # 在每个数据点上标注具体数值
    for x, y in zip(df['Season'], df['Area_km2']):
        plt.text(x, y + 0.5, f'{y:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 图表标题和标签
    plt.title("Urban Construction Land Area Change (2025)", fontsize=16, pad=20)
    plt.ylabel("Area (km²)", fontsize=12)
    plt.xlabel("Quarter", fontsize=12)
    
    # 设置Y轴范围，让图表看起来不那么挤
    if not df.empty:
        min_val = df['Area_km2'].min()
        max_val = df['Area_km2'].max()
        plt.ylim(bottom=min_val * 0.9, top=max_val * 1.05)
    
    # 保存图片
    stats_dir = os.path.join(DATA_PATHS["results"], "stats")
    if not os.path.exists(stats_dir):
        os.makedirs(stats_dir)
        
    out_path = os.path.join(stats_dir, "trend_chart.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    
    print(f"\n趋势图已保存至: {out_path}")
    
    # 显示图片 (如果在 VS Code 中运行，可能会弹窗显示)
    plt.show()

if __name__ == "__main__":
    # 1. 计算数据
    df = calculate_total_area_per_season()
    
    # 2. 保存数据到 CSV 备份
    if not df.empty:
        csv_save_path = os.path.join(DATA_PATHS["results"], "stats", "area_stats.csv")
        df.to_csv(csv_save_path, index=False)
        print(f"面积统计数据已保存: {csv_save_path}")

        # 3. 画图
        plot_chart(df)
#负责读取巨大的原始遥感影像（.tif）和标签，
#使用 Rasterio 的滑窗技术，将它们切分成256*256 的 .npz 小数据块。
print("正在启动程序...") 
import os
import sys
import numpy as np
import rasterio
from rasterio.windows import Window
import tqdm
# 将项目根目录加入环境路径，确保能导入 config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, IMAGE_INFO

def slice_single_season(season_name):
    """
    使用 rasterio 将大尺寸 TIF 切分为 NPZ 小块
    """
    # 路径拼接
    img_path = os.path.join(DATA_PATHS["raw_tif"], f"{season_name}.tif")
    label_path = os.path.join(DATA_PATHS["label_tif"], f"{season_name}_label.tif")
    save_dir = os.path.join(DATA_PATHS["npz_patches"], season_name)
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 使用 rasterio 打开文件
    with rasterio.open(img_path) as img_src, rasterio.open(label_path) as label_src:
        width = img_src.width    # 20043
        height = img_src.height  # 11300
        patch_size = IMAGE_INFO["patch_size"] # 256
        
        print(f"开始处理 {season_name}: {width}x{height}, 波段数: {img_src.count}")

        count = 0
        # 嵌套循环生成切片窗口
        for x in tqdm.tqdm(range(0, width - patch_size, patch_size), desc=f"{season_name}"):
            for y in range(0, height - patch_size, patch_size):
                
                # 定义读取窗口: Window(col_off, row_off, width, height)
                window = Window(x, y, patch_size, patch_size)
                
                # 读取窗口内的数据
                # img_patch 形状为 (4, 256, 256)
                img_patch = img_src.read(window=window)
                # label_patch 形状为 (1, 256, 256)
                label_patch = label_src.read(1, window=window) 
                
                # 数据过滤：跳过全黑或全背景区域
                if np.max(img_patch) == 0 or np.all(label_patch == 0):
                    continue
                
                # 归一化：将 UInt16 映射到 [0, 1]
                img_patch = img_patch.astype(np.float32) / 65535.0
                
                # 保存为 npz 文件
                save_name = f"{season_name}_patch_{count}.npz"
                np.savez_compressed(
                    os.path.join(save_dir, save_name), 
                    image=img_patch, 
                    label=label_patch
                )
                count += 1
                
    print(f"{season_name} 处理完成，有效切片: {count} 个。")

def main():
    seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
    for s in seasons:
        if os.path.exists(os.path.join(DATA_PATHS["raw_tif"], f"{s}.tif")):
            slice_single_season(s)
        else:
            print(f"跳过 {s}，未找到对应文件。")

if __name__ == "__main__":
    main()
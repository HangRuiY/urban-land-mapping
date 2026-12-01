#将切好的小块，按照设定的比例，打乱并自动划分为训练集（train）和验证集（val）
import os
import sys
import shutil
import random
import glob
from tqdm import tqdm

# 引用项目根目录配置
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, IMAGE_INFO

def split_train_val(season_name):
    """
    将生成的 NPZ 切片划分为训练集和验证集，并移动文件
    """
    # 原始切片所在的文件夹 
    season_dir = os.path.join(DATA_PATHS["npz_patches"], season_name)
    
    if not os.path.exists(season_dir):
        print(f"警告: 找不到 {season_name} 的文件夹，跳过。")
        return

    # 获取该目录下所有的 .npz 文件
    all_files = glob.glob(os.path.join(season_dir, "*.npz"))
    total_files = len(all_files)
    
    if total_files == 0:
        print(f"{season_name} 目录下没有 .npz 文件，请检查上一步是否运行成功。")
        return

    print(f"正在处理 {season_name}，共发现 {total_files} 个切片...")

    # 打乱顺序，保证训练集和验证集的随机性
    random.shuffle(all_files)

    # 计算划分的索引位置
    val_ratio = IMAGE_INFO["val_split"]  # 从 config 读取，通常是 0.2
    split_idx = int(total_files * val_ratio)

    # 划分列表
    val_files = all_files[:split_idx]    # 前 20% 为验证集
    train_files = all_files[split_idx:]  # 后 80% 为训练集

    # 创建 train 和 val 文件夹
    train_dir = os.path.join(season_dir, "train")
    val_dir = os.path.join(season_dir, "val")
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 移动文件函数
    def move_files(file_list, target_dir, tag):
        for f_path in tqdm(file_list, desc=f"移动 {season_name} -> {tag}"):
            f_name = os.path.basename(f_path)
            dst_path = os.path.join(target_dir, f_name)
            shutil.move(f_path, dst_path)

    # 执行移动
    move_files(train_files, train_dir, "train")
    move_files(val_files, val_dir, "val")
    
    print(f"{season_name} 划分完成：训练集 {len(train_files)} 个，验证集 {len(val_files)} 个。\n")

def main():
    # 这里列出你所有需要处理的季度
    seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
    
    for season in seasons:
        split_train_val(season)

if __name__ == "__main__":
    main()
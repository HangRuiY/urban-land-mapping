import os
# 结合你本地 T7(E:) 盘的真实路径
data_dir = r"E:\城市建设用地\data\npz_patches"
seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
total_train = 0
total_val = 0

print("📊 各季度 256x256 切片样本数量统计：")
print("-" * 50)

for s in seasons:
    train_path = os.path.join(data_dir, s, "train")
    val_path = os.path.join(data_dir, s, "val")
    
    # 自动计算文件夹下的 .npz 文件数量
    num_train = len([f for f in os.listdir(train_path) if f.endswith('.npz')]) if os.path.exists(train_path) else 0
    num_val = len([f for f in os.listdir(val_path) if f.endswith('.npz')]) if os.path.exists(val_path) else 0
    
    total_train += num_train
    total_val += num_val
    
    print(f" 季度 {s} -> 训练集: {num_train} 张 | 验证集: {num_val} 张 | 小计: {num_train + num_val} 张")

print("-" * 50)
print("总计：")
print(f" 总训练集（Train Set）数量: {total_train} 张切片")
print(f" 总验证集（Val Set）数量: {total_val} 张切片")
print(f" 全数据集总样本量: {total_train + total_val} 张切片")
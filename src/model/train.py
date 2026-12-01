#项目的算力核心，利用混合精度加速（AMP）
#加载全季度数据对模型进行训练，并在验证集 Loss 最低时自动保存 unet_best_model.pth 权重。
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

# 引用项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config import DATA_PATHS, TRAIN_PARAMS, WEIGHT_PATH
from src.data_processing.dataset import RSCDataset
from src.model.unet_model import UNet

def train_model():
    # --- 1. 基础配置 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备: {device}")
    
    batch_size = TRAIN_PARAMS["batch_size"]
    learning_rate = TRAIN_PARAMS["learning_rate"]
    epochs = TRAIN_PARAMS["epochs"]

    # --- 2. 准备数据集 ---
    print("正在加载 Q1-Q4 全季度数据集...")
    seasons = ["2025_Q1", "2025_Q2", "2025_Q3", "2025_Q4"]
    train_datasets = []
    val_datasets = []
    
    for s in seasons:
        t_dir = os.path.join(DATA_PATHS["npz_patches"], s, "train")
        v_dir = os.path.join(DATA_PATHS["npz_patches"], s, "val")
        if os.path.exists(t_dir) and len(os.listdir(t_dir)) > 0:
            train_datasets.append(RSCDataset(t_dir))
            val_datasets.append(RSCDataset(v_dir))

    if not train_datasets:
        print("错误：没有找到任何训练数据！")
        return

    full_train_set = ConcatDataset(train_datasets)
    full_val_set = ConcatDataset(val_datasets)
    
    print(f"训练集: {len(full_train_set)} | 验证集: {len(full_val_set)}")
    print(">>> 正在初始化数据加载器 (Single Thread Mode)...")

    # [绝对稳定配置]
    # num_workers=0: 主线程读取，绝不卡死
    # pin_memory=False: 减少内存开销
    train_loader = DataLoader(
        full_train_set, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,      # 关键：必须是 0
        pin_memory=False    # 关键：关闭
    )
    val_loader = DataLoader(
        full_val_set, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0, 
        pin_memory=False
    )
    
    # --- 3. 初始化模型 ---
    model = UNet(n_channels=TRAIN_PARAMS["in_channels"], n_classes=TRAIN_PARAMS["num_classes"])
    model.to(device)

    # 加载权重
    if os.path.exists(WEIGHT_PATH):
        print(f"加载旧权重: {WEIGHT_PATH}")
        try:
            model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
        except:
            print("权重不匹配，重新开始。")
    
    # --- 4. 优化器 ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    
    best_val_loss = float('inf')

    # --- 5. 训练循环 ---
    print(f"开始稳定训练 (共 {epochs} 轮)...")
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        # 进度条
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit='batch')
        
        for i, (images, labels) in enumerate(pbar):
            # 如果能进到这里，说明数据读取成功了
            
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # 正常的前向传播 (不使用 autocast)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # 实时更新 loss 显示
            pbar.set_postfix(**{'loss': f"{loss.item():.4f}"})

        # --- 验证阶段 ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        avg_train_loss = epoch_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1} 结束 -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(os.path.dirname(WEIGHT_PATH), exist_ok=True)
            torch.save(model.state_dict(), WEIGHT_PATH)
            print(f"★ 最佳模型已保存 (Val Loss: {best_val_loss:.4f})")

    print("训练结束！")

if __name__ == "__main__":
    train_model()
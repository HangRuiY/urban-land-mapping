#PyTorch 的 Dataset 类实现，负责在训练时把 .npz 格式的数据转换成显卡能认识的 Tensor（张量）矩阵
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

class RSCDataset(Dataset):
    """
    自定义遥感数据集加载器 (Remote Sensing Change Detection Dataset)
    """
    def __init__(self, data_dir, transform=None):
        """
        :param data_dir: 数据目录 (例如 .../npz_patches/2025_Q1/train)
        :param transform: 数据增强操作 (可选)
        """
        self.data_dir = data_dir
        self.transform = transform
        
        # 获取目录下所有的 .npz 文件路径
        self.file_list = glob.glob(os.path.join(data_dir, "*.npz"))
        
        # 简单检查
        if len(self.file_list) == 0:
            print(f"警告: 在 {data_dir} 下没找到任何 .npz 文件！")

    def __len__(self):
        """返回数据集总长度"""
        return len(self.file_list)

    def __getitem__(self, idx):
        """
        根据索引 idx 获取一个样本 (image, label)
        """
        # 1. 获取文件路径
        npz_path = self.file_list[idx]
        
        # 2. 加载 .npz 文件
        # allow_pickle=True 是为了防止某些 numpy 版本兼容性问题
        data = np.load(npz_path, allow_pickle=True)
        
        # 3. 提取图像和标签
        # 原始 image 形状: (4, 256, 256), 类型: float32 (0-1)
        # 原始 label 形状: (256, 256), 类型: uint8/byte
        image = data['image']
        label = data['label']
        
        # 4. 转换为 PyTorch Tensor
        # image 转为 FloatTensor (32位浮点)
        img_tensor = torch.from_numpy(image).float()
        
        # label 转为 LongTensor (64位整型)
        # 注意: CrossEntropyLoss 要求标签必须是 Long 类型
        lbl_tensor = torch.from_numpy(label).long()
        
        # 5. 数据增强 (仅在训练时使用)
        # 这里预留了接口，如果传入了 transform 函数就会执行
        # 注意：对 image 做增强时，label 也要做同样的几何变换（如翻转）
        if self.transform:
            img_tensor, lbl_tensor = self.transform(img_tensor, lbl_tensor)
            
        return img_tensor, lbl_tensor

# --- 简单的测试代码 (仅在直接运行此脚本时执行) ---
if __name__ == "__main__":
    # 假设你已经有了数据，我们测试一下能不能读出来
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
    from config import DATA_PATHS
    
    # 指向第一季度的训练集
    test_dir = os.path.join(DATA_PATHS["npz_patches"], "2025_Q1", "train")
    
    if os.path.exists(test_dir):
        dataset = RSCDataset(test_dir)
        print(f"数据集长度: {len(dataset)}")
        
        if len(dataset) > 0:
            img, lbl = dataset[0]
            print(f"图像张量形状: {img.shape}, 类型: {img.dtype}") # 应为 (4, 256, 256)
            print(f"标签张量形状: {lbl.shape}, 类型: {lbl.dtype}") # 应为 (256, 256)
            print("测试成功！")
    else:
        print(f"测试路径不存在: {test_dir}")
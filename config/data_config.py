import os

# 基础根目录 (根据你的要求修改为E盘路径)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据相关路径
DATA_PATHS = {
    "raw_tif": os.path.join(BASE_DIR, "data", "raw_tif"),      # 原始影像
    "label_tif": os.path.join(BASE_DIR, "data", "label_tif"),  # 标签影像
    "npz_patches": os.path.join(BASE_DIR, "data", "npz_patches"), # 切片存储路径
    "results": os.path.join(BASE_DIR, "results")               # 结果输出
}

# 影像参数
IMAGE_INFO = {
    "patch_size": 256,         # 切片大小
    "bands": 4,                # 原始影像波段数
    "val_split": 0.2           # 验证集比例
}

# 类别映射 (根据ENVI中的Classes定义)
CLASS_MAP = {
    0: "Unclassified",
    1: "建设用地",
    2: "林地",
    3: "耕地",
    4: "水体",
    5: "未利用地"
}

# 颜色映射 (用于后期结果可视化)
COLOR_MAP = {
    0: (0, 0, 0),        # 黑色
    1: (255, 0, 0),      # 红色
    2: (0, 255, 0),      # 绿色
    3: (0, 0, 255),      # 蓝色
    4: (255, 255, 0),    # 黄色
    5: (0, 255, 255)     # 青色
}
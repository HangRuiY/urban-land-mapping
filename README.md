# 城市建设用地自动制图和可视化系统

本仓库保存项目代码、配置、训练好的模型，以及可视化图片和统计结果。

## 数据与预测影像下载

大型数据和预测影像单独保存在百度网盘：

- [下载备份文件](https://pan.baidu.com/s/1YdkW4gYXfR82zzwU0t1taw?pwd=8888)
- 提取码：`8888`

下载并解压后，将内容恢复到对应目录：

```text
城市建设用地/
├─ config/
├─ data/
├─ model_weights/
├─ results/
│  └─ prediction_tif/
└─ src/
```

## 运行环境

恢复项目后，需要安装相应的 Python 依赖。
Web 应用入口为 `src/web_app/app.py`。

登录和操作日志功能依赖 MySQL 数据库。
数据库记录不包含在源码仓库中，需要单独配置。

数据库密码通过环境变量读取。在启动程序的同一个
PowerShell 终端中先执行：

```powershell
$env:LAND_USE_DB_PASSWORD = "填写自己的数据库密码"
```

模型路径配置位于 `config/model_config.py`。
更换项目位置后，需要检查其中的权重文件路径。
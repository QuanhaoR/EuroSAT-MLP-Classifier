# EuroSAT 图像分类：基于纯 NumPy 的三层 MLP 实现

本项目从零开始（仅使用 NumPy，不依赖任何支持自动微分的深度学习框架）搭建了一个三层多层感知机（MLP）分类器，并在遥感图像数据集 EuroSAT 上完成了 10 分类任务。

## 📦 环境依赖

本项目代码在 Python 3.10 环境下测试通过。在运行代码前，请确保安装了以下依赖库：

```bash
pip install numpy opencv-python matplotlib seaborn scikit-learn
```
## 📁 项目结构

```text
.
├── data/
│   └── EuroSAT_RGB/       # 存放解压后的原始数据集文件夹（需保证包含 10 个类别文件夹）
├── weights/               # 存放训练输出最好的权重
├── pics/                  # 存放运行脚本后自动生成的图表与可视化结果
├── dataloader.py          # 数据加载、图像展平归一化预处理及分层抽样模块
├── model.py               # MLP 模型定义（前向传播、纯手工 NumPy 反向传播、L2 正则化）
├── train.py               # 训练循环模块（SGD 优化器、学习率衰减、验证集精度监控）
├── search.py              # 超参数查找脚本（网格搜索最佳的隐藏层大小、学习率等）
├── eval.py                # 测试评估脚本（计算最终准确率并输出全部可视化图表）
└── README.md              # 项目说明文档
```
## 🚀 运行指南

### 1. 准备数据
请自行下载 EuroSAT RGB 数据集，并将其解压至项目的 data/ 目录下。确认目录路径为 data/EuroSAT_RGB/，且其内部包含 10 个类别文件夹（共计 27000 张 .jpg 图像）。

### 2. 训练模型
在终端运行以下命令开始训练。程序将自动划分数据集并进行训练。训练结束后，最高验证集准确率对应的模型权重将被保存至 weights/best_model.pkl，同时会在当前目录生成训练与验证的 Loss/Accuracy 曲线图。

```Bash
python train.py
```

### 3. 模型测试与评估
在确保 weights/ 目录下存在训练好的权重文件后，运行以下命令。程序将在独立的测试集上输出最终分类准确率，并自动生成并保存混淆矩阵图、隐藏层权重可视化图以及错例分析图。

```Bash
python eval.py
```

### 4. 超参数搜索（可选）
如果需要复现超参数自动调优过程，可以运行以下命令，程序将遍历预设的参数网格并输出最佳组合：

```Bash
python search.py
```

## 🔗 权重下载

预训练模型权重 (Google Drive) 下载地址: https://drive.google.com/file/d/1DScwwj10ub4qfMgFdz6dWUbFxKN7igpu/view?usp=sharing

注意：如需直接进行测试评估，请从上述 Google Drive 链接下载 best_model.pkl ，并放入 weights/ 文件夹中，然后直接运行 python eval.py。

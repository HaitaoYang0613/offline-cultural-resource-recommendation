# 文化遗产资源离线推荐

本项目提供论文离线推荐实验的数据和 Python 实现。模型从 99 名用户的 500 条历史交互记录中学习，根据文化遗产地描述、传感器读数、交互时刻和上一次交互情况，为雕塑、乐器、宗教文物和工艺品四类资源评分。

## 数据集

原始数据集见 [Cultural Heritage Learning Dataset for IoT](https://www.kaggle.com/datasets/ziya07/cultural-heritage-learning-dataset-for-iot)。

![离线资源推荐模块与拟议的课堂部署架构](docs/framework.png)

*代码实现了图中的离线推荐模块，课堂部署部分为论文提出的应用方案。*

## 运行实验

在项目根目录下依次执行以下命令，安装依赖、生成训练样本并运行训练与评估。

```bash
python -m pip install -r requirements.txt
python prepare.py
python train.py
```

训练脚本会运行完整模型和四组消融实验，每组使用七个随机种子，共 35 次训练。

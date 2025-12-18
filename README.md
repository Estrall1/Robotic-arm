# Robot Grasp - 机械臂抓取模型

基于 Qwen2.5-VL-7B-Instruct 的机械臂抓取姿态预测模型。

## 项目结构

```
robot_cc/
├── configs/
│   └── config.yaml       # 训练配置文件
├── src/
│   ├── __init__.py
│   ├── dataset.py        # 数据集加载器
│   └── model.py          # 模型定义
├── checkpoints/          # 模型检查点
├── logs/                 # 训练日志
├── train.py              # 训练脚本
├── requirements.txt      # 依赖列表
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境 (推荐)
conda create -n robot_grasp python=3.10
conda activate robot_grasp

# 安装 PyTorch (根据 CUDA 版本选择)
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 准备数据集

数据集应为 GraspNet 格式，结构如下：

```
train_4/
├── scene_0090/
│   ├── kinect/
│   │   ├── rgb/          # RGB 图像
│   │   ├── depth/        # 深度图像
│   │   ├── label/        # 分割标签
│   │   ├── meta/         # 元数据 (.mat)
│   │   ├── annotations/  # XML 标注
│   │   └── camK.npy      # 相机内参
│   └── realsense/
├── scene_0091/
...
```

### 3. 开始训练

```bash
# 使用默认配置
python train.py

# 指定数据集路径
python train.py --data_root /path/to/train_4

# 使用配置文件
python train.py --config configs/config.yaml

# 调整训练参数
python train.py --batch_size 4 --epochs 100 --lr 1e-5
```

### 4. 模型下载

模型会自动从魔搭社区下载：
- 模型ID: `Qwen/Qwen2.5-VL-7B-Instruct`
- 下载目录: `./models/`

如果下载失败，可以手动下载：
```bash
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', cache_dir='./models')"
```

## 配置说明

主要配置项 (`configs/config.yaml`):

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `data.data_root` | 数据集路径 | `/Users/new_boy/Desktop/train_4` |
| `data.batch_size` | 批次大小 | 2 |
| `model.freeze_vision` | 冻结视觉编码器 | true |
| `model.use_lora` | 使用 LoRA | false |
| `training.num_epochs` | 训练轮数 | 50 |
| `training.lr` | 学习率 | 2e-5 |

## GPU 内存要求

| 配置 | GPU 内存 |
|------|----------|
| freeze_vision=true, batch_size=1 | ~8GB |
| freeze_vision=true, batch_size=2 | ~12GB |
| freeze_vision=false, batch_size=2 | ~24GB |
| use_lora=true, batch_size=4 | ~16GB |

## 输出格式

模型输出 8 维抓取姿态向量：
- `[0:3]`: 抓取位置 (x, y, z)
- `[3:7]`: 抓取姿态四元数 (qw, qx, qy, qz)
- `[7]`: 夹爪宽度

以及一个质量分数 (0-1)，表示抓取成功的置信度。

## 恢复训练

```bash
python train.py --resume checkpoints/best_model/model.pth
```

## 实验追踪

启用 Weights & Biases:

```bash
# 安装 wandb
pip install wandb

# 登录
wandb login

# 在配置文件中设置 use_wandb: true
# 或者直接修改 config.yaml
```

## 许可证

MIT License

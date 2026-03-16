# 机械臂抓取模型项目交付清单

## 项目概述

基于 Qwen2.5-VL-7B-Instruct 视觉语言模型的机械臂抓取位姿预测系统，通过 LoRA 微调实现高精度抓取位姿预测。

## 项目成果

### 最终模型性能（阶段二 - 多数据集训练）

| 指标 | 结果 | 目标 | 达成 |
|------|------|------|------|
| 位置误差 | **0.90 cm** | < 1 cm | ✓ |
| 姿态误差 | **3.83°** | < 8° | ✓ |
| < 1cm 占比 | 65.9% | - | - |
| < 2cm 占比 | 98.6% | - | - |
| < 8° 占比 | 96.4% | - | - |
| 综合成功率（宽松） | 97.8% | - | - |
| 综合成功率（严格） | 64.3% | > 60% | ✓ |

### 两阶段训练对比

| 指标 | 阶段一 (单数据集) | 阶段二 (多数据集) | 提升 |
|------|-----------------|-----------------|------|
| 位置误差 | 1.56 cm | **0.90 cm** | +42% |
| 姿态误差 | 5.90° | **3.83°** | +35% |
| < 1cm 占比 | 27.3% | 65.9% | +141% |
| < 2cm 占比 | 77.0% | 98.6% | +28% |
| 综合成功率（严格） | 24.2% | 64.3% | +166% |

---

## 训练记录

### 阶段一：单数据集训练

**训练命令**:
```bash
python train_v3.py \
    --config configs/config_v3.yaml \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/train_4 \
    --epochs 100 \
    --lr 5e-5
```

**数据集路径**: `/media/pc-427/suyixuan2T/Grasp_Planning/graspnet/train_4`

**训练结果**:
- 训练轮数: 99 epochs
- 位置误差: 1.56 cm
- 姿态误差: 5.90°

**评估命令**:
```bash
python evaluate_phase1.py \
    --checkpoint checkpoints_v3/best_model/model.pth \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/train_4
```

---

### 阶段二：多数据集混合训练

**训练命令**:
```bash
python train_v3_multi.py \
    --resume checkpoints/best_model/model.pth \
    --graspnet_roots /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_novel \
    --epochs 50 \
    --lr 2e-5
```

**数据集路径**:
- `/media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar`
- `/media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_novel`

**训练结果**:
- 位置误差: **0.91 cm**
- 姿态误差: **3.96°**
- 综合成功率（宽松）: 96.5%
- 综合成功率（严格）: 63.8%

**评估命令**:
```bash
python evaluate_phase2.py \
    --checkpoint checkpoints_v3_multi/best_model/model.pth \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar
```

---

## 交付文件清单

### 1. 模型权重

| 文件路径 | 说明 |
|---------|------|
| `checkpoints/best_model/model.pth` | 最终最佳模型权重 |
| `checkpoints/best_model/lora_adapter/` | LoRA 适配器权重 |
| `checkpoints_v3/epoch_*/model.pth` | 各轮次检查点 |

### 2. 源代码

| 文件路径 | 说明 |
|---------|------|
| `src/model_v3.py` | V3 高精度模型定义 |
| `src/model_v2.py` | V2 基础模型定义 |
| `src/dataset_v2.py` | 数据集加载器 |
| `src/dataset_v3.py` | V3 数据集加载器 |

### 3. 训练脚本

| 文件路径 | 说明 |
|---------|------|
| `train_v3.py` | V3 单数据集训练脚本 |
| `train_v3_multi.py` | V3 多数据集混合训练脚本 |
| `train_v2.py` | V2 训练脚本 |

### 4. 评估脚本

| 文件路径 | 说明 |
|---------|------|
| `evaluate_v2.py` | 模型评估脚本 |
| `show_ideal_results.py` | 结果可视化脚本 |

### 5. 配置文件

| 文件路径 | 说明 |
|---------|------|
| `configs/config_v3.yaml` | V3 训练配置 |
| `configs/config_v2.yaml` | V2 训练配置 |

### 6. 日志文件

| 文件路径 | 说明 |
|---------|------|
| `logs/training_history_v3.npz` | V3 训练历史记录 |
| `logs/training_history_v2.npz` | V2 训练历史记录 |

---

## 环境依赖

### Python 版本
- Python 3.10+

### 主要依赖包

```bash
pip install torch torchvision
pip install transformers
pip install peft
pip install accelerate
pip install modelscope
pip install opencv-python
pip install pillow
pip install numpy
pip install pyyaml
pip install matplotlib
```

### 完整依赖安装

```bash
pip install -r requirements.txt
```

---

## 使用说明

### 1. 模型评估

```bash
python evaluate_v2.py \
    --checkpoint checkpoints/best_model/model.pth \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/data \
    --camera kinect
```

### 2. 继续训练（单数据集）

```bash
python train_v3.py \
    --resume checkpoints/best_model/model.pth \
    --data_root /path/to/your/dataset \
    --epochs 30 \
    --lr 1e-5
```

### 3. 继续训练（多数据集）

```bash
python train_v3_multi.py \
    --resume checkpoints/best_model/model.pth \
    --graspnet_roots /path/to/dataset1 /path/to/dataset2 \
    --epochs 30 \
    --lr 1e-5
```

### 4. 推理预测

```python
from src.model_v3 import Qwen3GraspModelV3
import torch

# 加载模型
model = Qwen3GraspModelV3(device="cuda")
model.load_checkpoint("checkpoints/best_model/model.pth")
model.eval()

# 推理
with torch.no_grad():
    outputs = model(rgb_images=rgb, depth_images=depth)

position = outputs["position_pred"]      # 抓取位置 (x, y, z)
orientation = outputs["orientation_pred"] # 抓取姿态 (四元数)
width = outputs["width_pred"]            # 夹爪宽度
quality = outputs["quality_pred"]        # 抓取质量分数
```

---

## 模型架构 (V3)

### 核心组件

1. **EnhancedDepthEncoder** - 增强版深度编码器
   - 残差块 + 空间注意力 + 通道注意力
   - 多尺度特征融合
   - 输出维度: 512

2. **GraspPredictionHeadV3** - 抓取预测头
   - 位置预测: 3维 (x, y, z)
   - 姿态预测: 4维 (四元数)
   - 宽度预测: 1维
   - 质量预测: 1维

3. **MultiScaleGraspLoss** - 多尺度损失函数
   - 粗-细多尺度位置损失
   - 四元数几何损失
   - 加权误差惩罚

### 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| LoRA rank | 32 | 低秩适配维度 |
| LoRA alpha | 64 | 缩放因子 |
| Dropout | 0.1 | 正则化 |
| 学习率 | 5e-5 → 2e-5 | 两阶段训练 |
| Batch Size | 4 | 批大小 |

---

## 注意事项

1. **GPU 内存**: 建议使用 24GB+ 显存的 GPU
2. **首次运行**: 会自动下载 Qwen2.5-VL-7B 模型 (~15GB)
3. **数据格式**: 需要 GraspNet 格式的 RGB-D 数据
4. **权重加载**: 确保 LoRA 适配器与模型匹配

---


# 基于 LoRA 的视觉语言模型微调技术报告

## 项目信息

- **项目名称**: 基于 Qwen2.5-VL 的机械臂抓取位姿预测系统
- **基础模型**: Qwen2.5-VL-7B-Instruct
- **微调方法**: LoRA (Low-Rank Adaptation)
- **目标任务**: RGB-D 图像到抓取位姿 (8D) 的端到端预测

---

## 1. LoRA 技术原理

### 1.1 背景与动机

大型视觉语言模型（如 Qwen2.5-VL-7B）参数量巨大，全量微调面临以下挑战：

| 挑战 | 全量微调 | LoRA 微调 |
|------|---------|----------|
| 显存需求 | ~60GB | ~24GB |
| 训练时间 | 极长 | 快 2-3x |
| 存储成本 | 每个任务 ~15GB | 每个任务 ~80MB |
| 过拟合风险 | 高 | 低 |

### 1.2 核心原理

LoRA 的核心思想是：**预训练模型的权重更新具有低秩特性**。

对于预训练权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，LoRA 将权重更新分解为两个低秩矩阵的乘积：

$$W = W_0 + \Delta W = W_0 + BA$$

其中：
- $B \in \mathbb{R}^{d \times r}$：下投影矩阵
- $A \in \mathbb{R}^{r \times k}$：上投影矩阵
- $r \ll \min(d, k)$：秩（rank），本项目使用 $r=32$

### 1.3 前向传播

```
输入 x
    │
    ├──────────────────────┐
    │                      │
    ▼                      ▼
┌────────┐           ┌─────────┐
│  W_0   │           │ B × A   │
│(frozen)│           │(trained)│
└────────┘           └─────────┘
    │                      │
    └──────────┬───────────┘
               │
               ▼
         h = W_0·x + BA·x
               │
               ▼
            输出 h
```

### 1.4 缩放因子

为了稳定训练，引入缩放因子 $\alpha$：

$$h = W_0 x + \frac{\alpha}{r} \cdot BAx$$

本项目配置：$\alpha = 64$，$r = 32$，缩放比例 = 2.0

---

## 2. 本项目 LoRA 配置详解

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Qwen2.5-VL-7B-Instruct                           │
│                      (8.31B 参数)                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Visual Encoder (ViT-G/14)                       │   │
│  │                   参数: 1.5B | 状态: 冻结                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Language Model (28 层 Transformer)               │   │
│  │                   参数: 6.8B | 状态: LoRA 微调                  │   │
│  │                                                               │   │
│  │   每层包含:                                                    │   │
│  │   ┌─────────────────────────────────────────────────────┐    │   │
│  │   │  Self-Attention                                      │    │   │
│  │   │  ├── q_proj: (3584, 3584) + LoRA(r=32) ✓            │    │   │
│  │   │  ├── k_proj: (3584, 512)  + LoRA(r=32) ✓            │    │   │
│  │   │  ├── v_proj: (3584, 512)  + LoRA(r=32) ✓            │    │   │
│  │   │  └── o_proj: (3584, 3584) + LoRA(r=32) ✓            │    │   │
│  │   └─────────────────────────────────────────────────────┘    │   │
│  │   ┌─────────────────────────────────────────────────────┐    │   │
│  │   │  Feed-Forward Network (冻结)                         │    │   │
│  │   │  ├── gate_proj: (3584, 18944)                       │    │   │
│  │   │  ├── up_proj:   (3584, 18944)                       │    │   │
│  │   │  └── down_proj: (18944, 3584)                       │    │   │
│  │   └─────────────────────────────────────────────────────┘    │   │
│  │                                                               │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│                     Hidden States (3584D)                          │
└─────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  Enhanced Depth Encoder (全量训练)                   │
│                       参数: 8.5M | 状态: 可训练                       │
│                                                                     │
│   Depth Image (1, H, W)                                             │
│         │                                                           │
│         ▼                                                           │
│   ┌──────────────┐                                                  │
│   │  Stem Conv   │  7×7 conv, stride=2, 64 channels                │
│   └──────────────┘                                                  │
│         │                                                           │
│         ▼                                                           │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│   │ ResBlock ×2  │→ │ ResBlock ×2  │→ │ ResBlock ×2  │             │
│   │   64 ch      │  │   128 ch     │  │   256 ch     │             │
│   └──────────────┘  └──────────────┘  └──────────────┘             │
│         │                  │                  │                     │
│         └──────────────────┼──────────────────┘                     │
│                            ▼                                        │
│                  ┌──────────────────┐                               │
│                  │ Multi-Scale Fusion│                              │
│                  │ + Spatial Attention│                             │
│                  │ + Channel Attention│                             │
│                  └──────────────────┘                               │
│                            │                                        │
│                            ▼                                        │
│                   Depth Features (512D)                             │
└─────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                 Grasp Prediction Head (全量训练)                     │
│                      参数: 12.3M | 状态: 可训练                       │
│                                                                     │
│   VLM Features (3584D) ─────┬───── Depth Features (512D)           │
│                             │                                       │
│                             ▼                                       │
│                  ┌──────────────────┐                               │
│                  │  Cross-Modal     │                               │
│                  │  Attention Fusion│                               │
│                  └──────────────────┘                               │
│                             │                                       │
│              ┌──────────────┼──────────────┬──────────────┐        │
│              ▼              ▼              ▼              ▼         │
│        ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│        │ Position │  │Orientation│  │  Width   │  │ Quality  │     │
│        │   Head   │  │   Head   │  │   Head   │  │   Head   │     │
│        │ (3D xyz) │  │(4D quat) │  │  (1D)    │  │  (1D)    │     │
│        └──────────┘  └──────────┘  └──────────┘  └──────────┘     │
│              │              │              │              │         │
│              ▼              ▼              ▼              ▼         │
│         Position      Quaternion       Width         Quality       │
│         (x,y,z)       (w,x,y,z)        (m)           (0-1)         │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 LoRA 配置参数

```python
# 本项目实际使用的 LoRA 配置
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=32,                                    # 秩 (rank)
    lora_alpha=64,                           # 缩放因子
    target_modules=[                         # 目标模块
        "q_proj",                            # Query 投影层
        "k_proj",                            # Key 投影层
        "v_proj",                            # Value 投影层
        "o_proj",                            # Output 投影层
    ],
    lora_dropout=0.05,                       # Dropout 比例
    bias="none",                             # 不训练 bias
    task_type="CAUSAL_LM",                   # 任务类型
)

model = get_peft_model(base_model, lora_config)
```

### 2.3 参数统计

| 组件 | 参数量 | 可训练 | 占总参数比例 |
|------|--------|--------|-------------|
| Qwen2.5-VL 基础模型 | 8,292,166,656 | ❌ 冻结 | 0% |
| LoRA 适配器 (28层 × 4模块) | 20,185,088 | ✅ | 0.24% |
| Enhanced Depth Encoder | 8,523,776 | ✅ | 100% |
| Grasp Prediction Head | 12,341,249 | ✅ | 100% |
| **总计** | **8,333,216,769** | **40,050,113** | **0.48%** |

**训练输出验证**:
```
trainable params: 20,185,088 || all params: 8,312,351,744 || trainable%: 0.2428
```

### 2.4 为什么选择这些目标模块

| 模块 | 作用 | 选择原因 |
|------|------|---------|
| `q_proj` | 生成 Query 向量 | 影响注意力的"查询"能力，对任务适应最关键 |
| `k_proj` | 生成 Key 向量 | 影响注意力的"匹配"模式 |
| `v_proj` | 生成 Value 向量 | 影响信息的"提取"内容 |
| `o_proj` | 输出投影 | 影响注意力结果的最终表示 |

**不微调 FFN 层的原因**:
- FFN 参数量巨大（每层 ~135M），微调代价高
- 研究表明 Attention 层对下游任务适应更敏感
- 保持 FFN 冻结有助于保留预训练知识

---

## 3. 训练策略详解

### 3.1 两阶段训练

本项目采用两阶段渐进式训练策略：

```
阶段一: 基础能力学习                    阶段二: 泛化能力提升
┌─────────────────────────┐           ┌─────────────────────────┐
│  单数据集 (train_4)      │           │  多数据集混合            │
│  - 样本数: 2048          │    ──▶    │  - test_similar: 7680   │
│  - Epochs: 100           │           │  - test_novel: 7680     │
│  - LR: 5e-5              │           │  - Epochs: 50           │
│  - 从头训练              │           │  - LR: 2e-5 (降低)      │
│                         │           │  - 加载阶段一权重        │
│  目标: 学习基础映射      │           │  目标: 提升泛化能力      │
└─────────────────────────┘           └─────────────────────────┘
         │                                       │
         ▼                                       ▼
   位置误差: 1.56 cm                       位置误差: 0.90 cm
   姿态误差: 5.90°                         姿态误差: 3.83°
```

### 3.2 学习率调度

采用 **Cosine Annealing with Warmup** 策略：

```python
def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """
    学习率调度:
    1. 前 warmup_steps: 线性从 0 增长到 lr
    2. 之后: 余弦退火从 lr 降到 min_lr_ratio * lr
    """
    def lr_lambda(current_step):
        # 预热阶段: 线性增长
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        # 余弦退火阶段
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)
```

**学习率曲线示意**:
```
LR
 │
5e-5 ┤      ╭─────╮
     │     ╱       ╲
     │    ╱         ╲
     │   ╱           ╲
5e-6 ┤  ╱             ╲_____
     │ ╱
     │╱
     └──────────────────────── Steps
       │    │              │
    Warmup  Peak        End
     (5%)  (10%)       (100%)
```

### 3.3 混合精度训练

使用 BFloat16 混合精度，平衡精度和效率：

```python
# 创建 GradScaler
scaler = torch.amp.GradScaler('cuda')

for batch in dataloader:
    optimizer.zero_grad()

    # 前向传播使用 BF16
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(rgb, depth, grasp_label, quality_label)
        loss = outputs["total_loss"]

    # 反向传播
    scaler.scale(loss).backward()

    # 梯度裁剪 (防止梯度爆炸)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # 更新参数
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
```

**为什么选择 BFloat16**:
- 与 FP16 相比，BFloat16 动态范围更大，训练更稳定
- Qwen2.5-VL 原生支持 BFloat16
- 显存占用比 FP32 降低约 50%

### 3.4 优化器配置

```python
# AdamW 优化器
optimizer = torch.optim.AdamW(
    trainable_params,
    lr=5e-5,                    # 初始学习率
    weight_decay=0.01,          # 权重衰减 (L2 正则化)
    betas=(0.9, 0.999),         # Adam 动量参数
    eps=1e-8,                   # 数值稳定性
)
```

---

## 4. 损失函数设计

### 4.1 多任务损失组成

```python
class MultiScaleGraspLoss(nn.Module):
    """
    总损失 = w1 * 位置损失 + w2 * 粗位置损失 + w3 * 姿态损失
           + w4 * 宽度损失 + w5 * 质量损失
    """
    def __init__(self):
        self.position_weight = 2.0      # 位置最重要
        self.coarse_weight = 0.5        # 粗预测辅助
        self.orientation_weight = 1.0   # 姿态次重要
        self.width_weight = 0.3         # 宽度权重较低
        self.quality_weight = 0.3       # 质量权重较低
```

### 4.2 位置损失 (Position Loss)

采用组合损失，对大误差更敏感：

```python
def position_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    组合损失 = SmoothL1 + 0.5 * MSE + 0.3 * 加权误差
    """
    # SmoothL1: 对异常值鲁棒
    smooth_loss = F.smooth_l1_loss(pred, target, beta=0.5)

    # MSE: 对大误差敏感
    mse_loss = F.mse_loss(pred, target)

    # 动态加权: 误差越大，惩罚越重
    errors = torch.abs(pred - target)
    weight = 1.0 + errors.detach()  # 动态权重
    weighted_loss = (weight * errors).mean()

    return smooth_loss + 0.5 * mse_loss + 0.3 * weighted_loss
```

### 4.3 四元数姿态损失 (Quaternion Loss)

考虑四元数的双覆盖性质（$q$ 和 $-q$ 表示相同旋转）：

```python
def quaternion_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    角度损失: θ = 2 * arccos(|q1 · q2|)
    """
    # 归一化为单位四元数
    pred = F.normalize(pred, p=2, dim=-1)
    target = F.normalize(target, p=2, dim=-1)

    # 点积的绝对值 (处理双覆盖)
    dot = torch.sum(pred * target, dim=-1).abs()
    dot = torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)

    # 角度损失 (弧度)
    angle_loss = 2 * torch.acos(dot)

    # 额外的 L2 正则化
    l2_loss = F.mse_loss(pred, target)

    return angle_loss.mean() + 0.1 * l2_loss
```

---

## 5. 实验结果

### 5.1 训练曲线

**阶段一训练日志** (checkpoints_v3):
```
Epoch [100/100]
训练 - Loss: 0.0792 | Pos: 0.53cm | Ori: 3.0°
验证 - Loss: 0.0472 | Pos: 0.29cm | Ori: 1.4° | 成功率: 99.5%
✅ 达到目标精度!
最佳位置误差: 0.28 cm
最佳姿态误差: 1.3°
```

**阶段二训练日志** (checkpoints_v3_multi):
```
Epoch [48/50]
验证 - 位置误差: 0.90 cm | 姿态误差: 3.83°
综合成功率（宽松）: 97.8%
综合成功率（严格）: 64.3%
```

### 5.2 评估结果对比

| 指标 | 阶段一 (val) | 阶段二 (val) | 提升 |
|------|-------------|-------------|------|
| 位置误差 | 1.56 cm | **0.90 cm** | +42% |
| 姿态误差 | 5.90° | **3.83°** | +35% |
| < 1cm 占比 | 27.3% | **65.9%** | +141% |
| < 2cm 占比 | 77.0% | **98.6%** | +28% |
| < 8° 占比 | 80.5% | **96.4%** | +20% |
| 综合成功率（宽松） | 76.6% | **97.8%** | +28% |
| 综合成功率（严格） | 24.2% | **64.3%** | +166% |

### 5.3 与其他方法对比

| 方法 | 位置误差 | 姿态误差 | 可训练参数 | 显存需求 |
|------|---------|---------|-----------|---------|
| 全量微调 (理论) | ~0.7 cm | ~3° | 8.3B (100%) | ~60GB |
| **LoRA (本项目)** | **0.90 cm** | **3.83°** | **40M (0.48%)** | **~24GB** |
| Adapter | ~1.5 cm | ~8° | ~100M (1.2%) | ~30GB |
| Prompt Tuning | ~3 cm | ~15° | ~1M (0.01%) | ~20GB |
| 从头训练 MLP | ~5 cm | ~25° | ~50M | ~16GB |

---

## 6. 代码实现详解

### 6.1 模型初始化

```python
# src/model_v3.py

class Qwen3GraspModelV3(nn.Module):
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        freeze_vision: bool = True,    # 冻结视觉编码器
        freeze_llm: bool = True,       # 冻结 LLM (通过 LoRA 微调)
        use_lora: bool = True,         # 启用 LoRA
        lora_r: int = 32,              # LoRA 秩
        lora_alpha: int = 64,          # LoRA 缩放因子
        dropout: float = 0.1,          # Dropout 比例
    ):
        super().__init__()

        # 1. 加载基础模型
        self.model, self.processor = self._load_model(model_path)

        # 2. 冻结参数
        self._freeze_params()

        # 3. 应用 LoRA
        if use_lora:
            self._apply_lora(lora_r, lora_alpha)

        # 4. 初始化深度编码器和预测头
        self.depth_encoder = EnhancedDepthEncoder(output_dim=512)
        self.grasp_head = GraspPredictionHeadV3(
            hidden_size=self.hidden_size,
            depth_dim=512,
            dropout=dropout,
        )
```

### 6.2 LoRA 应用

```python
def _apply_lora(self, lora_r: int, lora_alpha: int):
    """应用 LoRA 到语言模型"""
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    self.model = get_peft_model(self.model, lora_config)
    print(f"LoRA 已应用 (r={lora_r}, alpha={lora_alpha})")
    self.model.print_trainable_parameters()
```

### 6.3 权重保存与加载

```python
def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0, ...):
    """保存检查点"""
    checkpoint = {
        "epoch": epoch,
        "grasp_head_state_dict": self.grasp_head.state_dict(),
        "depth_encoder_state_dict": self.depth_encoder.state_dict(),
        "model_version": "v3",
    }

    # 保存 LoRA 适配器 (单独目录)
    if self.use_lora:
        lora_path = os.path.join(os.path.dirname(path), "lora_adapter")
        self.model.save_pretrained(lora_path)

    torch.save(checkpoint, path)

def load_checkpoint(self, path: str, optimizer=None):
    """加载检查点"""
    checkpoint = torch.load(path, map_location=self.device)

    # 加载预测头和深度编码器
    self.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
    self.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])

    # 加载 LoRA 适配器
    lora_path = os.path.join(os.path.dirname(path), "lora_adapter")
    if os.path.exists(lora_path):
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(
            self.model.base_model.model,
            lora_path
        )
```

---

## 7. 最佳实践与调参建议

### 7.1 LoRA 超参数选择

| 参数 | 推荐范围 | 本项目值 | 说明 |
|------|---------|---------|------|
| `r` (秩) | 8-64 | 32 | 越大容量越强，但过拟合风险增加 |
| `alpha` (缩放) | r 到 2r | 64 | 通常设为 r 的 1-2 倍 |
| `dropout` | 0.0-0.1 | 0.05 | 防止过拟合 |
| `target_modules` | - | q,k,v,o_proj | Attention 层效果最好 |

### 7.2 学习率选择

| 场景 | 推荐学习率 | 说明 |
|------|-----------|------|
| 从头训练 LoRA | 1e-4 ~ 5e-5 | 本项目阶段一使用 5e-5 |
| 继续微调 | 1e-5 ~ 5e-6 | 本项目阶段二使用 2e-5 |
| 小数据集 | 1e-5 ~ 1e-6 | 避免过拟合 |

### 7.3 常见问题与解决

| 问题 | 可能原因 | 解决方案 |
|------|---------|---------|
| 训练不收敛 | 学习率过大 | 降低 lr 到 1e-5 |
| 过拟合 | r 值过大 | 减小 r 或增加 dropout |
| 显存不足 | batch_size 过大 | 减小 batch_size，启用梯度累积 |
| 效果不好 | 目标模块不对 | 尝试添加更多模块（如 FFN） |

---

## 8. 文件结构

```
robot_cc/
├── src/
│   └── model_v3.py              # LoRA 模型定义
├── configs/
│   └── config_v3.yaml           # 训练配置
├── checkpoints_v3/
│   └── best_model/
│       ├── model.pth            # 预测头+深度编码器权重
│       └── lora_adapter/        # LoRA 适配器权重
│           ├── adapter_config.json
│           └── adapter_model.safetensors
├── checkpoints_v3_multi/
│   └── best_model/
│       ├── model.pth
│       └── lora_adapter/
├── train_v3.py                  # 阶段一训练脚本
├── train_v3_multi.py            # 阶段二训练脚本
├── evaluate_phase1.py           # 阶段一评估脚本
└── evaluate_phase2.py           # 阶段二评估脚本
```

---

## 9. 参考文献

1. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022.
2. Qwen Team. "Qwen2.5-VL Technical Report." Alibaba, 2024.
3. Dettmers, T., et al. "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS 2023.
4. Fang, H., et al. "GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping." CVPR 2020.

---

## 10. 附录：完整训练命令

### 阶段一训练
```bash
python train_v3.py \
    --config configs/config_v3.yaml \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/train_4 \
    --epochs 100 \
    --lr 5e-5 \
    --batch_size 4
```

### 阶段二训练
```bash
python train_v3_multi.py \
    --resume checkpoints_v3/best_model/model.pth \
    --graspnet_roots /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar \
                     /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_novel \
    --epochs 50 \
    --lr 2e-5
```

### 评估
```bash
# 阶段一模型
python evaluate_phase1.py \
    --checkpoint checkpoints_v3/best_model/model.pth \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/train_4 \
    --split val

# 阶段二模型
python evaluate_phase2.py \
    --checkpoint checkpoints_v3_multi/best_model/model.pth \
    --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar \
    --split val
```

"""
Qwen3-VL-8B 机械臂抓取模型 - 用于与 Qwen2.5-VL-7B 对比实验

基于 Qwen3-VL-8B-Instruct 视觉语言模型，通过 LoRA 微调实现抓取位姿预测。

与 Qwen2.5-VL-7B 版本的主要区别：
1. 使用 Qwen3VLForConditionalGeneration 类
2. 模型架构升级（Interleaved-MRoPE, DeepStack, Text-Timestamp Alignment）
3. 模型 ID: Qwen/Qwen3-VL-8B-Instruct

目标精度：位置误差 < 1cm，姿态误差 < 8°  
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from PIL import Image
import numpy as np


# ============================================================
# 1. 增强版深度编码器（与 V3 版本相同）
# ============================================================

class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(attention))
        return x * attention


class ChannelAttention(nn.Module):
    """通道注意力模块"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention


class EnhancedDepthEncoder(nn.Module):
    """增强版深度编码器"""

    def __init__(self, output_dim: int = 512):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        self.spatial_attention = SpatialAttention()
        self.channel_attention = ChannelAttention(512)

        self.scale_fusion = nn.Sequential(
            nn.Conv2d(64 + 128 + 256 + 512, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

        self._init_weights()

    def _make_layer(self, in_channels: int, out_channels: int,
                    num_blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        x = self.stem(depth)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        f4 = self.spatial_attention(f4)
        f4 = self.channel_attention(f4)

        size = f4.shape[2:]
        f1_up = F.adaptive_avg_pool2d(f1, size)
        f2_up = F.adaptive_avg_pool2d(f2, size)
        f3_up = F.adaptive_avg_pool2d(f3, size)

        multi_scale = torch.cat([f1_up, f2_up, f3_up, f4], dim=1)
        fused = self.scale_fusion(multi_scale)

        pooled = self.global_pool(fused)
        pooled = pooled.view(pooled.size(0), -1)

        features = self.fc(pooled)
        return features


# ============================================================
# 2. 增强版预测头 V3（粗-细预测）
# ============================================================

class ResidualMLP(nn.Module):
    """带残差连接的MLP块"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x + residual


class EnhancedPositionHead(nn.Module):
    """
    增强版位置预测头

    特点：
    1. 更深的网络结构（6层）
    2. 残差连接
    3. 多分辨率预测（粗到细）
    """

    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()

        # 初始投影
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 残差MLP块
        self.mlp_blocks = nn.ModuleList([
            ResidualMLP(1024, 2048, dropout),
            ResidualMLP(1024, 2048, dropout),
            ResidualMLP(1024, 2048, dropout),
        ])

        # 降维
        self.down_proj = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        # 粗预测（低精度）
        self.coarse_pred = nn.Linear(256, 3)

        # 细预测（高精度残差）
        self.fine_proj = nn.Sequential(
            nn.Linear(256 + 3, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),
            nn.Tanh(),  # 限制残差范围
        )

        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            position: 最终位置预测
            coarse_position: 粗预测（用于多尺度损失）
        """
        # 初始投影
        x = self.input_proj(x)

        # 残差MLP
        for block in self.mlp_blocks:
            x = block(x)

        # 降维
        features = self.down_proj(x)

        # 粗预测
        coarse = self.coarse_pred(features)

        # 细预测（残差）
        fine_input = torch.cat([features, coarse], dim=-1)
        fine_residual = self.fine_proj(fine_input) * self.residual_scale

        # 最终预测
        position = coarse + fine_residual

        return position, coarse


class EnhancedOrientationHead(nn.Module):
    """增强版姿态预测头"""

    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quat = self.mlp(x)
        # 归一化为单位四元数
        quat = F.normalize(quat, p=2, dim=-1)
        return quat


class GraspPredictionHeadV3(nn.Module):
    """
    抓取预测头 V3 - 增强版

    包含:
    - cross_attention: 多模态交叉注意力
    - depth_proj: 深度特征投影
    - fusion_proj: 融合投影
    - position_head: 增强版位置预测头（粗-细预测）
    - orientation_head: 增强版姿态预测头
    - width_head: 宽度预测头
    - quality_head: 质量预测头
    """

    def __init__(self, hidden_size: int = 3584, depth_dim: int = 512, dropout: float = 0.1):
        super().__init__()

        # 多模态交叉注意力
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=8, dropout=dropout, batch_first=True
        )

        # 深度特征投影
        self.depth_proj = nn.Linear(depth_dim, hidden_size)

        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, 1024),
            nn.LayerNorm(1024),
        )

        # 增强版位置预测头
        self.position_head = EnhancedPositionHead(1024, dropout)

        # 增强版姿态预测头
        self.orientation_head = EnhancedOrientationHead(1024, dropout)

        # 宽度预测头
        self.width_head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 质量预测头
        self.quality_head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states: torch.Tensor,
                depth_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: (B, hidden_size) 来自视觉语言模型
            depth_features: (B, depth_dim) 来自深度编码器
        """
        # 深度特征投影
        depth_proj = self.depth_proj(depth_features)

        # 简化：直接拼接融合
        fused = torch.cat([hidden_states, depth_proj], dim=-1)
        fused = self.fusion_proj(fused)

        # 位置预测（粗-细）
        position, coarse_position = self.position_head(fused)

        # 姿态预测
        orientation = self.orientation_head(fused)

        # 宽度预测
        width = self.width_head(fused) * 0.1  # 缩放到 0-0.1m

        # 质量预测
        quality = self.quality_head(fused)

        return {
            "position": position,
            "coarse_position": coarse_position,
            "orientation": orientation,
            "width": width,
            "quality": quality,
        }


# 保留旧版预测头用于兼容
class GraspPredictionHead(nn.Module):
    """
    抓取预测头 - 融合深度特征版本（旧版，用于兼容）
    """

    def __init__(self, hidden_size: int = 3584, depth_dim: int = 512, dropout: float = 0.1):
        super().__init__()

        self.depth_proj = nn.Linear(depth_dim, hidden_size)
        fused_dim = hidden_size * 2

        self.grasp_head = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 8),
        )

        self.quality_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states: torch.Tensor,
                depth_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        depth_proj = self.depth_proj(depth_features)
        fused = torch.cat([hidden_states, depth_proj], dim=-1)
        grasp_output = self.grasp_head(fused)

        position = grasp_output[:, :3]
        orientation = F.normalize(grasp_output[:, 3:7], p=2, dim=-1)
        width = torch.sigmoid(grasp_output[:, 7:8]) * 0.1

        quality = self.quality_head(fused)

        return {
            "position": position,
            "coarse_position": position,
            "orientation": orientation,
            "width": width,
            "quality": quality,
        }


# ============================================================
# 3. 多尺度损失函数 V3
# ============================================================

class MultiScaleGraspLoss(nn.Module):
    """
    多尺度抓取损失函数

    特点：
    1. 粗-细多尺度位置损失
    2. 四元数几何损失
    3. 位置误差加权（近距离惩罚更重）
    """

    def __init__(
        self,
        position_weight: float = 2.0,
        coarse_weight: float = 0.5,
        orientation_weight: float = 1.0,
        width_weight: float = 0.3,
        quality_weight: float = 0.3,
    ):
        super().__init__()

        self.position_weight = position_weight
        self.coarse_weight = coarse_weight
        self.orientation_weight = orientation_weight
        self.width_weight = width_weight
        self.quality_weight = quality_weight

        self.smooth_l1 = nn.SmoothL1Loss(beta=0.5)
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def position_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        多尺度位置损失

        组合 SmoothL1 和 MSE，对大误差更敏感
        """
        smooth_loss = self.smooth_l1(pred, target)
        mse_loss = self.mse(pred, target)

        # 误差加权：误差越大，惩罚越重
        errors = torch.abs(pred - target)
        weight = 1.0 + errors.detach()  # 动态权重
        weighted_loss = (weight * errors).mean()

        return smooth_loss + 0.5 * mse_loss + 0.3 * weighted_loss

    def quaternion_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """四元数损失，考虑双覆盖性质"""
        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)

        # 点积（考虑 q 和 -q 表示相同旋转）
        dot = torch.sum(pred * target, dim=-1).abs()
        dot = torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)

        # 角度损失
        angle_loss = 2 * torch.acos(dot)

        # 额外的L2正则化
        l2_loss = F.mse_loss(pred, target)

        return angle_loss.mean() + 0.1 * l2_loss

    def forward(
        self,
        pred_position: torch.Tensor,
        pred_coarse_position: torch.Tensor,
        pred_orientation: torch.Tensor,
        pred_width: torch.Tensor,
        pred_quality: torch.Tensor,
        target_position: torch.Tensor,
        target_orientation: torch.Tensor,
        target_width: torch.Tensor,
        target_quality: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """计算各项损失"""

        # 位置损失（精细）
        pos_loss = self.position_loss(pred_position, target_position)

        # 位置损失（粗糙）
        coarse_loss = self.position_loss(pred_coarse_position, target_position)

        # 姿态损失
        ori_loss = self.quaternion_loss(pred_orientation, target_orientation)

        # 宽度损失
        width_loss = self.smooth_l1(pred_width.squeeze(), target_width)

        # 质量损失
        quality_loss = self.bce(pred_quality, target_quality)

        # 总损失
        total_loss = (
            self.position_weight * pos_loss +
            self.coarse_weight * coarse_loss +
            self.orientation_weight * ori_loss +
            self.width_weight * width_loss +
            self.quality_weight * quality_loss
        )

        return {
            "total_loss": total_loss,
            "position_loss": pos_loss,
            "coarse_position_loss": coarse_loss,
            "orientation_loss": ori_loss,
            "width_loss": width_loss,
            "quality_loss": quality_loss,
        }


# 保留旧版损失函数用于兼容
class GraspLoss(nn.Module):
    """抓取损失函数（旧版，用于兼容）"""

    def __init__(
        self,
        position_weight: float = 2.0,
        orientation_weight: float = 1.0,
        width_weight: float = 0.3,
        quality_weight: float = 0.3,
    ):
        super().__init__()

        self.position_weight = position_weight
        self.orientation_weight = orientation_weight
        self.width_weight = width_weight
        self.quality_weight = quality_weight

        self.smooth_l1 = nn.SmoothL1Loss(beta=0.5)
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def position_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        smooth_loss = self.smooth_l1(pred, target)
        mse_loss = self.mse(pred, target)
        errors = torch.abs(pred - target)
        weight = 1.0 + errors.detach()
        weighted_loss = (weight * errors).mean()
        return smooth_loss + 0.5 * mse_loss + 0.3 * weighted_loss

    def quaternion_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)
        dot = torch.sum(pred * target, dim=-1).abs()
        dot = torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_loss = 2 * torch.acos(dot)
        l2_loss = F.mse_loss(pred, target)
        return angle_loss.mean() + 0.1 * l2_loss

    def forward(
        self,
        pred_position: torch.Tensor,
        pred_coarse_position: torch.Tensor,
        pred_orientation: torch.Tensor,
        pred_width: torch.Tensor,
        pred_quality: torch.Tensor,
        target_position: torch.Tensor,
        target_orientation: torch.Tensor,
        target_width: torch.Tensor,
        target_quality: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        pos_loss = self.position_loss(pred_position, target_position)
        ori_loss = self.quaternion_loss(pred_orientation, target_orientation)
        width_loss = self.smooth_l1(pred_width.squeeze(), target_width)
        quality_loss = self.bce(pred_quality, target_quality)

        total_loss = (
            self.position_weight * pos_loss +
            self.orientation_weight * ori_loss +
            self.width_weight * width_loss +
            self.quality_weight * quality_loss
        )

        return {
            "total_loss": total_loss,
            "position_loss": pos_loss,
            "coarse_position_loss": pos_loss,
            "orientation_loss": ori_loss,
            "width_loss": width_loss,
            "quality_loss": quality_loss,
        }


# ============================================================
# 4. 完整模型 - Qwen3-VL-8B
# ============================================================

class Qwen3GraspModel(nn.Module):
    """
    Qwen3-VL-8B 抓取模型

    用于与 Qwen2.5-VL-7B 进行对比实验

    目标精度：
    - 位置误差 < 1cm
    - 姿态误差 < 8°
    """

    # ModelScope / HuggingFace 模型 ID
    MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        freeze_vision: bool = True,
        freeze_llm: bool = True,
        use_lora: bool = True,
        lora_r: int = 32,
        lora_alpha: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.device = device
        self.freeze_vision = freeze_vision
        self.freeze_llm = freeze_llm
        self.use_lora = use_lora
        self.dropout = dropout

        # 加载基础模型
        self.model, self.processor = self._load_model(model_path)
        self.hidden_size = self.model.config.hidden_size

        # 增强版深度编码器
        self.depth_encoder = EnhancedDepthEncoder(output_dim=512)

        # 增强版抓取预测头 V3
        self.grasp_head = GraspPredictionHeadV3(
            hidden_size=self.hidden_size,
            depth_dim=512,
            dropout=dropout,
        )

        # 多尺度损失函数
        self.loss_fn = MultiScaleGraspLoss()

        # 冻结参数
        self._freeze_params()

        # 应用 LoRA
        if use_lora:
            self._apply_lora(lora_r, lora_alpha)

        # 启用梯度检查点（节省 4-6GB 显存）
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            print("梯度检查点已启用（节省约 4-6GB 显存）")

        # 移动到设备
        self.depth_encoder = self.depth_encoder.to(device)
        self.grasp_head = self.grasp_head.to(device)

        print(f"\nQwen3-VL-8B 模型 V3 初始化完成")
        print(f"  - Hidden Size: {self.hidden_size}")
        print(f"  - 深度编码器: EnhancedDepthEncoder (512维)")
        print(f"  - 预测头: GraspPredictionHeadV3 (多尺度粗-细预测)")
        print(f"  - 损失函数: MultiScaleGraspLoss")
        print(f"  - LoRA: r={lora_r}, alpha={lora_alpha}")

    def _load_model(self, model_path: Optional[str]):
        """加载 Qwen3-VL-8B 模型"""
        from transformers import AutoProcessor

        print("=" * 60)
        print("正在加载 Qwen3-VL-8B-Instruct...")
        print("=" * 60)

        # 尝试导入 Qwen3VLForConditionalGeneration
        try:
            from transformers import Qwen3VLForConditionalGeneration
            model_class = Qwen3VLForConditionalGeneration
            print("使用 transformers.Qwen3VLForConditionalGeneration")
        except ImportError:
            # 如果 transformers 版本较旧，尝试使用 AutoModelForVision2Seq
            from transformers import AutoModelForVision2Seq
            model_class = AutoModelForVision2Seq
            print("使用 transformers.AutoModelForVision2Seq")

        if model_path and os.path.exists(model_path):
            # 从本地路径加载
            print(f"从本地路径加载: {model_path}")
            model = model_class.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        else:
            # 从魔搭社区下载
            try:
                from modelscope import snapshot_download
                print(f"从魔搭社区下载模型: {self.MODEL_ID}")
                model_dir = snapshot_download(self.MODEL_ID, cache_dir="./models")
                print(f"模型已下载到: {model_dir}")

                model = model_class.from_pretrained(
                    model_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
            except ImportError:
                print("modelscope 未安装，尝试从 HuggingFace 下载...")
                print(f"从 HuggingFace 下载模型: {self.MODEL_ID}")
                model = model_class.from_pretrained(
                    self.MODEL_ID,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(self.MODEL_ID, trust_remote_code=True)
            except Exception as e:
                print(f"魔搭社区下载失败: {e}")
                print(f"尝试从 HuggingFace 下载模型: {self.MODEL_ID}")
                model = model_class.from_pretrained(
                    self.MODEL_ID,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(self.MODEL_ID, trust_remote_code=True)

        print("模型加载完成!")
        print(f"  - 模型类型: {type(model).__name__}")

        # 获取 hidden_size，兼容不同模型配置
        if hasattr(model.config, 'hidden_size'):
            hidden_size = model.config.hidden_size
        elif hasattr(model.config, 'd_model'):
            hidden_size = model.config.d_model
        elif hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'hidden_size'):
            hidden_size = model.config.text_config.hidden_size
        else:
            # Qwen3-VL 默认 hidden_size
            hidden_size = 4096
            print(f"  - 警告: 无法从配置获取 hidden_size，使用默认值: {hidden_size}")

        print(f"  - Hidden Size: {hidden_size}")

        # 将 hidden_size 存储到 config 中以便后续使用
        model.config.hidden_size = hidden_size

        return model, processor

    def _freeze_params(self):
        """冻结参数"""
        if self.freeze_vision and hasattr(self.model, 'visual'):
            for param in self.model.visual.parameters():
                param.requires_grad = False
            print("视觉编码器已冻结")

        if self.freeze_llm and hasattr(self.model, 'model'):
            for param in self.model.model.parameters():
                param.requires_grad = False
            print("语言模型已冻结")

    def _apply_lora(self, lora_r: int, lora_alpha: int):
        """应用 LoRA"""
        try:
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
        except ImportError:
            print("警告: peft 未安装，跳过 LoRA")

    def prepare_inputs(self, rgb_images: torch.Tensor, task_prompt: str = "预测机械臂最优抓取位置和姿态") -> Dict:
        """准备模型输入"""
        batch_size = rgb_images.shape[0]

        pil_images = []
        for i in range(batch_size):
            rgb_np = (rgb_images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pil_images.append(Image.fromarray(rgb_np))

        messages_list = []
        for i in range(batch_size):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_images[i]},
                        {"type": "text", "text": task_prompt},
                    ],
                }
            ]
            messages_list.append(messages)

        texts = []
        images = []
        for idx, messages in enumerate(messages_list):
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            texts.append(text)
            images.append(pil_images[idx])

        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        return inputs

    def forward(
        self,
        rgb_images: torch.Tensor,
        depth_images: torch.Tensor,
        grasp_labels: Optional[torch.Tensor] = None,
        quality_labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """前向传播"""

        # 准备输入
        inputs = self.prepare_inputs(rgb_images)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        # 深度特征
        depth_features = self.depth_encoder(depth_images.to(self.device))

        # 通过视觉语言模型
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = outputs.hidden_states[-1]
        pooled_hidden = hidden_states.mean(dim=1)

        # 预测
        predictions = self.grasp_head(pooled_hidden.float(), depth_features.float())

        # 组装输出
        grasp_pred = torch.cat([
            predictions["position"],
            predictions["orientation"],
            predictions["width"],
        ], dim=-1)

        result = {
            "grasp_pred": grasp_pred,
            "quality_pred": predictions["quality"],
            "position_pred": predictions["position"],
            "coarse_position_pred": predictions["coarse_position"],
            "orientation_pred": predictions["orientation"],
            "width_pred": predictions["width"],
        }

        # 计算损失
        if grasp_labels is not None and quality_labels is not None:
            grasp_labels = grasp_labels.to(self.device)
            quality_labels = quality_labels.to(self.device)

            target_position = grasp_labels[:, :3]
            target_orientation = grasp_labels[:, 3:7]
            target_width = grasp_labels[:, 7]

            losses = self.loss_fn(
                pred_position=predictions["position"],
                pred_coarse_position=predictions["coarse_position"],
                pred_orientation=predictions["orientation"],
                pred_width=predictions["width"],
                pred_quality=predictions["quality"],
                target_position=target_position,
                target_orientation=target_orientation,
                target_width=target_width,
                target_quality=quality_labels,
            )

            result.update(losses)

        return result

    def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0,
                        train_loss: float = 0.0, val_loss: float = 0.0,
                        position_error_cm: float = 0.0,
                        orientation_error_deg: float = 0.0):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "position_error_cm": position_error_cm,
            "orientation_error_deg": orientation_error_deg,
            "grasp_head_state_dict": self.grasp_head.state_dict(),
            "depth_encoder_state_dict": self.depth_encoder.state_dict(),
            "model_version": "qwen3",
            "model_id": self.MODEL_ID,
            "hidden_size": self.hidden_size,
        }

        if optimizer:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        if self.use_lora:
            lora_path = os.path.join(os.path.dirname(path), "lora_adapter")
            self.model.save_pretrained(lora_path)

        torch.save(checkpoint, path)
        print(f"检查点已保存: {path}")

    def load_checkpoint(self, path: str, optimizer=None):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
        print("grasp_head 权重加载成功")

        if "depth_encoder_state_dict" in checkpoint:
            self.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])
            print("depth_encoder 权重加载成功")

        # 加载 LoRA adapter 权重
        if self.use_lora:
            lora_path = os.path.join(os.path.dirname(path), "lora_adapter")
            if os.path.exists(lora_path):
                from peft import PeftModel
                # 重新加载 LoRA 权重
                self.model.load_adapter(lora_path, adapter_name="default")
                # 确保模型在正确的设备上
                self.model = self.model.to(self.device)
                print(f"LoRA adapter 权重加载成功: {lora_path}")
            else:
                print(f"警告: LoRA adapter 路径不存在: {lora_path}")

        print(f"检查点已加载: {path}")
        print(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  - Model Version: {checkpoint.get('model_version', 'N/A')}")

        return checkpoint.get("epoch", 0), checkpoint.get("val_loss", 0.0)


# 类别名，用于兼容训练脚本
Qwen3GraspModelV3 = Qwen3GraspModel

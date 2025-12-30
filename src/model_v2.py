"""
Qwen2.5-VL 机械臂抓取模型 V2
优化：
1. 分离位置和姿态损失
2. 位置损失使用 SmoothL1Loss
3. 姿态损失使用四元数专用损失
4. 增加 Dropout 防止过拟合
5. 融合深度信息
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from PIL import Image
import numpy as np


class DepthEncoder(nn.Module):
    """深度图编码器"""

    def __init__(self, output_dim: int = 256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.fc = nn.Linear(128, output_dim)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Args:
            depth: (B, 1, H, W)
        Returns:
            features: (B, output_dim)
        """
        x = self.conv(depth)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class GraspPredictionHeadV2(nn.Module):
    """抓取预测头 V2 - 分离位置和姿态预测"""

    def __init__(self, hidden_size: int = 4096, depth_dim: int = 256, dropout: float = 0.3):
        super().__init__()

        combined_dim = hidden_size + depth_dim

        # 共享特征提取
        self.shared = nn.Sequential(
            nn.Linear(combined_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 位置预测头 (3维: x, y, z)
        self.position_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 3),
        )

        # 姿态预测头 (4维: 四元数)
        self.orientation_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 4),
        )

        # 夹爪宽度预测头
        self.width_head = nn.Sequential(
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # 宽度在0-0.1m之间
        )

        # 质量预测头
        self.quality_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, hidden_states: torch.Tensor, depth_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: (B, hidden_size) 来自视觉语言模型
            depth_features: (B, depth_dim) 来自深度编码器

        Returns:
            包含各预测结果的字典
        """
        # 融合特征
        combined = torch.cat([hidden_states, depth_features], dim=-1)

        # 共享特征
        shared_features = self.shared(combined)

        # 各分支预测
        position = self.position_head(shared_features)

        orientation = self.orientation_head(shared_features)
        orientation = F.normalize(orientation, p=2, dim=-1)  # 归一化为单位四元数

        width = self.width_head(shared_features) * 0.1  # 缩放到0-0.1m

        quality = self.quality_head(shared_features)

        return {
            "position": position,
            "orientation": orientation,
            "width": width,
            "quality": quality,
        }


class GraspLoss(nn.Module):
    """抓取损失函数"""

    def __init__(
        self,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
        width_weight: float = 0.5,
        quality_weight: float = 0.5,
    ):
        super().__init__()

        self.position_weight = position_weight
        self.orientation_weight = orientation_weight
        self.width_weight = width_weight
        self.quality_weight = quality_weight

        self.position_loss = nn.SmoothL1Loss()
        self.width_loss = nn.SmoothL1Loss()
        self.quality_loss = nn.BCEWithLogitsLoss()

    def quaternion_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        四元数损失

        考虑四元数的双覆盖性质：q 和 -q 表示相同的旋转
        """
        # 归一化
        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)

        # 计算点积
        dot = torch.sum(pred * target, dim=-1).abs()
        dot = torch.clamp(dot, -1.0, 1.0)

        # 角度损失
        angle_loss = 2 * torch.acos(dot)  # 弧度

        return angle_loss.mean()

    def forward(
        self,
        pred_position: torch.Tensor,
        pred_orientation: torch.Tensor,
        pred_width: torch.Tensor,
        pred_quality: torch.Tensor,
        target_position: torch.Tensor,
        target_orientation: torch.Tensor,
        target_width: torch.Tensor,
        target_quality: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """计算各项损失"""

        # 位置损失
        pos_loss = self.position_loss(pred_position, target_position)

        # 姿态损失
        ori_loss = self.quaternion_loss(pred_orientation, target_orientation)

        # 宽度损失
        width_loss = self.width_loss(pred_width.squeeze(), target_width)

        # 质量损失
        quality_loss = self.quality_loss(pred_quality, target_quality)

        # 总损失
        total_loss = (
            self.position_weight * pos_loss +
            self.orientation_weight * ori_loss +
            self.width_weight * width_loss +
            self.quality_weight * quality_loss
        )

        return {
            "total_loss": total_loss,
            "position_loss": pos_loss,
            "orientation_loss": ori_loss,
            "width_loss": width_loss,
            "quality_loss": quality_loss,
        }


class Qwen3GraspModelV2(nn.Module):
    """
    Qwen2.5-VL 抓取模型 V2

    改进：
    1. 融合深度信息
    2. 分离位置和姿态预测
    3. 更强的正则化
    """

    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        freeze_vision: bool = True,
        freeze_llm: bool = True,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        dropout: float = 0.3,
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

        # 深度编码器
        self.depth_encoder = DepthEncoder(output_dim=256)

        # 抓取预测头
        self.grasp_head = GraspPredictionHeadV2(
            hidden_size=self.hidden_size,
            depth_dim=256,
            dropout=dropout,
        )

        # 损失函数
        self.loss_fn = GraspLoss()

        # 冻结参数
        self._freeze_params()

        # 应用 LoRA
        if use_lora:
            self._apply_lora(lora_r, lora_alpha)

        # 移动到设备
        self.depth_encoder = self.depth_encoder.to(device)
        self.grasp_head = self.grasp_head.to(device)

    def _load_model(self, model_path: Optional[str]):
        """加载模型"""
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        print("正在加载 Qwen2.5-VL-7B-Instruct...")

        if model_path and os.path.exists(model_path):
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        else:
            try:
                from modelscope import snapshot_download
                model_dir = snapshot_download(self.MODEL_ID, cache_dir="./models")
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
            except ImportError:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.MODEL_ID,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(self.MODEL_ID, trust_remote_code=True)

        print("模型加载完成!")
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
                target_modules=["q_proj", "v_proj"],  # 只对部分层应用
                lora_dropout=0.1,
                bias="none",
                task_type="CAUSAL_LM",
            )

            self.model = get_peft_model(self.model, lora_config)
            print(f"LoRA 已应用 (r={lora_r}, alpha={lora_alpha})")
            self.model.print_trainable_parameters()
        except ImportError:
            print("警告: peft 未安装，跳过 LoRA")

    def prepare_inputs(self, rgb_images: torch.Tensor, task_prompt: str = "预测抓取位置") -> Dict:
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
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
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

    def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0, train_loss: float = 0.0, val_loss: float = 0.0):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "grasp_head_state_dict": self.grasp_head.state_dict(),
            "depth_encoder_state_dict": self.depth_encoder.state_dict(),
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
        checkpoint = torch.load(path, map_location=self.device)

        self.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
        if "depth_encoder_state_dict" in checkpoint:
            self.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])

        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        print(f"检查点已加载: {path}")
        return checkpoint.get("epoch", 0), checkpoint.get("val_loss", 0.0)

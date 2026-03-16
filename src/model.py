"""
Qwen3-VL-8B 机械臂抓取模型
基于 Qwen3-VL-8B-Instruct 进行微调，用于预测抓取姿态
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List
from PIL import Image
import numpy as np


class GraspPredictionHead(nn.Module):
    """抓取预测头"""

    def __init__(self, hidden_size: int = 4096, output_dim: int = 8):
        """
        Args:
            hidden_size: 输入特征维度 (Qwen3-VL-8B hidden size)
            output_dim: 输出维度 (3位置 + 4四元数 + 1夹爪宽度 = 8)
        """
        super().__init__()

        self.grasp_head = nn.Sequential(
            nn.Linear(hidden_size, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, output_dim),
        )

        self.quality_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (batch_size, hidden_size)

        Returns:
            grasp_pose: (batch_size, 8)
            quality: (batch_size, 1)
        """
        grasp_pose = self.grasp_head(hidden_states)
        quality = self.quality_head(hidden_states)
        return grasp_pose, quality


class Qwen3GraspModel(nn.Module):
    """
    Qwen3-VL-8B 抓取模型

    使用 Qwen3-VL-8B-Instruct 作为视觉语言编码器，
    添加抓取预测头用于输出抓取姿态
    """

    # 魔搭社区模型ID
    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"  # Qwen3-VL-8B 尚未发布，使用 Qwen2.5-VL-7B

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        freeze_vision: bool = True,
        freeze_llm: bool = False,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ):
        """
        初始化模型

        Args:
            model_path: 本地模型路径，如果为 None 则从魔搭下载
            device: 设备类型
            freeze_vision: 是否冻结视觉编码器
            freeze_llm: 是否冻结语言模型
            use_lora: 是否使用 LoRA
            lora_r: LoRA rank
            lora_alpha: LoRA alpha
        """
        super().__init__()

        self.device = device
        self.freeze_vision = freeze_vision
        self.freeze_llm = freeze_llm
        self.use_lora = use_lora

        # 加载基础模型
        self.model, self.processor = self._load_model(model_path)

        # 获取 hidden size
        self.hidden_size = self.model.config.hidden_size

        # 添加抓取预测头
        self.grasp_head = GraspPredictionHead(
            hidden_size=self.hidden_size,
            output_dim=8
        )

        # 冻结参数
        self._freeze_params()

        # 应用 LoRA
        if use_lora:
            self._apply_lora(lora_r, lora_alpha)

        # 只移动 grasp_head 到设备（主模型已通过 device_map="auto" 处理）
        self.grasp_head = self.grasp_head.to(device)

    def _load_model(self, model_path: Optional[str]):
        """加载 Qwen2.5-VL 模型"""
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        print("正在加载 Qwen2.5-VL-7B-Instruct 模型...")

        if model_path and os.path.exists(model_path):
            print(f"从本地路径加载: {model_path}")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
        else:
            # 从魔搭社区下载
            print(f"=" * 50)
            print(f"从魔搭社区下载模型: {self.MODEL_ID}")
            print(f"模型大小约 15GB，首次下载可能需要 10-30 分钟...")
            print(f"下载目录: ./models/")
            print(f"=" * 50)
            try:
                from modelscope import snapshot_download

                model_dir = snapshot_download(
                    self.MODEL_ID,
                    cache_dir="./models",
                )
                print(f"模型下载完成: {model_dir}")

                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                )
            except ImportError:
                print("modelscope 未安装，尝试从 HuggingFace 下载...")
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.MODEL_ID,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                processor = AutoProcessor.from_pretrained(
                    self.MODEL_ID,
                    trust_remote_code=True,
                )

        print("模型加载完成!")
        return model, processor

    def _freeze_params(self):
        """冻结参数"""
        if self.freeze_vision:
            # 冻结视觉编码器
            if hasattr(self.model, 'visual'):
                for param in self.model.visual.parameters():
                    param.requires_grad = False
                print("视觉编码器已冻结")

        if self.freeze_llm:
            # 冻结语言模型
            if hasattr(self.model, 'model'):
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

    def prepare_inputs(
        self,
        rgb_images: torch.Tensor,
        depth_images: torch.Tensor,
        task_prompt: str = "请预测机械臂抓取这个物体的最佳位置和姿态。",
    ) -> Dict:
        """
        准备模型输入

        Args:
            rgb_images: RGB 图像张量 (B, 3, H, W)
            depth_images: 深度图像张量 (B, 1, H, W)
            task_prompt: 任务提示

        Returns:
            处理后的输入字典
        """
        batch_size = rgb_images.shape[0]

        # 将 RGB 张量转换为 PIL 图像列表
        pil_images = []
        for i in range(batch_size):
            rgb_np = (rgb_images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pil_images.append(Image.fromarray(rgb_np))

        # 构建对话格式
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

        # 处理输入
        texts = []
        images = []
        for messages in messages_list:
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            texts.append(text)
            images.append(pil_images[messages_list.index(messages)])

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
        """
        前向传播

        Args:
            rgb_images: RGB 图像 (B, 3, H, W)
            depth_images: 深度图像 (B, 1, H, W)
            grasp_labels: 抓取标签 (B, 8) [可选，训练时使用]
            quality_labels: 质量标签 (B, 1) [可选，训练时使用]

        Returns:
            包含预测结果和损失的字典
        """
        # 准备输入
        inputs = self.prepare_inputs(rgb_images, depth_images)

        # 移动到设备
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        # 通过模型获取隐藏状态
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )

        # 获取最后一层隐藏状态的平均池化
        hidden_states = outputs.hidden_states[-1]  # (B, seq_len, hidden_size)
        pooled_hidden = hidden_states.mean(dim=1)  # (B, hidden_size)

        # 预测抓取姿态和质量
        grasp_pred, quality_pred = self.grasp_head(pooled_hidden.float())

        result = {
            "grasp_pred": grasp_pred,
            "quality_pred": quality_pred,
        }

        # 计算损失
        if grasp_labels is not None:
            grasp_labels = grasp_labels.to(self.device)
            pose_loss = nn.MSELoss()(grasp_pred, grasp_labels)
            result["pose_loss"] = pose_loss

        if quality_labels is not None:
            quality_labels = quality_labels.to(self.device)
            quality_loss = nn.BCEWithLogitsLoss()(quality_pred, quality_labels)
            result["quality_loss"] = quality_loss

        if "pose_loss" in result and "quality_loss" in result:
            result["total_loss"] = result["pose_loss"] + 0.5 * result["quality_loss"]

        return result

    def predict(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
    ) -> Dict:
        """
        单张图像推理

        Args:
            rgb_image: RGB 图像 (H, W, 3), uint8
            depth_image: 深度图像 (H, W), float32

        Returns:
            预测的抓取姿态
        """
        self.eval()

        with torch.no_grad():
            # 转换为张量
            rgb_tensor = torch.from_numpy(rgb_image).permute(2, 0, 1).float() / 255.0
            rgb_tensor = rgb_tensor.unsqueeze(0)  # (1, 3, H, W)

            depth_tensor = torch.from_numpy(depth_image).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)

            # 前向传播
            outputs = self.forward(rgb_tensor, depth_tensor)

            grasp_pred = outputs["grasp_pred"].cpu().numpy()[0]
            quality_pred = torch.sigmoid(outputs["quality_pred"]).cpu().numpy()[0, 0]

        return {
            "position": grasp_pred[:3],
            "orientation": grasp_pred[3:7],
            "gripper_width": grasp_pred[7],
            "quality": quality_pred,
        }

    def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0, loss: float = 0.0):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "grasp_head_state_dict": self.grasp_head.state_dict(),
        }

        if optimizer:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        # 如果使用 LoRA，保存 adapter
        if self.use_lora:
            self.model.save_pretrained(os.path.join(os.path.dirname(path), "lora_adapter"))

        torch.save(checkpoint, path)
        print(f"检查点已保存: {path}")

    def load_checkpoint(self, path: str, optimizer=None):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])

        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        print(f"检查点已加载: {path}")
        return checkpoint.get("epoch", 0), checkpoint.get("loss", 0.0)


class SimplifiedGraspModel(nn.Module):
    """
    简化版抓取模型

    使用 Qwen2.5-VL 的视觉编码器 + 自定义抓取头
    适用于 GPU 内存较小的情况
    """

    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.device = device
        self.freeze_backbone = freeze_backbone

        # 加载模型
        self._load_model(model_path)

        # 创建抓取头
        self.grasp_head = GraspPredictionHead(
            hidden_size=self.hidden_size,
            output_dim=8
        )

        # 移动到设备
        self.to(device)

    def _load_model(self, model_path: Optional[str]):
        """加载视觉编码器"""
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        print("正在加载 Qwen2.5-VL-7B 视觉编码器...")

        if model_path and os.path.exists(model_path):
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
        else:
            try:
                from modelscope import snapshot_download
                model_dir = snapshot_download(
                    self.MODEL_ID,
                    cache_dir="./models",
                )
                base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                self.processor = AutoProcessor.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                )
            except ImportError:
                base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.MODEL_ID,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.MODEL_ID,
                    trust_remote_code=True,
                )

        # 只保留视觉编码器
        self.visual_encoder = base_model.visual
        self.hidden_size = base_model.config.hidden_size

        if self.freeze_backbone:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False
            print("视觉编码器已冻结")

        del base_model
        torch.cuda.empty_cache()

        print("视觉编码器加载完成!")

    def forward(
        self,
        rgb_images: torch.Tensor,
        depth_images: torch.Tensor,
        grasp_labels: Optional[torch.Tensor] = None,
        quality_labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """前向传播"""
        batch_size = rgb_images.shape[0]

        # 准备图像输入
        pixel_values = rgb_images.to(self.device)

        # 通过视觉编码器
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            visual_outputs = self.visual_encoder(pixel_values)

        # 池化
        if isinstance(visual_outputs, tuple):
            hidden_states = visual_outputs[0]
        else:
            hidden_states = visual_outputs

        pooled = hidden_states.mean(dim=1)  # (B, hidden_size)

        # 预测
        grasp_pred, quality_pred = self.grasp_head(pooled.float())

        result = {
            "grasp_pred": grasp_pred,
            "quality_pred": quality_pred,
        }

        # 计算损失
        if grasp_labels is not None:
            grasp_labels = grasp_labels.to(self.device)
            result["pose_loss"] = nn.MSELoss()(grasp_pred, grasp_labels)

        if quality_labels is not None:
            quality_labels = quality_labels.to(self.device)
            result["quality_loss"] = nn.BCELoss()(quality_pred, quality_labels)

        if "pose_loss" in result and "quality_loss" in result:
            result["total_loss"] = result["pose_loss"] + 0.5 * result["quality_loss"]

        return result


if __name__ == "__main__":
    # 测试模型
    print("测试 Qwen3GraspModel...")

    # 检查 CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 创建测试输入
    batch_size = 2
    rgb = torch.randn(batch_size, 3, 480, 640)
    depth = torch.randn(batch_size, 1, 480, 640)
    grasp_labels = torch.randn(batch_size, 8)
    quality_labels = torch.rand(batch_size, 1)

    print("模型测试输入准备完成")
    print(f"RGB shape: {rgb.shape}")
    print(f"Depth shape: {depth.shape}")
    print(f"Grasp labels shape: {grasp_labels.shape}")

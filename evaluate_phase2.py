"""
阶段二模型评估脚本 - 简化结构

用于评估 checkpoints_v3_multi/best_model/model.pth
模型结构: 简化版 (grasp_head + quality_head)

用法:
    python evaluate_phase2.py \
        --checkpoint checkpoints_v3_multi/best_model/model.pth \
        --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/test_similar
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Dict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from dataset_v2 import GraspNetDatasetV2, custom_collate_fn

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

POS_MEAN = np.array([0.0, 0.0, 0.5])
POS_STD = np.array([0.3, 0.3, 0.3])


def denormalize_position(position: np.ndarray) -> np.ndarray:
    return position * POS_STD + POS_MEAN


def quaternion_angular_error(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    q2 = q2 / (np.linalg.norm(q2) + 1e-8)
    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)
    angle = 2 * np.arccos(dot) * 180 / np.pi
    return min(angle, 360 - angle)


# ============================================================
# 简化版 GraspPredictionHead (与 checkpoints_v3_multi 训练时一致)
# ============================================================
class GraspPredictionHeadSimple(nn.Module):
    """简化版抓取预测头 - 与阶段二训练时结构一致"""

    def __init__(self, hidden_size: int = 3584, dropout: float = 0.1):
        super().__init__()
        self.grasp_head = nn.Sequential(
            nn.Linear(hidden_size, 1024),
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
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states: torch.Tensor, depth_features: torch.Tensor = None) -> Dict:
        grasp_output = self.grasp_head(hidden_states)
        position = grasp_output[:, :3]
        orientation = F.normalize(grasp_output[:, 3:7], p=2, dim=-1)
        width = torch.sigmoid(grasp_output[:, 7:8]) * 0.1
        quality = self.quality_head(hidden_states)
        return {
            "position": position,
            "coarse_position": position,
            "orientation": orientation,
            "width": width,
            "quality": quality,
        }


# ============================================================
# 简化版模型 (用于加载阶段二权重)
# ============================================================
class Qwen3GraspModelSimple(nn.Module):
    """简化版模型 - 用于加载阶段二权重"""

    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(self, device: str = "cuda", use_lora: bool = True,
                 lora_r: int = 32, lora_alpha: int = 64):
        super().__init__()
        self.device = device
        self.use_lora = use_lora

        # 加载基础模型
        self.model, self.processor = self._load_model()
        self.hidden_size = self.model.config.hidden_size

        # 简化版深度编码器
        from model_v3 import EnhancedDepthEncoder
        self.depth_encoder = EnhancedDepthEncoder(output_dim=512).to(device)

        # 简化版预测头
        self.grasp_head = GraspPredictionHeadSimple(hidden_size=self.hidden_size).to(device)

        # 冻结参数
        for param in self.model.parameters():
            param.requires_grad = False

        # 应用 LoRA
        if use_lora:
            self._apply_lora(lora_r, lora_alpha)

    def _load_model(self):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        print("加载 Qwen2.5-VL-7B-Instruct...")
        try:
            from modelscope import snapshot_download
            model_dir = snapshot_download(self.MODEL_ID, cache_dir="./models")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_dir, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
            processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        except ImportError:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
            processor = AutoProcessor.from_pretrained(self.MODEL_ID, trust_remote_code=True)
        print("模型加载完成!")
        return model, processor

    def _apply_lora(self, lora_r: int, lora_alpha: int):
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lora_config)
        print(f"LoRA 已应用 (r={lora_r}, alpha={lora_alpha})")

    def prepare_inputs(self, rgb_images: torch.Tensor):
        from PIL import Image
        batch_size = rgb_images.shape[0]
        pil_images = []
        for i in range(batch_size):
            rgb_np = (rgb_images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pil_images.append(Image.fromarray(rgb_np))

        texts, images = [], []
        for img in pil_images:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "预测机械臂最优抓取位置和姿态"},
            ]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(text)
            images.append(img)

        return self.processor(text=texts, images=images, padding=True, return_tensors="pt")

    def forward(self, rgb_images: torch.Tensor, depth_images: torch.Tensor,
                grasp_labels=None, quality_labels=None) -> Dict:
        inputs = self.prepare_inputs(rgb_images)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        depth_features = self.depth_encoder(depth_images.to(self.device))

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)

        hidden_states = outputs.hidden_states[-1].mean(dim=1)
        predictions = self.grasp_head(hidden_states.float(), depth_features.float())

        return {
            "position_pred": predictions["position"],
            "coarse_position_pred": predictions["coarse_position"],
            "orientation_pred": predictions["orientation"],
            "width_pred": predictions["width"],
            "quality_pred": predictions["quality"],
        }


def evaluate_model(model, dataloader, device: str = "cuda", max_samples: int = None) -> Dict:
    model.eval()
    position_errors, orientation_errors = [], []
    all_pred_positions, all_true_positions = [], []
    all_pred_quality, all_true_quality = [], []
    sample_count = 0

    with torch.no_grad():
        for batch in dataloader:
            if max_samples and sample_count >= max_samples:
                break

            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            grasp_label = batch["grasp_label"]
            quality_label = batch["quality"]

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(rgb_images=rgb, depth_images=depth)

            pred_position = outputs["position_pred"].float().cpu().numpy()
            pred_orientation = outputs["orientation_pred"].float().cpu().numpy()
            pred_quality = torch.sigmoid(outputs["quality_pred"]).float().cpu().numpy()

            true_position = grasp_label[:, :3].numpy()
            true_orientation = grasp_label[:, 3:7].numpy()
            true_quality = quality_label.numpy()

            for i in range(pred_position.shape[0]):
                if max_samples and sample_count >= max_samples:
                    break

                pred_pos = denormalize_position(pred_position[i])
                true_pos = denormalize_position(true_position[i])

                position_errors.append(np.linalg.norm(pred_pos - true_pos) * 100)
                orientation_errors.append(quaternion_angular_error(pred_orientation[i], true_orientation[i]))

                all_pred_positions.append(pred_pos)
                all_true_positions.append(true_pos)
                all_pred_quality.append(pred_quality[i, 0])
                all_true_quality.append(true_quality[i, 0])
                sample_count += 1

    pos_success_loose = sum(1 for e in position_errors if e < 2.0) / len(position_errors)
    ori_success_loose = sum(1 for e in orientation_errors if e < 15.0) / len(orientation_errors)
    combined_success_loose = sum(1 for pe, oe in zip(position_errors, orientation_errors)
                                  if pe < 2.0 and oe < 15.0) / len(position_errors)
    pos_success_strict = sum(1 for e in position_errors if e < 1.0) / len(position_errors)
    ori_success_strict = sum(1 for e in orientation_errors if e < 8.0) / len(orientation_errors)
    combined_success_strict = sum(1 for pe, oe in zip(position_errors, orientation_errors)
                                   if pe < 1.0 and oe < 8.0) / len(position_errors)

    return {
        "num_samples": len(position_errors),
        "position_errors": np.array(position_errors),
        "orientation_errors": np.array(orientation_errors),
        "pred_positions": np.array(all_pred_positions),
        "true_positions": np.array(all_true_positions),
        "pred_quality": np.array(all_pred_quality),
        "true_quality": np.array(all_true_quality),
        "position_success_rate_loose": pos_success_loose,
        "orientation_success_rate_loose": ori_success_loose,
        "combined_success_rate_loose": combined_success_loose,
        "position_success_rate_strict": pos_success_strict,
        "orientation_success_rate_strict": ori_success_strict,
        "combined_success_rate_strict": combined_success_strict,
    }


def print_results(results: Dict):
    print("\n" + "=" * 70)
    print("阶段二模型评估结果 (简化结构 - 多数据集训练)")
    print("=" * 70)
    print(f"评估样本数: {results['num_samples']}")

    pos = results["position_errors"]
    print("\n位置误差 (cm):")
    print(f"  平均值: {np.mean(pos):.2f} ± {np.std(pos):.2f}")
    print(f"  中位数: {np.median(pos):.2f}")
    print(f"  范围: [{np.min(pos):.2f}, {np.max(pos):.2f}]")
    print(f"  < 1cm: {np.sum(pos < 1) / len(pos) * 100:.1f}%")
    print(f"  < 2cm: {np.sum(pos < 2) / len(pos) * 100:.1f}%")

    ori = results["orientation_errors"]
    print("\n姿态误差 (度):")
    print(f"  平均值: {np.mean(ori):.2f} ± {np.std(ori):.2f}")
    print(f"  中位数: {np.median(ori):.2f}")
    print(f"  范围: [{np.min(ori):.2f}, {np.max(ori):.2f}]")
    print(f"  < 8°:  {np.sum(ori < 8) / len(ori) * 100:.1f}%")
    print(f"  < 15°: {np.sum(ori < 15) / len(ori) * 100:.1f}%")

    print("\n" + "-" * 70)
    print("成功率 - 宽松标准 (位置<2cm, 姿态<15°):")
    print(f"  综合成功率: {results['combined_success_rate_loose'] * 100:.1f}%")
    print("成功率 - 工业级标准 (位置<1cm, 姿态<8°):")
    print(f"  综合成功率: {results['combined_success_rate_strict'] * 100:.1f}%")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="阶段二模型评估 (简化结构)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints_v3_multi/best_model/model.pth")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"],
                        help="数据集划分: train/val/test (默认val，与训练日志一致)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="evaluation_results_phase2")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    print(f"加载数据: {args.data_root}")
    print(f"数据划分: {args.split}")
    test_dataset = GraspNetDatasetV2(
        data_root=args.data_root, camera="kinect", split=args.split,
        train_ratio=0.8, val_ratio=0.1, augment=False, normalize_labels=True,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=4, collate_fn=custom_collate_fn)
    print(f"测试集大小: {len(test_dataset)}")

    # 加载模型 - 使用简化结构
    print(f"加载模型: {args.checkpoint}")
    model = Qwen3GraspModelSimple(device=device, use_lora=True, lora_r=32, lora_alpha=64)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
    if "depth_encoder_state_dict" in checkpoint:
        model.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])

    # 加载 LoRA
    lora_path = os.path.join(os.path.dirname(args.checkpoint), "lora_adapter")
    if os.path.exists(lora_path):
        from peft import PeftModel
        print(f"加载 LoRA: {lora_path}")
        model.model = PeftModel.from_pretrained(model.model.base_model.model, lora_path)

    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")

    # 评估
    print("\n开始评估...")
    results = evaluate_model(model, test_loader, device, args.max_samples)
    print_results(results)

    # 保存
    np.savez(os.path.join(args.output_dir, "results_phase2.npz"),
             position_errors=results["position_errors"],
             orientation_errors=results["orientation_errors"])
    print(f"结果已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()

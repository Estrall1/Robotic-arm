"""
机械臂抓取模型训练脚本 V4 - 基于 Qwen3-VL-8B-Instruct

升级：
1. 升级到 Qwen3-VL-8B-Instruct (更强视觉理解能力)
2. 带预热的余弦退火学习率
3. 梯度累积支持更大等效batch size
4. 混合精度训练
5. 更详细的指标监控
6. 自动保存最佳模型

目标：
- 位置误差 < 1cm
- 姿态误差 < 8°
- 综合成功率 > 85%
"""

import os
import sys
import argparse
import yaml
import time
import math
from datetime import datetime
from typing import Dict, Optional
import numpy as np

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v2 import create_dataloaders_v2, custom_collate_fn
from model_v4 import Qwen3GraspModelV4


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """带预热的余弦退火学习率调度器"""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # 线性预热
            return float(current_step) / float(max(1, num_warmup_steps))
        # 余弦退火
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience: int = 20, min_delta: float = 0.0001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class GraspTrainerV4:
    """抓取模型训练器 V4 - 基于 Qwen3-VL-8B-Instruct"""

    # 位置反归一化参数
    POS_MEAN = np.array([0.0, 0.0, 0.5])
    POS_STD = np.array([0.3, 0.3, 0.3])

    def __init__(self, config: Dict):
        self.config = config

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")

        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU 内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        self.output_dir = config.get("output_dir", "checkpoints_v4")
        self.log_dir = config.get("log_dir", "logs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # 目标精度
        target_config = config.get("target", {})
        self.target_position_error = target_config.get("position_error_cm", 1.0)
        self.target_orientation_error = target_config.get("orientation_error_deg", 8.0)

        self._create_dataloaders()
        self._create_model()
        self._create_optimizer()

        # 早停
        train_config = config.get("training", {})
        self.early_stopping = EarlyStopping(
            patience=train_config.get("early_stop_patience", 20),
            min_delta=train_config.get("early_stop_min_delta", 0.0001),
        )

        # 混合精度训练
        self.scaler = torch.amp.GradScaler('cuda')

        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_position_error = float("inf")
        self.best_orientation_error = float("inf")

        # 历史记录
        self.train_losses = []
        self.val_losses = []
        self.position_errors = []
        self.orientation_errors = []

    def _create_dataloaders(self):
        """创建数据加载器"""
        data_config = self.config.get("data", {})

        self.train_loader, self.val_loader, self.test_loader = create_dataloaders_v2(
            data_root=data_config.get("data_root", "./data/train_4"),
            batch_size=data_config.get("batch_size", 4),
            num_workers=data_config.get("num_workers", 4),
            camera=data_config.get("camera", "kinect"),
            image_size=tuple(data_config.get("image_size", [480, 640])),
            train_ratio=data_config.get("train_ratio", 0.8),
            val_ratio=data_config.get("val_ratio", 0.1),
            augment=data_config.get("augment", True),
            normalize_labels=data_config.get("normalize_labels", True),
        )

        print(f"训练集: {len(self.train_loader.dataset)} 样本")
        print(f"验证集: {len(self.val_loader.dataset)} 样本")
        print(f"测试集: {len(self.test_loader.dataset)} 样本")

    def _create_model(self):
        """创建模型 - Qwen3-VL-8B-Instruct"""
        model_config = self.config.get("model", {})

        self.model = Qwen3GraspModelV4(
            model_path=model_config.get("model_path"),
            device=self.device,
            freeze_vision=model_config.get("freeze_vision", True),
            freeze_llm=model_config.get("freeze_llm", True),
            use_lora=model_config.get("use_lora", True),
            lora_r=model_config.get("lora_r", 32),
            lora_alpha=model_config.get("lora_alpha", 64),
            dropout=model_config.get("dropout", 0.1),
        )

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"总参数量: {total_params / 1e6:.2f}M")
        print(f"可训练参数量: {trainable_params / 1e6:.2f}M ({100*trainable_params/total_params:.2f}%)")

    def _create_optimizer(self):
        """创建优化器和调度器"""
        train_config = self.config.get("training", {})

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        lr = float(train_config.get("lr", 5e-5))
        weight_decay = float(train_config.get("weight_decay", 0.01))

        self.optimizer = AdamW(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # 计算总训练步数
        num_epochs = train_config.get("num_epochs", 100)
        steps_per_epoch = len(self.train_loader)
        total_steps = num_epochs * steps_per_epoch

        # 预热步数
        warmup_epochs = train_config.get("warmup_epochs", 5)
        warmup_steps = warmup_epochs * steps_per_epoch

        # 最小学习率比例
        min_lr = float(train_config.get("min_lr", 1e-6))
        min_lr_ratio = min_lr / lr

        # 创建调度器
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
            min_lr_ratio=min_lr_ratio,
        )

        print(f"优化器: AdamW (lr={lr}, weight_decay={weight_decay})")
        print(f"调度器: CosineWarmup (warmup={warmup_epochs} epochs, total={num_epochs} epochs)")

    def _denormalize_position(self, position: np.ndarray) -> np.ndarray:
        """反归一化位置"""
        return position * self.POS_STD + self.POS_MEAN

    def _compute_metrics(
        self,
        pred_position: torch.Tensor,
        pred_orientation: torch.Tensor,
        target_position: torch.Tensor,
        target_orientation: torch.Tensor,
    ) -> Dict[str, float]:
        """计算评估指标"""
        # 转换为 float32 再转 numpy（解决 bfloat16 不支持的问题）
        pred_pos_np = pred_position.detach().float().cpu().numpy()
        target_pos_np = target_position.detach().float().cpu().numpy()
        pred_ori_np = pred_orientation.detach().float().cpu().numpy()
        target_ori_np = target_orientation.detach().float().cpu().numpy()

        # 反归一化位置
        pred_pos = self._denormalize_position(pred_pos_np)
        target_pos = self._denormalize_position(target_pos_np)

        # 位置误差 (cm)
        pos_errors = np.linalg.norm(pred_pos - target_pos, axis=1) * 100
        mean_pos_error = pos_errors.mean()

        # 姿态误差 (度)
        pred_ori_norm = pred_ori_np / (np.linalg.norm(pred_ori_np, axis=1, keepdims=True) + 1e-8)
        target_ori_norm = target_ori_np / (np.linalg.norm(target_ori_np, axis=1, keepdims=True) + 1e-8)
        dot = np.abs(np.sum(pred_ori_norm * target_ori_norm, axis=1))
        dot = np.clip(dot, -1.0, 1.0)
        ori_errors = 2 * np.arccos(dot) * 180 / np.pi
        ori_errors = np.minimum(ori_errors, 360 - ori_errors)
        mean_ori_error = ori_errors.mean()

        # 成功率
        pos_success = (pos_errors < 2.0).mean()  # < 2cm
        ori_success = (ori_errors < 15.0).mean()  # < 15度
        combined_success = ((pos_errors < 2.0) & (ori_errors < 15.0)).mean()

        return {
            "position_error_cm": mean_pos_error,
            "orientation_error_deg": mean_ori_error,
            "position_success_rate": pos_success,
            "orientation_success_rate": ori_success,
            "combined_success_rate": combined_success,
        }

    def train_epoch(self) -> Dict:
        """训练一个 epoch"""
        self.model.train()

        total_loss = 0.0
        total_pos_loss = 0.0
        total_ori_loss = 0.0
        total_metrics = {
            "position_error_cm": 0.0,
            "orientation_error_deg": 0.0,
        }
        num_batches = 0

        train_config = self.config.get("training", {})
        grad_clip = train_config.get("grad_clip", 1.0)
        log_interval = train_config.get("log_interval", 5)

        for batch_idx, batch in enumerate(self.train_loader):
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality"].to(self.device)

            self.optimizer.zero_grad()

            # 混合精度前向传播
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = self.model(
                    rgb_images=rgb,
                    depth_images=depth,
                    grasp_labels=grasp_label,
                    quality_labels=quality_label,
                )

            loss = outputs.get("total_loss", torch.tensor(0.0))
            pos_loss = outputs.get("position_loss", torch.tensor(0.0))
            ori_loss = outputs.get("orientation_loss", torch.tensor(0.0))

            # 反向传播
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 更新学习率
            self.scheduler.step()
            self.global_step += 1

            # 计算指标
            metrics = self._compute_metrics(
                outputs["position_pred"],
                outputs["orientation_pred"],
                grasp_label[:, :3],
                grasp_label[:, 3:7],
            )

            total_loss += loss.item()
            total_pos_loss += pos_loss.item()
            total_ori_loss += ori_loss.item()
            total_metrics["position_error_cm"] += metrics["position_error_cm"]
            total_metrics["orientation_error_deg"] += metrics["orientation_error_deg"]
            num_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                avg_loss = total_loss / num_batches
                avg_pos_error = total_metrics["position_error_cm"] / num_batches
                avg_ori_error = total_metrics["orientation_error_deg"] / num_batches
                current_lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {loss.item():.4f} | "
                    f"Pos: {avg_pos_error:.2f}cm | "
                    f"Ori: {avg_ori_error:.1f}° | "
                    f"LR: {current_lr:.2e}"
                )

        return {
            "loss": total_loss / num_batches,
            "position_loss": total_pos_loss / num_batches,
            "orientation_loss": total_ori_loss / num_batches,
            "position_error_cm": total_metrics["position_error_cm"] / num_batches,
            "orientation_error_deg": total_metrics["orientation_error_deg"] / num_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict:
        """验证模型"""
        self.model.eval()

        total_loss = 0.0
        total_pos_loss = 0.0
        total_ori_loss = 0.0
        all_metrics = {
            "position_error_cm": [],
            "orientation_error_deg": [],
            "combined_success_rate": [],
        }
        num_batches = 0

        for batch in self.val_loader:
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality"].to(self.device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = self.model(
                    rgb_images=rgb,
                    depth_images=depth,
                    grasp_labels=grasp_label,
                    quality_labels=quality_label,
                )

            loss = outputs.get("total_loss", torch.tensor(0.0))
            pos_loss = outputs.get("position_loss", torch.tensor(0.0))
            ori_loss = outputs.get("orientation_loss", torch.tensor(0.0))

            metrics = self._compute_metrics(
                outputs["position_pred"],
                outputs["orientation_pred"],
                grasp_label[:, :3],
                grasp_label[:, 3:7],
            )

            total_loss += loss.item()
            total_pos_loss += pos_loss.item()
            total_ori_loss += ori_loss.item()
            all_metrics["position_error_cm"].append(metrics["position_error_cm"])
            all_metrics["orientation_error_deg"].append(metrics["orientation_error_deg"])
            all_metrics["combined_success_rate"].append(metrics["combined_success_rate"])
            num_batches += 1

        return {
            "loss": total_loss / max(num_batches, 1),
            "position_loss": total_pos_loss / max(num_batches, 1),
            "orientation_loss": total_ori_loss / max(num_batches, 1),
            "position_error_cm": np.mean(all_metrics["position_error_cm"]),
            "orientation_error_deg": np.mean(all_metrics["orientation_error_deg"]),
            "combined_success_rate": np.mean(all_metrics["combined_success_rate"]),
        }

    def save_checkpoint(self, epoch: int, val_metrics: Dict, train_metrics: Dict, is_best: bool = False):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f"epoch_{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
        self.model.save_checkpoint(
            checkpoint_path,
            self.optimizer,
            epoch,
            train_metrics["loss"],
            val_metrics["loss"],
            val_metrics["position_error_cm"],
        )

        # 保存配置
        config_path = os.path.join(checkpoint_dir, "config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(self.config, f)

        # 保存指标
        metrics_path = os.path.join(checkpoint_dir, "metrics.yaml")
        with open(metrics_path, "w") as f:
            yaml.dump({
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }, f)

        if is_best:
            best_dir = os.path.join(self.output_dir, "best_model")
            os.makedirs(best_dir, exist_ok=True)
            best_path = os.path.join(best_dir, "model.pth")
            self.model.save_checkpoint(
                best_path,
                self.optimizer,
                epoch,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["position_error_cm"],
            )
            print(f"✓ 最佳模型已保存: {best_path}")
            print(f"  位置误差: {val_metrics['position_error_cm']:.2f} cm")
            print(f"  姿态误差: {val_metrics['orientation_error_deg']:.1f}°")

    def train(self):
        """完整训练流程"""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 100)
        save_interval = train_config.get("save_interval", 5)

        print("=" * 70)
        print("开始训练 V4 - 基于 Qwen3-VL-8B-Instruct")
        print(f"目标: 位置误差 < {self.target_position_error}cm, 姿态误差 < {self.target_orientation_error}°")
        print("=" * 70)

        start_time = time.time()

        for epoch in range(self.current_epoch, num_epochs):
            epoch_start = time.time()
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 50)

            # 训练
            train_metrics = self.train_epoch()
            print(
                f"训练 - Loss: {train_metrics['loss']:.4f} | "
                f"Pos: {train_metrics['position_error_cm']:.2f}cm | "
                f"Ori: {train_metrics['orientation_error_deg']:.1f}°"
            )

            # 验证
            val_metrics = self.validate()
            print(
                f"验证 - Loss: {val_metrics['loss']:.4f} | "
                f"Pos: {val_metrics['position_error_cm']:.2f}cm | "
                f"Ori: {val_metrics['orientation_error_deg']:.1f}° | "
                f"成功率: {val_metrics['combined_success_rate']*100:.1f}%"
            )

            # 记录
            self.train_losses.append(train_metrics["loss"])
            self.val_losses.append(val_metrics["loss"])
            self.position_errors.append(val_metrics["position_error_cm"])
            self.orientation_errors.append(val_metrics["orientation_error_deg"])

            # 检查是否达到目标
            reached_target = (
                val_metrics["position_error_cm"] < self.target_position_error and
                val_metrics["orientation_error_deg"] < self.target_orientation_error
            )
            if reached_target:
                print(f"🎯 达到目标精度!")

            # 检查是否是最佳
            is_best = val_metrics["position_error_cm"] < self.best_position_error
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                self.best_position_error = val_metrics["position_error_cm"]
                self.best_orientation_error = val_metrics["orientation_error_deg"]

            # 保存检查点
            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch + 1, val_metrics, train_metrics, is_best)

            # 早停检查
            if self.early_stopping(val_metrics["position_error_cm"]):
                print(f"\n早停! 位置误差已连续 {self.early_stopping.patience} 轮未改善")
                break

            epoch_time = time.time() - epoch_start
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch 用时: {epoch_time:.1f}s | LR: {current_lr:.2e}")

            self.current_epoch = epoch + 1

        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print(f"训练完成! 总用时: {total_time / 60:.1f} 分钟")
        print(f"最佳位置误差: {self.best_position_error:.2f} cm")
        print(f"最佳姿态误差: {self.best_orientation_error:.1f}°")
        print("=" * 70)

        # 保存训练历史
        history_path = os.path.join(self.log_dir, "training_history_v4.npz")
        np.savez(
            history_path,
            train_losses=self.train_losses,
            val_losses=self.val_losses,
            position_errors=self.position_errors,
            orientation_errors=self.orientation_errors,
        )
        print(f"训练历史已保存: {history_path}")


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="机械臂抓取模型训练 V4 - 基于 Qwen3-VL-8B-Instruct")

    parser.add_argument("--config", type=str, default="configs/config_v4.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        print(f"配置文件不存在: {args.config}")
        print("使用默认配置...")
        config = {
            "data": {
                "data_root": "./data/train_4",
                "camera": "kinect",
                "batch_size": 4,
                "num_workers": 4,
                "image_size": [480, 640],
                "train_ratio": 0.8,
                "val_ratio": 0.1,
                "augment": True,
                "normalize_labels": True,
            },
            "model": {
                "model_path": None,  # 自动下载 Qwen3-VL-8B-Instruct
                "freeze_vision": True,
                "freeze_llm": True,
                "use_lora": True,
                "lora_r": 32,
                "lora_alpha": 64,
                "dropout": 0.1,
            },
            "training": {
                "num_epochs": 100,
                "lr": 5e-5,
                "min_lr": 1e-6,
                "warmup_epochs": 5,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "save_interval": 5,
                "log_interval": 5,
                "early_stop_patience": 20,
            },
            "target": {
                "position_error_cm": 1.0,
                "orientation_error_deg": 8.0,
            },
            "output_dir": "checkpoints_v4",
            "log_dir": "logs",
        }

    # 命令行覆盖
    if args.data_root:
        config["data"]["data_root"] = args.data_root
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.epochs:
        config["training"]["num_epochs"] = args.epochs
    if args.lr:
        config["training"]["lr"] = args.lr

    print("=" * 70)
    print("训练配置 V4 - 基于 Qwen3-VL-8B-Instruct")
    print("=" * 70)
    print(yaml.dump(config, default_flow_style=False))

    trainer = GraspTrainerV4(config)

    if args.resume:
        trainer.model.load_checkpoint(args.resume, trainer.optimizer)

    trainer.train()


if __name__ == "__main__":
    main()

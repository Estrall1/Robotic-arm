"""
机械臂抓取模型训练脚本

基于 Qwen2.5-VL-7B-Instruct (或 Qwen3-VL-8B-Instruct) 进行微调
用于从 RGB-D 图像预测 6-DoF 抓取姿态

使用方法:
    python train.py --config configs/config.yaml

    或直接运行 (使用默认配置):
    python train.py --data_root /path/to/train_4
"""

import os
import sys
import argparse
import yaml
import time
from datetime import datetime
from typing import Dict, Optional
import numpy as np

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import GraspNetDataset, create_dataloaders
from model import Qwen3GraspModel, SimplifiedGraspModel


class GraspTrainer:
    """抓取模型训练器"""

    def __init__(self, config: Dict):
        """
        初始化训练器

        Args:
            config: 训练配置字典
        """
        self.config = config

        # 设置设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")

        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU 内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        # 创建输出目录
        self.output_dir = config.get("output_dir", "checkpoints")
        self.log_dir = config.get("log_dir", "logs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # 创建数据加载器
        self._create_dataloaders()

        # 创建模型
        self._create_model()

        # 创建优化器和调度器
        self._create_optimizer()

        # 训练状态
        self.current_epoch = 0
        self.best_loss = float("inf")
        self.train_losses = []
        self.val_losses = []

        # WandB 日志
        self.use_wandb = config.get("use_wandb", False)
        if self.use_wandb:
            self._init_wandb()

    def _create_dataloaders(self):
        """创建数据加载器"""
        data_config = self.config.get("data", {})

        self.train_loader, self.val_loader = create_dataloaders(
            data_root=data_config.get("data_root", "/Users/new_boy/Desktop/train_4"),
            batch_size=data_config.get("batch_size", 2),
            num_workers=data_config.get("num_workers", 4),
            camera=data_config.get("camera", "kinect"),
            image_size=tuple(data_config.get("image_size", [480, 640])),
            train_ratio=data_config.get("train_ratio", 0.8),
        )

        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"验证集大小: {len(self.val_loader.dataset)}")

    def _create_model(self):
        """创建模型"""
        model_config = self.config.get("model", {})

        model_type = model_config.get("type", "full")

        if model_type == "simplified":
            # 简化版模型 (适用于小 GPU)
            self.model = SimplifiedGraspModel(
                model_path=model_config.get("model_path"),
                device=self.device,
                freeze_backbone=model_config.get("freeze_backbone", True),
            )
        else:
            # 完整模型
            self.model = Qwen3GraspModel(
                model_path=model_config.get("model_path"),
                device=self.device,
                freeze_vision=model_config.get("freeze_vision", True),
                freeze_llm=model_config.get("freeze_llm", False),
                use_lora=model_config.get("use_lora", False),
                lora_r=model_config.get("lora_r", 16),
                lora_alpha=model_config.get("lora_alpha", 32),
            )

        # 统计参数量
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"总参数量: {total_params / 1e6:.2f}M")
        print(f"可训练参数量: {trainable_params / 1e6:.2f}M")

    def _create_optimizer(self):
        """创建优化器和学习率调度器"""
        train_config = self.config.get("training", {})

        # 获取可训练参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        # 确保 lr 是浮点数
        lr = float(train_config.get("lr", 2e-5))
        weight_decay = float(train_config.get("weight_decay", 0.01))

        self.optimizer = AdamW(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )

        num_epochs = train_config.get("num_epochs", 50)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=lr * 0.01,
        )

    def _init_wandb(self):
        """初始化 WandB"""
        try:
            import wandb

            wandb.init(
                project=self.config.get("wandb_project", "robot-grasp"),
                name=self.config.get("experiment_name", f"grasp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                config=self.config,
            )
            print("WandB 初始化成功")
        except ImportError:
            print("警告: wandb 未安装，跳过日志记录")
            self.use_wandb = False

    def train_epoch(self) -> float:
        """训练一个 epoch"""
        self.model.train()

        total_loss = 0.0
        total_pose_loss = 0.0
        total_quality_loss = 0.0
        num_batches = 0

        train_config = self.config.get("training", {})
        grad_clip = train_config.get("grad_clip", 1.0)
        log_interval = train_config.get("log_interval", 10)

        for batch_idx, batch in enumerate(self.train_loader):
            # 获取数据
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality"].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = self.model(
                    rgb_images=rgb,
                    depth_images=depth,
                    grasp_labels=grasp_label,
                    quality_labels=quality_label,
                )

            loss = outputs.get("total_loss", outputs.get("pose_loss", torch.tensor(0.0)))
            pose_loss = outputs.get("pose_loss", torch.tensor(0.0))
            quality_loss = outputs.get("quality_loss", torch.tensor(0.0))

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

            # 更新参数
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            total_pose_loss += pose_loss.item() if isinstance(pose_loss, torch.Tensor) else pose_loss
            total_quality_loss += quality_loss.item() if isinstance(quality_loss, torch.Tensor) else quality_loss
            num_batches += 1

            # 打印日志
            if (batch_idx + 1) % log_interval == 0:
                avg_loss = total_loss / num_batches
                print(
                    f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {loss.item():.4f} (avg: {avg_loss:.4f})"
                )

        # 更新学习率
        self.scheduler.step()

        avg_loss = total_loss / num_batches
        avg_pose_loss = total_pose_loss / num_batches
        avg_quality_loss = total_quality_loss / num_batches

        return {
            "loss": avg_loss,
            "pose_loss": avg_pose_loss,
            "quality_loss": avg_quality_loss,
        }

    @torch.no_grad()
    def validate(self) -> Dict:
        """验证模型"""
        self.model.eval()

        total_loss = 0.0
        total_pose_loss = 0.0
        total_quality_loss = 0.0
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

            loss = outputs.get("total_loss", outputs.get("pose_loss", torch.tensor(0.0)))
            pose_loss = outputs.get("pose_loss", torch.tensor(0.0))
            quality_loss = outputs.get("quality_loss", torch.tensor(0.0))

            total_loss += loss.item()
            total_pose_loss += pose_loss.item() if isinstance(pose_loss, torch.Tensor) else pose_loss
            total_quality_loss += quality_loss.item() if isinstance(quality_loss, torch.Tensor) else quality_loss
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        avg_pose_loss = total_pose_loss / max(num_batches, 1)
        avg_quality_loss = total_quality_loss / max(num_batches, 1)

        return {
            "loss": avg_loss,
            "pose_loss": avg_pose_loss,
            "quality_loss": avg_quality_loss,
        }

    def save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
        """保存检查点"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint_epoch_{epoch}_{timestamp}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "model.pth")

        # 保存模型
        self.model.save_checkpoint(checkpoint_path, self.optimizer, epoch, loss)

        # 保存训练配置
        config_path = os.path.join(checkpoint_dir, "config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(self.config, f)

        # 保存最佳模型
        if is_best:
            best_dir = os.path.join(self.output_dir, "best_model")
            os.makedirs(best_dir, exist_ok=True)
            best_path = os.path.join(best_dir, "model.pth")
            self.model.save_checkpoint(best_path, self.optimizer, epoch, loss)
            print(f"最佳模型已保存: {best_path}")

    def train(self):
        """完整训练流程"""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 50)
        save_interval = train_config.get("save_interval", 5)

        print("=" * 60)
        print("开始训练")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(self.current_epoch, num_epochs):
            epoch_start = time.time()
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 40)

            # 训练
            train_metrics = self.train_epoch()
            print(
                f"训练 - Loss: {train_metrics['loss']:.4f}, "
                f"Pose Loss: {train_metrics['pose_loss']:.4f}, "
                f"Quality Loss: {train_metrics['quality_loss']:.4f}"
            )

            # 验证
            val_metrics = self.validate()
            print(
                f"验证 - Loss: {val_metrics['loss']:.4f}, "
                f"Pose Loss: {val_metrics['pose_loss']:.4f}, "
                f"Quality Loss: {val_metrics['quality_loss']:.4f}"
            )

            # 记录
            self.train_losses.append(train_metrics["loss"])
            self.val_losses.append(val_metrics["loss"])

            # WandB 日志
            if self.use_wandb:
                import wandb
                wandb.log({
                    "epoch": epoch + 1,
                    "train/loss": train_metrics["loss"],
                    "train/pose_loss": train_metrics["pose_loss"],
                    "train/quality_loss": train_metrics["quality_loss"],
                    "val/loss": val_metrics["loss"],
                    "val/pose_loss": val_metrics["pose_loss"],
                    "val/quality_loss": val_metrics["quality_loss"],
                    "lr": self.scheduler.get_last_lr()[0],
                })

            # 保存检查点
            is_best = val_metrics["loss"] < self.best_loss
            if is_best:
                self.best_loss = val_metrics["loss"]

            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch + 1, val_metrics["loss"], is_best)

            epoch_time = time.time() - epoch_start
            print(f"Epoch 用时: {epoch_time:.1f}s")

            self.current_epoch = epoch + 1

        total_time = time.time() - start_time
        print("=" * 60)
        print(f"训练完成! 总用时: {total_time / 60:.1f} 分钟")
        print(f"最佳验证损失: {self.best_loss:.4f}")
        print("=" * 60)

        # 保存训练历史
        history_path = os.path.join(self.log_dir, "training_history.npz")
        np.savez(
            history_path,
            train_losses=self.train_losses,
            val_losses=self.val_losses,
        )
        print(f"训练历史已保存: {history_path}")

        if self.use_wandb:
            import wandb
            wandb.finish()


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="机械臂抓取模型训练")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="数据集根目录 (覆盖配置文件)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="批次大小 (覆盖配置文件)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="训练轮数 (覆盖配置文件)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="学习率 (覆盖配置文件)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="从检查点恢复训练",
    )

    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        # 使用默认配置
        config = {
            "data": {
                "data_root": "./data/train_4",
                "camera": "kinect",
                "batch_size": 2,
                "num_workers": 4,
                "image_size": [480, 640],
                "train_ratio": 0.8,
            },
            "model": {
                "type": "full",
                "model_path": None,  # 自动从魔搭下载
                "freeze_vision": True,
                "freeze_llm": False,
                "use_lora": False,
            },
            "training": {
                "num_epochs": 50,
                "lr": 2e-5,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "save_interval": 5,
                "log_interval": 10,
            },
            "output_dir": "checkpoints",
            "log_dir": "logs",
            "use_wandb": False,
        }

    # 命令行参数覆盖
    if args.data_root:
        config["data"]["data_root"] = args.data_root
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.epochs:
        config["training"]["num_epochs"] = args.epochs
    if args.lr:
        config["training"]["lr"] = args.lr

    # 打印配置
    print("=" * 60)
    print("训练配置")
    print("=" * 60)
    print(yaml.dump(config, default_flow_style=False))

    # 创建训练器
    trainer = GraspTrainer(config)

    # 恢复训练
    if args.resume:
        trainer.model.load_checkpoint(args.resume, trainer.optimizer)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()

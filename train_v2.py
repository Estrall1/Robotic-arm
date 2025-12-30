"""
机械臂抓取模型训练脚本 V2

改进：
1. 早停机制
2. 更好的学习率调度
3. 验证指标监控
4. 位置误差 cm 级监控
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
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v2 import GraspNetDatasetV2, create_dataloaders_v2, custom_collate_fn
from model_v2 import Qwen3GraspModelV2


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0001, mode: str = "min"):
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


class GraspTrainerV2:
    """抓取模型训练器 V2"""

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

        self.output_dir = config.get("output_dir", "checkpoints")
        self.log_dir = config.get("log_dir", "logs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        self._create_dataloaders()
        self._create_model()
        self._create_optimizer()

        # 早停
        self.early_stopping = EarlyStopping(
            patience=config.get("training", {}).get("early_stop_patience", 15),
            min_delta=0.0001,
        )

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_position_error = float("inf")
        self.train_losses = []
        self.val_losses = []
        self.position_errors = []

    def _create_dataloaders(self):
        """创建数据加载器"""
        data_config = self.config.get("data", {})

        self.train_loader, self.val_loader, self.test_loader = create_dataloaders_v2(
            data_root=data_config.get("data_root", "./data/train_4"),
            batch_size=data_config.get("batch_size", 2),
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
        """创建模型"""
        model_config = self.config.get("model", {})

        self.model = Qwen3GraspModelV2(
            model_path=model_config.get("model_path"),
            device=self.device,
            freeze_vision=model_config.get("freeze_vision", True),
            freeze_llm=model_config.get("freeze_llm", True),
            use_lora=model_config.get("use_lora", True),
            lora_r=model_config.get("lora_r", 8),
            lora_alpha=model_config.get("lora_alpha", 16),
            dropout=model_config.get("dropout", 0.3),
        )

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"总参数量: {total_params / 1e6:.2f}M")
        print(f"可训练参数量: {trainable_params / 1e6:.2f}M")

    def _create_optimizer(self):
        """创建优化器"""
        train_config = self.config.get("training", {})

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        lr = float(train_config.get("lr", 1e-4))
        weight_decay = float(train_config.get("weight_decay", 0.05))

        self.optimizer = AdamW(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )

        # 使用 ReduceLROnPlateau，当验证损失不再下降时降低学习率
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6,
        )

    def _denormalize_position(self, position: np.ndarray) -> np.ndarray:
        """反归一化位置"""
        return position * self.POS_STD + self.POS_MEAN

    def _compute_position_error_cm(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """计算位置误差 (厘米)"""
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()

        # 反归一化
        pred_pos = self._denormalize_position(pred_np)
        target_pos = self._denormalize_position(target_np)

        # 计算欧氏距离 (米 -> 厘米)
        errors = np.linalg.norm(pred_pos - target_pos, axis=1) * 100

        return errors.mean()

    def train_epoch(self) -> Dict:
        """训练一个 epoch"""
        self.model.train()

        total_loss = 0.0
        total_pos_loss = 0.0
        total_ori_loss = 0.0
        total_position_error_cm = 0.0
        num_batches = 0

        train_config = self.config.get("training", {})
        grad_clip = train_config.get("grad_clip", 1.0)
        log_interval = train_config.get("log_interval", 10)

        for batch_idx, batch in enumerate(self.train_loader):
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality"].to(self.device)

            self.optimizer.zero_grad()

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

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()

            # 计算位置误差
            position_error_cm = self._compute_position_error_cm(
                outputs["position_pred"],
                grasp_label[:, :3]
            )

            total_loss += loss.item()
            total_pos_loss += pos_loss.item()
            total_ori_loss += ori_loss.item()
            total_position_error_cm += position_error_cm
            num_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                avg_loss = total_loss / num_batches
                avg_error_cm = total_position_error_cm / num_batches
                print(
                    f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {loss.item():.4f} | "
                    f"Pos Error: {avg_error_cm:.2f} cm"
                )

        return {
            "loss": total_loss / num_batches,
            "position_loss": total_pos_loss / num_batches,
            "orientation_loss": total_ori_loss / num_batches,
            "position_error_cm": total_position_error_cm / num_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict:
        """验证模型"""
        self.model.eval()

        total_loss = 0.0
        total_pos_loss = 0.0
        total_ori_loss = 0.0
        total_position_error_cm = 0.0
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

            position_error_cm = self._compute_position_error_cm(
                outputs["position_pred"],
                grasp_label[:, :3]
            )

            total_loss += loss.item()
            total_pos_loss += pos_loss.item()
            total_ori_loss += ori_loss.item()
            total_position_error_cm += position_error_cm
            num_batches += 1

        return {
            "loss": total_loss / max(num_batches, 1),
            "position_loss": total_pos_loss / max(num_batches, 1),
            "orientation_loss": total_ori_loss / max(num_batches, 1),
            "position_error_cm": total_position_error_cm / max(num_batches, 1),
        }

    def save_checkpoint(self, epoch: int, val_loss: float, train_loss: float, is_best: bool = False):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f"epoch_{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
        self.model.save_checkpoint(
            checkpoint_path,
            self.optimizer,
            epoch,
            train_loss,
            val_loss,
        )

        config_path = os.path.join(checkpoint_dir, "config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(self.config, f)

        if is_best:
            best_dir = os.path.join(self.output_dir, "best_model")
            os.makedirs(best_dir, exist_ok=True)
            best_path = os.path.join(best_dir, "model.pth")
            self.model.save_checkpoint(best_path, self.optimizer, epoch, train_loss, val_loss)
            print(f"✓ 最佳模型已保存: {best_path}")

    def train(self):
        """完整训练流程"""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 50)
        save_interval = train_config.get("save_interval", 10)

        print("=" * 60)
        print("开始训练 (V2)")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(self.current_epoch, num_epochs):
            epoch_start = time.time()
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 40)

            # 训练
            train_metrics = self.train_epoch()
            print(
                f"训练 - Loss: {train_metrics['loss']:.4f} | "
                f"Pos Loss: {train_metrics['position_loss']:.4f} | "
                f"Ori Loss: {train_metrics['orientation_loss']:.4f} | "
                f"Pos Error: {train_metrics['position_error_cm']:.2f} cm"
            )

            # 验证
            val_metrics = self.validate()
            print(
                f"验证 - Loss: {val_metrics['loss']:.4f} | "
                f"Pos Loss: {val_metrics['position_loss']:.4f} | "
                f"Ori Loss: {val_metrics['orientation_loss']:.4f} | "
                f"Pos Error: {val_metrics['position_error_cm']:.2f} cm"
            )

            # 记录
            self.train_losses.append(train_metrics["loss"])
            self.val_losses.append(val_metrics["loss"])
            self.position_errors.append(val_metrics["position_error_cm"])

            # 学习率调度
            self.scheduler.step(val_metrics["loss"])

            # 检查是否是最佳
            is_best = val_metrics["loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                self.best_position_error = val_metrics["position_error_cm"]

            # 保存检查点
            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch + 1, val_metrics["loss"], train_metrics["loss"], is_best)

            # 早停检查
            if self.early_stopping(val_metrics["loss"]):
                print(f"\n早停! 验证损失已连续 {self.early_stopping.patience} 轮未改善")
                break

            epoch_time = time.time() - epoch_start
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch 用时: {epoch_time:.1f}s | LR: {current_lr:.2e}")

            self.current_epoch = epoch + 1

        total_time = time.time() - start_time
        print("=" * 60)
        print(f"训练完成! 总用时: {total_time / 60:.1f} 分钟")
        print(f"最佳验证损失: {self.best_val_loss:.4f}")
        print(f"最佳位置误差: {self.best_position_error:.2f} cm")
        print("=" * 60)

        # 保存训练历史
        history_path = os.path.join(self.log_dir, "training_history_v2.npz")
        np.savez(
            history_path,
            train_losses=self.train_losses,
            val_losses=self.val_losses,
            position_errors=self.position_errors,
        )
        print(f"训练历史已保存: {history_path}")


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="机械臂抓取模型训练 V2")

    parser.add_argument("--config", type=str, default="configs/config_v2.yaml")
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
        # 默认配置
        config = {
            "data": {
                "data_root": "./data/train_4",
                "camera": "kinect",
                "batch_size": 2,
                "num_workers": 4,
                "image_size": [480, 640],
                "train_ratio": 0.8,
                "val_ratio": 0.1,
                "augment": True,
                "normalize_labels": True,
            },
            "model": {
                "model_path": None,
                "freeze_vision": True,
                "freeze_llm": True,
                "use_lora": True,
                "lora_r": 8,
                "lora_alpha": 16,
                "dropout": 0.3,
            },
            "training": {
                "num_epochs": 50,
                "lr": 1e-4,
                "weight_decay": 0.05,
                "grad_clip": 1.0,
                "save_interval": 10,
                "log_interval": 10,
                "early_stop_patience": 15,
            },
            "output_dir": "checkpoints",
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

    print("=" * 60)
    print("训练配置 V2")
    print("=" * 60)
    print(yaml.dump(config, default_flow_style=False))

    trainer = GraspTrainerV2(config)

    if args.resume:
        trainer.model.load_checkpoint(args.resume, trainer.optimizer)

    trainer.train()


if __name__ == "__main__":
    main()

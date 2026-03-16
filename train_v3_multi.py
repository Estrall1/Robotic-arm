"""
机械臂抓取模型训练脚本 V3 - 多数据集联合训练版本

支持:
1. 在已有权重基础上继续训练 (--resume)
2. 多数据集联合训练 (GraspNet + ACRONYM)
3. 提升模型泛化能力

用法:
    # 单数据集继续训练
    python train_v3_multi.py --resume checkpoints/best_model/model.pth --data_root /path/to/graspnet

    # 多数据集联合训练
    python train_v3_multi.py --resume checkpoints/best_model/model.pth --multi_dataset --graspnet_root /path/to/graspnet --acronym_root /path/to/acronym
"""

import os
import sys
import argparse
import yaml
import time
import math
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v3 import create_dataloaders_v2, create_multi_dataloaders, custom_collate_fn
from model_v3 import Qwen3GraspModelV3  # 使用 V3 模型结构


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """带预热的余弦退火学习率调度器"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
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


class GraspTrainerV3Multi:
    """抓取模型训练器 - 多数据集联合训练版本"""

    POS_MEAN = np.array([0.0, 0.0, 0.5])
    POS_STD = np.array([0.3, 0.3, 0.3])

    def __init__(self, config: Dict):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")

        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU 内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        self.output_dir = config.get("output_dir", "checkpoints_v3_multi")
        self.log_dir = config.get("log_dir", "logs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        target_config = config.get("target", {})
        self.target_position_error = target_config.get("position_error_cm", 1.0)
        self.target_orientation_error = target_config.get("orientation_error_deg", 8.0)

        self._create_dataloaders()
        self._create_model()
        self._create_optimizer()

        train_config = config.get("training", {})
        self.early_stopping = EarlyStopping(
            patience=train_config.get("early_stop_patience", 20),
            min_delta=train_config.get("early_stop_min_delta", 0.0001),
        )

        self.scaler = torch.amp.GradScaler('cuda')
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_position_error = float("inf")
        self.best_orientation_error = float("inf")

        self.train_losses = []
        self.val_losses = []
        self.position_errors = []
        self.orientation_errors = []

    def _create_dataloaders(self):
        """创建数据加载器 - 支持多数据集"""
        data_config = self.config.get("data", {})
        datasets_config = data_config.get("datasets", None)

        if datasets_config:
            # 多数据集模式
            print("\n使用多数据集联合训练模式")
            self.train_loader, self.val_loader, self.test_loader = create_multi_dataloaders(
                datasets_config=datasets_config,
                batch_size=data_config.get("batch_size", 4),
                num_workers=data_config.get("num_workers", 4),
                image_size=tuple(data_config.get("image_size", [480, 640])),
                augment=data_config.get("augment", True),
                normalize_labels=data_config.get("normalize_labels", True),
            )
        else:
            # 单数据集模式 (兼容旧版)
            print("\n使用单数据集训练模式")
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
        """创建模型 - 使用 V3 模型结构"""
        model_config = self.config.get("model", {})
        self.model = Qwen3GraspModelV3(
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
        print(f"可训练参数量: {trainable_params / 1e6:.2f}M")

    def _create_optimizer(self):
        """创建优化器"""
        train_config = self.config.get("training", {})
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        lr = float(train_config.get("lr", 5e-5))
        weight_decay = float(train_config.get("weight_decay", 0.01))

        self.optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        num_epochs = train_config.get("num_epochs", 100)
        steps_per_epoch = len(self.train_loader)
        total_steps = num_epochs * steps_per_epoch
        warmup_steps = train_config.get("warmup_epochs", 5) * steps_per_epoch
        min_lr_ratio = float(train_config.get("min_lr", 1e-6)) / lr

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps, min_lr_ratio
        )
        print(f"优化器: AdamW (lr={lr})")

    def _denormalize_position(self, position: np.ndarray) -> np.ndarray:
        return position * self.POS_STD + self.POS_MEAN

    def _compute_metrics(self, pred_pos, pred_ori, target_pos, target_ori) -> Dict:
        pred_pos_np = pred_pos.detach().float().cpu().numpy()
        target_pos_np = target_pos.detach().float().cpu().numpy()
        pred_ori_np = pred_ori.detach().float().cpu().numpy()
        target_ori_np = target_ori.detach().float().cpu().numpy()

        pred_pos = self._denormalize_position(pred_pos_np)
        target_pos = self._denormalize_position(target_pos_np)

        pos_errors = np.linalg.norm(pred_pos - target_pos, axis=1) * 100
        mean_pos_error = pos_errors.mean()

        pred_ori_norm = pred_ori_np / (np.linalg.norm(pred_ori_np, axis=1, keepdims=True) + 1e-8)
        target_ori_norm = target_ori_np / (np.linalg.norm(target_ori_np, axis=1, keepdims=True) + 1e-8)
        dot = np.abs(np.sum(pred_ori_norm * target_ori_norm, axis=1))
        dot = np.clip(dot, -1.0, 1.0)
        ori_errors = 2 * np.arccos(dot) * 180 / np.pi
        ori_errors = np.minimum(ori_errors, 360 - ori_errors)
        mean_ori_error = ori_errors.mean()

        return {
            "position_error_cm": mean_pos_error,
            "orientation_error_deg": mean_ori_error,
            "combined_success_rate": ((pos_errors < 2.0) & (ori_errors < 15.0)).mean(),
        }

    def train_epoch(self) -> Dict:
        """训练一个 epoch"""
        self.model.train()
        total_loss, total_pos_loss, total_ori_loss = 0.0, 0.0, 0.0
        total_metrics = {"position_error_cm": 0.0, "orientation_error_deg": 0.0}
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
                outputs = self.model(rgb, depth, grasp_label, quality_label)

            loss = outputs.get("total_loss", torch.tensor(0.0))
            pos_loss = outputs.get("position_loss", torch.tensor(0.0))
            ori_loss = outputs.get("orientation_loss", torch.tensor(0.0))

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.global_step += 1

            metrics = self._compute_metrics(
                outputs["position_pred"], outputs["orientation_pred"],
                grasp_label[:, :3], grasp_label[:, 3:7]
            )

            total_loss += loss.item()
            total_pos_loss += pos_loss.item()
            total_ori_loss += ori_loss.item()
            total_metrics["position_error_cm"] += metrics["position_error_cm"]
            total_metrics["orientation_error_deg"] += metrics["orientation_error_deg"]
            num_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                print(f"  Batch [{batch_idx+1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f} | "
                      f"Pos: {total_metrics['position_error_cm']/num_batches:.2f}cm")

        return {
            "loss": total_loss / num_batches,
            "position_error_cm": total_metrics["position_error_cm"] / num_batches,
            "orientation_error_deg": total_metrics["orientation_error_deg"] / num_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        all_metrics = {"position_error_cm": [], "orientation_error_deg": []}
        num_batches = 0

        for batch in self.val_loader:
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality"].to(self.device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = self.model(rgb, depth, grasp_label, quality_label)

            loss = outputs.get("total_loss", torch.tensor(0.0))
            metrics = self._compute_metrics(
                outputs["position_pred"], outputs["orientation_pred"],
                grasp_label[:, :3], grasp_label[:, 3:7]
            )

            total_loss += loss.item()
            all_metrics["position_error_cm"].append(metrics["position_error_cm"])
            all_metrics["orientation_error_deg"].append(metrics["orientation_error_deg"])
            num_batches += 1

        return {
            "loss": total_loss / max(num_batches, 1),
            "position_error_cm": np.mean(all_metrics["position_error_cm"]),
            "orientation_error_deg": np.mean(all_metrics["orientation_error_deg"]),
        }

    def save_checkpoint(self, epoch: int, val_metrics: Dict, train_metrics: Dict, is_best: bool = False):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f"epoch_{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
        self.model.save_checkpoint(
            checkpoint_path, self.optimizer, epoch,
            train_metrics["loss"], val_metrics["loss"],
            val_metrics["position_error_cm"],
        )

        if is_best:
            best_dir = os.path.join(self.output_dir, "best_model")
            os.makedirs(best_dir, exist_ok=True)
            best_path = os.path.join(best_dir, "model.pth")
            self.model.save_checkpoint(
                best_path, self.optimizer, epoch,
                train_metrics["loss"], val_metrics["loss"],
                val_metrics["position_error_cm"],
            )
            print(f"✓ 最佳模型已保存: {best_path}")

    def train(self):
        """完整训练流程"""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 50)
        save_interval = train_config.get("save_interval", 5)

        print("=" * 60)
        print("开始训练 - 多数据集联合训练版本")
        print("=" * 60)

        for epoch in range(self.current_epoch, num_epochs):
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")

            train_metrics = self.train_epoch()
            print(f"训练 - Loss: {train_metrics['loss']:.4f} | "
                  f"Pos: {train_metrics['position_error_cm']:.2f}cm")

            val_metrics = self.validate()
            print(f"验证 - Loss: {val_metrics['loss']:.4f} | "
                  f"Pos: {val_metrics['position_error_cm']:.2f}cm")

            is_best = val_metrics["position_error_cm"] < self.best_position_error
            if is_best:
                self.best_position_error = val_metrics["position_error_cm"]

            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch + 1, val_metrics, train_metrics, is_best)

            if self.early_stopping(val_metrics["position_error_cm"]):
                print("早停!")
                break

        print(f"\n训练完成! 最佳位置误差: {self.best_position_error:.2f}cm")


def main():
    parser = argparse.ArgumentParser(description="多数据集联合训练")
    parser.add_argument("--resume", type=str, default=None, help="继续训练的权重路径")
    parser.add_argument("--graspnet_roots", type=str, nargs='+', default=None,
                        help="GraspNet数据集路径列表，如: --graspnet_roots /path/train_1 /path/train_4")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5, help="继续训练用较小学习率")
    args = parser.parse_args()

    # 构建数据集配置
    datasets_config = []
    if args.graspnet_roots:
        for root in args.graspnet_roots:
            datasets_config.append({
                "type": "graspnet",
                "data_root": root,
                "camera": "kinect",
            })
            print(f"添加数据集: {root}")

    config = {
        "data": {
            "datasets": datasets_config if datasets_config else None,
            "data_root": args.graspnet_roots[0] if args.graspnet_roots else "./data/train_4",
            "batch_size": args.batch_size,
            "num_workers": 4,
        },
        "model": {"use_lora": True, "lora_r": 32},
        "training": {
            "num_epochs": args.epochs,
            "lr": args.lr,
            "save_interval": 5,
        },
        "output_dir": "checkpoints_v3_multi",
    }

    trainer = GraspTrainerV3Multi(config)

    if args.resume:
        print(f"\n加载已有权重: {args.resume}")
        trainer.model.load_checkpoint(args.resume, trainer.optimizer)

    trainer.train()


if __name__ == "__main__":
    main()

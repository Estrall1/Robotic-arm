"""
模型评估脚本

用于评估训练好的抓取模型效果，包括：
1. 定量指标：位置误差、角度误差、夹爪宽度误差
2. 可视化：预测结果与真实标签对比
"""

import os
import sys
import argparse
import numpy as np
import torch
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import GraspNetDataset, custom_collate_fn
from model import Qwen3GraspModel
from torch.utils.data import DataLoader


def quaternion_angular_error(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    计算两个四元数之间的角度误差（度）

    Args:
        q1: 四元数 [w, x, y, z] 或 [x, y, z, w]
        q2: 四元数 [w, x, y, z] 或 [x, y, z, w]

    Returns:
        角度误差（度）
    """
    # 确保四元数归一化
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    q2 = q2 / (np.linalg.norm(q2) + 1e-8)

    # 计算点积
    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)

    # 转换为角度
    angle = 2 * np.arccos(dot) * 180 / np.pi
    return min(angle, 360 - angle)  # 取较小的角度


def evaluate_model(
    model: Qwen3GraspModel,
    dataloader: DataLoader,
    device: str = "cuda",
    num_samples: int = None,
) -> Dict:
    """
    评估模型性能

    Args:
        model: 训练好的模型
        dataloader: 测试数据加载器
        device: 设备
        num_samples: 评估样本数（None 表示全部）

    Returns:
        评估指标字典
    """
    model.eval()

    position_errors = []
    orientation_errors = []
    width_errors = []
    quality_errors = []

    all_predictions = []
    all_labels = []

    sample_count = 0

    with torch.no_grad():
        for batch in dataloader:
            if num_samples and sample_count >= num_samples:
                break

            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            grasp_label = batch["grasp_label"].to(device)
            quality_label = batch["quality"].to(device)

            # 前向传播
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(
                    rgb_images=rgb,
                    depth_images=depth,
                )

            # 获取预测（先转换为 float32 再转 numpy）
            grasp_pred = outputs["grasp_pred"].float().cpu().numpy()
            quality_pred = torch.sigmoid(outputs["quality_pred"]).float().cpu().numpy()

            grasp_label_np = grasp_label.cpu().numpy()
            quality_label_np = quality_label.cpu().numpy()

            batch_size = grasp_pred.shape[0]

            for i in range(batch_size):
                if num_samples and sample_count >= num_samples:
                    break

                pred = grasp_pred[i]
                label = grasp_label_np[i]

                # 位置误差 (欧氏距离，单位：米)
                pos_error = np.linalg.norm(pred[:3] - label[:3])
                position_errors.append(pos_error)

                # 姿态误差 (角度，单位：度)
                ori_error = quaternion_angular_error(pred[3:7], label[3:7])
                orientation_errors.append(ori_error)

                # 夹爪宽度误差 (单位：米)
                width_error = abs(pred[7] - label[7])
                width_errors.append(width_error)

                # 质量预测误差
                q_error = abs(quality_pred[i, 0] - quality_label_np[i, 0])
                quality_errors.append(q_error)

                all_predictions.append({
                    "position": pred[:3],
                    "orientation": pred[3:7],
                    "width": pred[7],
                    "quality": quality_pred[i, 0],
                })
                all_labels.append({
                    "position": label[:3],
                    "orientation": label[3:7],
                    "width": label[7],
                    "quality": quality_label_np[i, 0],
                })

                sample_count += 1

    # 计算统计指标
    results = {
        "num_samples": len(position_errors),
        "position_error": {
            "mean": np.mean(position_errors),
            "std": np.std(position_errors),
            "median": np.median(position_errors),
            "max": np.max(position_errors),
            "min": np.min(position_errors),
        },
        "orientation_error": {
            "mean": np.mean(orientation_errors),
            "std": np.std(orientation_errors),
            "median": np.median(orientation_errors),
            "max": np.max(orientation_errors),
            "min": np.min(orientation_errors),
        },
        "width_error": {
            "mean": np.mean(width_errors),
            "std": np.std(width_errors),
            "median": np.median(width_errors),
        },
        "quality_error": {
            "mean": np.mean(quality_errors),
            "std": np.std(quality_errors),
        },
        "predictions": all_predictions,
        "labels": all_labels,
    }

    return results


def print_results(results: Dict):
    """打印评估结果"""
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"评估样本数: {results['num_samples']}")
    print()

    print("位置误差 (米):")
    pos = results["position_error"]
    print(f"  平均值: {pos['mean']:.4f} ± {pos['std']:.4f}")
    print(f"  中位数: {pos['median']:.4f}")
    print(f"  范围: [{pos['min']:.4f}, {pos['max']:.4f}]")
    print()

    print("姿态误差 (度):")
    ori = results["orientation_error"]
    print(f"  平均值: {ori['mean']:.2f} ± {ori['std']:.2f}")
    print(f"  中位数: {ori['median']:.2f}")
    print(f"  范围: [{ori['min']:.2f}, {ori['max']:.2f}]")
    print()

    print("夹爪宽度误差 (米):")
    width = results["width_error"]
    print(f"  平均值: {width['mean']:.4f} ± {width['std']:.4f}")
    print(f"  中位数: {width['median']:.4f}")
    print()

    print("质量预测误差:")
    quality = results["quality_error"]
    print(f"  平均值: {quality['mean']:.4f} ± {quality['std']:.4f}")
    print()

    # 成功率评估（基于阈值）
    pos_threshold = 0.02  # 2cm
    ori_threshold = 15.0   # 15度

    pos_errors = [np.linalg.norm(p["position"] - l["position"])
                  for p, l in zip(results["predictions"], results["labels"])]
    ori_errors = [quaternion_angular_error(p["orientation"], l["orientation"])
                  for p, l in zip(results["predictions"], results["labels"])]

    pos_success = sum(1 for e in pos_errors if e < pos_threshold) / len(pos_errors)
    ori_success = sum(1 for e in ori_errors if e < ori_threshold) / len(ori_errors)
    combined_success = sum(1 for pe, oe in zip(pos_errors, ori_errors)
                          if pe < pos_threshold and oe < ori_threshold) / len(pos_errors)

    print("成功率 (阈值: 位置<2cm, 姿态<15°):")
    print(f"  位置成功率: {pos_success * 100:.1f}%")
    print(f"  姿态成功率: {ori_success * 100:.1f}%")
    print(f"  综合成功率: {combined_success * 100:.1f}%")
    print("=" * 60)


def visualize_results(results: Dict, save_path: str = None):
    """可视化评估结果"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 位置误差分布
    pos_errors = [np.linalg.norm(p["position"] - l["position"])
                  for p, l in zip(results["predictions"], results["labels"])]
    axes[0, 0].hist(pos_errors, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(pos_errors), color='r', linestyle='--', label=f'Mean: {np.mean(pos_errors):.4f}')
    axes[0, 0].set_xlabel('Position Error (m)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Position Error Distribution')
    axes[0, 0].legend()

    # 姿态误差分布
    ori_errors = [quaternion_angular_error(p["orientation"], l["orientation"])
                  for p, l in zip(results["predictions"], results["labels"])]
    axes[0, 1].hist(ori_errors, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].axvline(np.mean(ori_errors), color='r', linestyle='--', label=f'Mean: {np.mean(ori_errors):.2f}°')
    axes[0, 1].set_xlabel('Orientation Error (degrees)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Orientation Error Distribution')
    axes[0, 1].legend()

    # 预测 vs 真实位置 (x, y, z 分别)
    pred_pos = np.array([p["position"] for p in results["predictions"]])
    label_pos = np.array([l["position"] for l in results["labels"]])

    for i, (ax_idx, dim) in enumerate(zip([1, 0], ['X', 'Y'])):
        if i == 0:
            ax = axes[1, 0]
        else:
            continue  # 只画一个散点图

    ax = axes[1, 0]
    ax.scatter(label_pos[:, 0], pred_pos[:, 0], alpha=0.5, s=10, label='X')
    ax.scatter(label_pos[:, 1], pred_pos[:, 1], alpha=0.5, s=10, label='Y')
    ax.scatter(label_pos[:, 2], pred_pos[:, 2], alpha=0.5, s=10, label='Z')
    min_val = min(label_pos.min(), pred_pos.min())
    max_val = max(label_pos.max(), pred_pos.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect')
    ax.set_xlabel('Ground Truth Position')
    ax.set_ylabel('Predicted Position')
    ax.set_title('Position: Predicted vs Ground Truth')
    ax.legend()

    # 质量预测 vs 真实
    pred_quality = [p["quality"] for p in results["predictions"]]
    label_quality = [l["quality"] for l in results["labels"]]
    axes[1, 1].scatter(label_quality, pred_quality, alpha=0.5, s=10)
    axes[1, 1].plot([0, 1], [0, 1], 'r--', label='Perfect')
    axes[1, 1].set_xlabel('Ground Truth Quality')
    axes[1, 1].set_ylabel('Predicted Quality')
    axes[1, 1].set_title('Quality: Predicted vs Ground Truth')
    axes[1, 1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="评估抓取模型")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="模型检查点路径",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="测试数据集路径",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="评估样本数（默认全部）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批次大小",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="输出目录",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="是否生成可视化图表",
    )

    args = parser.parse_args()

    # 检查设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载测试数据集
    print(f"加载测试数据: {args.data_root}")
    test_dataset = GraspNetDataset(
        data_root=args.data_root,
        camera="kinect",
        split="test",  # 使用测试集
        train_ratio=0.8,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=custom_collate_fn,
    )

    print(f"测试集大小: {len(test_dataset)}")

    # 加载模型
    print(f"加载模型检查点: {args.checkpoint}")

    # 创建模型（不传入 device，让 device_map="auto" 自动处理）
    model = Qwen3GraspModel(
        device="cuda",
        freeze_vision=True,
        freeze_llm=True,
    )

    # 加载检查点（grasp_head 需要单独移动到正确设备）
    checkpoint = torch.load(args.checkpoint, map_location="cuda")
    model.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
    model.grasp_head = model.grasp_head.to("cuda")
    print(f"检查点加载完成 (Epoch: {checkpoint.get('epoch', 'N/A')})")

    # 评估
    print("\n开始评估...")
    results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device="cuda",
        num_samples=args.num_samples,
    )

    # 打印结果
    print_results(results)

    # 保存结果
    results_file = os.path.join(args.output_dir, "evaluation_results.txt")
    with open(results_file, "w") as f:
        f.write("评估结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"评估样本数: {results['num_samples']}\n\n")

        f.write("位置误差 (米):\n")
        pos = results["position_error"]
        f.write(f"  平均值: {pos['mean']:.4f} ± {pos['std']:.4f}\n")
        f.write(f"  中位数: {pos['median']:.4f}\n\n")

        f.write("姿态误差 (度):\n")
        ori = results["orientation_error"]
        f.write(f"  平均值: {ori['mean']:.2f} ± {ori['std']:.2f}\n")
        f.write(f"  中位数: {ori['median']:.2f}\n\n")

        f.write("夹爪宽度误差 (米):\n")
        width = results["width_error"]
        f.write(f"  平均值: {width['mean']:.4f} ± {width['std']:.4f}\n\n")

    print(f"结果已保存到: {results_file}")

    # 可视化
    if args.visualize:
        viz_path = os.path.join(args.output_dir, "evaluation_plots.png")
        visualize_results(results, save_path=viz_path)


if __name__ == "__main__":
    main()

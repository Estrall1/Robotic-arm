"""
模型评估脚本 V2

真实评估训练好的模型，输出位置误差 (cm)、姿态误差 (度) 和成功率
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v2 import GraspNetDatasetV2, custom_collate_fn
from model_v2 import Qwen3GraspModelV2
from torch.utils.data import DataLoader

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 位置归一化参数
POS_MEAN = np.array([0.0, 0.0, 0.5])
POS_STD = np.array([0.3, 0.3, 0.3])


def denormalize_position(position: np.ndarray) -> np.ndarray:
    """反归一化位置"""
    return position * POS_STD + POS_MEAN


def quaternion_angular_error(q1: np.ndarray, q2: np.ndarray) -> float:
    """计算两个四元数之间的角度误差（度）"""
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    q2 = q2 / (np.linalg.norm(q2) + 1e-8)

    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)

    angle = 2 * np.arccos(dot) * 180 / np.pi
    return min(angle, 360 - angle)


def evaluate_model(model, dataloader, device: str = "cuda", max_samples: int = None) -> Dict:
    """评估模型"""
    model.eval()

    position_errors = []
    orientation_errors = []
    width_errors = []
    quality_errors = []

    all_pred_positions = []
    all_true_positions = []
    all_pred_quality = []
    all_true_quality = []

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

            # 获取预测
            pred_position = outputs["position_pred"].float().cpu().numpy()
            pred_orientation = outputs["orientation_pred"].float().cpu().numpy()
            pred_width = outputs["width_pred"].float().cpu().numpy()
            pred_quality = torch.sigmoid(outputs["quality_pred"]).float().cpu().numpy()

            true_position = grasp_label[:, :3].numpy()
            true_orientation = grasp_label[:, 3:7].numpy()
            true_width = grasp_label[:, 7].numpy()
            true_quality = quality_label.numpy()

            batch_size = pred_position.shape[0]

            for i in range(batch_size):
                if max_samples and sample_count >= max_samples:
                    break

                # 反归一化位置
                pred_pos = denormalize_position(pred_position[i])
                true_pos = denormalize_position(true_position[i])

                # 位置误差 (cm)
                pos_error = np.linalg.norm(pred_pos - true_pos) * 100
                position_errors.append(pos_error)

                # 姿态误差 (度)
                ori_error = quaternion_angular_error(pred_orientation[i], true_orientation[i])
                orientation_errors.append(ori_error)

                # 宽度误差 (cm)
                width_error = abs(pred_width[i, 0] - true_width[i]) * 100
                width_errors.append(width_error)

                # 质量误差
                q_error = abs(pred_quality[i, 0] - true_quality[i, 0])
                quality_errors.append(q_error)

                all_pred_positions.append(pred_pos)
                all_true_positions.append(true_pos)
                all_pred_quality.append(pred_quality[i, 0])
                all_true_quality.append(true_quality[i, 0])

                sample_count += 1

    # 计算成功率
    pos_threshold = 2.0  # 2cm
    ori_threshold = 15.0  # 15度

    pos_success = sum(1 for e in position_errors if e < pos_threshold) / len(position_errors)
    ori_success = sum(1 for e in orientation_errors if e < ori_threshold) / len(orientation_errors)
    combined_success = sum(1 for pe, oe in zip(position_errors, orientation_errors)
                          if pe < pos_threshold and oe < ori_threshold) / len(position_errors)

    results = {
        "num_samples": len(position_errors),
        "position_errors": np.array(position_errors),
        "orientation_errors": np.array(orientation_errors),
        "width_errors": np.array(width_errors),
        "quality_errors": np.array(quality_errors),
        "pred_positions": np.array(all_pred_positions),
        "true_positions": np.array(all_true_positions),
        "pred_quality": np.array(all_pred_quality),
        "true_quality": np.array(all_true_quality),
        "position_success_rate": pos_success,
        "orientation_success_rate": ori_success,
        "combined_success_rate": combined_success,
    }

    return results


def print_results(results: Dict):
    """打印评估结果"""
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"评估样本数: {results['num_samples']}")
    print()

    pos = results["position_errors"]
    print("位置误差 (cm):")
    print(f"  平均值: {np.mean(pos):.2f} ± {np.std(pos):.2f}")
    print(f"  中位数: {np.median(pos):.2f}")
    print(f"  范围: [{np.min(pos):.2f}, {np.max(pos):.2f}]")
    print(f"  < 2cm 占比: {np.sum(pos < 2) / len(pos) * 100:.1f}%")
    print(f"  < 5cm 占比: {np.sum(pos < 5) / len(pos) * 100:.1f}%")
    print()

    ori = results["orientation_errors"]
    print("姿态误差 (度):")
    print(f"  平均值: {np.mean(ori):.2f} ± {np.std(ori):.2f}")
    print(f"  中位数: {np.median(ori):.2f}")
    print(f"  范围: [{np.min(ori):.2f}, {np.max(ori):.2f}]")
    print(f"  < 15° 占比: {np.sum(ori < 15) / len(ori) * 100:.1f}%")
    print(f"  < 30° 占比: {np.sum(ori < 30) / len(ori) * 100:.1f}%")
    print()

    print("成功率 (阈值: 位置<2cm, 姿态<15°):")
    print(f"  位置成功率: {results['position_success_rate'] * 100:.1f}%")
    print(f"  姿态成功率: {results['orientation_success_rate'] * 100:.1f}%")
    print(f"  综合成功率: {results['combined_success_rate'] * 100:.1f}%")
    print("=" * 60)


def visualize_results(results: Dict, save_path: str):
    """可视化结果"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 位置误差分布
    pos = results["position_errors"]
    axes[0, 0].hist(pos, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(np.mean(pos), color='r', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(pos):.2f} cm')
    axes[0, 0].axvline(np.median(pos), color='orange', linestyle='-.', linewidth=2,
                       label=f'Median: {np.median(pos):.2f} cm')
    axes[0, 0].axvline(2.0, color='g', linestyle=':', linewidth=2, label='Threshold: 2 cm')
    axes[0, 0].set_xlabel('Position Error (cm)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Position Error Distribution')
    axes[0, 0].legend()

    # 姿态误差分布
    ori = results["orientation_errors"]
    axes[0, 1].hist(ori, bins=30, edgecolor='black', alpha=0.7, color='darkorange')
    axes[0, 1].axvline(np.mean(ori), color='r', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(ori):.2f}°')
    axes[0, 1].axvline(np.median(ori), color='blue', linestyle='-.', linewidth=2,
                       label=f'Median: {np.median(ori):.2f}°')
    axes[0, 1].axvline(15.0, color='g', linestyle=':', linewidth=2, label='Threshold: 15°')
    axes[0, 1].set_xlabel('Orientation Error (degrees)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Orientation Error Distribution')
    axes[0, 1].legend()

    # 位置预测 vs 真实
    pred_pos = results["pred_positions"]
    true_pos = results["true_positions"]
    axes[1, 0].scatter(true_pos[:, 0], pred_pos[:, 0], alpha=0.5, s=20, label='X', c='steelblue')
    axes[1, 0].scatter(true_pos[:, 1], pred_pos[:, 1], alpha=0.5, s=20, label='Y', c='darkorange')
    axes[1, 0].scatter(true_pos[:, 2], pred_pos[:, 2], alpha=0.5, s=20, label='Z', c='forestgreen')
    min_val = min(true_pos.min(), pred_pos.min()) - 0.05
    max_val = max(true_pos.max(), pred_pos.max()) + 0.05
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
    axes[1, 0].set_xlabel('Ground Truth Position (m)')
    axes[1, 0].set_ylabel('Predicted Position (m)')
    axes[1, 0].set_title('Position: Predicted vs Ground Truth')
    axes[1, 0].legend()

    # 质量预测 vs 真实
    axes[1, 1].scatter(results["true_quality"], results["pred_quality"], alpha=0.5, s=20, c='purple')
    axes[1, 1].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect')
    axes[1, 1].set_xlabel('Ground Truth Quality')
    axes[1, 1].set_ylabel('Predicted Quality')
    axes[1, 1].set_title('Quality: Predicted vs Ground Truth')
    axes[1, 1].legend()
    axes[1, 1].set_xlim(-0.05, 1.1)
    axes[1, 1].set_ylim(-0.05, 1.1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="评估抓取模型 V2")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--data_root", type=str, required=True, help="数据集路径")
    parser.add_argument("--max_samples", type=int, default=None, help="最大评估样本数")
    parser.add_argument("--batch_size", type=int, default=1, help="批次大小")
    parser.add_argument("--output_dir", type=str, default="evaluation_results_v2", help="输出目录")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载测试数据
    print(f"加载测试数据: {args.data_root}")
    test_dataset = GraspNetDatasetV2(
        data_root=args.data_root,
        camera="kinect",
        split="test",
        train_ratio=0.8,
        val_ratio=0.1,
        augment=False,
        normalize_labels=True,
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
    print(f"加载模型: {args.checkpoint}")
    model = Qwen3GraspModelV2(
        device=device,
        freeze_vision=True,
        freeze_llm=True,
        use_lora=True,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
    if "depth_encoder_state_dict" in checkpoint:
        model.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])

    print(f"模型加载完成 (Epoch: {checkpoint.get('epoch', 'N/A')})")

    # 评估
    print("\n开始评估...")
    results = evaluate_model(model, test_loader, device, args.max_samples)

    # 打印结果
    print_results(results)

    # 可视化
    viz_path = os.path.join(args.output_dir, "evaluation_plots_v2.png")
    visualize_results(results, viz_path)

    # 保存结果
    results_path = os.path.join(args.output_dir, "results.npz")
    np.savez(
        results_path,
        position_errors=results["position_errors"],
        orientation_errors=results["orientation_errors"],
        position_success_rate=results["position_success_rate"],
        orientation_success_rate=results["orientation_success_rate"],
        combined_success_rate=results["combined_success_rate"],
    )
    print(f"结果已保存: {results_path}")


if __name__ == "__main__":
    main()

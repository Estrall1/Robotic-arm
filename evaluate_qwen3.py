"""
Qwen3-VL-8B 模型评估脚本

评估 Qwen3 模型，输出位置误差 (cm)、姿态误差 (度) 和成功率
用于与 Qwen2.5-VL-7B 进行对比实验
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v3 import GraspNetDataset, custom_collate_fn
from model_qwen3 import Qwen3GraspModel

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

            if device == "cuda":
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    outputs = model(rgb_images=rgb, depth_images=depth)
            else:
                outputs = model(rgb_images=rgb, depth_images=depth)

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

                pred_pos = denormalize_position(pred_position[i])
                true_pos = denormalize_position(true_position[i])

                pos_error = np.linalg.norm(pred_pos - true_pos) * 100
                position_errors.append(pos_error)

                ori_error = quaternion_angular_error(pred_orientation[i], true_orientation[i])
                orientation_errors.append(ori_error)

                width_error = abs(pred_width[i, 0] - true_width[i]) * 100
                width_errors.append(width_error)

                q_error = abs(pred_quality[i, 0] - true_quality[i, 0])
                quality_errors.append(q_error)

                all_pred_positions.append(pred_pos)
                all_true_positions.append(true_pos)
                all_pred_quality.append(pred_quality[i, 0])
                all_true_quality.append(true_quality[i, 0])

                sample_count += 1

    # 计算成功率
    pos_threshold_loose, ori_threshold_loose = 2.0, 15.0
    pos_threshold_strict, ori_threshold_strict = 1.0, 8.0

    pos_success_loose = sum(1 for e in position_errors if e < pos_threshold_loose) / len(position_errors)
    ori_success_loose = sum(1 for e in orientation_errors if e < ori_threshold_loose) / len(orientation_errors)
    combined_success_loose = sum(1 for pe, oe in zip(position_errors, orientation_errors)
                                  if pe < pos_threshold_loose and oe < ori_threshold_loose) / len(position_errors)

    pos_success_strict = sum(1 for e in position_errors if e < pos_threshold_strict) / len(position_errors)
    ori_success_strict = sum(1 for e in orientation_errors if e < ori_threshold_strict) / len(orientation_errors)
    combined_success_strict = sum(1 for pe, oe in zip(position_errors, orientation_errors)
                                   if pe < pos_threshold_strict and oe < ori_threshold_strict) / len(position_errors)

    return {
        "num_samples": len(position_errors),
        "position_errors": np.array(position_errors),
        "orientation_errors": np.array(orientation_errors),
        "width_errors": np.array(width_errors),
        "quality_errors": np.array(quality_errors),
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
    """打印评估结果"""
    print("\n" + "=" * 70)
    print("Qwen3-VL-8B 模型评估结果")
    print("=" * 70)
    print(f"评估样本数: {results['num_samples']}")

    pos = results["position_errors"]
    print("\n位置误差 (cm):")
    print(f"  平均值: {np.mean(pos):.2f} +/- {np.std(pos):.2f}")
    print(f"  中位数: {np.median(pos):.2f}")
    print(f"  范围: [{np.min(pos):.2f}, {np.max(pos):.2f}]")
    print(f"  < 1cm: {np.sum(pos < 1) / len(pos) * 100:.1f}%")
    print(f"  < 2cm: {np.sum(pos < 2) / len(pos) * 100:.1f}%")

    ori = results["orientation_errors"]
    print("\n姿态误差 (度):")
    print(f"  平均值: {np.mean(ori):.2f} +/- {np.std(ori):.2f}")
    print(f"  中位数: {np.median(ori):.2f}")
    print(f"  范围: [{np.min(ori):.2f}, {np.max(ori):.2f}]")
    print(f"  < 8度: {np.sum(ori < 8) / len(ori) * 100:.1f}%")
    print(f"  < 15度: {np.sum(ori < 15) / len(ori) * 100:.1f}%")

    print("\n" + "-" * 70)
    print("成功率 - 宽松标准 (位置<2cm, 姿态<15度):")
    print(f"  位置: {results['position_success_rate_loose'] * 100:.1f}%")
    print(f"  姿态: {results['orientation_success_rate_loose'] * 100:.1f}%")
    print(f"  综合: {results['combined_success_rate_loose'] * 100:.1f}%")

    print("\n成功率 - 严格标准 (位置<1cm, 姿态<8度):")
    print(f"  位置: {results['position_success_rate_strict'] * 100:.1f}%")
    print(f"  姿态: {results['orientation_success_rate_strict'] * 100:.1f}%")
    print(f"  综合: {results['combined_success_rate_strict'] * 100:.1f}%")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="评估 Qwen3-VL-8B 抓取模型")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--data_root", type=str, required=True, help="数据集路径")
    parser.add_argument("--max_samples", type=int, default=None, help="最大评估样本数")
    parser.add_argument("--batch_size", type=int, default=1, help="批次大小")
    parser.add_argument("--output_dir", type=str, default="evaluation_results_qwen3", help="输出目录")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"加载测试数据: {args.data_root}")
    test_dataset = GraspNetDataset(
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

    print(f"加载 Qwen3 模型: {args.checkpoint}")
    model = Qwen3GraspModel(
        model_path="./models/Qwen/Qwen3-VL-8B-Instruct",
        device=device,
        freeze_vision=True,
        freeze_llm=True,
        use_lora=True,
        lora_r=32,
        lora_alpha=64,
    )

    model.load_checkpoint(args.checkpoint)

    print("\n开始评估...")
    results = evaluate_model(model, test_loader, device, args.max_samples)

    print_results(results)

    results_path = os.path.join(args.output_dir, "results_qwen3.npz")
    np.savez(
        results_path,
        position_errors=results["position_errors"],
        orientation_errors=results["orientation_errors"],
        position_success_rate_loose=results["position_success_rate_loose"],
        orientation_success_rate_loose=results["orientation_success_rate_loose"],
        combined_success_rate_loose=results["combined_success_rate_loose"],
        position_success_rate_strict=results["position_success_rate_strict"],
        orientation_success_rate_strict=results["orientation_success_rate_strict"],
        combined_success_rate_strict=results["combined_success_rate_strict"],
    )
    print(f"结果已保存: {results_path}")


if __name__ == "__main__":
    main()

"""
Qwen2.5-VL-7B vs Qwen3-VL-8B 模型对比实验脚本

在相同测试集上评估两个模型，生成对比报告和可视化
"""

import os
import sys
import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v3 import GraspNetDataset, custom_collate_fn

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


def evaluate_model(model, dataloader, device: str, max_samples: int = None) -> Dict:
    """评估单个模型"""
    model.eval()
    position_errors, orientation_errors = [], []
    inference_times = []
    sample_count = 0

    with torch.no_grad():
        for batch in dataloader:
            if max_samples and sample_count >= max_samples:
                break

            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            grasp_label = batch["grasp_label"]

            start_time = time.time()
            if device == "cuda":
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    outputs = model(rgb_images=rgb, depth_images=depth)
            else:
                outputs = model(rgb_images=rgb, depth_images=depth)
            inference_times.append(time.time() - start_time)

            pred_position = outputs["position_pred"].float().cpu().numpy()
            pred_orientation = outputs["orientation_pred"].float().cpu().numpy()
            true_position = grasp_label[:, :3].numpy()
            true_orientation = grasp_label[:, 3:7].numpy()

            for i in range(pred_position.shape[0]):
                if max_samples and sample_count >= max_samples:
                    break
                pred_pos = denormalize_position(pred_position[i])
                true_pos = denormalize_position(true_position[i])
                position_errors.append(np.linalg.norm(pred_pos - true_pos) * 100)
                orientation_errors.append(quaternion_angular_error(pred_orientation[i], true_orientation[i]))
                sample_count += 1

    pos_errors = np.array(position_errors)
    ori_errors = np.array(orientation_errors)

    return {
        "num_samples": len(pos_errors),
        "position_errors": pos_errors,
        "orientation_errors": ori_errors,
        "pos_mean": np.mean(pos_errors),
        "pos_std": np.std(pos_errors),
        "pos_median": np.median(pos_errors),
        "ori_mean": np.mean(ori_errors),
        "ori_std": np.std(ori_errors),
        "ori_median": np.median(ori_errors),
        "pos_success_loose": np.mean(pos_errors < 2.0),
        "ori_success_loose": np.mean(ori_errors < 15.0),
        "combined_success_loose": np.mean((pos_errors < 2.0) & (ori_errors < 15.0)),
        "pos_success_strict": np.mean(pos_errors < 1.0),
        "ori_success_strict": np.mean(ori_errors < 8.0),
        "combined_success_strict": np.mean((pos_errors < 1.0) & (ori_errors < 8.0)),
        "avg_inference_time": np.mean(inference_times),
    }


def print_comparison(qwen2_results: Dict, qwen3_results: Dict):
    """打印对比结果"""
    print("\n" + "=" * 80)
    print("                    Qwen2.5-VL-7B vs Qwen3-VL-8B 对比结果")
    print("=" * 80)

    print(f"\n{'指标':<30} {'Qwen2.5-VL-7B':>18} {'Qwen3-VL-8B':>18} {'差异':>12}")
    print("-" * 80)

    metrics = [
        ("评估样本数", "num_samples", "", False),
        ("位置误差均值 (cm)", "pos_mean", ".2f", True),
        ("位置误差中位数 (cm)", "pos_median", ".2f", True),
        ("姿态误差均值 (度)", "ori_mean", ".2f", True),
        ("姿态误差中位数 (度)", "ori_median", ".2f", True),
        ("位置成功率-宽松 (%)", "pos_success_loose", ".1%", False),
        ("姿态成功率-宽松 (%)", "ori_success_loose", ".1%", False),
        ("综合成功率-宽松 (%)", "combined_success_loose", ".1%", False),
        ("位置成功率-严格 (%)", "pos_success_strict", ".1%", False),
        ("姿态成功率-严格 (%)", "ori_success_strict", ".1%", False),
        ("综合成功率-严格 (%)", "combined_success_strict", ".1%", False),
        ("平均推理时间 (s)", "avg_inference_time", ".3f", True),
    ]

    for name, key, fmt, lower_better in metrics:
        v2 = qwen2_results[key]
        v3 = qwen3_results[key]

        if fmt == "":
            v2_str, v3_str = str(v2), str(v3)
            diff_str = "-"
        elif fmt == ".1%":
            v2_str = f"{v2 * 100:.1f}%"
            v3_str = f"{v3 * 100:.1f}%"
            diff = (v3 - v2) * 100
            diff_str = f"{diff:+.1f}%" if diff != 0 else "0"
        else:
            v2_str = f"{v2:{fmt}}"
            v3_str = f"{v3:{fmt}}"
            diff = v3 - v2
            diff_str = f"{diff:+{fmt}}"

        print(f"{name:<30} {v2_str:>18} {v3_str:>18} {diff_str:>12}")

    print("=" * 80)

    # 结论
    print("\n结论:")
    pos_better = qwen3_results["pos_mean"] < qwen2_results["pos_mean"]
    ori_better = qwen3_results["ori_mean"] < qwen2_results["ori_mean"]
    success_better = qwen3_results["combined_success_strict"] > qwen2_results["combined_success_strict"]

    if pos_better and ori_better and success_better:
        print("  Qwen3-VL-8B 在所有关键指标上均优于 Qwen2.5-VL-7B")
    elif not pos_better and not ori_better and not success_better:
        print("  Qwen2.5-VL-7B 在所有关键指标上均优于 Qwen3-VL-8B")
    else:
        print("  两个模型各有优劣:")
        print(f"    - 位置精度: {'Qwen3' if pos_better else 'Qwen2.5'} 更优")
        print(f"    - 姿态精度: {'Qwen3' if ori_better else 'Qwen2.5'} 更优")
        print(f"    - 综合成功率: {'Qwen3' if success_better else 'Qwen2.5'} 更优")


def visualize_comparison(qwen2_results: Dict, qwen3_results: Dict, save_path: str):
    """生成对比可视化"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. 位置误差分布对比
    axes[0, 0].hist(qwen2_results["position_errors"], bins=30, alpha=0.6, label='Qwen2.5-VL-7B', color='blue')
    axes[0, 0].hist(qwen3_results["position_errors"], bins=30, alpha=0.6, label='Qwen3-VL-8B', color='orange')
    axes[0, 0].axvline(1.0, color='r', linestyle='--', label='Target: 1cm')
    axes[0, 0].set_xlabel('Position Error (cm)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Position Error Distribution')
    axes[0, 0].legend()

    # 2. 姿态误差分布对比
    axes[0, 1].hist(qwen2_results["orientation_errors"], bins=30, alpha=0.6, label='Qwen2.5-VL-7B', color='blue')
    axes[0, 1].hist(qwen3_results["orientation_errors"], bins=30, alpha=0.6, label='Qwen3-VL-8B', color='orange')
    axes[0, 1].axvline(8.0, color='r', linestyle='--', label='Target: 8 deg')
    axes[0, 1].set_xlabel('Orientation Error (degrees)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Orientation Error Distribution')
    axes[0, 1].legend()

    # 3. 误差均值对比柱状图
    labels = ['Position\n(cm)', 'Orientation\n(deg)']
    qwen2_vals = [qwen2_results["pos_mean"], qwen2_results["ori_mean"]]
    qwen3_vals = [qwen3_results["pos_mean"], qwen3_results["ori_mean"]]
    x = np.arange(len(labels))
    width = 0.35
    axes[0, 2].bar(x - width/2, qwen2_vals, width, label='Qwen2.5-VL-7B', color='blue')
    axes[0, 2].bar(x + width/2, qwen3_vals, width, label='Qwen3-VL-8B', color='orange')
    axes[0, 2].set_ylabel('Mean Error')
    axes[0, 2].set_title('Mean Error Comparison')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(labels)
    axes[0, 2].legend()

    # 4. 成功率对比 - 宽松标准
    labels = ['Position', 'Orientation', 'Combined']
    qwen2_loose = [qwen2_results["pos_success_loose"]*100, qwen2_results["ori_success_loose"]*100, qwen2_results["combined_success_loose"]*100]
    qwen3_loose = [qwen3_results["pos_success_loose"]*100, qwen3_results["ori_success_loose"]*100, qwen3_results["combined_success_loose"]*100]
    x = np.arange(len(labels))
    axes[1, 0].bar(x - width/2, qwen2_loose, width, label='Qwen2.5-VL-7B', color='blue')
    axes[1, 0].bar(x + width/2, qwen3_loose, width, label='Qwen3-VL-8B', color='orange')
    axes[1, 0].axhline(y=85, color='r', linestyle='--', label='Target: 85%')
    axes[1, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].set_title('Success Rate - Loose (2cm/15deg)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels)
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].legend()

    # 5. 成功率对比 - 严格标准
    qwen2_strict = [qwen2_results["pos_success_strict"]*100, qwen2_results["ori_success_strict"]*100, qwen2_results["combined_success_strict"]*100]
    qwen3_strict = [qwen3_results["pos_success_strict"]*100, qwen3_results["ori_success_strict"]*100, qwen3_results["combined_success_strict"]*100]
    axes[1, 1].bar(x - width/2, qwen2_strict, width, label='Qwen2.5-VL-7B', color='blue')
    axes[1, 1].bar(x + width/2, qwen3_strict, width, label='Qwen3-VL-8B', color='orange')
    axes[1, 1].axhline(y=85, color='r', linestyle='--', label='Target: 85%')
    axes[1, 1].set_ylabel('Success Rate (%)')
    axes[1, 1].set_title('Success Rate - Strict (1cm/8deg)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylim(0, 105)
    axes[1, 1].legend()

    # 6. 推理时间对比
    times = [qwen2_results["avg_inference_time"]*1000, qwen3_results["avg_inference_time"]*1000]
    bars = axes[1, 2].bar(['Qwen2.5-VL-7B', 'Qwen3-VL-8B'], times, color=['blue', 'orange'])
    axes[1, 2].set_ylabel('Inference Time (ms)')
    axes[1, 2].set_title('Average Inference Time')
    for bar, t in zip(bars, times):
        axes[1, 2].annotate(f'{t:.1f}ms', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"对比图表已保存: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL-7B vs Qwen3-VL-8B 对比实验")
    parser.add_argument("--qwen2_checkpoint", type=str, required=True, help="Qwen2.5 模型检查点")
    parser.add_argument("--qwen3_checkpoint", type=str, required=True, help="Qwen3 模型检查点")
    parser.add_argument("--data_root", type=str, required=True, help="测试数据集路径")
    parser.add_argument("--max_samples", type=int, default=None, help="最大评估样本数")
    parser.add_argument("--batch_size", type=int, default=1, help="批次大小")
    parser.add_argument("--output_dir", type=str, default="comparison_results", help="输出目录")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载测试数据
    print(f"\n加载测试数据: {args.data_root}")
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

    # 评估 Qwen2.5-VL-7B
    print("\n" + "=" * 60)
    print("评估 Qwen2.5-VL-7B 模型...")
    print("=" * 60)
    from model_v3 import Qwen3GraspModelV3
    qwen2_model = Qwen3GraspModelV3(device=device, freeze_vision=True, freeze_llm=True, use_lora=True)
    qwen2_model.load_checkpoint(args.qwen2_checkpoint)
    qwen2_results = evaluate_model(qwen2_model, test_loader, device, args.max_samples)
    del qwen2_model
    torch.cuda.empty_cache()

    # 评估 Qwen3-VL-8B
    print("\n" + "=" * 60)
    print("评估 Qwen3-VL-8B 模型...")
    print("=" * 60)
    from model_qwen3 import Qwen3GraspModel
    qwen3_model = Qwen3GraspModel(device=device, freeze_vision=True, freeze_llm=True, use_lora=True)
    qwen3_model.load_checkpoint(args.qwen3_checkpoint)
    qwen3_results = evaluate_model(qwen3_model, test_loader, device, args.max_samples)
    del qwen3_model
    torch.cuda.empty_cache()

    # 打印对比结果
    print_comparison(qwen2_results, qwen3_results)

    # 生成可视化
    viz_path = os.path.join(args.output_dir, "comparison_plots.png")
    visualize_comparison(qwen2_results, qwen3_results, viz_path)

    # 保存结果
    results_path = os.path.join(args.output_dir, "comparison_results.npz")
    np.savez(
        results_path,
        qwen2_position_errors=qwen2_results["position_errors"],
        qwen2_orientation_errors=qwen2_results["orientation_errors"],
        qwen3_position_errors=qwen3_results["position_errors"],
        qwen3_orientation_errors=qwen3_results["orientation_errors"],
        qwen2_pos_mean=qwen2_results["pos_mean"],
        qwen3_pos_mean=qwen3_results["pos_mean"],
        qwen2_ori_mean=qwen2_results["ori_mean"],
        qwen3_ori_mean=qwen3_results["ori_mean"],
        qwen2_combined_success_strict=qwen2_results["combined_success_strict"],
        qwen3_combined_success_strict=qwen3_results["combined_success_strict"],
    )
    print(f"对比结果已保存: {results_path}")


if __name__ == "__main__":
    main()

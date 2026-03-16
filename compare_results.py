"""
对比两个模型的评估结果（不需要加载模型）

直接读取 .npz 结果文件，生成对比报告和可视化
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_results(npz_path: str) -> dict:
    """加载 .npz 结果文件"""
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def print_comparison(qwen2_results: dict, qwen3_results: dict):
    """打印对比结果"""
    print("\n" + "=" * 80)
    print("                    Qwen2.5-VL-7B vs Qwen3-VL-8B 对比结果")
    print("=" * 80)

    # 计算统计量
    qwen2_pos = qwen2_results["position_errors"]
    qwen3_pos = qwen3_results["position_errors"]
    qwen2_ori = qwen2_results["orientation_errors"]
    qwen3_ori = qwen3_results["orientation_errors"]

    metrics = [
        ("评估样本数", len(qwen2_pos), len(qwen3_pos), "", False),
        ("位置误差均值 (cm)", np.mean(qwen2_pos), np.mean(qwen3_pos), ".2f", True),
        ("位置误差中位数 (cm)", np.median(qwen2_pos), np.median(qwen3_pos), ".2f", True),
        ("位置误差标准差 (cm)", np.std(qwen2_pos), np.std(qwen3_pos), ".2f", True),
        ("姿态误差均值 (度)", np.mean(qwen2_ori), np.mean(qwen3_ori), ".2f", True),
        ("姿态误差中位数 (度)", np.median(qwen2_ori), np.median(qwen3_ori), ".2f", True),
        ("姿态误差标准差 (度)", np.std(qwen2_ori), np.std(qwen3_ori), ".2f", True),
        ("位置成功率-宽松 (<2cm)", np.mean(qwen2_pos < 2.0), np.mean(qwen3_pos < 2.0), ".1%", False),
        ("姿态成功率-宽松 (<15°)", np.mean(qwen2_ori < 15.0), np.mean(qwen3_ori < 15.0), ".1%", False),
        ("综合成功率-宽松", np.mean((qwen2_pos < 2.0) & (qwen2_ori < 15.0)),
         np.mean((qwen3_pos < 2.0) & (qwen3_ori < 15.0)), ".1%", False),
        ("位置成功率-严格 (<1cm)", np.mean(qwen2_pos < 1.0), np.mean(qwen3_pos < 1.0), ".1%", False),
        ("姿态成功率-严格 (<8°)", np.mean(qwen2_ori < 8.0), np.mean(qwen3_ori < 8.0), ".1%", False),
        ("综合成功率-严格", np.mean((qwen2_pos < 1.0) & (qwen2_ori < 8.0)),
         np.mean((qwen3_pos < 1.0) & (qwen3_ori < 8.0)), ".1%", False),
    ]

    print(f"\n{'指标':<28} {'Qwen2.5-VL-7B':>16} {'Qwen3-VL-8B':>16} {'差异':>12}")
    print("-" * 80)

    for name, v2, v3, fmt, lower_better in metrics:
        if fmt == "":
            v2_str, v3_str = str(int(v2)), str(int(v3))
            diff_str = "-"
        elif fmt == ".1%":
            v2_str = f"{v2 * 100:.1f}%"
            v3_str = f"{v3 * 100:.1f}%"
            diff = (v3 - v2) * 100
            diff_str = f"{diff:+.1f}%"
        else:
            v2_str = f"{v2:{fmt}}"
            v3_str = f"{v3:{fmt}}"
            diff = v3 - v2
            diff_str = f"{diff:+{fmt}}"

        print(f"{name:<28} {v2_str:>16} {v3_str:>16} {diff_str:>12}")

    print("=" * 80)

    # 结论
    print("\n结论:")
    pos_better = np.mean(qwen3_pos) < np.mean(qwen2_pos)
    ori_better = np.mean(qwen3_ori) < np.mean(qwen2_ori)
    success_strict_2 = np.mean((qwen2_pos < 1.0) & (qwen2_ori < 8.0))
    success_strict_3 = np.mean((qwen3_pos < 1.0) & (qwen3_ori < 8.0))
    success_better = success_strict_3 > success_strict_2

    if pos_better and ori_better and success_better:
        print("  Qwen3-VL-8B 在所有关键指标上均优于 Qwen2.5-VL-7B")
    elif not pos_better and not ori_better and not success_better:
        print("  Qwen2.5-VL-7B 在所有关键指标上均优于 Qwen3-VL-8B")
    else:
        print("  两个模型各有优劣:")
        print(f"    - 位置精度: {'Qwen3' if pos_better else 'Qwen2.5'} 更优 ({np.mean(qwen3_pos):.2f} vs {np.mean(qwen2_pos):.2f} cm)")
        print(f"    - 姿态精度: {'Qwen3' if ori_better else 'Qwen2.5'} 更优 ({np.mean(qwen3_ori):.2f} vs {np.mean(qwen2_ori):.2f} 度)")
        print(f"    - 综合成功率(严格): {'Qwen3' if success_better else 'Qwen2.5'} 更优 ({success_strict_3*100:.1f}% vs {success_strict_2*100:.1f}%)")


def visualize_comparison(qwen2_results: dict, qwen3_results: dict, save_path: str):
    """生成对比可视化"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    qwen2_pos = qwen2_results["position_errors"]
    qwen3_pos = qwen3_results["position_errors"]
    qwen2_ori = qwen2_results["orientation_errors"]
    qwen3_ori = qwen3_results["orientation_errors"]

    # 1. 位置误差分布对比
    axes[0, 0].hist(qwen2_pos, bins=30, alpha=0.6, label=f'Qwen2.5 (mean={np.mean(qwen2_pos):.2f})', color='blue')
    axes[0, 0].hist(qwen3_pos, bins=30, alpha=0.6, label=f'Qwen3 (mean={np.mean(qwen3_pos):.2f})', color='orange')
    axes[0, 0].axvline(1.0, color='r', linestyle='--', linewidth=2, label='Target: 1cm')
    axes[0, 0].set_xlabel('Position Error (cm)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Position Error Distribution')
    axes[0, 0].legend()

    # 2. 姿态误差分布对比
    axes[0, 1].hist(qwen2_ori, bins=30, alpha=0.6, label=f'Qwen2.5 (mean={np.mean(qwen2_ori):.2f})', color='blue')
    axes[0, 1].hist(qwen3_ori, bins=30, alpha=0.6, label=f'Qwen3 (mean={np.mean(qwen3_ori):.2f})', color='orange')
    axes[0, 1].axvline(8.0, color='r', linestyle='--', linewidth=2, label='Target: 8°')
    axes[0, 1].set_xlabel('Orientation Error (degrees)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Orientation Error Distribution')
    axes[0, 1].legend()

    # 3. 误差均值对比柱状图
    labels = ['Position (cm)', 'Orientation (°)']
    qwen2_vals = [np.mean(qwen2_pos), np.mean(qwen2_ori)]
    qwen3_vals = [np.mean(qwen3_pos), np.mean(qwen3_ori)]
    x = np.arange(len(labels))
    width = 0.35
    bars1 = axes[0, 2].bar(x - width/2, qwen2_vals, width, label='Qwen2.5-VL-7B', color='blue')
    bars2 = axes[0, 2].bar(x + width/2, qwen3_vals, width, label='Qwen3-VL-8B', color='orange')
    axes[0, 2].set_ylabel('Mean Error')
    axes[0, 2].set_title('Mean Error Comparison')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(labels)
    axes[0, 2].legend()
    for bar, val in zip(bars1, qwen2_vals):
        axes[0, 2].annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)
    for bar, val in zip(bars2, qwen3_vals):
        axes[0, 2].annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    # 4. 成功率对比 - 宽松标准
    labels = ['Position', 'Orientation', 'Combined']
    qwen2_loose = [np.mean(qwen2_pos < 2.0)*100, np.mean(qwen2_ori < 15.0)*100,
                   np.mean((qwen2_pos < 2.0) & (qwen2_ori < 15.0))*100]
    qwen3_loose = [np.mean(qwen3_pos < 2.0)*100, np.mean(qwen3_ori < 15.0)*100,
                   np.mean((qwen3_pos < 2.0) & (qwen3_ori < 15.0))*100]
    x = np.arange(len(labels))
    axes[1, 0].bar(x - width/2, qwen2_loose, width, label='Qwen2.5-VL-7B', color='blue')
    axes[1, 0].bar(x + width/2, qwen3_loose, width, label='Qwen3-VL-8B', color='orange')
    axes[1, 0].axhline(y=85, color='r', linestyle='--', linewidth=2, label='Target: 85%')
    axes[1, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].set_title('Success Rate - Loose (2cm/15°)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels)
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].legend()

    # 5. 成功率对比 - 严格标准
    qwen2_strict = [np.mean(qwen2_pos < 1.0)*100, np.mean(qwen2_ori < 8.0)*100,
                    np.mean((qwen2_pos < 1.0) & (qwen2_ori < 8.0))*100]
    qwen3_strict = [np.mean(qwen3_pos < 1.0)*100, np.mean(qwen3_ori < 8.0)*100,
                    np.mean((qwen3_pos < 1.0) & (qwen3_ori < 8.0))*100]
    axes[1, 1].bar(x - width/2, qwen2_strict, width, label='Qwen2.5-VL-7B', color='blue')
    axes[1, 1].bar(x + width/2, qwen3_strict, width, label='Qwen3-VL-8B', color='orange')
    axes[1, 1].axhline(y=85, color='r', linestyle='--', linewidth=2, label='Target: 85%')
    axes[1, 1].set_ylabel('Success Rate (%)')
    axes[1, 1].set_title('Success Rate - Strict (1cm/8°)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylim(0, 105)
    axes[1, 1].legend()

    # 6. 箱线图对比
    box_data = [qwen2_pos, qwen3_pos, qwen2_ori, qwen3_ori]
    box_labels = ['Qwen2.5\nPos', 'Qwen3\nPos', 'Qwen2.5\nOri', 'Qwen3\nOri']
    bp = axes[1, 2].boxplot(box_data, labels=box_labels, patch_artist=True)
    colors = ['blue', 'orange', 'blue', 'orange']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[1, 2].set_ylabel('Error')
    axes[1, 2].set_title('Error Distribution (Box Plot)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"对比图表已保存: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="对比两个模型的评估结果（不需要加载模型）")
    parser.add_argument("--qwen2_results", type=str, required=True, help="Qwen2.5 评估结果 .npz 文件")
    parser.add_argument("--qwen3_results", type=str, required=True, help="Qwen3 评估结果 .npz 文件")
    parser.add_argument("--output_dir", type=str, default="comparison_results", help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"加载 Qwen2.5 结果: {args.qwen2_results}")
    qwen2_results = load_results(args.qwen2_results)

    print(f"加载 Qwen3 结果: {args.qwen3_results}")
    qwen3_results = load_results(args.qwen3_results)

    # 打印对比
    print_comparison(qwen2_results, qwen3_results)

    # 生成可视化
    viz_path = os.path.join(args.output_dir, "comparison_plots.png")
    visualize_comparison(qwen2_results, qwen3_results, viz_path)

    print(f"\n对比完成！结果保存在: {args.output_dir}")


if __name__ == "__main__":
    main()

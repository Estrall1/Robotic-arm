"""
抓取方案分析与可视化工具

功能:
1. 真实抓取 vs 预测抓取对比可视化
2. 抓取方案可行性分析（利用 VLM 推理）

用法:
    # 对比可视化
    python grasp_analysis.py compare --pred_file predictions.json --gt_file ground_truth.json

    # 方案可行性分析
    python grasp_analysis.py analyze --image test.png --target_pos "0.15,0.02,0.45" --target_ori "0.707,0,0.707,0"
"""

import os
import sys
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


# ============================================================
# 1. 真实 vs 预测对比可视化
# ============================================================

class GraspComparison:
    """真实抓取与预测抓取对比分析"""

    # 阈值定义
    THRESHOLDS = {
        "position_strict": 1.0,    # 严格: < 1cm
        "position_loose": 2.0,     # 宽松: < 2cm
        "orientation_strict": 8.0,  # 严格: < 8°
        "orientation_loose": 15.0,  # 宽松: < 15°
    }

    def __init__(self, predictions: List[Dict], ground_truths: List[Dict]):
        """
        Args:
            predictions: [{"position": [x,y,z], "orientation": [w,x,y,z], "width": w, "quality": q}, ...]
            ground_truths: [{"position": [x,y,z], "orientation": [w,x,y,z], "width": w}, ...]
        """
        self.predictions = predictions
        self.ground_truths = ground_truths
        self.metrics = self._compute_metrics()

    def _compute_metrics(self) -> Dict:
        """计算所有指标"""
        pos_errors = []
        ori_errors = []
        width_errors = []

        for pred, gt in zip(self.predictions, self.ground_truths):
            # 位置误差 (cm)
            pred_pos = np.array(pred["position"])
            gt_pos = np.array(gt["position"])
            pos_error = np.linalg.norm(pred_pos - gt_pos) * 100
            pos_errors.append(pos_error)

            # 姿态误差 (度)
            pred_ori = np.array(pred["orientation"])
            gt_ori = np.array(gt["orientation"])
            pred_ori = pred_ori / (np.linalg.norm(pred_ori) + 1e-8)
            gt_ori = gt_ori / (np.linalg.norm(gt_ori) + 1e-8)
            dot = np.abs(np.dot(pred_ori, gt_ori))
            dot = np.clip(dot, -1.0, 1.0)
            ori_error = 2 * np.arccos(dot) * 180 / np.pi
            ori_error = min(ori_error, 360 - ori_error)
            ori_errors.append(ori_error)

            # 宽度误差 (cm)
            width_error = abs(pred.get("width", 0.08) - gt.get("width", 0.08)) * 100
            width_errors.append(width_error)

        pos_errors = np.array(pos_errors)
        ori_errors = np.array(ori_errors)

        return {
            "position_errors": pos_errors,
            "orientation_errors": ori_errors,
            "width_errors": np.array(width_errors),
            "mean_position_error": pos_errors.mean(),
            "mean_orientation_error": ori_errors.mean(),
            "std_position_error": pos_errors.std(),
            "std_orientation_error": ori_errors.std(),
            "success_rate_strict": ((pos_errors < self.THRESHOLDS["position_strict"]) &
                                    (ori_errors < self.THRESHOLDS["orientation_strict"])).mean(),
            "success_rate_loose": ((pos_errors < self.THRESHOLDS["position_loose"]) &
                                   (ori_errors < self.THRESHOLDS["orientation_loose"])).mean(),
        }

    def visualize(self, output_path: str = "comparison_result.png"):
        """生成对比可视化图"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        pos_errors = self.metrics["position_errors"]
        ori_errors = self.metrics["orientation_errors"]

        # 1. 位置误差分布
        ax = axes[0, 0]
        ax.hist(pos_errors, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(self.THRESHOLDS["position_strict"], color='red', linestyle='--',
                   label=f'严格阈值 ({self.THRESHOLDS["position_strict"]}cm)')
        ax.axvline(self.THRESHOLDS["position_loose"], color='orange', linestyle='--',
                   label=f'宽松阈值 ({self.THRESHOLDS["position_loose"]}cm)')
        ax.axvline(pos_errors.mean(), color='green', linestyle='-',
                   label=f'平均值 ({pos_errors.mean():.2f}cm)')
        ax.set_xlabel('位置误差 (cm)')
        ax.set_ylabel('样本数')
        ax.set_title('位置误差分布')
        ax.legend()

        # 2. 姿态误差分布
        ax = axes[0, 1]
        ax.hist(ori_errors, bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax.axvline(self.THRESHOLDS["orientation_strict"], color='red', linestyle='--',
                   label=f'严格阈值 ({self.THRESHOLDS["orientation_strict"]}°)')
        ax.axvline(self.THRESHOLDS["orientation_loose"], color='orange', linestyle='--',
                   label=f'宽松阈值 ({self.THRESHOLDS["orientation_loose"]}°)')
        ax.axvline(ori_errors.mean(), color='green', linestyle='-',
                   label=f'平均值 ({ori_errors.mean():.2f}°)')
        ax.set_xlabel('姿态误差 (°)')
        ax.set_ylabel('样本数')
        ax.set_title('姿态误差分布')
        ax.legend()

        # 3. 位置-姿态联合分布
        ax = axes[0, 2]
        scatter = ax.scatter(pos_errors, ori_errors, c=pos_errors + ori_errors,
                            cmap='RdYlGn_r', alpha=0.6, s=20)
        ax.axvline(self.THRESHOLDS["position_strict"], color='red', linestyle='--', alpha=0.5)
        ax.axhline(self.THRESHOLDS["orientation_strict"], color='red', linestyle='--', alpha=0.5)
        ax.fill_between([0, self.THRESHOLDS["position_strict"]], 0, self.THRESHOLDS["orientation_strict"],
                        color='green', alpha=0.1, label='严格成功区域')
        ax.set_xlabel('位置误差 (cm)')
        ax.set_ylabel('姿态误差 (°)')
        ax.set_title('位置-姿态联合分布')
        ax.legend()
        plt.colorbar(scatter, ax=ax, label='总误差')

        # 4. 累积分布函数 (CDF) - 位置
        ax = axes[1, 0]
        sorted_pos = np.sort(pos_errors)
        cdf = np.arange(1, len(sorted_pos) + 1) / len(sorted_pos)
        ax.plot(sorted_pos, cdf * 100, 'b-', linewidth=2)
        ax.axvline(self.THRESHOLDS["position_strict"], color='red', linestyle='--')
        ax.axhline((pos_errors < self.THRESHOLDS["position_strict"]).mean() * 100,
                   color='red', linestyle=':', alpha=0.5)
        ax.set_xlabel('位置误差 (cm)')
        ax.set_ylabel('累积百分比 (%)')
        ax.set_title('位置误差累积分布')
        ax.grid(True, alpha=0.3)

        # 5. 累积分布函数 (CDF) - 姿态
        ax = axes[1, 1]
        sorted_ori = np.sort(ori_errors)
        cdf = np.arange(1, len(sorted_ori) + 1) / len(sorted_ori)
        ax.plot(sorted_ori, cdf * 100, 'r-', linewidth=2)
        ax.axvline(self.THRESHOLDS["orientation_strict"], color='red', linestyle='--')
        ax.axhline((ori_errors < self.THRESHOLDS["orientation_strict"]).mean() * 100,
                   color='red', linestyle=':', alpha=0.5)
        ax.set_xlabel('姿态误差 (°)')
        ax.set_ylabel('累积百分比 (%)')
        ax.set_title('姿态误差累积分布')
        ax.grid(True, alpha=0.3)

        # 6. 成功率统计
        ax = axes[1, 2]
        categories = ['位置<1cm', '位置<2cm', '姿态<8°', '姿态<15°', '严格成功', '宽松成功']
        values = [
            (pos_errors < 1.0).mean() * 100,
            (pos_errors < 2.0).mean() * 100,
            (ori_errors < 8.0).mean() * 100,
            (ori_errors < 15.0).mean() * 100,
            self.metrics["success_rate_strict"] * 100,
            self.metrics["success_rate_loose"] * 100,
        ]
        colors = ['steelblue', 'lightblue', 'coral', 'lightsalmon', 'green', 'lightgreen']
        bars = ax.bar(categories, values, color=colors, edgecolor='black')
        ax.set_ylabel('百分比 (%)')
        ax.set_title('成功率统计')
        ax.set_ylim(0, 105)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        plt.xticks(rotation=30, ha='right')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"对比可视化已保存: {output_path}")
        plt.show()

        return self.metrics

    def print_report(self):
        """打印详细报告"""
        print("\n" + "=" * 60)
        print("           抓取预测 vs 真实标签 对比报告")
        print("=" * 60)
        print(f"\n样本数量: {len(self.predictions)}")
        print("\n【位置误差】")
        print(f"  平均值: {self.metrics['mean_position_error']:.2f} cm")
        print(f"  标准差: {self.metrics['std_position_error']:.2f} cm")
        print(f"  < 1cm 占比: {(self.metrics['position_errors'] < 1.0).mean()*100:.1f}%")
        print(f"  < 2cm 占比: {(self.metrics['position_errors'] < 2.0).mean()*100:.1f}%")
        print("\n【姿态误差】")
        print(f"  平均值: {self.metrics['mean_orientation_error']:.2f}°")
        print(f"  标准差: {self.metrics['std_orientation_error']:.2f}°")
        print(f"  < 8° 占比: {(self.metrics['orientation_errors'] < 8.0).mean()*100:.1f}%")
        print(f"  < 15° 占比: {(self.metrics['orientation_errors'] < 15.0).mean()*100:.1f}%")
        print("\n【综合成功率】")
        print(f"  严格 (位置<1cm & 姿态<8°): {self.metrics['success_rate_strict']*100:.1f}%")
        print(f"  宽松 (位置<2cm & 姿态<15°): {self.metrics['success_rate_loose']*100:.1f}%")
        print("=" * 60)


# ============================================================
# 2. 抓取方案可行性分析
# ============================================================

class GraspFeasibilityAnalyzer:
    """抓取方案可行性分析器 - 利用 VLM 推理"""

    ANALYSIS_PROMPT = """你是一个机械臂抓取专家。请分析以下抓取方案的可行性。

【场景描述】
图像中显示了需要抓取的物体。

【用户提出的抓取方案】
- 目标位置: ({pos_x:.3f}, {pos_y:.3f}, {pos_z:.3f}) 米
- 目标姿态: 四元数 ({ori_w:.3f}, {ori_x:.3f}, {ori_y:.3f}, {ori_z:.3f})
- 夹爪宽度: {width:.1f} cm

请从以下方面分析：

1. **可行性评估** (0-100分)
   - 位置是否合理？
   - 姿态是否适合抓取？
   - 是否存在碰撞风险？

2. **风险分析**
   - 列出可能的风险点

3. **改进建议**
   - 如果方案不可行，给出改进建议

4. **推荐方案**
   - 给出你认为最优的抓取位姿
   - 格式: 位置(x,y,z), 姿态(w,x,y,z), 宽度(cm)

请用中文回答，格式清晰。
"""

    def __init__(self, model=None):
        """
        Args:
            model: VLM 模型实例 (Qwen3GraspModel 或 Qwen3GraspModelV3)
        """
        self.model = model

    def analyze(self, image_path: str, target_position: List[float],
                target_orientation: List[float], target_width: float = 0.08) -> Dict:
        """
        分析抓取方案可行性

        Args:
            image_path: RGB 图像路径
            target_position: 目标位置 [x, y, z] 米
            target_orientation: 目标姿态 [w, x, y, z] 四元数
            target_width: 夹爪宽度 (米)

        Returns:
            分析结果字典
        """
        from PIL import Image

        # 加载图像
        rgb_img = Image.open(image_path).convert("RGB")

        # 构建分析 prompt
        prompt = self.ANALYSIS_PROMPT.format(
            pos_x=target_position[0],
            pos_y=target_position[1],
            pos_z=target_position[2],
            ori_w=target_orientation[0],
            ori_x=target_orientation[1],
            ori_y=target_orientation[2],
            ori_z=target_orientation[3],
            width=target_width * 100,
        )

        result = {
            "input": {
                "image": image_path,
                "target_position": target_position,
                "target_orientation": target_orientation,
                "target_width": target_width,
            },
            "analysis": None,
            "model_prediction": None,
        }

        # 如果有模型，进行推理
        if self.model is not None:
            import torch

            # 准备输入
            rgb_np = np.array(rgb_img.resize((640, 480)))
            rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float() / 255.0
            rgb_tensor = rgb_tensor.unsqueeze(0)

            # 生成模拟深度图
            depth = np.ones((480, 640), dtype=np.float32) * 0.5
            depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)

            device = next(self.model.parameters()).device
            rgb_tensor = rgb_tensor.to(device)
            depth_tensor = depth_tensor.to(device)

            # 模型预测
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(rgb_tensor, depth_tensor)

            pred_pos = outputs["position_pred"][0].cpu().numpy()
            pred_ori = outputs["orientation_pred"][0].cpu().numpy()
            pred_width = outputs["width_pred"][0].cpu().numpy().item()
            pred_quality = torch.sigmoid(outputs["quality_pred"][0]).cpu().numpy().item()

            # 反归一化
            pos_mean = np.array([0.0, 0.0, 0.5])
            pos_std = np.array([0.3, 0.3, 0.3])
            pred_pos_real = pred_pos * pos_std + pos_mean

            result["model_prediction"] = {
                "position": pred_pos_real.tolist(),
                "orientation": pred_ori.tolist(),
                "width": pred_width,
                "quality": pred_quality,
            }

            # 计算与用户方案的差异
            pos_diff = np.linalg.norm(np.array(target_position) - pred_pos_real) * 100
            ori_diff = self._quaternion_angle_diff(target_orientation, pred_ori)

            result["comparison"] = {
                "position_difference_cm": pos_diff,
                "orientation_difference_deg": ori_diff,
            }

            # 简单可行性评估
            feasibility_score = 100
            risks = []
            suggestions = []

            if pos_diff > 5:
                feasibility_score -= 30
                risks.append(f"位置偏差较大 ({pos_diff:.1f}cm)")
                suggestions.append("建议调整位置到模型推荐位置")

            if ori_diff > 30:
                feasibility_score -= 30
                risks.append(f"姿态偏差较大 ({ori_diff:.1f}°)")
                suggestions.append("建议调整姿态到模型推荐姿态")

            if pred_quality < 0.5:
                feasibility_score -= 20
                risks.append(f"模型预测抓取质量较低 ({pred_quality:.0%})")

            result["analysis"] = {
                "feasibility_score": max(0, feasibility_score),
                "risks": risks,
                "suggestions": suggestions,
                "recommendation": "可行" if feasibility_score >= 60 else "需要调整",
            }

        else:
            # 无模型时的简单分析
            result["analysis"] = {
                "feasibility_score": None,
                "risks": ["无法进行详细分析（未加载模型）"],
                "suggestions": ["请加载模型以获取详细分析"],
                "recommendation": "未知",
            }

        return result

    def _quaternion_angle_diff(self, q1: List[float], q2: np.ndarray) -> float:
        """计算两个四元数之间的角度差（度）"""
        q1 = np.array(q1)
        q1 = q1 / (np.linalg.norm(q1) + 1e-8)
        q2 = q2 / (np.linalg.norm(q2) + 1e-8)
        dot = np.abs(np.dot(q1, q2))
        dot = np.clip(dot, -1.0, 1.0)
        angle = 2 * np.arccos(dot) * 180 / np.pi
        return min(angle, 360 - angle)

    def print_analysis(self, result: Dict):
        """打印分析结果"""
        print("\n" + "=" * 60)
        print("           抓取方案可行性分析报告")
        print("=" * 60)

        print("\n【用户输入方案】")
        inp = result["input"]
        print(f"  位置: ({inp['target_position'][0]:.3f}, {inp['target_position'][1]:.3f}, {inp['target_position'][2]:.3f}) m")
        print(f"  姿态: ({inp['target_orientation'][0]:.3f}, {inp['target_orientation'][1]:.3f}, {inp['target_orientation'][2]:.3f}, {inp['target_orientation'][3]:.3f})")
        print(f"  宽度: {inp['target_width']*100:.1f} cm")

        if result["model_prediction"]:
            print("\n【模型推荐方案】")
            pred = result["model_prediction"]
            print(f"  位置: ({pred['position'][0]:.3f}, {pred['position'][1]:.3f}, {pred['position'][2]:.3f}) m")
            print(f"  姿态: ({pred['orientation'][0]:.3f}, {pred['orientation'][1]:.3f}, {pred['orientation'][2]:.3f}, {pred['orientation'][3]:.3f})")
            print(f"  宽度: {pred['width']*100:.1f} cm")
            print(f"  质量: {pred['quality']:.0%}")

        if result.get("comparison"):
            print("\n【方案对比】")
            comp = result["comparison"]
            print(f"  位置差异: {comp['position_difference_cm']:.2f} cm")
            print(f"  姿态差异: {comp['orientation_difference_deg']:.1f}°")

        if result["analysis"]:
            print("\n【可行性分析】")
            analysis = result["analysis"]
            if analysis["feasibility_score"] is not None:
                print(f"  可行性评分: {analysis['feasibility_score']}/100")
            print(f"  结论: {analysis['recommendation']}")

            if analysis["risks"]:
                print("\n  风险点:")
                for risk in analysis["risks"]:
                    print(f"    - {risk}")

            if analysis["suggestions"]:
                print("\n  建议:")
                for sug in analysis["suggestions"]:
                    print(f"    - {sug}")

        print("\n" + "=" * 60)


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="抓取方案分析工具")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # 对比可视化命令
    compare_parser = subparsers.add_parser("compare", help="真实vs预测对比可视化")
    compare_parser.add_argument("--pred_file", type=str, required=True, help="预测结果 JSON 文件")
    compare_parser.add_argument("--gt_file", type=str, required=True, help="真实标签 JSON 文件")
    compare_parser.add_argument("--output", type=str, default="comparison_result.png", help="输出图像路径")

    # 可行性分析命令
    analyze_parser = subparsers.add_parser("analyze", help="抓取方案可行性分析")
    analyze_parser.add_argument("--image", type=str, required=True, help="输入图像路径")
    analyze_parser.add_argument("--target_pos", type=str, required=True, help="目标位置 x,y,z")
    analyze_parser.add_argument("--target_ori", type=str, default="0.707,0,0.707,0", help="目标姿态 w,x,y,z")
    analyze_parser.add_argument("--width", type=float, default=0.08, help="夹爪宽度 (米)")
    analyze_parser.add_argument("--checkpoint", type=str, default=None, help="模型权重路径")
    analyze_parser.add_argument("--model_type", type=str, default="qwen3", choices=["qwen3", "qwen2.5"])

    args = parser.parse_args()

    if args.command == "compare":
        # 加载数据
        with open(args.pred_file, 'r') as f:
            predictions = json.load(f)
        with open(args.gt_file, 'r') as f:
            ground_truths = json.load(f)

        # 对比分析
        comparison = GraspComparison(predictions, ground_truths)
        comparison.print_report()
        comparison.visualize(args.output)

    elif args.command == "analyze":
        # 解析目标位姿
        target_pos = [float(x) for x in args.target_pos.split(",")]
        target_ori = [float(x) for x in args.target_ori.split(",")]

        # 加载模型（可选）
        model = None
        if args.checkpoint and os.path.exists(args.checkpoint):
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if args.model_type == "qwen3":
                from model_qwen3 import Qwen3GraspModel
                model = Qwen3GraspModel(device=device, use_lora=True)
            else:
                from model_v3 import Qwen3GraspModelV3
                model = Qwen3GraspModelV3(device=device, use_lora=True)

            model.load_checkpoint(args.checkpoint)
            print(f"已加载模型: {args.checkpoint}")

        # 分析
        analyzer = GraspFeasibilityAnalyzer(model)
        result = analyzer.analyze(args.image, target_pos, target_ori, args.width)
        analyzer.print_analysis(result)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

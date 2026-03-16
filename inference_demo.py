"""
抓取位姿预测可视化演示脚本

用法:
    # 使用测试数据集（推荐）
    python inference_demo.py --data_root /media/pc-427/suyixuan2T/Grasp_Planning/graspnet/data --checkpoint checkpoints_v3_multi/best_model/model.pth --model_type qwen2.5

    # 使用单张图片
    python inference_demo.py --image test.png --checkpoint checkpoints_v3_multi/best_model/model.pth --model_type qwen2.5

    # 演示模式（无需模型）
    python inference_demo.py --image test.png
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def load_image(image_path: str, size=(480, 640)):
    """加载并预处理图像"""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size[1], size[0]), Image.BILINEAR)
    return img


def load_depth(depth_path: str, size=(480, 640), scale=1000.0):
    """加载深度图"""
    if depth_path and os.path.exists(depth_path):
        depth = np.array(Image.open(depth_path))
        depth = cv2.resize(depth, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
        depth = depth.astype(np.float32) / scale
    else:
        # 生成模拟深度图
        depth = np.ones(size, dtype=np.float32) * 0.5
        depth += np.random.normal(0, 0.05, size).astype(np.float32)
        depth = np.clip(depth, 0.1, 2.0)
    return depth


def load_sample_from_dataset(data_root: str, camera: str = "kinect", sample_idx: int = None):
    """从数据集加载一个样本"""
    import glob

    scene_dirs = sorted(glob.glob(os.path.join(data_root, "scene_*")))
    if not scene_dirs:
        raise ValueError(f"未找到场景目录: {data_root}")

    # 收集所有样本
    all_samples = []
    for scene_dir in scene_dirs:
        rgb_dir = os.path.join(scene_dir, camera, "rgb")
        if not os.path.exists(rgb_dir):
            continue

        rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        for rgb_path in rgb_files:
            frame_id = os.path.splitext(os.path.basename(rgb_path))[0]
            depth_path = os.path.join(scene_dir, camera, "depth", f"{frame_id}.png")
            if os.path.exists(depth_path):
                all_samples.append({
                    "rgb_path": rgb_path,
                    "depth_path": depth_path,
                    "scene": os.path.basename(scene_dir),
                    "frame": frame_id,
                })

    if not all_samples:
        raise ValueError(f"未找到有效样本: {data_root}")

    # 选择样本
    if sample_idx is None:
        sample_idx = random.randint(0, len(all_samples) - 1)
    else:
        sample_idx = sample_idx % len(all_samples)

    sample = all_samples[sample_idx]
    print(f"加载样本: {sample['scene']}/{sample['frame']} (共 {len(all_samples)} 个样本)")

    rgb_img = load_image(sample["rgb_path"])
    depth = load_depth(sample["depth_path"])

    return rgb_img, depth, sample


def quaternion_to_rotation_matrix(q):
    """四元数转旋转矩阵 (w, x, y, z)"""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])


def quaternion_to_euler(q):
    """四元数转欧拉角 (roll, pitch, yaw) 度"""
    w, x, y, z = q

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def draw_grasp_pose(img, position, orientation, width, quality, intrinsic=None):
    """在图像上绘制抓取位姿"""
    img_draw = np.array(img).copy()
    h, w = img_draw.shape[:2]

    # 默认相机内参 (假设)
    if intrinsic is None:
        fx, fy = 600, 600
        cx, cy = w / 2, h / 2
    else:
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    # 反归一化位置 (假设训练时的归一化参数)
    pos_mean = np.array([0.0, 0.0, 0.5])
    pos_std = np.array([0.3, 0.3, 0.3])
    pos_3d = position * pos_std + pos_mean

    # 3D 到 2D 投影
    if pos_3d[2] > 0:
        u = int(fx * pos_3d[0] / pos_3d[2] + cx)
        v = int(fy * pos_3d[1] / pos_3d[2] + cy)
    else:
        u, v = w // 2, h // 2

    # 限制在图像范围内
    u = np.clip(u, 50, w - 50)
    v = np.clip(v, 50, h - 50)

    # 绘制抓取中心点
    cv2.circle(img_draw, (u, v), 8, (0, 255, 0), -1)
    cv2.circle(img_draw, (u, v), 12, (0, 255, 0), 2)

    # 根据姿态绘制夹爪方向
    R = quaternion_to_rotation_matrix(orientation)
    gripper_length = 60  # 像素
    gripper_width_px = int(width * 500)  # 宽度映射到像素

    # 夹爪方向 (沿 x 轴)
    direction = R[:2, 0] * gripper_length

    # 绘制夹爪
    p1 = (int(u - direction[0]), int(v - direction[1]))
    p2 = (int(u + direction[0]), int(v + direction[1]))

    # 夹爪线
    cv2.line(img_draw, p1, p2, (255, 0, 0), 3)

    # 夹爪端点
    cv2.circle(img_draw, p1, 6, (255, 0, 0), -1)
    cv2.circle(img_draw, p2, 6, (255, 0, 0), -1)

    # 绘制抓取方向箭头 (z 轴)
    z_dir = R[:2, 2] * 40
    arrow_end = (int(u + z_dir[0]), int(v + z_dir[1]))
    cv2.arrowedLine(img_draw, (u, v), arrow_end, (0, 0, 255), 2, tipLength=0.3)

    # 质量分数颜色
    quality_color = (0, int(255 * quality), int(255 * (1 - quality)))
    cv2.rectangle(img_draw, (u - 30, v - 50), (u + 30, v - 35), quality_color, -1)
    cv2.putText(img_draw, f"{quality:.0%}", (u - 25, v - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return img_draw


def visualize_results(rgb_img, depth, position, orientation, width, quality, output_path=None):
    """可视化结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. 原始 RGB 图像 + 抓取位姿
    img_with_grasp = draw_grasp_pose(rgb_img, position, orientation, width, quality)
    axes[0].imshow(img_with_grasp)
    axes[0].set_title("抓取位姿可视化", fontsize=12)
    axes[0].axis('off')

    # 2. 深度图热力图
    depth_vis = axes[1].imshow(depth, cmap='jet')
    axes[1].set_title("深度图", fontsize=12)
    axes[1].axis('off')
    plt.colorbar(depth_vis, ax=axes[1], fraction=0.046, pad=0.04, label='深度 (m)')

    # 3. 抓取参数信息
    axes[2].axis('off')

    # 反归一化位置
    pos_mean = np.array([0.0, 0.0, 0.5])
    pos_std = np.array([0.3, 0.3, 0.3])
    pos_real = position * pos_std + pos_mean

    # 欧拉角
    roll, pitch, yaw = quaternion_to_euler(orientation)

    info_text = f"""
    ═══════════════════════════════
           抓取预测结果
    ═══════════════════════════════

    【位置 (米)】
      X: {pos_real[0]:.4f}
      Y: {pos_real[1]:.4f}
      Z: {pos_real[2]:.4f}

    【姿态 (四元数)】
      W: {orientation[0]:.4f}
      X: {orientation[1]:.4f}
      Y: {orientation[2]:.4f}
      Z: {orientation[3]:.4f}

    【姿态 (欧拉角)】
      Roll:  {roll:.1f}°
      Pitch: {pitch:.1f}°
      Yaw:   {yaw:.1f}°

    【夹爪宽度】
      {width * 100:.1f} cm

    【抓取质量】
      {quality:.1%}

    ═══════════════════════════════
    """

    axes[2].text(0.1, 0.95, info_text, transform=axes[2].transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[2].set_title("抓取参数", fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"结果已保存到: {output_path}")

    plt.show()


def run_inference(model, rgb_img, depth, device="cuda", model_type="v1", instruction="预测机械臂最优抓取位置和姿态"):
    """运行推理"""
    model.eval()

    # 转换为张量
    rgb_np = np.array(rgb_img)
    rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float() / 255.0
    rgb_tensor = rgb_tensor.unsqueeze(0).to(device)

    depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        outputs = model(rgb_tensor, depth_tensor, instruction=instruction)

    # 根据模型类型提取结果
    if model_type in ["v3", "qwen2.5"]:
        # V3 模型：分开的输出
        position = outputs["position_pred"][0].cpu().numpy()
        orientation = outputs["orientation_pred"][0].cpu().numpy()
        width = outputs["width_pred"][0].cpu().numpy().item()
        quality = torch.sigmoid(outputs["quality_pred"][0]).cpu().numpy().item()
    else:
        # V1 模型：合并的 grasp_pred 输出
        grasp_pred = outputs["grasp_pred"][0].cpu().numpy()
        position = grasp_pred[:3]
        orientation = grasp_pred[3:7]
        # 归一化四元数
        orientation = orientation / (np.linalg.norm(orientation) + 1e-8)
        width = grasp_pred[7]
        quality = torch.sigmoid(outputs["quality_pred"][0]).cpu().numpy().item()

    return position, orientation, width, quality


def main():
    parser = argparse.ArgumentParser(description="抓取位姿预测可视化演示")
    parser.add_argument("--image", type=str, default=None, help="输入 RGB 图像路径")
    parser.add_argument("--depth", type=str, default=None, help="输入深度图路径 (可选)")
    parser.add_argument("--data_root", type=str, default=None, help="数据集根目录 (使用数据集中的样本)")
    parser.add_argument("--sample_idx", type=int, default=None, help="指定样本索引 (默认随机)")
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重路径")
    parser.add_argument("--prompt", type=str, default="预测机械臂最优抓取位置和姿态", help="任务提示")
    parser.add_argument("--output", type=str, default="grasp_result.png", help="输出图像路径")
    parser.add_argument("--model_type", type=str, default="v1", choices=["qwen3", "qwen2.5", "v1", "v3"], help="模型类型 (v1=旧版简单模型, v3=新版复杂模型)")
    parser.add_argument("--num_samples", type=int, default=1, help="可视化样本数量")
    args = parser.parse_args()

    # 检查输入参数
    if args.image is None and args.data_root is None:
        print("错误: 必须指定 --image 或 --data_root 参数")
        print("示例:")
        print("  python inference_demo.py --data_root /path/to/graspnet/data --checkpoint checkpoints_v3_multi/best_model/model.pth --model_type qwen2.5")
        print("  python inference_demo.py --image test.png --checkpoint checkpoints_v3_multi/best_model/model.pth")
        sys.exit(1)

    print("=" * 60)
    print("抓取位姿预测可视化演示")
    print("=" * 60)

    # 加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    model = None
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"加载模型权重: {args.checkpoint}")

        if args.model_type == "qwen3":
            from model_qwen3 import Qwen3GraspModel
            model = Qwen3GraspModel(device=device, use_lora=True)
        elif args.model_type in ["v3", "qwen2.5"]:
            from model_v3 import Qwen3GraspModelV3
            model = Qwen3GraspModelV3(device=device, use_lora=True)
        else:  # v1 - 旧版简单模型
            from model import Qwen3GraspModel
            model = Qwen3GraspModel(device=device, use_lora=True)

        model.load_checkpoint(args.checkpoint)
        print("模型加载完成!")
    else:
        print("未指定模型权重，使用演示模式（模拟结果）")

    # 处理多个样本
    for i in range(args.num_samples):
        print(f"\n--- 样本 {i+1}/{args.num_samples} ---")

        # 加载图像
        if args.data_root:
            sample_idx = args.sample_idx if args.sample_idx is not None else None
            if args.num_samples > 1 and sample_idx is None:
                sample_idx = i  # 多样本时按顺序
            rgb_img, depth, sample_info = load_sample_from_dataset(args.data_root, sample_idx=sample_idx)
            output_path = args.output.replace(".png", f"_{sample_info['scene']}_{sample_info['frame']}.png")
        else:
            print(f"加载图像: {args.image}")
            rgb_img = load_image(args.image)
            depth = load_depth(args.depth)
            output_path = args.output

        # 运行推理
        if model is not None:
            print(f"指令: {args.prompt}")
            print("运行推理...")
            position, orientation, width, quality = run_inference(model, rgb_img, depth, device, args.model_type, args.prompt)
        else:
            # 演示模式：生成模拟结果
            position = np.array([0.05, 0.02, 0.15])
            orientation = np.array([0.707, 0.0, 0.707, 0.0])
            width = 0.075
            quality = 0.92

        # 打印结果
        print("\n预测结果:")
        print(f"  位置 (归一化): [{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}]")
        print(f"  姿态 (四元数): [{orientation[0]:.4f}, {orientation[1]:.4f}, {orientation[2]:.4f}, {orientation[3]:.4f}]")
        print(f"  夹爪宽度: {width * 100:.1f} cm")
        print(f"  抓取质量: {quality:.1%}")

        # 可视化
        print(f"\n生成可视化结果: {output_path}")
        visualize_results(rgb_img, depth, position, orientation, width, quality, output_path)

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
抓取结果可视化脚本

将模型预测的抓取位姿标记在图像上，支持：
1. 单张图像预测可视化
2. 批量图像可视化
3. 3D抓取姿态绘制
"""

import os
import sys
import argparse
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, Tuple, Optional
from scipy.spatial.transform import Rotation as R
import platform
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免显示问题
import matplotlib.font_manager as fm

# 全局字体属性，用于绘图时显式指定
CHINESE_FONT_PROP = None

# 设置中文字体
def setup_chinese_font():
    """设置中文字体，如果找不到则使用英文"""
    global CHINESE_FONT_PROP

    # 根据系统选择字体路径
    if platform.system() == 'Darwin':  # macOS
        font_paths = [
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/System/Library/Fonts/Hiragino Sans GB.ttc',
            '/System/Library/Fonts/PingFang.ttc',
            '/Library/Fonts/Arial Unicode.ttf',
        ]
    elif platform.system() == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
        ]
    else:  # Linux
        font_paths = [
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        ]

    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                # 创建字体属性对象
                CHINESE_FONT_PROP = fm.FontProperties(fname=font_path)
                # 同时设置 rcParams
                fm.fontManager.addfont(font_path)
                font_name = CHINESE_FONT_PROP.get_name()
                plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False
                plt.rcParams['font.family'] = 'sans-serif'
                return True
            except Exception:
                continue

    # 如果没有找到中文字体，使用默认字体
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return False

HAS_CHINESE_FONT = setup_chinese_font()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


# 位置归一化参数
POS_MEAN = np.array([0.0, 0.0, 0.5])
POS_STD = np.array([0.3, 0.3, 0.3])


def denormalize_position(position: np.ndarray) -> np.ndarray:
    """反归一化位置"""
    return position * POS_STD + POS_MEAN


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """四元数转旋转矩阵 (qw, qx, qy, qz)"""
    qw, qx, qy, qz = q
    return R.from_quat([qx, qy, qz, qw]).as_matrix()


def project_3d_to_2d(
    point_3d: np.ndarray,
    camera_intrinsic: np.ndarray,
) -> Tuple[int, int]:
    """将3D点投影到2D图像平面"""
    fx, fy = camera_intrinsic[0, 0], camera_intrinsic[1, 1]
    cx, cy = camera_intrinsic[0, 2], camera_intrinsic[1, 2]

    x, y, z = point_3d
    if z <= 0:
        z = 0.001

    u = int(fx * x / z + cx)
    v = int(fy * y / z + cy)

    return u, v


def draw_grasp_on_image(
    rgb_image: np.ndarray,
    position: np.ndarray,
    orientation: np.ndarray,
    gripper_width: float,
    quality: float,
    camera_intrinsic: Optional[np.ndarray] = None,
    show_3d_axes: bool = True,
) -> np.ndarray:
    """
    在RGB图像上绘制抓取位姿

    Args:
        rgb_image: RGB图像 (H, W, 3)
        position: 抓取位置 (x, y, z) 米
        orientation: 四元数 (qw, qx, qy, qz)
        gripper_width: 夹爪宽度 (米)
        quality: 抓取质量 (0-1)
        camera_intrinsic: 相机内参矩阵 (3x3)
        show_3d_axes: 是否显示3D坐标轴

    Returns:
        标注后的图像
    """
    img = rgb_image.copy()
    h, w = img.shape[:2]

    # 默认相机内参 (Kinect)
    if camera_intrinsic is None:
        camera_intrinsic = np.array([
            [631.5, 0, 320],
            [0, 631.5, 240],
            [0, 0, 1]
        ], dtype=np.float32)

    # 投影抓取中心点到2D
    center_2d = project_3d_to_2d(position, camera_intrinsic)

    # 检查是否在图像范围内
    if not (0 <= center_2d[0] < w and 0 <= center_2d[1] < h):
        print(f"警告: 抓取点 {center_2d} 超出图像范围")
        center_2d = (max(0, min(w-1, center_2d[0])), max(0, min(h-1, center_2d[1])))

    # 获取旋转矩阵
    rot_matrix = quaternion_to_rotation_matrix(orientation)

    # 根据质量选择颜色 (绿色=高质量, 红色=低质量)
    color = (
        int((1 - quality) * 255),  # R
        int(quality * 255),         # G
        0                           # B
    )
    color_bgr = (color[2], color[1], color[0])  # OpenCV使用BGR

    # 绘制抓取中心点
    cv2.circle(img, center_2d, 8, color_bgr, -1)
    cv2.circle(img, center_2d, 10, (255, 255, 255), 2)

    # 绘制夹爪
    gripper_half_width = gripper_width / 2
    gripper_depth = 0.02  # 夹爪深度 2cm

    # 夹爪的四个角点 (在抓取坐标系中)
    gripper_points_local = np.array([
        [-gripper_half_width, 0, 0],           # 左指尖
        [gripper_half_width, 0, 0],            # 右指尖
        [-gripper_half_width, 0, -gripper_depth],  # 左指根
        [gripper_half_width, 0, -gripper_depth],   # 右指根
    ])

    # 转换到相机坐标系
    gripper_points_cam = (rot_matrix @ gripper_points_local.T).T + position

    # 投影到2D
    gripper_2d = []
    for pt in gripper_points_cam:
        gripper_2d.append(project_3d_to_2d(pt, camera_intrinsic))

    # 绘制夹爪轮廓
    # 左指
    cv2.line(img, gripper_2d[0], gripper_2d[2], color_bgr, 3)
    # 右指
    cv2.line(img, gripper_2d[1], gripper_2d[3], color_bgr, 3)
    # 连接线
    cv2.line(img, gripper_2d[2], gripper_2d[3], color_bgr, 3)

    # 绘制3D坐标轴
    if show_3d_axes:
        axis_length = 0.03  # 3cm
        axes_local = np.array([
            [axis_length, 0, 0],  # X轴 (红)
            [0, axis_length, 0],  # Y轴 (绿)
            [0, 0, axis_length],  # Z轴 (蓝)
        ])

        axes_cam = (rot_matrix @ axes_local.T).T + position

        axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR
        axis_names = ['X', 'Y', 'Z']

        for i, (axis_pt, color_ax, name) in enumerate(zip(axes_cam, axis_colors, axis_names)):
            end_2d = project_3d_to_2d(axis_pt, camera_intrinsic)
            cv2.arrowedLine(img, center_2d, end_2d, color_ax, 2, tipLength=0.3)

    # 添加文字信息 (使用PIL支持中文)
    from PIL import Image, ImageDraw, ImageFont

    # 转换为PIL图像
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)

    # 尝试加载中文字体
    font = None
    font_paths = []

    if platform.system() == 'Darwin':  # macOS
        font_paths = [
            '/System/Library/Fonts/PingFang.ttc',
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/Library/Fonts/Arial Unicode.ttf',
        ]
    elif platform.system() == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc',
        ]
    else:  # Linux
        font_paths = [
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
            '/usr/share/fonts/truetype/arphic/uming.ttc',
            '/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        ]

    for font_path in font_paths:
        try:
            if os.path.exists(font_path):
                font = ImageFont.truetype(font_path, 20)
                break
        except Exception:
            continue

    if font is None:
        # 使用默认字体，改用英文标签
        font = ImageFont.load_default()
        info_text = [
            f"Position: ({position[0]*100:.1f}, {position[1]*100:.1f}, {position[2]*100:.1f}) cm",
            f"Width: {gripper_width*100:.1f} cm",
            f"Quality: {quality:.2f}",
        ]
    else:
        info_text = [
            f"位置: ({position[0]*100:.1f}, {position[1]*100:.1f}, {position[2]*100:.1f}) cm",
            f"夹爪宽度: {gripper_width*100:.1f} cm",
            f"抓取质量: {quality:.2f}",
        ]

    y_offset = 20
    for text in info_text:
        # 绘制白色描边
        for dx, dy in [(-1,-1), (-1,1), (1,-1), (1,1)]:
            draw.text((10+dx, y_offset+dy), text, font=font, fill=(255, 255, 255))
        # 绘制黑色文字
        draw.text((10, y_offset), text, font=font, fill=(0, 0, 0))
        y_offset += 28

    # 转换回numpy数组
    img = np.array(img_pil)

    return img


def visualize_grasp_3d(
    position: np.ndarray,
    orientation: np.ndarray,
    gripper_width: float,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    3D可视化抓取姿态

    Args:
        position: 抓取位置 (x, y, z)
        orientation: 四元数 (qw, qx, qy, qz)
        gripper_width: 夹爪宽度
        ax: matplotlib 3D轴

    Returns:
        matplotlib 3D轴
    """
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

    rot_matrix = quaternion_to_rotation_matrix(orientation)

    # 夹爪参数
    gripper_half_width = gripper_width / 2
    gripper_depth = 0.02
    gripper_height = 0.04

    # 夹爪点 (在抓取坐标系中)
    # 左指
    left_finger = np.array([
        [-gripper_half_width, 0, 0],
        [-gripper_half_width, 0, -gripper_depth],
        [-gripper_half_width, gripper_height, -gripper_depth],
    ])

    # 右指
    right_finger = np.array([
        [gripper_half_width, 0, 0],
        [gripper_half_width, 0, -gripper_depth],
        [gripper_half_width, gripper_height, -gripper_depth],
    ])

    # 连接杆
    bar = np.array([
        [-gripper_half_width, gripper_height, -gripper_depth],
        [gripper_half_width, gripper_height, -gripper_depth],
    ])

    # 转换到世界坐标系
    left_finger_world = (rot_matrix @ left_finger.T).T + position
    right_finger_world = (rot_matrix @ right_finger.T).T + position
    bar_world = (rot_matrix @ bar.T).T + position

    # 绘制夹爪
    if HAS_CHINESE_FONT:
        ax.plot3D(left_finger_world[:, 0], left_finger_world[:, 1], left_finger_world[:, 2],
                  'b-', linewidth=3, label='左指')
        ax.plot3D(right_finger_world[:, 0], right_finger_world[:, 1], right_finger_world[:, 2],
                  'r-', linewidth=3, label='右指')
        ax.plot3D(bar_world[:, 0], bar_world[:, 1], bar_world[:, 2],
                  'g-', linewidth=3, label='连接杆')
        ax.scatter(*position, c='yellow', s=100, marker='o', label='抓取中心')
    else:
        ax.plot3D(left_finger_world[:, 0], left_finger_world[:, 1], left_finger_world[:, 2],
                  'b-', linewidth=3, label='Left')
        ax.plot3D(right_finger_world[:, 0], right_finger_world[:, 1], right_finger_world[:, 2],
                  'r-', linewidth=3, label='Right')
        ax.plot3D(bar_world[:, 0], bar_world[:, 1], bar_world[:, 2],
                  'g-', linewidth=3, label='Bar')
        ax.scatter(*position, c='yellow', s=100, marker='o', label='Center')

    # 绘制坐标轴
    axis_length = 0.05
    axes_local = np.array([
        [axis_length, 0, 0],
        [0, axis_length, 0],
        [0, 0, axis_length],
    ])
    axes_world = (rot_matrix @ axes_local.T).T + position

    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']
    for i in range(3):
        ax.plot3D([position[0], axes_world[i, 0]],
                  [position[1], axes_world[i, 1]],
                  [position[2], axes_world[i, 2]],
                  colors[i] + '-', linewidth=2)

    if HAS_CHINESE_FONT:
        ax.set_xlabel('X轴 (米)')
        ax.set_ylabel('Y轴 (米)')
        ax.set_zlabel('Z轴 (米)')
        ax.set_title('3D抓取姿态可视化')
    else:
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Grasp Visualization')
    ax.legend()

    return ax


def predict_and_visualize(
    model,
    rgb_path: str,
    depth_path: str,
    device: str = "cuda",
    output_path: Optional[str] = None,
    show: bool = True,
) -> Dict:
    """
    对单张图像进行预测并可视化

    Args:
        model: 加载好的模型
        rgb_path: RGB图像路径
        depth_path: 深度图路径
        device: 设备
        output_path: 输出图像路径
        show: 是否显示图像

    Returns:
        预测结果字典
    """
    # 读取图像
    rgb = cv2.imread(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)

    # 预处理
    rgb_resized = cv2.resize(rgb, (640, 480))
    depth_resized = cv2.resize(depth, (640, 480))

    # 转换为tensor
    rgb_tensor = torch.from_numpy(rgb_resized).permute(2, 0, 1).float() / 255.0
    rgb_tensor = rgb_tensor.unsqueeze(0).to(device)

    depth_tensor = torch.from_numpy(depth_resized.astype(np.float32))
    if len(depth_tensor.shape) == 2:
        depth_tensor = depth_tensor.unsqueeze(0)
    depth_tensor = depth_tensor.unsqueeze(0).to(device) / 1000.0  # 转换为米

    # 预测
    model.eval()
    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(rgb_images=rgb_tensor, depth_images=depth_tensor)
        else:
            outputs = model(rgb_images=rgb_tensor, depth_images=depth_tensor)

    # 获取预测结果
    pred_position = outputs["position_pred"].float().cpu().numpy()[0]
    pred_orientation = outputs["orientation_pred"].float().cpu().numpy()[0]
    pred_width = outputs["width_pred"].float().cpu().numpy()[0, 0]
    pred_quality = torch.sigmoid(outputs["quality_pred"]).float().cpu().numpy()[0, 0]

    # 反归一化位置
    position = denormalize_position(pred_position)

    # 归一化四元数
    orientation = pred_orientation / (np.linalg.norm(pred_orientation) + 1e-8)

    print("\n" + "=" * 50)
    print("预测结果:")
    print("=" * 50)
    print(f"位置 (x, y, z): ({position[0]*100:.2f}, {position[1]*100:.2f}, {position[2]*100:.2f}) cm")
    print(f"姿态 (qw, qx, qy, qz): ({orientation[0]:.4f}, {orientation[1]:.4f}, {orientation[2]:.4f}, {orientation[3]:.4f})")
    print(f"夹爪宽度: {pred_width*100:.2f} cm")
    print(f"抓取质量: {pred_quality:.4f}")
    print("=" * 50)

    # 可视化
    fig = plt.figure(figsize=(16, 6))

    # 1. 原始RGB图像
    ax1 = fig.add_subplot(131)
    ax1.imshow(rgb_resized)
    ax1.set_title('Original RGB' if not HAS_CHINESE_FONT else '原始RGB图像')
    ax1.axis('off')

    # 2. 标注抓取的图像
    ax2 = fig.add_subplot(132)
    annotated_img = draw_grasp_on_image(
        rgb_resized, position, orientation, pred_width, pred_quality
    )
    ax2.imshow(annotated_img)
    ax2.set_title('Grasp Prediction' if not HAS_CHINESE_FONT else '抓取预测结果')
    ax2.axis('off')

    # 3. 3D可视化
    ax3 = fig.add_subplot(133, projection='3d')
    visualize_grasp_3d(position, orientation, pred_width, ax3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n结果已保存: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return {
        "position": position,
        "orientation": orientation,
        "gripper_width": pred_width,
        "quality": pred_quality,
    }


def load_model(checkpoint_path: str, device: str = "cuda"):
    """加载模型"""
    from model_v3 import Qwen3GraspModelV3

    print(f"加载模型: {checkpoint_path}")

    model = Qwen3GraspModelV3(
        device=device,
        freeze_vision=True,
        freeze_llm=True,
        use_lora=True,
        lora_r=32,
        lora_alpha=64,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.grasp_head.load_state_dict(checkpoint["grasp_head_state_dict"])
    if "depth_encoder_state_dict" in checkpoint:
        model.depth_encoder.load_state_dict(checkpoint["depth_encoder_state_dict"])

    # 加载 LoRA 权重
    checkpoint_dir = os.path.dirname(checkpoint_path)
    lora_path = os.path.join(checkpoint_dir, "lora_adapter")
    if os.path.exists(lora_path):
        from peft import PeftModel
        print(f"加载 LoRA 权重: {lora_path}")
        model.model = PeftModel.from_pretrained(model.model.base_model.model, lora_path)

    print("模型加载完成")
    return model


def main():
    parser = argparse.ArgumentParser(description="抓取结果可视化")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--rgb", type=str, required=True, help="RGB图像路径")
    parser.add_argument("--depth", type=str, required=True, help="深度图路径")
    parser.add_argument("--output", type=str, default=None, help="输出图像路径")
    parser.add_argument("--no-show", action="store_true", help="不显示图像")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载模型
    model = load_model(args.checkpoint, device)

    # 预测并可视化
    predict_and_visualize(
        model,
        args.rgb,
        args.depth,
        device,
        args.output,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()

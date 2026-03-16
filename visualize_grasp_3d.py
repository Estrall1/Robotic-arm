#!/usr/bin/env python3
"""
GraspNet官方风格的3D抓取可视化脚本

支持两种模式:
1. 使用训练好的模型预测抓取 (--checkpoint)
2. 在物体上随机生成抓取演示

修复版本 - 解决以下问题:
1. 夹爪太小太细 -> 增大尺寸和粗细
2. 夹爪散落在桌面 -> 只在物体区域采样
3. 底部噪点 -> 更严格的深度过滤
4. 夹爪结构不清晰 -> 使用更粗的圆柱体
"""

import os
import sys
import argparse
import numpy as np
import torch
from typing import List
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def get_graspnet_camera_intrinsic():
    """GraspNet Kinect相机内参"""
    return np.array([
        [631.54864502, 0, 639.5],
        [0, 631.20751953, 359.5],
        [0, 0, 1]
    ])


def create_point_cloud(rgb, depth, depth_scale=1000.0):
    """从RGB-D创建点云 - 超严格过滤，彻底去除噪点"""
    camera_intrinsic = get_graspnet_camera_intrinsic()

    h, w = depth.shape

    # 根据实际分辨率调整内参
    fx = camera_intrinsic[0, 0] * w / 1280
    fy = camera_intrinsic[1, 1] * h / 720
    cx = camera_intrinsic[0, 2] * w / 1280
    cy = camera_intrinsic[1, 2] * h / 720

    # 创建网格
    xmap, ymap = np.meshgrid(np.arange(w), np.arange(h))

    # 深度转米
    depth_m = depth.astype(np.float32) / depth_scale

    # 计算3D坐标
    z = depth_m
    x = (xmap - cx) * z / fx
    y = (ymap - cy) * z / fy

    # ★ 超严格的深度过滤
    # 1. 深度范围限制 - GraspNet桌面场景在0.4-0.8m
    depth_mask = (depth_m > 0.40) & (depth_m < 0.80)

    # 2. 去除边缘区域
    edge_margin = 30
    edge_mask = np.zeros_like(depth_m, dtype=bool)
    edge_mask[edge_margin:-edge_margin, edge_margin:-edge_margin] = True

    # 3. 去除深度跳变区域
    depth_padded = np.pad(depth_m, 1, mode='edge')
    grad_x = np.abs(depth_padded[1:-1, 2:] - depth_padded[1:-1, :-2])
    grad_y = np.abs(depth_padded[2:, 1:-1] - depth_padded[:-2, 1:-1])
    grad_mask = (grad_x < 0.015) & (grad_y < 0.015)  # 梯度小于1.5cm

    # 4. 去除Y坐标过大的点（底部噪点）
    y_mask = y < 0.3  # Y坐标限制

    # 组合所有mask
    mask = depth_mask & edge_mask & grad_mask & y_mask

    # 提取点和颜色
    points = np.stack([x, y, z], axis=-1)
    colors = rgb.astype(np.float32) / 255.0

    cloud_points = points[mask]
    cloud_colors = colors[mask]

    return cloud_points, cloud_colors


def create_gripper_marker(center, R, width=0.08, depth=0.06, color=[1, 0, 0], tube_radius=0.005):
    """
    创建GraspNet风格的夹爪 - 粗线条版本

    夹爪结构 (与GraspNet-baseline一致):

              |-------- width --------|

         p1 ========================== p2      <- 顶部横杆
         ||                          ||
         ||                          ||        <- 手指 (depth)
         ||                          ||
         p3                          p4

                      ||
                      ||                       <- 尾部
                      ||
                      p5
    """
    import open3d as o3d

    meshes = []

    # 夹爪参数 - 增大尺寸使其更明显
    finger_depth = depth
    tail_length = 0.06  # 增大尾部长度
    hw = width / 2

    # 关键点（局部坐标系，Z轴指向抓取方向）
    p1 = np.array([-hw, 0, 0])           # 左上
    p2 = np.array([hw, 0, 0])            # 右上
    p3 = np.array([-hw, 0, finger_depth]) # 左下（手指末端）
    p4 = np.array([hw, 0, finger_depth])  # 右下（手指末端）
    p0 = np.array([0, 0, 0])             # 中心
    p5 = np.array([0, 0, -tail_length])  # 尾部

    # 变换到世界坐标系
    def transform(p):
        return R @ p + center

    p0_w = transform(p0)
    p1_w = transform(p1)
    p2_w = transform(p2)
    p3_w = transform(p3)
    p4_w = transform(p4)
    p5_w = transform(p5)

    # 定义线段
    segments = [
        (p1_w, p2_w),   # 顶部横杆 ★最重要
        (p1_w, p3_w),   # 左手指
        (p2_w, p4_w),   # 右手指
        (p0_w, p5_w),   # 尾部
    ]

    # 创建圆柱体
    for p_start, p_end in segments:
        cyl = create_cylinder(p_start, p_end, tube_radius, color)
        if cyl is not None:
            meshes.append(cyl)

    # 在关键点添加球体（使连接处更圆滑）
    sphere_radius = tube_radius * 1.3
    for p in [p1_w, p2_w, p3_w, p4_w, p5_w]:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        sphere.translate(p)
        sphere.paint_uniform_color(color)
        sphere.compute_vertex_normals()
        meshes.append(sphere)

    return meshes


def create_cylinder(p1, p2, radius, color, resolution=12):
    """在两点之间创建圆柱体"""
    import open3d as o3d

    direction = p2 - p1
    length = np.linalg.norm(direction)

    if length < 1e-6:
        return None

    direction = direction / length

    # 创建圆柱体
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius,
        height=length,
        resolution=resolution
    )

    # 圆柱体默认沿Z轴，需要旋转到目标方向
    # 先平移使底部在原点
    cylinder.translate([0, 0, length/2])

    # 计算旋转
    z_axis = np.array([0, 0, 1])

    if np.allclose(direction, z_axis):
        rot_matrix = np.eye(3)
    elif np.allclose(direction, -z_axis):
        rot_matrix = np.diag([1, -1, -1])
    else:
        v = np.cross(z_axis, direction)
        s = np.linalg.norm(v)
        c = np.dot(z_axis, direction)
        vx = np.array([[0, -v[2], v[1]],
                       [v[2], 0, -v[0]],
                       [-v[1], v[0], 0]])
        rot_matrix = np.eye(3) + vx + vx @ vx * (1 - c) / (s * s + 1e-10)

    cylinder.rotate(rot_matrix, center=[0, 0, 0])
    cylinder.translate(p1)
    cylinder.paint_uniform_color(color)
    cylinder.compute_vertex_normals()

    return cylinder


def get_graspnet_colors():
    """GraspNet官方使用的颜色"""
    return [
        [1.0, 0.0, 0.0],      # 红
        [0.0, 0.0, 1.0],      # 蓝
        [0.6, 0.0, 0.9],      # 紫
        [1.0, 0.5, 0.0],      # 橙
        [0.0, 0.8, 0.8],      # 青
        [0.9, 0.0, 0.6],      # 洋红
        [0.0, 0.8, 0.0],      # 绿
        [0.9, 0.9, 0.0],      # 黄
    ]


def find_object_points(points, colors):
    """
    找到物体区域的点（非桌面）
    改进版：正确处理白色物体和各种颜色物体
    """
    r, g, b = colors[:, 0], colors[:, 1], colors[:, 2]

    # 桌面检测：绿色/青色桌面
    # 桌面特征：G分量高，且G明显大于R
    is_green_table = (g > 0.35) & (g > r * 1.2) & (g > b * 0.9)

    # 非桌面点就是物体点
    object_mask = ~is_green_table

    # 深度过滤：物体通常在较近的位置
    z = points[:, 2]
    z_min, z_max = z.min(), z.max()
    z_range = z_max - z_min
    near_points = z < (z_min + z_range * 0.8)

    # 组合条件
    object_mask = object_mask & near_points

    # 确保有足够的点
    if object_mask.sum() < 100:
        object_mask = ~is_green_table
    if object_mask.sum() < 100:
        object_mask = near_points

    return object_mask


def segment_objects(points, colors, min_cluster_size=200, eps=0.03):
    """
    使用DBSCAN聚类分割不同物体 - 改进版

    参数调整：
    - eps=0.03 (3cm) 更适合分割相邻物体
    - min_cluster_size=200 允许较小物体
    """
    from sklearn.cluster import DBSCAN

    # 先找到物体点
    object_mask = find_object_points(points, colors)
    object_points = points[object_mask]
    object_colors = colors[object_mask]

    print(f"物体点数: {len(object_points)} / {len(points)}")

    if len(object_points) < min_cluster_size:
        print("物体点太少，返回全部点")
        center = points.mean(axis=0)
        return [(points, colors, center)]

    # DBSCAN聚类 - 调整参数以更好地分割物体
    print(f"DBSCAN聚类 (eps={eps}, min_samples=30)...")
    clustering = DBSCAN(eps=eps, min_samples=30).fit(object_points)
    labels = clustering.labels_

    # 提取每个聚类
    unique_labels = set(labels)
    unique_labels.discard(-1)  # 去除噪声点

    print(f"聚类标签: {unique_labels}")

    object_clusters = []
    for label in sorted(unique_labels):
        mask = labels == label
        cluster_points = object_points[mask]
        cluster_colors = object_colors[mask]

        if len(cluster_points) >= min_cluster_size:
            center = cluster_points.mean(axis=0)
            object_clusters.append((cluster_points, cluster_colors, center))
            print(f"  聚类 {label}: {len(cluster_points)} 点")

    print(f"有效物体数: {len(object_clusters)}")

    # 如果只找到1个或0个物体，尝试更小的eps重新聚类
    if len(object_clusters) <= 1 and len(object_points) > 1000:
        print("尝试更小的eps重新聚类...")
        clustering = DBSCAN(eps=eps*0.6, min_samples=20).fit(object_points)
        labels = clustering.labels_
        unique_labels = set(labels)
        unique_labels.discard(-1)

        object_clusters = []
        for label in sorted(unique_labels):
            mask = labels == label
            cluster_points = object_points[mask]
            cluster_colors = object_colors[mask]

            if len(cluster_points) >= min_cluster_size // 2:
                center = cluster_points.mean(axis=0)
                object_clusters.append((cluster_points, cluster_colors, center))

        print(f"重新聚类后物体数: {len(object_clusters)}")

    # 如果还是没找到多个物体，按空间位置分割
    if len(object_clusters) <= 1:
        print("聚类失败，按空间位置分割...")
        object_clusters = split_by_position(object_points, object_colors)

    return object_clusters


def split_by_position(points, colors, n_splits=4):
    """
    按空间位置简单分割点云
    """
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    x_mid = (x_min + x_max) / 2
    y_mid = (y_min + y_max) / 2

    clusters = []

    # 四象限分割
    quadrants = [
        (points[:, 0] <= x_mid) & (points[:, 1] <= y_mid),
        (points[:, 0] > x_mid) & (points[:, 1] <= y_mid),
        (points[:, 0] <= x_mid) & (points[:, 1] > y_mid),
        (points[:, 0] > x_mid) & (points[:, 1] > y_mid),
    ]

    for i, mask in enumerate(quadrants):
        if mask.sum() > 100:
            cluster_points = points[mask]
            cluster_colors = colors[mask]
            center = cluster_points.mean(axis=0)
            clusters.append((cluster_points, cluster_colors, center))

    if len(clusters) == 0:
        center = points.mean(axis=0)
        clusters = [(points, colors, center)]

    return clusters


def euler_to_rotation_matrix(rx, ry, rz):
    """欧拉角转旋转矩阵（角度制）"""
    return Rotation.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix()


def quaternion_to_rotation_matrix(quat):
    """四元数转旋转矩阵 (qw, qx, qy, qz)"""
    qw, qx, qy, qz = quat
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


# ============================================================
# 模型加载和预测
# ============================================================

def load_model(checkpoint_path: str, device: str = "cuda"):
    """加载训练好的模型"""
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

    model.eval()
    print("模型加载完成")
    return model


def predict_grasp(model, rgb, depth, device="cuda"):
    """使用模型预测抓取"""
    import cv2

    # 预处理
    rgb_resized = cv2.resize(rgb, (640, 480))
    depth_resized = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)

    # 转换为tensor
    rgb_tensor = torch.from_numpy(rgb_resized).permute(2, 0, 1).float() / 255.0
    rgb_tensor = rgb_tensor.unsqueeze(0).to(device)

    depth_tensor = torch.from_numpy(depth_resized.astype(np.float32))
    if len(depth_tensor.shape) == 2:
        depth_tensor = depth_tensor.unsqueeze(0)
    depth_tensor = depth_tensor.unsqueeze(0).to(device) / 1000.0

    # 预测
    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(rgb_images=rgb_tensor, depth_images=depth_tensor)
        else:
            outputs = model(rgb_images=rgb_tensor, depth_images=depth_tensor)

    # 提取结果
    position = outputs["position_pred"].float().cpu().numpy()[0]
    orientation = outputs["orientation_pred"].float().cpu().numpy()[0]
    width = outputs["width_pred"].float().cpu().numpy()[0, 0]
    quality = torch.sigmoid(outputs["quality_pred"]).float().cpu().numpy()[0, 0]

    # 反归一化位置
    pos_mean = np.array([0.0, 0.0, 0.5])
    pos_std = np.array([0.3, 0.3, 0.3])
    position = position * pos_std + pos_mean

    # 归一化四元数
    orientation = orientation / (np.linalg.norm(orientation) + 1e-8)

    return {
        'position': position,
        'orientation': orientation,
        'rotation': quaternion_to_rotation_matrix(orientation),
        'width': float(np.clip(width, 0.02, 0.1)),
        'score': float(quality)
    }


def generate_grasps_from_model(model, rgb, depth, device="cuda", num_grasps=30, noise_scale=0.015):
    """
    基于模型预测生成多个抓取

    通过在基础预测上添加小扰动，模拟密集抓取预测效果
    """
    # 获取基础预测
    base_grasp = predict_grasp(model, rgb, depth, device)

    print(f"\n模型预测结果:")
    print(f"  位置: ({base_grasp['position'][0]*100:.2f}, {base_grasp['position'][1]*100:.2f}, {base_grasp['position'][2]*100:.2f}) cm")
    print(f"  宽度: {base_grasp['width']*100:.2f} cm")
    print(f"  质量: {base_grasp['score']:.4f}")

    grasps = [base_grasp]  # 第一个是原始预测（最准确）

    # 生成扰动版本
    np.random.seed(42)
    for i in range(num_grasps - 1):
        # 位置扰动
        pos_noise = np.random.randn(3) * noise_scale
        new_position = base_grasp['position'] + pos_noise

        # 姿态扰动（小角度）
        angle_noise = np.random.randn(3) * 8  # 8度标准差
        base_rot = base_grasp['rotation']
        noise_rot = euler_to_rotation_matrix(angle_noise[0], angle_noise[1], angle_noise[2])
        new_rot = noise_rot @ base_rot

        # 宽度扰动
        width_noise = np.random.randn() * 0.008
        new_width = np.clip(base_grasp['width'] + width_noise, 0.03, 0.1)

        grasps.append({
            'position': new_position,
            'rotation': new_rot,
            'width': float(new_width),
            'score': base_grasp['score'] * np.random.uniform(0.75, 1.0)
        })

    return grasps


def generate_grasps_on_objects(points, colors, num_grasps=25):
    """
    在每个物体上分别生成抓取 - GraspNet风格
    每个物体的抓取使用相同颜色（红、蓝、紫等）
    """
    # 分割物体
    object_clusters = segment_objects(points, colors, min_cluster_size=200, eps=0.03)

    num_objects = len(object_clusters)
    print(f"\n分割出 {num_objects} 个物体区域")

    grasps = []
    # 每个物体至少3个抓取，平均分配
    grasps_per_object = max(3, num_grasps // max(1, num_objects))

    np.random.seed(42)

    for obj_idx, (obj_points, obj_colors, obj_center) in enumerate(object_clusters):
        print(f"物体 {obj_idx+1}: {len(obj_points)} 点, 中心: [{obj_center[0]:.3f}, {obj_center[1]:.3f}, {obj_center[2]:.3f}]")

        # 在该物体上采样抓取点
        n_samples = min(grasps_per_object, len(obj_points))
        if n_samples < 1:
            continue

        indices = np.random.choice(len(obj_points), n_samples, replace=False)

        for idx in indices:
            pos = obj_points[idx].copy()

            # 随机旋转
            rx = np.random.uniform(-30, 30)
            ry = np.random.uniform(-30, 30)
            rz = np.random.uniform(-180, 180)
            rot = euler_to_rotation_matrix(rx, ry, rz)

            # 随机宽度
            width = np.random.uniform(0.05, 0.10)

            grasps.append({
                'position': pos,
                'rotation': rot,
                'width': width,
                'object_id': obj_idx,  # 记录属于哪个物体，用于颜色分配
            })

    print(f"总共生成 {len(grasps)} 个抓取")
    return grasps


def create_geometries(points, colors, grasps):
    """创建点云和夹爪几何体"""
    import open3d as o3d

    print(f"原始点云: {len(points)} 点")

    # 创建点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 多级去噪
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=0.8)
    print(f"统计滤波后: {len(pcd.points)} 点")

    pcd, _ = pcd.remove_radius_outlier(nb_points=16, radius=0.015)
    print(f"半径滤波后: {len(pcd.points)} 点")

    geometries = [pcd]

    # 添加夹爪
    graspnet_colors = get_graspnet_colors()
    print(f"创建 {len(grasps)} 个夹爪...")

    for i, grasp in enumerate(grasps):
        obj_id = grasp.get('object_id', i)
        color = graspnet_colors[obj_id % len(graspnet_colors)]

        gripper_meshes = create_gripper_marker(
            center=grasp['position'],
            R=grasp['rotation'],
            width=grasp['width'],
            depth=0.05,
            color=color,
            tube_radius=0.006
        )
        geometries.extend(gripper_meshes)

    return geometries, pcd


def visualize_grasps(points, colors, grasps, save_path=None):
    """GraspNet风格可视化 - 同一物体的抓取用相同颜色"""
    import open3d as o3d

    geometries, pcd = create_geometries(points, colors, grasps)

    # 可视化
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1920, height=1080, window_name='GraspNet Visualization')

    for geom in geometries:
        vis.add_geometry(geom)

    # 渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.array([1, 1, 1])
    opt.point_size = 2.0
    opt.light_on = True

    # 设置视角
    ctr = vis.get_view_control()
    pcd_center = pcd.get_center()

    ctr.set_front([0.0, 0.5, -0.866])
    ctr.set_lookat(pcd_center)
    ctr.set_up([0, -1, 0])
    ctr.set_zoom(0.45)

    vis.poll_events()
    vis.update_renderer()

    if save_path:
        for _ in range(30):
            vis.poll_events()
            vis.update_renderer()
        vis.capture_screen_image(save_path)
        print(f"已保存: {save_path}")
        vis.destroy_window()
    else:
        print("\n鼠标操作: 左键旋转, 滚轮缩放, 右键平移")
        print("按 Q 退出")
        vis.run()
        vis.destroy_window()


def create_rotation_gif(points, colors, grasps, output_path, num_frames=60, fps=15):
    """
    创建GraspNet官方风格的旋转动图

    Args:
        points: 点云坐标
        colors: 点云颜色
        grasps: 抓取列表
        output_path: 输出GIF路径
        num_frames: 帧数 (默认60帧，360度旋转)
        fps: 帧率 (默认15fps)
    """
    import open3d as o3d
    import imageio
    import tempfile
    import shutil

    geometries, pcd = create_geometries(points, colors, grasps)
    pcd_center = pcd.get_center()

    # 创建临时目录存储帧
    temp_dir = tempfile.mkdtemp()
    frame_paths = []

    print(f"生成 {num_frames} 帧旋转动画...")

    # 创建可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=800, height=600, visible=False)

    for geom in geometries:
        vis.add_geometry(geom)

    # 渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.array([1, 1, 1])
    opt.point_size = 2.0
    opt.light_on = True

    ctr = vis.get_view_control()

    # 生成每一帧
    for i in range(num_frames):
        # 计算旋转角度 (360度旋转)
        angle = 2 * np.pi * i / num_frames

        # 计算相机位置 (绕Y轴旋转)
        radius = 0.8
        front_x = radius * np.sin(angle)
        front_z = -radius * np.cos(angle)
        front_y = 0.4

        ctr.set_front([front_x, front_y, front_z])
        ctr.set_lookat(pcd_center)
        ctr.set_up([0, -1, 0])
        ctr.set_zoom(0.5)

        vis.poll_events()
        vis.update_renderer()

        # 保存帧
        frame_path = os.path.join(temp_dir, f"frame_{i:04d}.png")
        vis.capture_screen_image(frame_path)
        frame_paths.append(frame_path)

        if (i + 1) % 10 == 0:
            print(f"  已生成 {i + 1}/{num_frames} 帧")

    vis.destroy_window()

    # 合成GIF
    print(f"合成GIF: {output_path}")
    images = [imageio.imread(p) for p in frame_paths]
    imageio.mimsave(output_path, images, fps=fps, loop=0)

    # 清理临时文件
    shutil.rmtree(temp_dir)

    print(f"GIF已���存: {output_path}")
    print(f"  帧数: {num_frames}, 帧率: {fps}fps, 时长: {num_frames/fps:.1f}s")


def main():
    parser = argparse.ArgumentParser(description='GraspNet风格3D可视化')
    parser.add_argument('--rgb', type=str, required=True, help='RGB图像路径')
    parser.add_argument('--depth', type=str, required=True, help='深度图路径')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型检查点路径 (使用模型预测)')
    parser.add_argument('--output', type=str, default=None, help='输出图像路径')
    parser.add_argument('--gif', type=str, default=None, help='输出GIF动图路径 (如: output.gif)')
    parser.add_argument('--num_grasps', type=int, default=25, help='显示抓取数量')
    parser.add_argument('--num_frames', type=int, default=60, help='GIF帧数 (默认60)')
    parser.add_argument('--fps', type=int, default=15, help='GIF帧率 (默认15)')
    parser.add_argument('--no_model', action='store_true', help='不使用模型，仅随机生成')

    args = parser.parse_args()

    import cv2

    try:
        import open3d as o3d
        print(f"Open3D: {o3d.__version__}")
    except ImportError:
        print("请安装: pip install open3d")
        return

    # 读取图像
    print(f"\nRGB: {args.rgb}")
    rgb = cv2.imread(args.rgb)
    if rgb is None:
        print("错误: 无法读取RGB图像")
        return
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    print(f"Depth: {args.depth}")
    depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED)
    if depth is None:
        print("错误: 无法读取深度图")
        return

    print(f"图像尺寸: RGB {rgb.shape}, Depth {depth.shape}")
    print(f"深度范围: {depth.min()} - {depth.max()} mm")

    # 创建点云
    points, colors = create_point_cloud(rgb, depth)
    print(f"点云: {len(points)} 点")

    if len(points) == 0:
        print("错误: 点云为空")
        return

    # 生成抓取
    if args.checkpoint and not args.no_model:
        # 使用模型预测
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n使用设备: {device}")

        try:
            model = load_model(args.checkpoint, device)
            grasps = generate_grasps_from_model(
                model, rgb, depth, device,
                num_grasps=args.num_grasps
            )
            print(f"基于模型生成 {len(grasps)} 个抓取")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("回退到随机生成...")
            grasps = generate_grasps_on_objects(points, colors, args.num_grasps)
    else:
        # 随机生成抓取（演示用）
        if args.checkpoint is None:
            print("\n提示: 未指定 --checkpoint，将随机生成抓取演示")
            print("      使用模型预测请添加: --checkpoint checkpoints/best_model/model.pth")
        grasps = generate_grasps_on_objects(points, colors, args.num_grasps)

    print(f"生成抓取: {len(grasps)} 个")

    # 可视化
    if args.gif:
        # 生成旋转动图
        create_rotation_gif(
            points, colors, grasps,
            output_path=args.gif,
            num_frames=args.num_frames,
            fps=args.fps
        )
    else:
        # 静态可视化
        visualize_grasps(points, colors, grasps, save_path=args.output)


if __name__ == '__main__':
    main()

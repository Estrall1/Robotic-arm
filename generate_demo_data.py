"""
生成模拟抓取数据集用于快速测试训练效果

生成的数据包括：
- RGB 图像（模拟的彩色图像）
- 深度图像
- 抓取标注（XML格式）
- 元数据（MAT格式）
"""

import os
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
from xml.dom import minidom
import scipy.io as sio
import argparse
from typing import Tuple
import random


def create_random_rgb_image(size: Tuple[int, int] = (480, 640),
                            object_pos: Tuple[int, int] = None) -> np.ndarray:
    """
    创建带有模拟物体的 RGB 图像

    Args:
        size: 图像尺寸 (H, W)
        object_pos: 物体中心位置 (y, x)，如果为 None 则随机生成
    """
    H, W = size

    # 创建背景（桌面颜色）
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = [139, 119, 101]  # 棕色桌面

    # 随机物体位置
    if object_pos is None:
        obj_y = random.randint(H // 4, 3 * H // 4)
        obj_x = random.randint(W // 4, 3 * W // 4)
    else:
        obj_y, obj_x = object_pos

    # 绘制一个简单的物体（圆形/椭圆）
    obj_color = [random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)]
    obj_radius_y = random.randint(30, 60)
    obj_radius_x = random.randint(30, 60)

    for y in range(max(0, obj_y - obj_radius_y), min(H, obj_y + obj_radius_y)):
        for x in range(max(0, obj_x - obj_radius_x), min(W, obj_x + obj_radius_x)):
            if ((y - obj_y) / obj_radius_y) ** 2 + ((x - obj_x) / obj_radius_x) ** 2 <= 1:
                img[y, x] = obj_color

    return img, (obj_y, obj_x)


def create_depth_image(size: Tuple[int, int] = (480, 640),
                       object_pos: Tuple[int, int] = None,
                       table_depth: float = 0.8,
                       object_height: float = 0.05) -> np.ndarray:
    """
    创建深度图像

    Args:
        size: 图像尺寸 (H, W)
        object_pos: 物体中心位置 (y, x)
        table_depth: 桌面深度（米）
        object_height: 物体高度（米）
    """
    H, W = size

    # 桌面深度（转换为 uint16，单位毫米）
    depth = np.ones((H, W), dtype=np.float32) * table_depth

    if object_pos:
        obj_y, obj_x = object_pos
        obj_radius = random.randint(30, 50)

        for y in range(max(0, obj_y - obj_radius), min(H, obj_y + obj_radius)):
            for x in range(max(0, obj_x - obj_radius), min(W, obj_x + obj_radius)):
                dist = np.sqrt((y - obj_y) ** 2 + (x - obj_x) ** 2)
                if dist <= obj_radius:
                    # 物体表面深度
                    depth[y, x] = table_depth - object_height * (1 - dist / obj_radius)

    # 转换为 uint16（毫米）
    depth_uint16 = (depth * 1000).astype(np.uint16)
    return depth_uint16


def pixel_to_world(pixel_y: int, pixel_x: int, depth: float,
                   fx: float = 500, fy: float = 500,
                   cx: float = 320, cy: float = 240) -> np.ndarray:
    """
    将像素坐标转换为世界坐标
    """
    z = depth
    x = (pixel_x - cx) * z / fx
    y = (pixel_y - cy) * z / fy
    return np.array([x, y, z], dtype=np.float32)


def random_quaternion() -> np.ndarray:
    """生成随机四元数（归一化）"""
    q = np.random.randn(4)
    q = q / np.linalg.norm(q)
    return q.astype(np.float32)


def create_annotation_xml(obj_id: int, obj_name: str,
                          position: np.ndarray, orientation: np.ndarray) -> str:
    """
    创建 XML 标注文件
    """
    root = ET.Element("annotations")

    obj = ET.SubElement(root, "obj")

    obj_id_elem = ET.SubElement(obj, "obj_id")
    obj_id_elem.text = str(obj_id)

    obj_name_elem = ET.SubElement(obj, "obj_name")
    obj_name_elem.text = obj_name

    pos_elem = ET.SubElement(obj, "pos_in_world")
    pos_elem.text = f"{position[0]:.6f} {position[1]:.6f} {position[2]:.6f}"

    ori_elem = ET.SubElement(obj, "ori_in_world")
    ori_elem.text = f"{orientation[0]:.6f} {orientation[1]:.6f} {orientation[2]:.6f} {orientation[3]:.6f}"

    # 格式化 XML
    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    return xml_str


def create_meta_mat(position: np.ndarray, orientation: np.ndarray,
                    intrinsic_matrix: np.ndarray, factor_depth: float = 1000.0) -> dict:
    """
    创建 MAT 元数据文件
    """
    # 构建 4x4 变换矩阵
    from scipy.spatial.transform import Rotation
    r = Rotation.from_quat([orientation[1], orientation[2], orientation[3], orientation[0]])  # xyzw
    rot_matrix = r.as_matrix()

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rot_matrix
    pose[:3, 3] = position

    # poses 形状为 (3, 4, N)
    poses = pose[:3, :].reshape(3, 4, 1)

    meta = {
        "poses": poses,
        "cls_indexes": np.array([[1]], dtype=np.int32),
        "intrinsic_matrix": intrinsic_matrix,
        "factor_depth": np.array([[factor_depth]], dtype=np.float64),
    }

    return meta


def generate_scene(output_dir: str, scene_id: int, num_frames: int = 256,
                   image_size: Tuple[int, int] = (480, 640)):
    """
    生成一个场景的数据

    Args:
        output_dir: 输出目录
        scene_id: 场景 ID
        num_frames: 帧数
        image_size: 图像尺寸
    """
    scene_name = f"scene_{scene_id:04d}"
    scene_dir = os.path.join(output_dir, scene_name, "kinect")

    # 创建目录
    os.makedirs(os.path.join(scene_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(scene_dir, "depth"), exist_ok=True)
    os.makedirs(os.path.join(scene_dir, "label"), exist_ok=True)
    os.makedirs(os.path.join(scene_dir, "meta"), exist_ok=True)
    os.makedirs(os.path.join(scene_dir, "annotations"), exist_ok=True)

    # 相机内参
    fx, fy = 500.0, 500.0
    cx, cy = image_size[1] / 2, image_size[0] / 2
    intrinsic_matrix = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)

    # 保存相机内参
    np.save(os.path.join(scene_dir, "camK.npy"), intrinsic_matrix)

    # 场景中物体的基础位置（每个场景略有不同）
    base_obj_y = random.randint(180, 300)
    base_obj_x = random.randint(250, 390)
    base_depth = random.uniform(0.4, 0.6)

    print(f"  生成 {scene_name}...")

    for frame_idx in range(num_frames):
        frame_id = f"{frame_idx:04d}"

        # 物体位置随帧轻微变化（模拟相机移动或物体移动）
        obj_y = base_obj_y + random.randint(-20, 20)
        obj_x = base_obj_x + random.randint(-20, 20)
        obj_depth = base_depth + random.uniform(-0.05, 0.05)

        # 生成 RGB 图像
        rgb_img, obj_pos = create_random_rgb_image(image_size, (obj_y, obj_x))
        rgb_path = os.path.join(scene_dir, "rgb", f"{frame_id}.png")
        Image.fromarray(rgb_img).save(rgb_path)

        # 生成深度图像
        depth_img = create_depth_image(image_size, obj_pos, table_depth=obj_depth + 0.3)
        depth_path = os.path.join(scene_dir, "depth", f"{frame_id}.png")
        Image.fromarray(depth_img).save(depth_path)

        # 计算世界坐标
        world_pos = pixel_to_world(obj_y, obj_x, obj_depth, fx, fy, cx, cy)

        # 随机姿态（四元数）
        orientation = random_quaternion()

        # 生成标注 XML
        xml_content = create_annotation_xml(
            obj_id=1,
            obj_name="object_001",
            position=world_pos,
            orientation=orientation
        )
        xml_path = os.path.join(scene_dir, "annotations", f"{frame_id}.xml")
        with open(xml_path, "w") as f:
            f.write(xml_content)

        # 生成元数据 MAT
        meta = create_meta_mat(world_pos, orientation, intrinsic_matrix)
        meta_path = os.path.join(scene_dir, "meta", f"{frame_id}.mat")
        sio.savemat(meta_path, meta)

        # 生成空的 label 图像
        label_img = np.zeros(image_size, dtype=np.uint8)
        label_path = os.path.join(scene_dir, "label", f"{frame_id}.png")
        Image.fromarray(label_img).save(label_path)


def main():
    parser = argparse.ArgumentParser(description="生成模拟抓取数据集")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./demo_data",
        help="输出目录",
    )
    parser.add_argument(
        "--num_scenes",
        type=int,
        default=5,
        help="场景数量",
    )
    parser.add_argument(
        "--frames_per_scene",
        type=int,
        default=100,
        help="每个场景的帧数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )

    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 60)
    print("生成模拟抓取数据集")
    print("=" * 60)
    print(f"输出目录: {args.output_dir}")
    print(f"场景数量: {args.num_scenes}")
    print(f"每场景帧数: {args.frames_per_scene}")
    print(f"总样本数: {args.num_scenes * args.frames_per_scene}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 生成每个场景
    for scene_id in range(args.num_scenes):
        generate_scene(
            output_dir=args.output_dir,
            scene_id=scene_id,
            num_frames=args.frames_per_scene,
        )

    print("\n" + "=" * 60)
    print("数据生成完成!")
    print(f"数据目录: {args.output_dir}")
    print("=" * 60)
    print("\n使用方法:")
    print(f"  python train.py --data_root {args.output_dir}")
    print(f"  python evaluate.py --checkpoint checkpoints/best_model/model.pth --data_root {args.output_dir}")


if __name__ == "__main__":
    main()

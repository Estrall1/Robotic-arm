"""
GraspNet 数据集加载器
用于加载 RGB-D 图像和抓取标注数据
"""

import os
import glob
import numpy as np
import scipy.io as sio
import xml.etree.ElementTree as ET
from PIL import Image
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader


class GraspNetDataset(Dataset):
    """
    GraspNet 数据集加载器

    数据集结构:
    train_4/
    ├── scene_xxxx/
    │   ├── kinect/
    │   │   ├── rgb/          # RGB 图像 (PNG)
    │   │   ├── depth/        # 深度图像 (PNG, uint16)
    │   │   ├── label/        # 分割标签 (PNG)
    │   │   ├── meta/         # 元数据 (.mat)
    │   │   ├── annotations/  # XML 标注
    │   │   ├── camK.npy      # 相机内参
    │   │   └── camera_poses.npy
    │   ├── realsense/        # 类似结构
    │   └── object_id_list.txt
    """

    def __init__(
        self,
        data_root: str,
        camera: str = "kinect",
        split: str = "train",
        train_ratio: float = 0.8,
        image_size: Tuple[int, int] = (480, 640),
        max_samples_per_scene: Optional[int] = None,
        depth_scale: float = 1000.0,
    ):
        """
        初始化数据集

        Args:
            data_root: 数据集根目录 (如 /path/to/train_4)
            camera: 相机类型 ('kinect' 或 'realsense')
            split: 数据集划分 ('train', 'val', 'test')
            train_ratio: 训练集比例
            image_size: 输出图像大小 (H, W)
            max_samples_per_scene: 每个场景最大样本数
            depth_scale: 深度缩放因子
        """
        self.data_root = data_root
        self.camera = camera
        self.split = split
        self.image_size = image_size
        self.max_samples_per_scene = max_samples_per_scene
        self.depth_scale = depth_scale
        self.train_ratio = train_ratio

        # 获取所有场景
        self.scenes = self._get_scenes()

        # 划分数据集（现在返回所有场景）
        self.scenes = self._split_scenes(train_ratio)

        # 构建样本列表（在这里按帧划分）
        self.samples = self._build_sample_list()

        print(f"[{split}] 加载了 {len(self.scenes)} 个场景, {len(self.samples)} 个样本")

    def _get_scenes(self) -> List[str]:
        """获取所有场景目录"""
        scene_dirs = sorted(glob.glob(os.path.join(self.data_root, "scene_*")))
        return scene_dirs

    def _split_scenes(self, train_ratio: float) -> List[str]:
        """划分训练/验证/测试集 - 使用所有场景，按帧划分"""
        # 返回所有场景，不按场景划分
        # 实际的划分会在 _build_sample_list 中按帧进行
        return self._get_scenes()

    def _build_sample_list(self) -> List[Dict]:
        """构建样本列表，按帧划分训练/验证/测试集"""
        all_samples = []

        for scene_dir in self.scenes:
            rgb_dir = os.path.join(scene_dir, self.camera, "rgb")
            if not os.path.exists(rgb_dir):
                continue

            rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))

            if self.max_samples_per_scene:
                rgb_files = rgb_files[:self.max_samples_per_scene]

            for rgb_path in rgb_files:
                frame_id = os.path.splitext(os.path.basename(rgb_path))[0]

                sample = {
                    "scene_dir": scene_dir,
                    "frame_id": frame_id,
                    "rgb_path": rgb_path,
                    "depth_path": os.path.join(scene_dir, self.camera, "depth", f"{frame_id}.png"),
                    "label_path": os.path.join(scene_dir, self.camera, "label", f"{frame_id}.png"),
                    "meta_path": os.path.join(scene_dir, self.camera, "meta", f"{frame_id}.mat"),
                    "annotation_path": os.path.join(scene_dir, self.camera, "annotations", f"{frame_id}.xml"),
                    "camK_path": os.path.join(scene_dir, self.camera, "camK.npy"),
                }

                # 检查文件是否存在
                if os.path.exists(sample["rgb_path"]) and os.path.exists(sample["depth_path"]):
                    all_samples.append(sample)

        # 按帧划分数据集（每个场景的帧都会被划分）
        n_samples = len(all_samples)
        n_train = int(n_samples * self.train_ratio)
        n_val = (n_samples - n_train) // 2

        if self.split == "train":
            return all_samples[:n_train]
        elif self.split == "val":
            return all_samples[n_train:n_train + n_val]
        else:  # test
            return all_samples[n_train + n_val:]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: str) -> np.ndarray:
        """加载 RGB 图像"""
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        return np.array(img)

    def _load_depth(self, path: str) -> np.ndarray:
        """加载深度图像"""
        depth = np.array(Image.open(path))
        # 调整大小
        depth_pil = Image.fromarray(depth)
        depth_pil = depth_pil.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        depth = np.array(depth_pil).astype(np.float32) / self.depth_scale
        return depth

    def _load_meta(self, path: str) -> Dict:
        """加载元数据"""
        if os.path.exists(path):
            meta = sio.loadmat(path)
            return {
                "poses": meta["poses"],  # (3, 4, N) 物体姿态
                "cls_indexes": meta["cls_indexes"].flatten(),  # 物体类别索引
                "intrinsic_matrix": meta["intrinsic_matrix"],  # 相机内参
                "factor_depth": meta["factor_depth"].item(),  # 深度缩放因子
            }
        return {}

    def _load_annotation(self, path: str) -> List[Dict]:
        """加载 XML 标注"""
        objects = []
        if os.path.exists(path):
            tree = ET.parse(path)
            root = tree.getroot()

            for obj in root.findall("obj"):
                obj_data = {
                    "obj_id": int(obj.find("obj_id").text),
                    "obj_name": obj.find("obj_name").text,
                    "pos_in_world": np.array([float(x) for x in obj.find("pos_in_world").text.split()]),
                    "ori_in_world": np.array([float(x) for x in obj.find("ori_in_world").text.split()]),  # 四元数
                }
                objects.append(obj_data)

        return objects

    def _compute_grasp_pose(self, objects: List[Dict], meta: Dict) -> Dict:
        """
        从物体标注计算抓取姿态

        返回:
            grasp_pose: 包含位置和姿态的字典
        """
        if not objects:
            # 返回默认值
            return {
                "position": np.zeros(3, dtype=np.float32),
                "orientation": np.array([1, 0, 0, 0], dtype=np.float32),  # 单位四元数
                "gripper_width": 0.08,
                "quality": 0.0,
            }

        # 选择第一个物体作为抓取目标
        target_obj = objects[0]

        # 物体位置作为抓取点
        position = target_obj["pos_in_world"].astype(np.float32)

        # 物体姿态 (四元数 w, x, y, z)
        orientation = target_obj["ori_in_world"].astype(np.float32)

        # 根据物体大小估计夹爪宽度 (默认值)
        gripper_width = 0.08

        # 抓取质量 (可以根据实际情况调整)
        quality = 1.0

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": gripper_width,
            "quality": quality,
        }

    def __getitem__(self, idx: int) -> Dict:
        """获取单个样本"""
        sample = self.samples[idx]

        # 加载数据
        rgb = self._load_rgb(sample["rgb_path"])
        depth = self._load_depth(sample["depth_path"])
        meta = self._load_meta(sample["meta_path"])
        objects = self._load_annotation(sample["annotation_path"])

        # 计算抓取姿态
        grasp = self._compute_grasp_pose(objects, meta)

        # 转换为张量
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()  # (1, H, W)

        # 抓取标签
        grasp_label = np.concatenate([
            grasp["position"],      # x, y, z (3)
            grasp["orientation"],   # qw, qx, qy, qz (4)
            [grasp["gripper_width"]]  # width (1)
        ]).astype(np.float32)  # 总共 8 维

        return {
            "rgb": rgb_tensor,
            "depth": depth_tensor,
            "grasp_label": torch.from_numpy(grasp_label),
            "quality": torch.tensor([grasp["quality"]], dtype=torch.float32),
            "scene_id": os.path.basename(sample["scene_dir"]),
            "frame_id": sample["frame_id"],
        }


def custom_collate_fn(batch: List[Dict]) -> Dict:
    """
    自定义 collate 函数，处理不同大小的数据
    """
    rgb = torch.stack([item["rgb"] for item in batch])
    depth = torch.stack([item["depth"] for item in batch])
    grasp_label = torch.stack([item["grasp_label"] for item in batch])
    quality = torch.stack([item["quality"] for item in batch])
    scene_ids = [item["scene_id"] for item in batch]
    frame_ids = [item["frame_id"] for item in batch]

    return {
        "rgb": rgb,
        "depth": depth,
        "grasp_label": grasp_label,
        "quality": quality,
        "scene_id": scene_ids,
        "frame_id": frame_ids,
    }


def create_dataloaders(
    data_root: str,
    batch_size: int = 4,
    num_workers: int = 4,
    camera: str = "kinect",
    image_size: Tuple[int, int] = (480, 640),
    train_ratio: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器

    Args:
        data_root: 数据集根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        camera: 相机类型
        image_size: 图像大小
        train_ratio: 训练集比例

    Returns:
        train_loader, val_loader
    """
    train_dataset = GraspNetDataset(
        data_root=data_root,
        camera=camera,
        split="train",
        train_ratio=train_ratio,
        image_size=image_size,
    )

    val_dataset = GraspNetDataset(
        data_root=data_root,
        camera=camera,
        split="val",
        train_ratio=train_ratio,
        image_size=image_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # 测试数据集加载
    data_root = "/Users/new_boy/Desktop/train_4"

    dataset = GraspNetDataset(
        data_root=data_root,
        camera="kinect",
        split="train",
        max_samples_per_scene=10,
    )

    print(f"数据集大小: {len(dataset)}")

    # 测试单个样本
    sample = dataset[0]
    print(f"RGB shape: {sample['rgb'].shape}")
    print(f"Depth shape: {sample['depth'].shape}")
    print(f"Grasp label shape: {sample['grasp_label'].shape}")
    print(f"Grasp label: {sample['grasp_label']}")
    print(f"Quality: {sample['quality']}")
    print(f"Scene: {sample['scene_id']}, Frame: {sample['frame_id']}")
    print(f"Objects: {len(sample['objects'])}")

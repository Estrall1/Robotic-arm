"""
多数据集联合训练数据加载器 V3

支持:
1. GraspNet-1Billion (你已有)
2. ACRONYM (新增)
3. 多数据集混合训练
4. 在已有权重基础上继续训练
"""

import os
import glob
import h5py
import numpy as np
import scipy.io as sio
import xml.etree.ElementTree as ET
from PIL import Image, ImageEnhance, ImageFilter
from typing import Dict, List, Tuple, Optional, Union
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import random


# ============================================================
# 1. GraspNet 数据集 (你已有的)
# ============================================================

class GraspNetDataset(Dataset):
    """GraspNet-1Billion 数据集加载器"""

    POS_MEAN = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    POS_STD = np.array([0.3, 0.3, 0.3], dtype=np.float32)

    def __init__(
        self,
        data_root: str,
        camera: str = "kinect",
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        image_size: Tuple[int, int] = (480, 640),
        max_samples_per_scene: Optional[int] = None,
        depth_scale: float = 1000.0,
        augment: bool = True,
        normalize_labels: bool = True,
        seed: int = 42,
    ):
        self.data_root = data_root
        self.camera = camera
        self.split = split
        self.image_size = image_size
        self.max_samples_per_scene = max_samples_per_scene
        self.depth_scale = depth_scale
        self.augment = augment and (split == "train")
        self.normalize_labels = normalize_labels
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.dataset_name = "graspnet"

        self.samples = self._build_and_split_samples()
        print(f"[GraspNet-{split}] 加载了 {len(self.samples)} 个样本")

    def _build_and_split_samples(self) -> List[Dict]:
        """构建样本列表"""
        all_samples = []
        scene_dirs = sorted(glob.glob(os.path.join(self.data_root, "scene_*")))

        for scene_dir in scene_dirs:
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
                    "meta_path": os.path.join(scene_dir, self.camera, "meta", f"{frame_id}.mat"),
                    "annotation_path": os.path.join(scene_dir, self.camera, "annotations", f"{frame_id}.xml"),
                }
                if os.path.exists(sample["rgb_path"]) and os.path.exists(sample["depth_path"]):
                    all_samples.append(sample)

        random.seed(self.seed)
        random.shuffle(all_samples)

        n_samples = len(all_samples)
        n_train = int(n_samples * self.train_ratio)
        n_val = int(n_samples * self.val_ratio)

        if self.split == "train":
            return all_samples[:n_train]
        elif self.split == "val":
            return all_samples[n_train:n_train + n_val]
        else:
            return all_samples[n_train + n_val:]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: str) -> Image.Image:
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        return img

    def _load_depth(self, path: str) -> np.ndarray:
        depth = np.array(Image.open(path))
        depth_pil = Image.fromarray(depth)
        depth_pil = depth_pil.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        depth = np.array(depth_pil).astype(np.float32) / self.depth_scale
        return depth

    def _load_meta(self, path: str) -> Dict:
        if os.path.exists(path):
            try:
                meta = sio.loadmat(path)
                return {
                    "poses": meta.get("poses", None),
                    "cls_indexes": meta.get("cls_indexes", np.array([])).flatten(),
                    "intrinsic_matrix": meta.get("intrinsic_matrix", None),
                    "factor_depth": meta.get("factor_depth", np.array([[1000]])).item(),
                }
            except:
                pass
        return {}

    def _load_annotation(self, path: str) -> List[Dict]:
        objects = []
        if os.path.exists(path):
            try:
                tree = ET.parse(path)
                root = tree.getroot()
                for obj in root.findall("obj"):
                    obj_data = {
                        "obj_id": int(obj.find("obj_id").text),
                        "obj_name": obj.find("obj_name").text,
                        "pos_in_world": np.array([float(x) for x in obj.find("pos_in_world").text.split()]),
                        "ori_in_world": np.array([float(x) for x in obj.find("ori_in_world").text.split()]),
                    }
                    objects.append(obj_data)
            except:
                pass
        return objects

    def _augment_image(self, img: Image.Image, depth: np.ndarray) -> Tuple[Image.Image, np.ndarray, Dict]:
        transform_params = {"flip_h": False}

        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            depth = np.fliplr(depth).copy()
            transform_params["flip_h"] = True

        if random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(random.uniform(0.8, 1.2))

        if random.random() > 0.5:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(random.uniform(0.8, 1.2))

        if random.random() > 0.7:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

        if random.random() > 0.5:
            noise = np.random.normal(0, 0.01, depth.shape).astype(np.float32)
            depth = np.clip(depth + noise, 0, 10)

        return img, depth, transform_params

    def _transform_label(self, grasp: Dict, transform_params: Dict) -> Dict:
        position = grasp["position"].copy()
        orientation = grasp["orientation"].copy()

        if transform_params.get("flip_h", False):
            position[0] = -position[0]
            orientation[1] = -orientation[1]
            orientation[3] = -orientation[3]

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": grasp["gripper_width"],
            "quality": grasp["quality"],
        }

    def _compute_grasp_pose(self, objects: List[Dict], meta: Dict) -> Dict:
        if not objects:
            return {
                "position": np.zeros(3, dtype=np.float32),
                "orientation": np.array([1, 0, 0, 0], dtype=np.float32),
                "gripper_width": 0.08,
                "quality": 0.0,
            }

        target_obj = objects[0]
        position = target_obj["pos_in_world"].astype(np.float32)
        orientation = target_obj["ori_in_world"].astype(np.float32)
        orientation = orientation / (np.linalg.norm(orientation) + 1e-8)

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": 0.08,
            "quality": 1.0,
        }

    def _normalize_position(self, position: np.ndarray) -> np.ndarray:
        return (position - self.POS_MEAN) / self.POS_STD

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        rgb_img = self._load_rgb(sample["rgb_path"])
        depth = self._load_depth(sample["depth_path"])
        meta = self._load_meta(sample["meta_path"])
        objects = self._load_annotation(sample["annotation_path"])

        grasp = self._compute_grasp_pose(objects, meta)

        transform_params = {}
        if self.augment:
            rgb_img, depth, transform_params = self._augment_image(rgb_img, depth)
            grasp = self._transform_label(grasp, transform_params)

        rgb = np.array(rgb_img)
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()

        position = grasp["position"]
        if self.normalize_labels:
            position = self._normalize_position(position)

        grasp_label = np.concatenate([
            position,
            grasp["orientation"],
            [grasp["gripper_width"]]
        ]).astype(np.float32)

        return {
            "rgb": rgb_tensor,
            "depth": depth_tensor,
            "grasp_label": torch.from_numpy(grasp_label),
            "quality": torch.tensor([grasp["quality"]], dtype=torch.float32),
            "scene_id": os.path.basename(sample["scene_dir"]),
            "frame_id": sample["frame_id"],
            "dataset": self.dataset_name,
        }


# ============================================================
# 2. ACRONYM 数据集 (新增)
# ============================================================

class ACRONYMDataset(Dataset):
    """
    ACRONYM 数据集加载器

    ACRONYM 数据集格式 (HDF5):
    - grasps/qualities: 抓取质量分数
    - grasps/transforms: 4x4 抓取变换矩阵
    - object/file: 物体mesh文件路径
    - object/scale: 物体缩放
    """

    POS_MEAN = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    POS_STD = np.array([0.3, 0.3, 0.3], dtype=np.float32)

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        image_size: Tuple[int, int] = (480, 640),
        max_grasps_per_object: int = 10,
        augment: bool = True,
        normalize_labels: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            data_root: ACRONYM 数据集根目录 (包含 .h5 文件)
            split: train/val/test
            max_grasps_per_object: 每个物体最多采样的抓取数
        """
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.max_grasps_per_object = max_grasps_per_object
        self.augment = augment and (split == "train")
        self.normalize_labels = normalize_labels
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.dataset_name = "acronym"

        self.samples = self._build_and_split_samples()
        print(f"[ACRONYM-{split}] 加载了 {len(self.samples)} 个样本")

    def _build_and_split_samples(self) -> List[Dict]:
        """构建样本列表"""
        all_samples = []

        # 查找所有 .h5 文件
        h5_files = glob.glob(os.path.join(self.data_root, "**/*.h5"), recursive=True)

        if not h5_files:
            print(f"警告: 在 {self.data_root} 未找到 .h5 文件")
            return []

        for h5_path in h5_files:
            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'grasps/transforms' not in f or 'grasps/qualities' not in f:
                        continue

                    transforms = f['grasps/transforms'][:]
                    qualities = f['grasps/qualities'][:]

                    # 筛选成功的抓取 (quality > 0)
                    success_mask = qualities > 0
                    success_indices = np.where(success_mask)[0]

                    if len(success_indices) == 0:
                        continue

                    # 采样抓取
                    if len(success_indices) > self.max_grasps_per_object:
                        np.random.seed(self.seed)
                        selected = np.random.choice(
                            success_indices,
                            self.max_grasps_per_object,
                            replace=False
                        )
                    else:
                        selected = success_indices

                    for idx in selected:
                        sample = {
                            "h5_path": h5_path,
                            "grasp_idx": int(idx),
                            "transform": transforms[idx],
                            "quality": float(qualities[idx]),
                        }
                        all_samples.append(sample)

            except Exception as e:
                print(f"警告: 加载 {h5_path} 失败: {e}")
                continue

        # 打乱并划分
        random.seed(self.seed)
        random.shuffle(all_samples)

        n_samples = len(all_samples)
        n_train = int(n_samples * self.train_ratio)
        n_val = int(n_samples * self.val_ratio)

        if self.split == "train":
            return all_samples[:n_train]
        elif self.split == "val":
            return all_samples[n_train:n_train + n_val]
        else:
            return all_samples[n_train + n_val:]

    def __len__(self) -> int:
        return len(self.samples)

    def _transform_to_grasp(self, transform: np.ndarray) -> Dict:
        """将 4x4 变换矩阵转换为位置和四元数"""
        # 提取位置
        position = transform[:3, 3].astype(np.float32)

        # 提取旋转矩阵并转换为四元数
        rotation = transform[:3, :3]
        quat = self._rotation_matrix_to_quaternion(rotation)

        return {
            "position": position,
            "orientation": quat.astype(np.float32),
            "gripper_width": 0.08,
        }

    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """旋转矩阵转四元数 (w, x, y, z)"""
        trace = np.trace(R)

        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

        quat = np.array([w, x, y, z])
        return quat / (np.linalg.norm(quat) + 1e-8)

    def _generate_synthetic_rgbd(self, grasp: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        为 ACRONYM 生成合成 RGB-D 图像
        (ACRONYM 只有抓取标注，没有图像，需要生成占位图像)

        实际使用时，可以用渲染器生成真实图像
        这里使用简单的占位图像
        """
        h, w = self.image_size

        # 生成简单的合成图像 (灰色背景 + 随机噪声)
        rgb = np.ones((h, w, 3), dtype=np.uint8) * 128
        rgb = rgb + np.random.randint(-20, 20, (h, w, 3), dtype=np.int16)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        # 生成简单的深度图 (基于位置)
        depth = np.ones((h, w), dtype=np.float32) * grasp["position"][2]
        depth = depth + np.random.normal(0, 0.05, (h, w)).astype(np.float32)
        depth = np.clip(depth, 0.1, 2.0)

        return rgb, depth

    def _normalize_position(self, position: np.ndarray) -> np.ndarray:
        return (position - self.POS_MEAN) / self.POS_STD

    def _augment_grasp(self, grasp: Dict) -> Dict:
        """数据增强"""
        position = grasp["position"].copy()
        orientation = grasp["orientation"].copy()

        # 添加小的位置噪声
        if random.random() > 0.5:
            position += np.random.normal(0, 0.01, 3).astype(np.float32)

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": grasp["gripper_width"],
        }

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # 解析抓取姿态
        grasp = self._transform_to_grasp(sample["transform"])
        quality = sample["quality"]

        # 数据增强
        if self.augment:
            grasp = self._augment_grasp(grasp)

        # 生成合成 RGB-D
        rgb, depth = self._generate_synthetic_rgbd(grasp)

        # 转换为张量
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()

        # 归一化位置
        position = grasp["position"]
        if self.normalize_labels:
            position = self._normalize_position(position)

        grasp_label = np.concatenate([
            position,
            grasp["orientation"],
            [grasp["gripper_width"]]
        ]).astype(np.float32)

        return {
            "rgb": rgb_tensor,
            "depth": depth_tensor,
            "grasp_label": torch.from_numpy(grasp_label),
            "quality": torch.tensor([quality], dtype=torch.float32),
            "scene_id": os.path.basename(sample["h5_path"]).replace(".h5", ""),
            "frame_id": str(sample["grasp_idx"]),
            "dataset": self.dataset_name,
        }


# ============================================================
# 3. 多数据集联合加载器
# ============================================================

class MultiDatasetLoader:
    """
    多数据集联合训练加载器

    支持:
    - GraspNet-1Billion
    - ACRONYM
    - 可扩展其他数据集
    """

    def __init__(
        self,
        datasets_config: List[Dict],
        batch_size: int = 4,
        num_workers: int = 4,
        image_size: Tuple[int, int] = (480, 640),
        augment: bool = True,
        normalize_labels: bool = True,
    ):
        """
        Args:
            datasets_config: 数据集配置列表，每个元素为:
                {
                    "type": "graspnet" | "acronym",
                    "data_root": "/path/to/data",
                    "weight": 1.0,  # 采样权重
                    ...其他参数
                }
        """
        self.datasets_config = datasets_config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.augment = augment
        self.normalize_labels = normalize_labels

    def _create_dataset(self, config: Dict, split: str) -> Dataset:
        """创建单个数据集"""
        dataset_type = config.get("type", "graspnet")

        if dataset_type == "graspnet":
            return GraspNetDataset(
                data_root=config["data_root"],
                camera=config.get("camera", "kinect"),
                split=split,
                train_ratio=config.get("train_ratio", 0.8),
                val_ratio=config.get("val_ratio", 0.1),
                image_size=self.image_size,
                augment=self.augment,
                normalize_labels=self.normalize_labels,
            )
        elif dataset_type == "acronym":
            return ACRONYMDataset(
                data_root=config["data_root"],
                split=split,
                train_ratio=config.get("train_ratio", 0.8),
                val_ratio=config.get("val_ratio", 0.1),
                image_size=self.image_size,
                max_grasps_per_object=config.get("max_grasps_per_object", 10),
                augment=self.augment,
                normalize_labels=self.normalize_labels,
            )
        else:
            raise ValueError(f"未知数据集类型: {dataset_type}")

    def create_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """创建联合数据加载器"""
        train_datasets = []
        val_datasets = []
        test_datasets = []

        for config in self.datasets_config:
            train_datasets.append(self._create_dataset(config, "train"))
            val_datasets.append(self._create_dataset(config, "val"))
            test_datasets.append(self._create_dataset(config, "test"))

        # 合并数据集
        combined_train = ConcatDataset(train_datasets)
        combined_val = ConcatDataset(val_datasets)
        combined_test = ConcatDataset(test_datasets)

        print(f"\n联合数据集统计:")
        print(f"  训练集: {len(combined_train)} 样本")
        print(f"  验证集: {len(combined_val)} 样本")
        print(f"  测试集: {len(combined_test)} 样本")

        train_loader = DataLoader(
            combined_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=custom_collate_fn,
        )

        val_loader = DataLoader(
            combined_val,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )

        test_loader = DataLoader(
            combined_test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )

        return train_loader, val_loader, test_loader


def custom_collate_fn(batch: List[Dict]) -> Dict:
    """自定义 collate 函数"""
    rgb = torch.stack([item["rgb"] for item in batch])
    depth = torch.stack([item["depth"] for item in batch])
    grasp_label = torch.stack([item["grasp_label"] for item in batch])
    quality = torch.stack([item["quality"] for item in batch])
    scene_ids = [item["scene_id"] for item in batch]
    frame_ids = [item["frame_id"] for item in batch]
    datasets = [item["dataset"] for item in batch]

    return {
        "rgb": rgb,
        "depth": depth,
        "grasp_label": grasp_label,
        "quality": quality,
        "scene_id": scene_ids,
        "frame_id": frame_ids,
        "dataset": datasets,
    }


# ============================================================
# 4. 便捷函数
# ============================================================

def create_dataloaders_v2(
    data_root: str,
    batch_size: int = 4,
    num_workers: int = 4,
    camera: str = "kinect",
    image_size: Tuple[int, int] = (480, 640),
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    augment: bool = True,
    normalize_labels: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    兼容旧版 API - 单数据集加载
    """
    datasets_config = [{
        "type": "graspnet",
        "data_root": data_root,
        "camera": camera,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
    }]

    loader = MultiDatasetLoader(
        datasets_config=datasets_config,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        augment=augment,
        normalize_labels=normalize_labels,
    )

    return loader.create_dataloaders()


def create_multi_dataloaders(
    datasets_config: List[Dict],
    batch_size: int = 4,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (480, 640),
    augment: bool = True,
    normalize_labels: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建多数据集联合加载器

    Example:
        datasets_config = [
            {
                "type": "graspnet",
                "data_root": "/path/to/graspnet/train_4",
                "camera": "kinect",
            },
            {
                "type": "graspnet",
                "data_root": "/path/to/graspnet/train_1",
                "camera": "kinect",
            },
        ]

        train_loader, val_loader, test_loader = create_multi_dataloaders(datasets_config)
    """
    loader = MultiDatasetLoader(
        datasets_config=datasets_config,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        augment=augment,
        normalize_labels=normalize_labels,
    )

    return loader.create_dataloaders()


def create_graspnet_multi_dataloaders(
    data_roots: List[str],
    batch_size: int = 4,
    num_workers: int = 4,
    camera: str = "kinect",
    image_size: Tuple[int, int] = (480, 640),
    augment: bool = True,
    normalize_labels: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建多个 GraspNet 场景联合加载器 (简化版)

    Example:
        train_loader, val_loader, test_loader = create_graspnet_multi_dataloaders(
            data_roots=[
                "/path/to/graspnet/train_1",
                "/path/to/graspnet/train_4",
            ],
            batch_size=4,
        )
    """
    datasets_config = [
        {"type": "graspnet", "data_root": root, "camera": camera}
        for root in data_roots
    ]

    return create_multi_dataloaders(
        datasets_config=datasets_config,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        augment=augment,
        normalize_labels=normalize_labels,
    )


if __name__ == "__main__":
    # 测试单数据集
    print("测试单数据集加载...")
    train_loader, val_loader, test_loader = create_dataloaders_v2(
        data_root="/path/to/graspnet/train_4",
        batch_size=2,
    )

    # 测试多数据集
    print("\n测试多数据集加载...")
    datasets_config = [
        {
            "type": "graspnet",
            "data_root": "/path/to/graspnet/train_4",
            "camera": "kinect",
        },
        {
            "type": "acronym",
            "data_root": "/path/to/acronym",
            "max_grasps_per_object": 10,
        },
    ]

    train_loader, val_loader, test_loader = create_multi_dataloaders(
        datasets_config=datasets_config,
        batch_size=4,
    )

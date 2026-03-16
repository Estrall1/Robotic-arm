"""
GraspNet 数据集加载器 V2
增加数据增强、随机打乱、标签归一化
"""

import os
import glob
import numpy as np
import scipy.io as sio
import xml.etree.ElementTree as ET
from PIL import Image, ImageEnhance, ImageFilter
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
import random


class GraspNetDatasetV2(Dataset):
    """
    GraspNet 数据集加载器 V2

    改进：
    1. 数据增强（颜色、翻转、噪声）
    2. 随机打乱后划分数据集
    3. 标签归一化
    4. 深度图有效处理
    """

    # 位置归一化参数（根据数据集范围设置）
    POS_MEAN = np.array([0.0, 0.0, 0.5], dtype=np.float32)  # 位置均值
    POS_STD = np.array([0.3, 0.3, 0.3], dtype=np.float32)   # 位置标准差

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
        """
        初始化数据集

        Args:
            data_root: 数据集根目录
            camera: 相机类型
            split: 数据集划分 ('train', 'val', 'test')
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            image_size: 输出图像大小
            max_samples_per_scene: 每个场景最大样本数
            depth_scale: 深度缩放因子
            augment: 是否进行数据增强（仅训练集）
            normalize_labels: 是否归一化标签
            seed: 随机种子
        """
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

        # 构建并划分样本列表
        self.samples = self._build_and_split_samples()

        print(f"[{split}] 加载了 {len(self.samples)} 个样本 (augment={self.augment})")

    def _build_and_split_samples(self) -> List[Dict]:
        """构建样本列表并按随机打乱后划分"""
        all_samples = []

        # 获取所有场景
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

        # 使用固定随机种子打乱
        random.seed(self.seed)
        random.shuffle(all_samples)

        # 划分数据集
        n_samples = len(all_samples)
        n_train = int(n_samples * self.train_ratio)
        n_val = int(n_samples * self.val_ratio)

        if self.split == "train":
            return all_samples[:n_train]
        elif self.split == "val":
            return all_samples[n_train:n_train + n_val]
        else:  # test
            return all_samples[n_train + n_val:]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: str) -> Image.Image:
        """加载 RGB 图像"""
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        return img

    def _load_depth(self, path: str) -> np.ndarray:
        """加载深度图像"""
        depth = np.array(Image.open(path))
        depth_pil = Image.fromarray(depth)
        depth_pil = depth_pil.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        depth = np.array(depth_pil).astype(np.float32) / self.depth_scale
        return depth

    def _load_meta(self, path: str) -> Dict:
        """加载元数据"""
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
        """加载 XML 标注"""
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
        """
        数据增强

        Returns:
            augmented_img, augmented_depth, transform_params
        """
        transform_params = {"flip_h": False, "flip_v": False}

        # 1. 随机水平翻转
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            depth = np.fliplr(depth).copy()
            transform_params["flip_h"] = True

        # 2. 随机颜色增强
        if random.random() > 0.5:
            # 亮度
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(random.uniform(0.8, 1.2))

        if random.random() > 0.5:
            # 对比度
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(random.uniform(0.8, 1.2))

        if random.random() > 0.5:
            # 饱和度
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(random.uniform(0.8, 1.2))

        # 3. 随机高斯模糊
        if random.random() > 0.7:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

        # 4. 深度噪声
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.01, depth.shape).astype(np.float32)
            depth = depth + noise
            depth = np.clip(depth, 0, 10)

        return img, depth, transform_params

    def _transform_label(self, grasp: Dict, transform_params: Dict) -> Dict:
        """根据数据增强变换标签"""
        position = grasp["position"].copy()
        orientation = grasp["orientation"].copy()

        # 水平翻转时，x坐标取反
        if transform_params.get("flip_h", False):
            position[0] = -position[0]
            # 四元数也需要调整 (绕y轴的对称)
            orientation[1] = -orientation[1]  # qx
            orientation[3] = -orientation[3]  # qz

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": grasp["gripper_width"],
            "quality": grasp["quality"],
        }

    def _compute_grasp_pose(self, objects: List[Dict], meta: Dict) -> Dict:
        """从物体标注计算抓取姿态"""
        if not objects:
            return {
                "position": np.zeros(3, dtype=np.float32),
                "orientation": np.array([1, 0, 0, 0], dtype=np.float32),
                "gripper_width": 0.08,
                "quality": 0.0,
            }

        # 选择第一个物体
        target_obj = objects[0]
        position = target_obj["pos_in_world"].astype(np.float32)
        orientation = target_obj["ori_in_world"].astype(np.float32)

        # 归一化四元数
        orientation = orientation / (np.linalg.norm(orientation) + 1e-8)

        return {
            "position": position,
            "orientation": orientation,
            "gripper_width": 0.08,
            "quality": 1.0,
        }

    def _normalize_position(self, position: np.ndarray) -> np.ndarray:
        """归一化位置"""
        return (position - self.POS_MEAN) / self.POS_STD

    def _denormalize_position(self, position: np.ndarray) -> np.ndarray:
        """反归一化位置"""
        return position * self.POS_STD + self.POS_MEAN

    def __getitem__(self, idx: int) -> Dict:
        """获取单个样本"""
        sample = self.samples[idx]

        # 加载数据
        rgb_img = self._load_rgb(sample["rgb_path"])
        depth = self._load_depth(sample["depth_path"])
        meta = self._load_meta(sample["meta_path"])
        objects = self._load_annotation(sample["annotation_path"])

        # 计算抓取姿态
        grasp = self._compute_grasp_pose(objects, meta)

        # 数据增强
        transform_params = {}
        if self.augment:
            rgb_img, depth, transform_params = self._augment_image(rgb_img, depth)
            grasp = self._transform_label(grasp, transform_params)

        # 转换为numpy
        rgb = np.array(rgb_img)

        # 转换为张量
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()

        # 处理位置标签
        position = grasp["position"]
        if self.normalize_labels:
            position = self._normalize_position(position)

        # 抓取标签
        grasp_label = np.concatenate([
            position,
            grasp["orientation"],
            [grasp["gripper_width"]]
        ]).astype(np.float32)

        return {
            "rgb": rgb_tensor,
            "depth": depth_tensor,
            "grasp_label": torch.from_numpy(grasp_label),
            "quality_label": torch.tensor([grasp["quality"]], dtype=torch.float32),
            "obj_name": objects[0]["obj_name"] if objects else "unknown",
            "scene_id": os.path.basename(sample["scene_dir"]),
            "frame_id": sample["frame_id"],
        }


def custom_collate_fn(batch: List[Dict]) -> Dict:
    """自定义 collate 函数"""
    rgb = torch.stack([item["rgb"] for item in batch])
    depth = torch.stack([item["depth"] for item in batch])
    grasp_label = torch.stack([item["grasp_label"] for item in batch])
    quality_label = torch.stack([item["quality_label"] for item in batch])
    obj_names = [item["obj_name"] for item in batch]
    scene_ids = [item["scene_id"] for item in batch]
    frame_ids = [item["frame_id"] for item in batch]

    return {
        "rgb": rgb,
        "depth": depth,
        "grasp_label": grasp_label,
        "quality_label": quality_label,
        "obj_names": obj_names,
        "scene_id": scene_ids,
        "frame_id": frame_ids,
    }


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
    创建训练、验证和测试数据加载器
    """
    train_dataset = GraspNetDatasetV2(
        data_root=data_root,
        camera=camera,
        split="train",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        image_size=image_size,
        augment=augment,
        normalize_labels=normalize_labels,
    )

    val_dataset = GraspNetDatasetV2(
        data_root=data_root,
        camera=camera,
        split="val",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        image_size=image_size,
        augment=False,
        normalize_labels=normalize_labels,
    )

    test_dataset = GraspNetDatasetV2(
        data_root=data_root,
        camera=camera,
        split="test",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        image_size=image_size,
        augment=False,
        normalize_labels=normalize_labels,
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

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试
    data_root = "/Users/new_boy/Desktop/train_4"

    train_loader, val_loader, test_loader = create_dataloaders_v2(
        data_root=data_root,
        batch_size=2,
        augment=True,
    )

    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")

    # 测试一个batch
    batch = next(iter(train_loader))
    print(f"RGB shape: {batch['rgb'].shape}")
    print(f"Grasp label: {batch['grasp_label'][0]}")

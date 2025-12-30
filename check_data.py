"""
检查数据集标签是否正确加载
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import GraspNetDataset


def check_dataset(data_root: str, num_samples: int = 10):
    """检查数据集"""

    print(f"数据集路径: {data_root}")
    print("=" * 60)

    # 加载训练集
    train_dataset = GraspNetDataset(
        data_root=data_root,
        camera="kinect",
        split="train",
        train_ratio=0.8,
    )

    print(f"\n训练集样本数: {len(train_dataset)}")

    # 检查前几个样本
    print(f"\n检查前 {num_samples} 个样本的标签:")
    print("-" * 60)

    positions = []
    orientations = []

    for i in range(min(num_samples, len(train_dataset))):
        sample = train_dataset[i]

        grasp_label = sample["grasp_label"].numpy()
        position = grasp_label[:3]
        orientation = grasp_label[3:7]
        width = grasp_label[7]
        quality = sample["quality"].numpy()[0]

        positions.append(position)
        orientations.append(orientation)

        print(f"\n样本 {i} ({sample['scene_id']}, {sample['frame_id']}):")
        print(f"  位置 (x, y, z): [{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}]")
        print(f"  姿态 (四元数): [{orientation[0]:.4f}, {orientation[1]:.4f}, {orientation[2]:.4f}, {orientation[3]:.4f}]")
        print(f"  夹爪宽度: {width:.4f}")
        print(f"  质量: {quality:.4f}")

    # 统计信息
    positions = np.array(positions)
    orientations = np.array(orientations)

    print("\n" + "=" * 60)
    print("标签统计信息:")
    print("-" * 60)

    print(f"\n位置统计:")
    print(f"  X: min={positions[:, 0].min():.4f}, max={positions[:, 0].max():.4f}, mean={positions[:, 0].mean():.4f}")
    print(f"  Y: min={positions[:, 1].min():.4f}, max={positions[:, 1].max():.4f}, mean={positions[:, 1].mean():.4f}")
    print(f"  Z: min={positions[:, 2].min():.4f}, max={positions[:, 2].max():.4f}, mean={positions[:, 2].mean():.4f}")

    print(f"\n姿态统计 (四元数):")
    print(f"  W: min={orientations[:, 0].min():.4f}, max={orientations[:, 0].max():.4f}")
    print(f"  X: min={orientations[:, 1].min():.4f}, max={orientations[:, 1].max():.4f}")
    print(f"  Y: min={orientations[:, 2].min():.4f}, max={orientations[:, 2].max():.4f}")
    print(f"  Z: min={orientations[:, 3].min():.4f}, max={orientations[:, 3].max():.4f}")

    # 检查是否所有标签都一样（可能是标签加载问题）
    print("\n" + "=" * 60)
    print("检查标签多样性:")
    print("-" * 60)

    unique_positions = len(np.unique(positions, axis=0))
    unique_orientations = len(np.unique(orientations, axis=0))

    print(f"  不同的位置数: {unique_positions}/{num_samples}")
    print(f"  不同的姿态数: {unique_orientations}/{num_samples}")

    if unique_positions == 1:
        print("\n  ⚠️ 警告: 所有样本的位置标签都一样！可能是标签加载有问题。")
    if unique_orientations == 1:
        print("\n  ⚠️ 警告: 所有样本的姿态标签都一样！可能是标签加载有问题。")

    # 检查测试集
    print("\n" + "=" * 60)
    print("检查测试集:")
    print("-" * 60)

    test_dataset = GraspNetDataset(
        data_root=data_root,
        camera="kinect",
        split="test",
        train_ratio=0.8,
    )

    print(f"测试集样本数: {len(test_dataset)}")

    if len(test_dataset) > 0:
        test_sample = test_dataset[0]
        test_label = test_sample["grasp_label"].numpy()
        print(f"\n测试集第一个样本:")
        print(f"  位置: [{test_label[0]:.4f}, {test_label[1]:.4f}, {test_label[2]:.4f}]")
        print(f"  姿态: [{test_label[3]:.4f}, {test_label[4]:.4f}, {test_label[5]:.4f}, {test_label[6]:.4f}]")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="数据集路径")
    parser.add_argument("--num_samples", type=int, default=20, help="检查的样本数")
    args = parser.parse_args()

    check_dataset(args.data_root, args.num_samples)

"""
Qwen3-VL-8B 增强训练脚本 - 融合所有创新点

新增功能：
1. 强化学习微调 (RLHF)
2. 可解释性 (Prompt工程)
3. 知识引导增强
4. 推理速度优化

用于与 Qwen2.5-VL-7B 对比实验

模型下载：优先从魔搭社区(ModelScope)下载
"""

import os
import sys
import argparse
import yaml
import time
import math
import json
from datetime import datetime
from typing import Dict, Optional, List, Tuple
from collections import deque
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

# ============================================================
# 环境配置 - 确保从魔搭社区下载模型
# ============================================================

def setup_modelscope():
    """配置魔搭社区环境"""
    try:
        import modelscope
        print(f"✓ ModelScope 已安装 (版本: {modelscope.__version__})")

        # 设置缓存目录
        cache_dir = os.environ.get('MODELSCOPE_CACHE', './models')
        os.makedirs(cache_dir, exist_ok=True)
        print(f"✓ 模型缓存目录: {cache_dir}")

        return True
    except ImportError:
        print("=" * 60)
        print("⚠️  警告: ModelScope 未安装!")
        print("请运行以下命令安装:")
        print("  pip install modelscope")
        print("=" * 60)
        print("将尝试从 HuggingFace 下载模型...")
        return False

# 初始化时检查
MODELSCOPE_AVAILABLE = setup_modelscope()

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset_v2 import create_dataloaders_v2
from model_qwen3 import Qwen3GraspModel as Qwen3GraspModelV3  # Qwen3-VL模型


# ============================================================
# 1. 可解释性模块 - Prompt工程
# ============================================================

class PromptEngineer:
    """Prompt工程模块 - 设计和管理Prompt"""

    def __init__(self, config: Dict):
        self.config = config
        self.base_prompt = config.get("base_prompt", "")
        self.task_prompts = config.get("task_specific_prompts", {})

    def generate_grasp_prompt(self, object_info: Optional[Dict] = None) -> str:
        """生成抓取任务的Prompt"""
        prompt = self.base_prompt

        # 如果有物体信息，添加特定提示
        if object_info:
            if object_info.get("fragile", False):
                prompt += "\n" + self.task_prompts.get("fragile_object", "")
            if object_info.get("transparent", False):
                prompt += "\n" + self.task_prompts.get("transparent_object", "")
            if object_info.get("shape") == "irregular":
                prompt += "\n" + self.task_prompts.get("irregular_shape", "")

        return prompt

    def generate_explanation_prompt(self, grasp_pred: Dict) -> str:
        """生成解释生成的Prompt"""
        return self.config.get("explanation_prompt", "").format(
            position=grasp_pred.get("position", "N/A"),
            orientation=grasp_pred.get("orientation", "N/A"),
            width=grasp_pred.get("width", "N/A"),
            quality=grasp_pred.get("quality", "N/A")
        )


class ExplanationGenerator:
    """可解释性生成模块"""

    def __init__(self, model, config: Dict):
        self.model = model
        self.config = config
        self.enabled = config.get("enabled", False)
        self.generate_interval = config.get("generate_interval", 10)

    def generate_explanation(
        self,
        rgb: torch.Tensor,
        grasp_pred: Dict,
        prompt_engineer: PromptEngineer
    ) -> str:
        """生成抓取决策的解释"""
        if not self.enabled:
            return ""

        # 构建解释Prompt
        explanation_prompt = prompt_engineer.generate_explanation_prompt(grasp_pred)

        # 使用VLM生成解释（这里简化处理，实际需要调用VLM的generate方法）
        # explanation = self.model.generate_explanation(rgb, explanation_prompt)

        # 简化版：基于预测结果生成结构化解释
        explanation = self._generate_structured_explanation(grasp_pred)

        return explanation

    def _generate_structured_explanation(self, grasp_pred: Dict) -> str:
        """生成结构化解释"""
        position = grasp_pred.get("position", [0, 0, 0])
        quality = grasp_pred.get("quality", 0)

        explanation = f"""
【抓取位置】: ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f})
【质量评分】: {quality:.2f}
【推理过程】:
1. 根据物体几何特征选择稳定抓取点
2. 考虑物体重心分布和平衡性
3. 避免碰撞和滑落风险
【置信度】: {quality:.1%}
"""
        return explanation


# ============================================================
# 2. 知识引导模块
# ============================================================

class KnowledgeBase:
    """物体知识库"""

    def __init__(self, knowledge_path: str):
        self.knowledge_path = knowledge_path
        self.knowledge = self._load_knowledge()

    def _load_knowledge(self) -> Dict:
        """加载知识库"""
        if not os.path.exists(self.knowledge_path):
            print(f"⚠️  知识库文件不存在: {self.knowledge_path}")
            return {}

        with open(self.knowledge_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def get_object_info(self, object_name: str) -> Optional[Dict]:
        """获取物体信息"""
        objects = self.knowledge.get("objects", {})
        return objects.get(object_name, None)

    def get_grasp_strategy(self, object_name: str) -> Optional[Dict]:
        """获取抓取策略"""
        obj_info = self.get_object_info(object_name)
        if obj_info:
            return obj_info.get("grasp_strategy", None)
        return None

    def get_force_level(self, object_name: str) -> str:
        """获取推荐力度"""
        obj_info = self.get_object_info(object_name)
        if obj_info:
            return obj_info.get("force_level", "medium")
        return "medium"


class KnowledgeGuidedModule:
    """知识引导模块"""

    def __init__(self, config: Dict):
        self.enabled = config.get("enabled", False)

        if self.enabled:
            knowledge_path = config.get("knowledge_base_path", "")
            self.knowledge_base = KnowledgeBase(knowledge_path)
        else:
            self.knowledge_base = None

    def augment_prompt_with_knowledge(
        self,
        base_prompt: str,
        object_name: Optional[str] = None
    ) -> str:
        """用知识增强Prompt"""
        if not self.enabled or not object_name:
            return base_prompt

        obj_info = self.knowledge_base.get_object_info(object_name)
        if not obj_info:
            return base_prompt

        # 添加物体属性信息
        knowledge_text = f"\n\n【物体知识】:\n"
        knowledge_text += f"- 类别: {obj_info.get('category', 'unknown')}\n"
        knowledge_text += f"- 材质: {obj_info.get('material', 'unknown')}\n"
        knowledge_text += f"- 易碎性: {'是' if obj_info.get('fragile', False) else '否'}\n"
        knowledge_text += f"- 推荐力度: {obj_info.get('force_level', 'medium')}\n"

        strategy = obj_info.get("grasp_strategy", {})
        if strategy:
            knowledge_text += f"- 主要策略: {strategy.get('primary', 'unknown')}\n"
            if strategy.get("avoid"):
                knowledge_text += f"- 避免: {', '.join(strategy['avoid'])}\n"

        return base_prompt + knowledge_text

    def compute_knowledge_consistency_loss(
        self,
        grasp_pred: Dict,
        obj_names: Optional[List[str]] = None
    ) -> torch.Tensor:
        """
        计算知识一致性损失（可微分）

        约束:
        1. 夹爪宽度约束: fragile/gentle 物体 → 限制最大宽度
        2. 质量约束: fragile 物体 → 要求更高 quality score
        """
        if not self.enabled or not obj_names or self.knowledge_base is None:
            return torch.tensor(0.0)

        device = grasp_pred["width_pred"].device
        width_pred = grasp_pred["width_pred"].squeeze(-1)  # (B,)
        quality_pred = grasp_pred["quality_pred"].squeeze(-1)  # (B,)

        batch_loss = torch.tensor(0.0, device=device)
        valid_count = 0

        # 力度级别 → 最大宽度比例
        force_to_max_width = {
            "very_gentle": 0.04,  # 4cm
            "gentle": 0.05,       # 5cm
            "light": 0.07,        # 7cm
            "medium": 0.085,      # 8.5cm (无限制)
            "strong": 0.085,
        }
        # 力度级别 → 最低 quality 要求 (sigmoid 空间)
        force_to_min_quality = {
            "very_gentle": 0.8,
            "gentle": 0.7,
            "light": 0.5,
            "medium": 0.3,
            "strong": 0.2,
        }

        for i, name in enumerate(obj_names):
            if name == "unknown":
                continue

            obj_info = self.knowledge_base.get_object_info(name)
            if obj_info is None:
                continue

            force_level = obj_info.get("force_level", "medium")
            valid_count += 1

            # 宽度约束: relu(width_pred - max_width) 超限惩罚
            max_width = force_to_max_width.get(force_level, 0.085)
            width_violation = F.relu(width_pred[i] - max_width)
            batch_loss = batch_loss + width_violation

            # 质量约束: relu(min_quality - sigmoid(quality_pred)) 不足惩罚
            min_quality = force_to_min_quality.get(force_level, 0.3)
            quality_sigmoid = torch.sigmoid(quality_pred[i])
            quality_violation = F.relu(min_quality - quality_sigmoid)
            batch_loss = batch_loss + quality_violation

        if valid_count > 0:
            batch_loss = batch_loss / valid_count

        return batch_loss


# ============================================================
# 3. 强化学习模块 (RLHF)
# ============================================================

class RewardFunction:
    """奖励函数"""

    def __init__(self, config: Dict):
        self.config = config

        # 奖励权重
        self.position_weight = config.get("position_reward_weight", 2.0)
        self.orientation_weight = config.get("orientation_reward_weight", 1.0)
        self.quality_weight = config.get("quality_reward_weight", 0.5)
        self.efficiency_weight = config.get("efficiency_reward_weight", 0.3)
        self.safety_weight = config.get("safety_reward_weight", 0.5)

        # 阈值
        self.position_threshold = config.get("position_threshold_cm", 1.0) / 100.0  # 转换为米
        self.orientation_threshold = config.get("orientation_threshold_deg", 8.0)
        self.quality_threshold = config.get("quality_threshold", 0.8)

    def compute_reward(
        self,
        pred: Dict,
        target: Dict,
        inference_time: float = 0.0
    ) -> Tuple[float, Dict]:
        """
        计算奖励

        返回:
            total_reward: 总奖励
            reward_breakdown: 奖励分解
        """
        rewards = {}

        # 1. 位置奖励
        position_error = torch.norm(pred["position"] - target["position"], dim=-1).item()
        if position_error < self.position_threshold:
            position_reward = 1.0
        else:
            position_reward = max(0, 1.0 - position_error / (2 * self.position_threshold))
        rewards["position"] = position_reward * self.position_weight

        # 2. 姿态奖励
        # 计算四元数角度误差
        pred_quat = F.normalize(pred["orientation"], p=2, dim=-1)
        target_quat = F.normalize(target["orientation"], p=2, dim=-1)
        dot = torch.abs(torch.sum(pred_quat * target_quat, dim=-1))
        dot = torch.clamp(dot, 0, 1)
        orientation_error = 2 * torch.acos(dot) * 180 / np.pi  # 转换为度
        orientation_error = orientation_error.item()

        if orientation_error < self.orientation_threshold:
            orientation_reward = 1.0
        else:
            orientation_reward = max(0, 1.0 - orientation_error / (2 * self.orientation_threshold))
        rewards["orientation"] = orientation_reward * self.orientation_weight

        # 3. 质量奖励
        quality_score = pred["quality"].item()
        if quality_score > self.quality_threshold:
            quality_reward = 1.0
        else:
            quality_reward = quality_score / self.quality_threshold
        rewards["quality"] = quality_reward * self.quality_weight

        # 4. 效率奖励（推理速度）
        if inference_time > 0:
            # 假设目标推理时间为100ms
            target_time = 0.1
            if inference_time < target_time:
                efficiency_reward = 1.0
            else:
                efficiency_reward = max(0, 1.0 - (inference_time - target_time) / target_time)
            rewards["efficiency"] = efficiency_reward * self.efficiency_weight
        else:
            rewards["efficiency"] = 0.0

        # 5. 安全性奖励（简化版：基于质量分数）
        safety_reward = quality_score
        rewards["safety"] = safety_reward * self.safety_weight

        # 总奖励
        total_reward = sum(rewards.values())

        return total_reward, rewards

    def compute_differentiable_reward(
        self,
        pred: Dict,
        target: Dict,
    ) -> torch.Tensor:
        """
        计算可微分奖励 — 所有运算保持在 tensor 空间，保留梯度链

        Args:
            pred: 包含 position_pred, orientation_pred, quality_pred 的字典
            target: 包含 position, orientation 的字典

        Returns:
            reward: 可微分的标量 tensor
        """
        device = pred["position_pred"].device

        # 1. 位置奖励: exp(-position_error / threshold)
        position_error = torch.norm(
            pred["position_pred"] - target["position"], dim=-1
        )  # (B,)
        threshold_m = self.position_threshold  # 已经是米
        position_reward = torch.exp(-position_error / max(threshold_m, 1e-6))

        # 2. 姿态奖励: exp(-angle_error / threshold_rad)
        pred_quat = F.normalize(pred["orientation_pred"], p=2, dim=-1)
        target_quat = F.normalize(target["orientation"], p=2, dim=-1)
        dot = torch.abs(torch.sum(pred_quat * target_quat, dim=-1))
        dot = torch.clamp(dot, 0.0, 1.0 - 1e-7)
        angle_error_rad = 2.0 * torch.acos(dot)  # 弧度
        threshold_rad = self.orientation_threshold * np.pi / 180.0
        orientation_reward = torch.exp(-angle_error_rad / max(threshold_rad, 1e-6))

        # 3. 质量奖励: sigmoid(quality_pred)
        quality_reward = torch.sigmoid(pred["quality_pred"].squeeze(-1))

        # 加权汇总
        reward = (
            self.position_weight * position_reward
            + self.orientation_weight * orientation_reward
            + self.quality_weight * quality_reward
        ).mean()  # 标量

        return reward


class PPOBuffer:
    """PPO经验回放缓冲区"""

    def __init__(self, size: int = 10000):
        self.size = size
        self.buffer = deque(maxlen=size)

    def add(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """采样经验"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        return batch

    def __len__(self):
        return len(self.buffer)


class RLHFTrainer:
    """强化学习微调训练器"""

    def __init__(self, config: Dict):
        self.config = config
        self.enabled = config.get("enabled", False)
        self.warmup_epochs = config.get("warmup_epochs", 20)

        if self.enabled:
            self.reward_function = RewardFunction(config["reward_function"])

            # PPO配置
            ppo_config = config.get("ppo", {})
            self.ppo_enabled = ppo_config.get("enabled", False)
            if self.ppo_enabled:
                self.clip_epsilon = ppo_config.get("clip_epsilon", 0.2)
                self.value_coef = ppo_config.get("value_coef", 0.5)
                self.entropy_coef = ppo_config.get("entropy_coef", 0.01)

            # 经验回放
            replay_config = config.get("experience_replay", {})
            if replay_config.get("enabled", False):
                self.buffer = PPOBuffer(replay_config.get("buffer_size", 10000))
            else:
                self.buffer = None

    def compute_rl_loss(
        self,
        pred: Dict,
        target: Dict,
        epoch: int,
        inference_time: float = 0.0
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算强化学习损失（可微分版本）

        返回:
            rl_loss: RL损失（可微分 tensor）
            metrics: 指标字典
        """
        if not self.enabled or epoch < self.warmup_epochs:
            return torch.tensor(0.0, device=pred.get("position_pred", torch.tensor(0.0)).device), {}

        # 计算可微分奖励
        reward = self.reward_function.compute_differentiable_reward(pred, target)

        # 将奖励转换为损失（负奖励），保留梯度
        rl_loss = -reward

        metrics = {
            "rl_reward": reward.item(),
        }

        return rl_loss, metrics


# ============================================================
# 4. 推理速度优化模块
# ============================================================

class InferenceOptimizer:
    """推理速度优化器"""

    def __init__(self, config: Dict):
        self.config = config
        self.enabled = config.get("enabled", False)

        # 缓存配置
        caching_config = config.get("caching", {})
        self.caching_enabled = caching_config.get("enabled", False)
        if self.caching_enabled:
            self.cache_vlm_features = caching_config.get("cache_vlm_features", True)
            self.feature_cache = {}
            self.cache_size = caching_config.get("cache_size", 1000)

    def cache_features(self, key: str, features: torch.Tensor):
        """缓存特征"""
        if not self.caching_enabled:
            return

        if len(self.feature_cache) >= self.cache_size:
            # 移除最旧的缓存项
            self.feature_cache.pop(next(iter(self.feature_cache)))

        self.feature_cache[key] = features.detach().cpu()

    def get_cached_features(self, key: str) -> Optional[torch.Tensor]:
        """获取缓存的特征"""
        if not self.caching_enabled:
            return None

        return self.feature_cache.get(key, None)

    def measure_inference_time(self, model, rgb, depth):
        """测量推理时间"""
        if not self.enabled:
            return 0.0

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()

        with torch.no_grad():
            _ = model(rgb, depth)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()

        return end_time - start_time


# ============================================================
# 5. 可解释性损失模块
# ============================================================

class ExplainabilityLoss(nn.Module):
    """
    可解释性损失 — 利用粗-细预测结构

    两个子损失:
    1. 粗细一致性损失: fine_pred - coarse_pred 残差应尽量小
       → 鼓励 coarse 做主要工作，fine 只做微调
    2. 置信度校准损失: quality_score 应反映实际预测准确度
       → MSE(sigmoid(quality_pred), actual_accuracy.detach())
    """

    def __init__(self, consistency_weight: float = 1.0, calibration_weight: float = 1.0):
        super().__init__()
        self.consistency_weight = consistency_weight
        self.calibration_weight = calibration_weight

    def forward(
        self,
        position_pred: torch.Tensor,
        coarse_position_pred: torch.Tensor,
        quality_pred: torch.Tensor,
        target_position: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            position_pred: (B, 3) 精细位置预测
            coarse_position_pred: (B, 3) 粗糙位置预测
            quality_pred: (B, 1) 质量预测 (logit)
            target_position: (B, 3) 目标位置
        Returns:
            loss, metrics_dict
        """
        # 1. 粗细一致性损失: 残差的 L2 范数的均值
        residual = position_pred - coarse_position_pred
        consistency_loss = torch.norm(residual, dim=-1).mean()

        # 2. 置信度校准损失
        # 真实准确度: exp(-pos_error * 10), 范围 [0, 1]
        with torch.no_grad():
            pos_error = torch.norm(position_pred - target_position, dim=-1)  # (B,)
            actual_accuracy = torch.exp(-pos_error * 10.0)  # (B,)

        predicted_quality = torch.sigmoid(quality_pred.squeeze(-1))  # (B,)
        calibration_loss = F.mse_loss(predicted_quality, actual_accuracy)

        total_loss = (
            self.consistency_weight * consistency_loss
            + self.calibration_weight * calibration_loss
        )

        metrics = {
            "explain_consistency_loss": consistency_loss.item(),
            "explain_calibration_loss": calibration_loss.item(),
            "explain_loss": total_loss.item(),
        }

        return total_loss, metrics


# ============================================================
# 6. 增强训练器
# ============================================================

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """带预热的余弦退火学习率调度器"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """早停机制"""
    def __init__(self, patience: int = 20, min_delta: float = 0.0001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class EnhancedGraspTrainer:
    """增强抓取训练器 - 融合所有创新点"""

    # 位置反归一化参数
    POS_MEAN = np.array([0.0, 0.0, 0.5])
    POS_STD = np.array([0.3, 0.3, 0.3])

    def __init__(self, config: Dict, model_name: str = "qwen2.5"):
        self.config = config
        self.model_name = model_name

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 使用设备: {self.device}")

        if self.device == "cuda":
            print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU 内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        # 输出目录（添加模型名称后缀）
        base_dir = config["output"]["base_dir"]
        self.output_dir = f"{base_dir}_{model_name}"
        self.log_dir = f"{config['output']['log_dir']}_{model_name}"
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        print(f"📁 输出目录: {self.output_dir}")
        print(f"📝 日志目录: {self.log_dir}")

        # 初始化各个模块
        self._init_modules()

        # 创建数据加载器
        self._create_dataloaders()

        # 创建模型
        self._create_model()

        # 创建优化器
        self._create_optimizer()

        # 早停
        es_config = config["training"]["early_stopping"]
        self.early_stopping = EarlyStopping(
            patience=es_config.get("patience", 20),
            min_delta=es_config.get("min_delta", 0.0001),
            mode="min"
        )

        # 混合精度训练
        self.scaler = torch.amp.GradScaler('cuda') if config["training"]["mixed_precision"] else None

        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_position_error = float("inf")
        self.best_orientation_error = float("inf")

        # 历史记录
        self.history = {
            "train_losses": [],
            "val_losses": [],
            "position_errors": [],
            "orientation_errors": [],
            "rl_rewards": [],
            "inference_times": []
        }

        print("✅ 训练器初始化完成")

    def _init_modules(self):
        """初始化各个功能模块"""
        print("\n🔧 初始化功能模块...")

        # 1. Prompt工程
        prompt_config = self.config.get("explainability", {}).get("prompt_engineering", {})
        self.prompt_engineer = PromptEngineer(prompt_config) if prompt_config.get("enabled") else None
        if self.prompt_engineer:
            print("  ✓ Prompt工程模块已启用")

        # 2. 可解释性
        exp_config = self.config.get("explainability", {}).get("explanation_generation", {})
        self.explanation_enabled = exp_config.get("enabled", False)
        if self.explanation_enabled:
            print("  ✓ 可解释性模块已启用")

        # 3. 知识引导
        kg_config = self.config.get("knowledge_guided", {})
        self.knowledge_guided = KnowledgeGuidedModule(kg_config)
        if kg_config.get("enabled"):
            print("  ✓ 知识引导模块已启用")

        # 4. 强化学习
        rl_config = self.config.get("reinforcement_learning", {}).get("rlhf", {})
        self.rlhf_trainer = RLHFTrainer(rl_config)
        if rl_config.get("enabled"):
            print(f"  ✓ 强化学习模块已启用 (预热{rl_config.get('warmup_epochs', 20)}轮)")

        # 5. 推理优化
        opt_config = self.config.get("inference_optimization", {})
        self.inference_optimizer = InferenceOptimizer(opt_config)
        if opt_config.get("enabled"):
            print("  ✓ 推理优化模块已启用")

        # 6. 可解释性损失
        loss_config = self.config.get("loss", {})
        self.explainability_loss = ExplainabilityLoss(
            consistency_weight=loss_config.get("explain_consistency_weight", 1.0),
            calibration_weight=loss_config.get("explain_calibration_weight", 1.0),
        )
        print("  ✓ 可解释性损失模块已启用")

    def _create_dataloaders(self):
        """创建数据加载器"""
        print("\n📦 创建数据加载器...")
        data_config = self.config.get("data", {})

        self.train_loader, self.val_loader, self.test_loader = create_dataloaders_v2(
            data_root=data_config.get("data_root"),
            camera=data_config.get("camera", "kinect"),
            batch_size=data_config.get("batch_size", 4),
            num_workers=data_config.get("num_workers", 4),
            train_ratio=data_config.get("train_ratio", 0.8),
            val_ratio=data_config.get("val_ratio", 0.1),
            image_size=tuple(data_config.get("image_size", [480, 640])),
            augment=data_config.get("augment", False),
            normalize_labels=data_config.get("normalize_labels", True),
        )

        print(f"  ✓ 训练集: {len(self.train_loader.dataset)} 样本")
        print(f"  ✓ 验证集: {len(self.val_loader.dataset)} 样本")
        print(f"  ✓ 测试集: {len(self.test_loader.dataset)} 样本")

    def _create_model(self):
        """创建模型"""
        print("\n🤖 创建模型...")
        model_config = self.config.get("model", {})

        self.model = Qwen3GraspModelV3(
            model_path=model_config.get("model_path"),
            device=self.device,
            freeze_vision=model_config.get("freeze_vision", True),
            freeze_llm=model_config.get("freeze_llm", True),
            use_lora=model_config.get("use_lora", True),
            lora_r=model_config.get("lora_r", 32),
            lora_alpha=model_config.get("lora_alpha", 64),
            dropout=model_config.get("dropout", 0.1),
        )

        # 如果需要生成解释，保存模型引用
        if self.explanation_enabled:
            exp_config = self.config["explainability"]["explanation_generation"]
            self.explanation_generator = ExplanationGenerator(self.model, exp_config)

        print(f"  ✓ 模型: Qwen3-VL-8B-Instruct")
        print(f"  ✓ 设备: {self.device}")

    def _create_optimizer(self):
        """创建优化器和调度器"""
        print("\n⚙️  创建优化器...")
        train_config = self.config.get("training", {})

        # 获取学习率（强制转换为 float，防止 YAML 解析为字符串）
        lr = float(train_config.get("lr", 5e-5))
        min_lr = float(train_config.get("min_lr", 1e-6))
        weight_decay = float(train_config.get("weight_decay", 0.01))

        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # 学习率调度器
        num_training_steps = len(self.train_loader) * train_config.get("num_epochs", 100)
        num_warmup_steps = len(self.train_loader) * train_config.get("warmup_epochs", 5)

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=min_lr / lr,
        )

        print(f"  ✓ 优化器: AdamW")
        print(f"  ✓ 初始学习率: {lr}")
        print(f"  ✓ 预热步数: {num_warmup_steps}")

    def train_epoch(self, epoch: int) -> Dict:
        """训练一个epoch（含梯度累积 + 全部创新点损失）"""
        self.model.train()

        accum_steps = self.config["training"].get("gradient_accumulation_steps", 1)
        loss_config = self.config.get("loss", {})

        total_loss = 0.0
        total_rl_reward = 0.0
        total_knowledge_loss = 0.0
        total_explain_loss = 0.0
        total_inference_time = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality_label"].to(self.device)
            obj_names = batch.get("obj_names", None)

            inference_start = time.time()

            # ---------- 前向传播 ----------
            if self.scaler:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    outputs = self.model(rgb, depth, grasp_label, quality_label)
                    loss = outputs["total_loss"]

                    # 创新点 1: RLHF 可微分奖励损失
                    rl_loss, rl_metrics = self.rlhf_trainer.compute_rl_loss(
                        outputs,
                        {"position": grasp_label[:, :3], "orientation": grasp_label[:, 3:7]},
                        epoch,
                    )
                    loss = loss + rl_loss * loss_config.get("rl_policy_weight", 1.0)

                    # 创新点 2: 知识引导约束损失
                    knowledge_loss = self.knowledge_guided.compute_knowledge_consistency_loss(
                        outputs, obj_names
                    )
                    loss = loss + knowledge_loss * loss_config.get("knowledge_consistency_weight", 0.2)

                    # 创新点 3: 可解释性损失
                    explain_loss, explain_metrics = self.explainability_loss(
                        position_pred=outputs["position_pred"],
                        coarse_position_pred=outputs["coarse_position_pred"],
                        quality_pred=outputs["quality_pred"],
                        target_position=grasp_label[:, :3],
                    )
                    loss = loss + explain_loss * loss_config.get("explain_weight", 0.1)

                    # 梯度累积: 除以累积步数
                    loss = loss / accum_steps

                self.scaler.scale(loss).backward()

                # 梯度累积: 每 accum_steps 步执行一次优化
                if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["training"]["grad_clip"])
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(rgb, depth, grasp_label, quality_label)
                loss = outputs["total_loss"]

                # 创新点 1: RLHF 可微分奖励损失
                rl_loss, rl_metrics = self.rlhf_trainer.compute_rl_loss(
                    outputs,
                    {"position": grasp_label[:, :3], "orientation": grasp_label[:, 3:7]},
                    epoch,
                )
                loss = loss + rl_loss * loss_config.get("rl_policy_weight", 1.0)

                # 创新点 2: 知识引导约束损失
                knowledge_loss = self.knowledge_guided.compute_knowledge_consistency_loss(
                    outputs, obj_names
                )
                loss = loss + knowledge_loss * loss_config.get("knowledge_consistency_weight", 0.2)

                # 创新点 3: 可解释性损失
                explain_loss, explain_metrics = self.explainability_loss(
                    position_pred=outputs["position_pred"],
                    coarse_position_pred=outputs["coarse_position_pred"],
                    quality_pred=outputs["quality_pred"],
                    target_position=grasp_label[:, :3],
                )
                loss = loss + explain_loss * loss_config.get("explain_weight", 0.1)

                # 梯度累积: 除以累积步数
                loss = loss / accum_steps

                loss.backward()

                # 梯度累积: 每 accum_steps 步执行一次优化
                if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["training"]["grad_clip"])
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            self.scheduler.step()
            self.global_step += 1

            inference_time = time.time() - inference_start

            # 记录指标（还原累积除法对 loss 数值的影响）
            total_loss += loss.item() * accum_steps
            total_rl_reward += rl_metrics.get("rl_reward", 0.0)
            total_knowledge_loss += knowledge_loss.item() if torch.is_tensor(knowledge_loss) else knowledge_loss
            total_explain_loss += explain_metrics.get("explain_loss", 0.0)
            total_inference_time += inference_time
            num_batches += 1

            # 打印进度
            if (batch_idx + 1) % self.config["training"]["log_interval"] == 0:
                print(f"  Batch [{batch_idx+1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item()*accum_steps:.4f} "
                      f"RL: {rl_metrics.get('rl_reward', 0.0):.4f} "
                      f"Know: {knowledge_loss.item() if torch.is_tensor(knowledge_loss) else 0.0:.4f} "
                      f"Expl: {explain_metrics.get('explain_loss', 0.0):.4f} "
                      f"LR: {self.scheduler.get_last_lr()[0]:.2e} "
                      f"Time: {inference_time*1000:.1f}ms")

        avg_loss = total_loss / num_batches
        avg_reward = total_rl_reward / num_batches
        avg_knowledge = total_knowledge_loss / num_batches
        avg_explain = total_explain_loss / num_batches
        avg_time = total_inference_time / num_batches

        return {
            "loss": avg_loss,
            "rl_reward": avg_reward,
            "knowledge_loss": avg_knowledge,
            "explain_loss": avg_explain,
            "inference_time": avg_time,
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict:
        """验证"""
        self.model.eval()

        total_loss = 0.0
        position_errors = []
        orientation_errors = []

        for batch in self.val_loader:
            rgb = batch["rgb"].to(self.device)
            depth = batch["depth"].to(self.device)
            grasp_label = batch["grasp_label"].to(self.device)
            quality_label = batch["quality_label"].to(self.device)

            outputs = self.model(rgb, depth, grasp_label, quality_label)
            total_loss += outputs["total_loss"].item()

            # 计算误差
            pred_pos = outputs["position_pred"] * torch.tensor(self.POS_STD, device=self.device) + torch.tensor(self.POS_MEAN, device=self.device)
            target_pos = grasp_label[:, :3] * torch.tensor(self.POS_STD, device=self.device) + torch.tensor(self.POS_MEAN, device=self.device)
            pos_error = torch.norm(pred_pos - target_pos, dim=-1) * 100  # 转换为cm
            position_errors.extend(pos_error.cpu().numpy())

            # 姿态误差
            pred_quat = F.normalize(outputs["orientation_pred"], p=2, dim=-1)
            target_quat = F.normalize(grasp_label[:, 3:7], p=2, dim=-1)
            dot = torch.abs(torch.sum(pred_quat * target_quat, dim=-1))
            dot = torch.clamp(dot, 0, 1)
            ori_error = 2 * torch.acos(dot) * 180 / np.pi
            orientation_errors.extend(ori_error.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)
        avg_pos_error = np.mean(position_errors)
        avg_ori_error = np.mean(orientation_errors)

        return {
            "loss": avg_loss,
            "position_error": avg_pos_error,
            "orientation_error": avg_ori_error
        }

    def train(self):
        """训练主循环"""
        print(f"\n{'='*60}")
        print(f"🎯 开始训练 - {self.model_name.upper()}")
        print(f"{'='*60}\n")

        num_epochs = self.config["training"]["num_epochs"]
        start_epoch = self.current_epoch  # 支持从检查点恢复

        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch

            print(f"\n📅 Epoch [{epoch+1}/{num_epochs}]")
            print("-" * 60)

            # 训练
            train_metrics = self.train_epoch(epoch)
            print(f"  训练 - Loss: {train_metrics['loss']:.4f} "
                  f"RL Reward: {train_metrics['rl_reward']:.4f} "
                  f"Know: {train_metrics['knowledge_loss']:.4f} "
                  f"Expl: {train_metrics['explain_loss']:.4f} "
                  f"Time: {train_metrics['inference_time']*1000:.1f}ms")

            # 验证
            val_metrics = self.validate(epoch)
            print(f"  验证 - Loss: {val_metrics['loss']:.4f} "
                  f"Pos: {val_metrics['position_error']:.2f}cm "
                  f"Ori: {val_metrics['orientation_error']:.2f}°")

            # 记录历史
            self.history["train_losses"].append(train_metrics["loss"])
            self.history["val_losses"].append(val_metrics["loss"])
            self.history["position_errors"].append(val_metrics["position_error"])
            self.history["orientation_errors"].append(val_metrics["orientation_error"])
            self.history["rl_rewards"].append(train_metrics["rl_reward"])
            self.history["inference_times"].append(train_metrics["inference_time"])

            # 保存最佳模型
            if val_metrics["position_error"] < self.best_position_error:
                self.best_position_error = val_metrics["position_error"]
                self.best_orientation_error = val_metrics["orientation_error"]
                self.save_checkpoint("best_model")
                print(f"  ✨ 新的最佳模型！Pos: {self.best_position_error:.2f}cm")

            # 早停检查
            if self.config["training"]["early_stopping"]["enabled"]:
                if self.early_stopping(val_metrics["loss"]):
                    print(f"\n⛔ 早停触发 (epoch {epoch+1})")
                    break

        print(f"\n{'='*60}")
        print(f"✅ 训练完成！")
        print(f"{'='*60}")
        print(f"📊 最佳结果:")
        print(f"   位置误差: {self.best_position_error:.2f} cm")
        print(f"   姿态误差: {self.best_orientation_error:.2f}°")

    def save_checkpoint(self, name: str):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, name)
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
        self.model.save_checkpoint(
            path=checkpoint_path,
            optimizer=self.optimizer,
            epoch=self.current_epoch,
            val_loss=self.best_val_loss,
            position_error_cm=self.best_position_error,
            orientation_error_deg=self.best_orientation_error,
        )

        # 保存历史（转换 numpy 类型为 Python 原生类型）
        def convert_to_serializable(obj):
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        history_path = os.path.join(self.log_dir, "history.json")
        with open(history_path, 'w') as f:
            json.dump(convert_to_serializable(self.history), f, indent=2)


# ============================================================
# 7. 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Qwen3-VL增强训练")
    parser.add_argument("--config", type=str, default="configs/config_enhanced.yaml",
                        help="配置文件路径")
    parser.add_argument("--resume", type=str, default=None,
                        help="恢复训练的检查点路径")
    parser.add_argument("--data_root", type=str, default=None,
                        help="数据集根目录")
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 覆盖配置
    if args.data_root:
        config["data"]["data_root"] = args.data_root

    # 设置模型名称
    config["model_name"] = "qwen3"

    # 创建训练器
    trainer = EnhancedGraspTrainer(config, model_name="qwen3")

    # 如果指定了恢复训练，加载检查点
    if args.resume:
        print(f"\n📂 从检查点恢复训练: {args.resume}")
        epoch, val_loss = trainer.model.load_checkpoint(args.resume, trainer.optimizer)
        trainer.current_epoch = epoch + 1  # 从下一个 epoch 开始
        trainer.best_val_loss = val_loss
        # 尝试恢复更多指标
        checkpoint = torch.load(args.resume, map_location=trainer.device, weights_only=False)
        trainer.best_position_error = checkpoint.get("position_error_cm", float("inf"))
        trainer.best_orientation_error = checkpoint.get("orientation_error_deg", float("inf"))
        print(f"  从 epoch {epoch + 1} 继续训练")
        print(f"  最佳位置误差: {trainer.best_position_error:.2f} cm")
        print(f"  最佳姿态误差: {trainer.best_orientation_error:.2f}°\n")

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()

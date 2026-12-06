
"""CTDE-MASAC 的分散式 Gaussian Actor。"""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F
from gymnasium import spaces

from src.delay_encoder import DelayAwareGRUEncoder
from src.envs.observation import LEADER_FEATURE_SCALE


class GaussianActor(nn.Module):
    """单辆 Ego 的 DAROM-GRU + 随机策略。"""

    LOG_STD_BOUNDS = (-20.0, 2.0)

    def __init__(
        self,
        obs_dim=134,
        action_dim=2,
        action_scale=5.0,
        hidden_dim=256,
        nav_dim=0,
        actor_leader_features=False,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_scale = float(action_scale)

        if self.action_scale <= 0:
            raise ValueError("Invalid action scale")

        observation_space = spaces.Box(
            low=-5000.0,
            high=5000.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # 复用 DAROM 的延迟感知 GRU
        self.encoder = DelayAwareGRUEncoder(
            observation_space=observation_space,
            act_dim=2,
            hist_len=20,
            delay_dim=1,
            features_dim=256,
            gru_hidden=64,
            input_mode="antwerp_scaled_reversed",
            nav_dim=nav_dim,
            actor_leader_features=actor_leader_features,
        )

        self.policy = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean_head = nn.Linear(
            hidden_dim, action_dim
        )

        self.log_std_head = nn.Linear(
            hidden_dim, action_dim
        )

    def forward(self, observation, deterministic=False):
        """返回动作和经过 tanh 修正的 log probability。"""

        if observation.ndim != 2 or observation.shape[1] != self.obs_dim:
            raise ValueError(f"Expected observation (B, {self.obs_dim})")

        features = self.encoder(observation)
        hidden = self.policy(features)

        mean = self.mean_head(hidden)

        log_std = self.log_std_head(hidden)
        log_std = torch.clamp(log_std, *self.LOG_STD_BOUNDS)

        std = log_std.exp()
        distribution = Normal(mean, std)

        if deterministic:
            pre_tanh = mean
        else:
            # 重参数化采样，允许 Actor 反向传播
            pre_tanh = distribution.rsample()

        squashed = torch.tanh(pre_tanh)
        action = squashed * self.action_scale

        # tanh 的 Jacobian 修正，使用数值稳定公式
        log_det_tanh = 2.0 * (
            math.log(2.0)
            - pre_tanh
            - F.softplus(-2.0 * pre_tanh)
        )

        log_prob = (
            distribution.log_prob(pre_tanh)
            - log_det_tanh
            - math.log(self.action_scale)
        ).sum(dim=-1)

        return action, log_prob

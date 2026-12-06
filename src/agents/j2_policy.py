"""Single-Ego J2 policy variants and their shared joint Twin-Q."""

from dataclasses import dataclass
from math import log

import torch
from torch import nn
from torch.nn import functional as F

from src.agents.j2_darom_encoder import J2AsyncDAROMEncoder
from src.envs.j2_observation import (
    ACTOR_DIM, CONTROL_START, CRITIC_DIM, HISTORY_END, TRAFFIC_DIM, TRAFFIC_SCALE,
)


ACTION_SCALE = 5.0
CRITIC_STATE_DIMS = {"live": CRITIC_DIM, "actor_only": ACTOR_DIM, "live_actor": CRITIC_DIM + CONTROL_START - 3}
POLICY_WIDTHS = {"A": 256, "B": 160}


def effective_action(action, lateral_mask):
    lateral = torch.where(lateral_mask, action[:, 1], 0.0)
    return torch.stack((action[:, 0], lateral), dim=-1)


@dataclass(frozen=True)
class PolicySample:
    raw_action: torch.Tensor
    action: torch.Tensor
    log_prob_by_dim: torch.Tensor

    @property
    def log_prob(self):
        return self.log_prob_by_dim.sum(dim=-1)


class GaussianHead(nn.Module):
    def __init__(self, width, dimensions):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.mean = nn.Linear(width, dimensions)
        self.log_std = nn.Linear(width, dimensions)

    def forward(self, features, deterministic):
        hidden = self.mlp(features)
        distribution = torch.distributions.Normal(self.mean(hidden), self.log_std(hidden).clamp(-20.0, 2.0).exp())
        latent = distribution.loc if deterministic else distribution.rsample()
        # Density in the normalized tanh coordinates, before multiplying actions by 5.
        log_jacobian = 2 * (log(2) - latent - F.softplus(-2 * latent))
        return ACTION_SCALE * latent.tanh(), distribution.log_prob(latent) - log_jacobian

    def output_grad_norm(self, dimension):
        terms = [p.grad[dimension].square().sum() for layer in (self.mean, self.log_std)
                 for p in layer.parameters() if p.grad is not None]
        return float(torch.stack(terms).sum().sqrt()) if terms else 0.0


class J2Actor(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in POLICY_WIDTHS:
            raise ValueError(f"Unknown J2 actor variant: {variant}")
        self.variant = variant
        self.encoder = J2AsyncDAROMEncoder()
        width = POLICY_WIDTHS[variant]
        if variant == "A":
            self.shared = GaussianHead(width, 2)
        else:
            self.longitudinal = GaussianHead(width, 1)
            self.lateral = GaussianHead(width, 1)

    def forward(self, observation, lateral_mask, *, deterministic=False):
        if observation.ndim != 2 or lateral_mask.shape != observation.shape[:1] or lateral_mask.dtype != torch.bool:
            raise ValueError("J2 Actor expects batched observations and a boolean lateral mask per sample")
        features = self.encoder(observation)
        if self.variant == "A":
            raw, log_prob = self.shared(features, deterministic)
            return PolicySample(raw, effective_action(raw, lateral_mask), effective_action(log_prob, lateral_mask))

        lon_action, lon_log_prob = self.longitudinal(features, deterministic)
        indices = lateral_mask.nonzero(as_tuple=True)[0]
        lat_action = torch.zeros_like(lon_action)
        lat_log_prob = torch.zeros_like(lon_log_prob)
        if indices.numel():
            action, log_prob = self.lateral(features.index_select(0, indices), deterministic)
            lat_action = lat_action.index_copy(0, indices, action)
            lat_log_prob = lat_log_prob.index_copy(0, indices, log_prob)
        actions = torch.cat((lon_action, lat_action), dim=-1)
        return PolicySample(actions, actions, torch.cat((lon_log_prob, lat_log_prob), dim=-1))

    def output_grad_norms(self):
        if self.variant == "A":
            return self.shared.output_grad_norm(0), self.shared.output_grad_norm(1)
        return self.longitudinal.output_grad_norm(0), self.lateral.output_grad_norm(0)

    def parameter_counts(self):
        heads = (self.shared,) if self.variant == "A" else (self.longitudinal, self.lateral)
        return {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "policy_mlp": sum(p.numel() for head in heads for p in head.mlp.parameters()),
            "gaussian_outputs": sum(p.numel() for head in heads for layer in (head.mean, head.log_std)
                                    for p in layer.parameters()),
            "actor_total": sum(p.numel() for p in self.parameters()),
        }


class J2TwinQ(nn.Module):
    def __init__(self, mode="live"):
        super().__init__()
        if mode not in CRITIC_STATE_DIMS:
            raise ValueError(f"Unknown J2 critic mode: {mode}")
        self.mode = mode
        self.register_buffer("traffic_scale", torch.tensor(TRAFFIC_SCALE, dtype=torch.float32))
        width = CRITIC_STATE_DIMS[mode] + 2
        self.q1 = self._network(width)
        self.q2 = self._network(width)

    @staticmethod
    def _network(width):
        return nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, state, action, actor_obs=None):
        parts = []
        if self.mode != "actor_only":
            if state.shape != (len(action), CRITIC_DIM):
                raise ValueError("Expected a batch of live J2 observations")
            parts.extend((state[:, :TRAFFIC_DIM] / self.traffic_scale, state[:, TRAFFIC_DIM:]))
        if self.mode != "live":
            if actor_obs is None or actor_obs.shape != (len(action), ACTOR_DIM):
                raise ValueError("Expected a matching batch of J2 Actor observations")
            start = 0 if self.mode == "actor_only" else 3
            parts.extend((actor_obs[:, start:TRAFFIC_DIM] / self.traffic_scale[start:],
                          actor_obs[:, TRAFFIC_DIM:HISTORY_END] / ACTION_SCALE,
                          actor_obs[:, HISTORY_END:CONTROL_START] / 20.0))
            if self.mode == "actor_only":
                parts.append(actor_obs[:, CONTROL_START:])
        if action.ndim != 2 or action.shape[1] != 2:
            raise ValueError("Expected joint 2-dimensional J2 actions")
        inputs = torch.cat((*parts, action / ACTION_SCALE), dim=-1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)

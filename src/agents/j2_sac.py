"""One SAC update rule for both J2 Actor variants."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import nn

from src.agents.j2_policy import J2Actor, J2TwinQ, effective_action


@dataclass(frozen=True)
class J2SACConfig:
    gamma: float = .99
    tau: float = .005
    learning_rate: float = 3e-5
    initial_alpha: float = .01
    batch_size: int = 512
    replay_capacity: int = 1_000_000
    learning_starts: int = 100
    train_every: int = 1

    def __post_init__(self):
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("Invalid SAC discount or Polyak coefficient")
        if any(not isfinite(x) or x <= 0 for x in (self.learning_rate, self.initial_alpha)):
            raise ValueError("Invalid SAC learning rate or initial alpha")
        if not 0 < self.batch_size <= self.replay_capacity or self.learning_starts < 0 or self.train_every < 1:
            raise ValueError("Invalid SAC replay or update schedule")


def temperature_loss(log_alpha, log_prob, lateral_mask):
    target_entropy = -1.0 - lateral_mask.to(dtype=log_prob.dtype)
    return -(log_alpha * (log_prob.detach() + target_entropy)).mean()


def _backward(loss, optimizer, parameters, max_norm):
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite J2 SAC loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    return nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)


class J2SAC:
    def __init__(self, variant, config=J2SACConfig(), device="cpu", *, critic_mode="live"):
        self.config = config
        self.actor = J2Actor(variant).to(device)
        self.critic = J2TwinQ(critic_mode).to(device)
        self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(log(config.initial_alpha), dtype=torch.float32, device=device))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)

    def _policy_sample(self, obs, mask, bounds):
        if bounds is None:
            return self.actor(obs, mask), mask
        from src.j2_first_legal import map_sample
        active = mask & (bounds[:, 1] > bounds[:, 0])
        return map_sample(self.actor(obs, active), active, bounds), active

    @torch.no_grad()
    def td_target(self, batch):
        target = batch["reward"].clone()
        bootstrap = ~batch["terminated"]
        if bootstrap.any():
            bounds = batch.get("next_bounds")
            next_actor_obs = batch["next_actor_obs"][bootstrap]
            sample, _ = self._policy_sample(next_actor_obs, batch["next_lateral_mask"][bootstrap],
                                            bounds[bootstrap] if bounds is not None else None)
            q1, q2 = self.target_critic(batch["next_critic_obs"][bootstrap], sample.action, next_actor_obs)
            target[bootstrap] += self.config.gamma * (torch.minimum(q1, q2) - self.log_alpha.exp() * sample.log_prob)
        return target

    @torch.no_grad()
    def soft_update_target(self):
        for target, online in zip(self.target_critic.parameters(), self.critic.parameters()):
            target.lerp_(online, self.config.tau)

    def update(self, batch):
        mask = batch["lateral_mask"]
        current_action = effective_action(batch["action"], mask)
        target = self.td_target(batch)
        q1, q2 = self.critic(batch["critic_obs"], current_action, batch["actor_obs"])
        q1_loss, q2_loss = ((q1 - target).square().mean(), (q2 - target).square().mean())
        critic_grad = _backward(q1_loss + q2_loss, self.critic_optimizer, self.critic.parameters(), 10.0)
        self.critic_optimizer.step()
        self.soft_update_target()

        self.critic.requires_grad_(False)
        try:
            sample, active = self._policy_sample(batch["actor_obs"], mask, batch.get("bounds"))
            policy_q1, policy_q2 = self.critic(batch["critic_obs"], sample.action, batch["actor_obs"])
            actor_loss = (self.log_alpha.detach().exp() * sample.log_prob - torch.minimum(policy_q1, policy_q2)).mean()
            actor_grad = _backward(actor_loss, self.actor_optimizer, self.actor.parameters(), 10.0)
            lon_grad, lat_grad = self.actor.output_grad_norms()
            encoder_grad = torch.stack([p.grad.square().sum() for p in self.actor.encoder.parameters()]).sum().sqrt()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        with torch.no_grad():
            entropy_sample, active = self._policy_sample(batch["actor_obs"], mask, batch.get("bounds"))
        alpha_loss = temperature_loss(self.log_alpha, entropy_sample.log_prob, active)
        alpha_grad = _backward(alpha_loss, self.alpha_optimizer, [self.log_alpha], float("inf"))
        self.alpha_optimizer.step()
        lat_count = int(active.sum())
        lon_log_prob = float(entropy_sample.log_prob_by_dim[:, 0].mean())
        lat_log_prob = float(entropy_sample.log_prob_by_dim[:, 1].sum()) / lat_count if lat_count else None
        alpha = float(self.log_alpha.detach().exp())
        if not isfinite(alpha) or alpha <= 0:
            raise RuntimeError("Non-finite or zero J2 SAC alpha")
        return {
            "q1_loss": float(q1_loss.detach()), "q2_loss": float(q2_loss.detach()),
            "q1_mean": float(q1.detach().mean()), "q2_mean": float(q2.detach().mean()), "target_mean": float(target.mean()),
            "actor_loss": float(actor_loss.detach()), "alpha_loss": float(alpha_loss.detach()), "alpha": alpha,
            "lon_log_prob": lon_log_prob, "lat_log_prob": lat_log_prob,
            "lon_entropy": -lon_log_prob, "lat_entropy": -lat_log_prob if lat_log_prob is not None else None,
            "lon_output_grad_norm": lon_grad, "lat_output_grad_norm": lat_grad, "encoder_grad_norm": float(encoder_grad),
            "actor_grad_norm": float(actor_grad), "critic_grad_norm": float(critic_grad), "alpha_grad_norm": float(alpha_grad),
            "lateral_batch_count": lat_count,
        }

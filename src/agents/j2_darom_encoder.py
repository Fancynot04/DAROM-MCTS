"""DAROM-GRU encoder for the versioned J2 single-Ego observation."""

import torch
from torch import nn

from src.envs.j2_observation import (
    ACTOR_DIM, CONTROL_DIM, CONTROL_START, HISTORY_END, TRAFFIC_DIM, TRAFFIC_SCALE,
    observation_schema, validate_observation_schema,
)


class J2AsyncDAROMEncoder(nn.Module):
    features_dim = 256

    def __init__(self):
        super().__init__()
        self.register_buffer("observation_scale", torch.tensor(TRAFFIC_SCALE))
        self.obs_encoder = nn.Sequential(
            nn.Linear(TRAFFIC_DIM, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
        )
        self.gru = nn.GRU(2, 64, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64 + 1 + CONTROL_DIM, 128), nn.LayerNorm(128), nn.Tanh(),
            nn.Linear(128, self.features_dim), nn.LayerNorm(self.features_dim), nn.Tanh(),
        )

    def forward(self, obs):
        if obs.ndim not in (1, 2) or obs.shape[-1] != ACTOR_DIM:
            raise ValueError(f"Expected {ACTOR_DIM} features in the J2 observation layout")
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        traffic = self.obs_encoder(obs[:, :TRAFFIC_DIM] / self.observation_scale)
        history = obs[:, TRAFFIC_DIM:HISTORY_END].reshape(obs.shape[0], 20, 2).flip(1) / 5.0
        _, last_hidden = self.gru(history)
        age = obs[:, HISTORY_END:CONTROL_START] / 20.0
        controls = obs[:, CONTROL_START:]
        return self.fusion(torch.cat((traffic, last_hidden.squeeze(0), age, controls), dim=-1))

    def get_extra_state(self):
        return observation_schema()

    def set_extra_state(self, state):
        validate_observation_schema(state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Enforce the layout for nested and non-strict loads as well.
        validate_observation_schema(state_dict.get(prefix + "_extra_state"))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

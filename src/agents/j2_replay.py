"""Uniform replay for one J2 Ego, sampled at its 0.1 s control rate."""

from dataclasses import dataclass
from copy import deepcopy

import numpy as np

from src.envs.j2_observation import ACTOR_DIM, CRITIC_DIM, J2ObservationSnapshot


@dataclass(frozen=True)
class DecisionFrame:
    observation: J2ObservationSnapshot
    lateral_mask: bool


@dataclass(frozen=True)
class Transition:
    frame: DecisionFrame
    action: np.ndarray
    reward: float
    next_frame: DecisionFrame | None
    terminated: bool = False
    truncated: bool = False


class J2Replay:
    SHAPES = {
        "actor_obs": (ACTOR_DIM,), "critic_obs": (CRITIC_DIM,), "action": (2,), "lateral_mask": (),
        "reward": (), "next_actor_obs": (ACTOR_DIM,), "next_critic_obs": (CRITIC_DIM,),
        "next_lateral_mask": (), "terminated": (), "truncated": (),
    }
    FLAGS = frozenset(("lateral_mask", "next_lateral_mask", "terminated", "truncated"))

    def __init__(self, capacity, seed):
        if capacity <= 0:
            raise ValueError("J2 replay capacity must be positive")
        self.capacity = capacity
        self.size = self.position = self.lateral_count = 0
        self.rng = np.random.default_rng(seed)
        self.data = {key: np.empty((capacity, *shape), dtype=np.bool_ if key in self.FLAGS else np.float32)
                     for key, shape in self.SHAPES.items()}

    def __len__(self):
        return self.size

    def add(self, transition):
        frame, successor = transition.frame, transition.next_frame
        if transition.terminated == (successor is not None) or (transition.terminated and transition.truncated):
            raise ValueError("Only a true termination can omit the next observation")
        if successor and (successor.observation.active_step != frame.observation.active_step + 1
                          or not np.isclose(successor.observation.simulation_time - frame.observation.simulation_time,
                                            .1, rtol=0, atol=1e-6)):
            raise ValueError("J2 replay requires consecutive snapshots in the same episode")
        for item in (frame, successor):
            if item and (item.lateral_mask != bool(item.observation.actor[-1] == 0)
                         or item.observation.actor[-1] != item.observation.critic[-1]):
                raise ValueError("J2 replay mask does not match its observation phase")
        if not frame.lateral_mask and transition.action[1] != 0:
            raise ValueError("J2 replay requires a masked lateral action off-cycle")

        row = dict(actor_obs=frame.observation.actor, critic_obs=frame.observation.critic,
                   lateral_mask=frame.lateral_mask, action=transition.action, reward=transition.reward,
                   terminated=transition.terminated, truncated=transition.truncated,
                   next_actor_obs=successor.observation.actor if successor else np.zeros(ACTOR_DIM, dtype=np.float32),
                   next_critic_obs=successor.observation.critic if successor else np.zeros(CRITIC_DIM, dtype=np.float32),
                   next_lateral_mask=successor.lateral_mask if successor else False)
        if any(np.shape(value) != self.SHAPES[key] or not np.isfinite(value).all() for key, value in row.items()):
            raise ValueError("Invalid shape or non-finite field in J2 replay")
        if self.size == self.capacity:
            self.lateral_count -= int(self.data["lateral_mask"][self.position])
        for key, value in row.items():
            self.data[key][self.position] = value
        self.lateral_count += int(frame.lateral_mask)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def state_dict(self):
        import torch

        # Save occupied physical slots in place, including the write cursor after wraparound.
        return {"version": 1, "capacity": self.capacity, "size": self.size, "position": self.position,
                "lateral_count": self.lateral_count, "rng": deepcopy(self.rng.bit_generator.state),
                "data": {key: torch.from_numpy(values[:self.size]) for key, values in self.data.items()}}

    def load_state_dict(self, state):
        size, position = state["size"], state["position"]
        if (state["version"] != 1 or state["capacity"] != self.capacity or not 0 <= size <= self.capacity
                or not 0 <= position < self.capacity or (size < self.capacity and position != size)
                or set(state["data"]) != set(self.data)):
            raise ValueError("Incompatible J2 replay metadata")
        data = {}
        for key, target in self.data.items():
            values = state["data"][key].numpy()
            if values.shape != (size, *self.SHAPES[key]) or values.dtype != target.dtype:
                raise ValueError(f"Incompatible J2 replay field: {key}")
            data[key] = values
        lateral_count = int(np.count_nonzero(data["lateral_mask"]))
        if lateral_count != state["lateral_count"] or np.any(data["terminated"] & data["truncated"]):
            raise ValueError("Invalid J2 replay flags")
        self.rng.bit_generator.state = deepcopy(state["rng"])
        for key, values in data.items():
            self.data[key][:size] = values
        self.size, self.position, self.lateral_count = size, position, lateral_count

    def sample(self, batch_size, device, *, return_indices=False):
        import torch

        if not 0 < batch_size <= self.size:
            raise ValueError("Not enough J2 replay transitions")
        indices = self.rng.integers(self.size, size=batch_size)
        batch = {key: torch.from_numpy(array[indices]).to(device) for key, array in self.data.items()}
        return (batch, indices) if return_indices else batch

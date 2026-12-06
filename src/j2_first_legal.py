"""Opt-in static lateral domain for Original First. Bounds are in executor coordinates."""

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from src.agents.j2_policy import ACTION_SCALE
from src.agents.j2_replay import DecisionFrame, J2Replay
from src.j2_implicit_reward import ENTRY_HASHES, J2ImplicitRewardEnv


ACTION_VERSION = "j2_zero_centered_legal_v1"
KEEP_EDGE = ACTION_SCALE / 3 - 1e-4


def lateral_bounds(can_left, can_right):
    if not (can_left or can_right):
        return (0., 0.)
    return (-ACTION_SCALE if can_right else -KEEP_EDGE, ACTION_SCALE if can_left else KEEP_EDGE)


@dataclass(frozen=True)
class LegalFrame(DecisionFrame):
    bounds: tuple[float, float]
    mapping_log: dict = field(default_factory=dict, compare=False)


class FirstLegalEnv(J2ImplicitRewardEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.j2_world.runtime["action_version"] = ACTION_VERSION

    def decision_frame(self):
        frame = super().decision_frame()
        control = self.control_state("ego")
        plan = self.route_lane_plans["ego"]
        node = self._route_lane_position("ego")
        # Committed internal lanes map downstream for route accounting only.
        bounds = (0., 0.)
        if node and control.road and not control.road.startswith(":"):
            neighbors = plan.lateral_neighbors.get(node, ())
            index, lane = node
            bounds = lateral_bounds((index, lane + 1) in neighbors, (index, lane - 1) in neighbors)
        return LegalFrame(frame.observation, frame.lateral_mask, bounds)


def map_proposal(frame, action):
    """Map a warmup or policy proposal once, before history, executor and replay."""
    raw = action[1]
    lower, upper = frame.bounds
    # Match the actor tensor dtype during scaling, including its rounding.
    relative_scale = action.dtype.type(upper if raw >= 0 else -lower) / action.dtype.type(ACTION_SCALE)
    mapped = action.copy()
    mapped[1] = raw * relative_scale if frame.lateral_mask else 0.
    frame.mapping_log.update(before=float(raw), after=float(mapped[1]), bounds=frame.bounds)
    return mapped


def map_sample(sample, active, bounds):
    """The Gaussian head already accounts for tanh in normalized coordinates."""
    lateral = sample.raw_action[:, 1]
    relative_scale = torch.where(lateral >= 0, bounds[:, 1], -bounds[:, 0]) / ACTION_SCALE
    lateral = torch.where(active, lateral * relative_scale, 0.)
    action = torch.stack((sample.action[:, 0], lateral), dim=1)
    safe_scale = torch.where(active, relative_scale, 1.)
    lat_logp = torch.where(active, sample.log_prob_by_dim[:, 1] - safe_scale.log(), 0.)
    return replace(sample, action=action, raw_action=action,
                   log_prob_by_dim=torch.stack((sample.log_prob_by_dim[:, 0], lat_logp), dim=1))


class LegalReplay(J2Replay):
    SHAPES = {**J2Replay.SHAPES, "bounds": (2,), "next_bounds": (2,)}

    def add(self, transition):
        bounds = transition.frame.bounds
        successor = transition.next_frame
        next_bounds = successor.bounds if successor else (0., 0.)
        if not np.float32(bounds[0]) <= transition.action[1] <= np.float32(bounds[1]):
            raise ValueError("Replay action exceeds its decision domain")
        slot = self.position
        super().add(transition)
        self.data["bounds"][slot] = bounds
        self.data["next_bounds"][slot] = next_bounds

    def state_dict(self):
        return {**super().state_dict(), "version": 2, "action_version": ACTION_VERSION}

    def load_state_dict(self, state):
        if state.get("version") != 2 or state.get("action_version") != ACTION_VERSION:
            raise ValueError("First-Legal requires its own replay and static domains")
        super().load_state_dict({**state, "version": 1})


PRE_LEGAL_HASHES = {**ENTRY_HASHES, "src/agents/j2_sac.py": "a58332b1f4ab7fb1a6d874429c04f81d826520dd06904af803787f9ffcad084d"}
REVIEWED_ENTRY_HASHES = {
    "src/j2_training.py": "e5a625bbf796a59387ec9fd8d2e1f92af8332ed6b94c46761c73dc60d89d46b9",
    "src/j2_checkpoint.py": "5de7b404c1482cac95b4eb7b720be01180a21f701bc8f710a52455836b55993e",
    "src/agents/j2_sac.py": "fc074c8d81dd0c71f607f66655be4c9dc4a2a7be43fa934687d5a31338297502",
}

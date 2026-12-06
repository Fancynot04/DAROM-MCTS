"""J2 task-only rewards and per-active-step time cost."""

from dataclasses import asdict, dataclass
from math import isfinite

from src.envs.j2_learning import J2LearningEnv
from src.rewards.events import EMERGENCY_BRAKING_EVENT
from src.rewards.masac import MASACRewardConfig, MASACRewards


R0_VERSION = "j2_reward_r0_v1"
STEP_S = .1
# Legacy-only resume migration, pinned on both sides of the reviewed change.
PRE_R0_ENTRY_HASHES = {
    "src/j2_training.py": "1613813cd21fa5a416f664843c6457b263900f469de60fc71a054e4233a71385",
    "src/j2_checkpoint.py": "91b7529fa6bb47b8ca750731e397c8a907faa58fdd9c657bd05d7b9a183372cf",
}
R0_099_ENTRY_HASHES = {
    "src/j2_training.py": "f5fcb85b4658c6b5d87344e7e36e31ba72d4f01f77ea93c78dc519b5d21aff8e",
    "src/j2_checkpoint.py": "14626087bef874fe7a75b655f8afbd67a2331cb1676fefa2fa00db0ca1cbe341",
}
POST_R0_ENTRY_HASHES = {
    "src/j2_training.py": "256e6ffe89a5d5e316881d8f254438eeb0e2e797c119c3c537531f00176cb4c7",
    "src/j2_checkpoint.py": "c3a6339dc4fcc7854aab700e5bd05ae29ce7b0e690385d3534ff3c1dfd77064b",
}
LEGACY_ENTRY_PREDECESSORS = (PRE_R0_ENTRY_HASHES, R0_099_ENTRY_HASHES)
TERMINAL_REWARDS = {
    "Arrived": 50.,
    "Collision": -500.,
    "Missed Exit": -400.,
    EMERGENCY_BRAKING_EVENT: -400.,
    "Timeout": -400.,
}


@dataclass(frozen=True)
class R0Parameters:
    time_cost_per_second: float

    def __post_init__(self):
        cost = self.time_cost_per_second
        if isinstance(cost, bool) or not isfinite(cost) or cost <= 0:
            raise ValueError("R0 time cost must be finite and positive")


class R0Rewards(MASACRewards):
    """Reuse the shared once-per-episode merge detector and execution diagnostics."""

    def __init__(self, parameters):
        self.parameters = parameters
        super().__init__(MASACRewardConfig(following=False, rear_following=False, lane_change=False,
                                            efficiency=False, comfort=False, team=False,
                                            route_preparation=False))

    def empty(self):
        return {**super().empty(), "time": 0.}

    def terminal(self, event):
        return TERMINAL_REWARDS[event]

    def after_step(self, *args, **kwargs):
        # The shared environment calls after_step exactly once for each acting
        # Ego, including one removed by SUMO on the action's tick.
        values = super().after_step(*args, **kwargs)
        values["time"] = -self.parameters.time_cost_per_second * STEP_S
        return values


def components(values):
    task = values["task"] + values["merge"]
    time = values["time"]
    return dict(task=task, time=time, total=task + time)


class J2R0Env(J2LearningEnv):
    reward_version = R0_VERSION

    def __init__(self, *args, parameters, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_tracker = R0Rewards(parameters)
        self.route_preparation = None
        self.reward_parameters = asdict(parameters)

    def reset(self, seed=None):
        result = super().reset(seed)
        # This is checkpoint/evaluation provenance. It does not affect observations.
        self.j2_world.runtime.update(reward_version=self.reward_version,
                                     reward_parameters=dict(self.reward_parameters))
        return result

    def step(self, actions):
        obs, reward, terminated, truncated, infos = super().step(actions)
        info = infos["ego"]
        values = info["reward_components"]
        info["reward_events"] = {"merged": bool(values["merge"]), "terminal": info["terminal_reason"]}
        info["reward_components"] = components(values)
        return obs, reward, terminated, truncated, infos

    def reward_summary(self):
        result = super().reward_summary()
        result["reward_components"] = {key: components(value)
                                       for key, value in result["reward_components"].items()}
        return result

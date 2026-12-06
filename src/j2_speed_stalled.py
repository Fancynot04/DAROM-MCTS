"""Opt-in J2 task and saturated speed reward with traffic-aware Stalled termination."""

from src.envs.j2_learning import J2LearningEnv
from src.envs.stalled import BLOCK_GRACE_SECONDS, MIN_PROGRESS_M, WINDOW_SECONDS
from src.rewards.events import STALLED_PENALTY
from src.rewards.masac import MASACRewardConfig, MASACRewardProtocol, MASACRewards


SPEED_STALLED_VERSION = "j2_reward_speed_stalled_v1"
SPEED_STALLED_TERMINATION = "j2_task_stalled_terminal_v1"
# Reviewed entry-point changes only. Checks for other sources and the full
# reward, termination, SAC and traffic contracts remain strict.
SPEED_STALLED_ENTRY_HASHES = {
    "src/j2_training.py": "f073575d89a55390113ccdbb2eb46b1a79862a399abd6d8d9842e15cfb0c1a8b",
    "src/j2_checkpoint.py": "8d0c66c4a043b6871a49990ff40ae255fb446ae3c9931c4ce8b1799abcc78eb0",
}


class J2SpeedStalledEnv(J2LearningEnv):
    reward_version = SPEED_STALLED_VERSION
    termination_version = SPEED_STALLED_TERMINATION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        protocol = MASACRewardProtocol(efficiency_weight=.01, efficiency_reference_speed_mps=20.)
        self.reward_tracker = MASACRewards(
            MASACRewardConfig(following=False, rear_following=False, lane_change=False,
                              comfort=False, team=False, route_preparation=False),
            protocol,
        )
        self.route_preparation = None
        # The shared reset/step hooks initialize, sample, and adjudicate the detector.
        self.stalled_terminate = True
        self.stalled_shadow = True
        self.stalled_block_grace_s = BLOCK_GRACE_SECONDS
        self.stalled_match_route_links = True
        self.reward_parameters = {
            "efficiency_weight": protocol.efficiency_weight,
            "efficiency_reference_speed_mps": protocol.efficiency_reference_speed_mps,
            "stalled_window_s": WINDOW_SECONDS,
            "stalled_min_progress_m": MIN_PROGRESS_M,
            "stalled_block_grace_s": self.stalled_block_grace_s,
            "stalled_match_route_links": self.stalled_match_route_links,
            "stalled_penalty": STALLED_PENALTY,
        }

    def reset(self, seed=None):
        self.j2_world.runtime.update(reward_version=self.reward_version,
                                     reward_parameters=dict(self.reward_parameters),
                                     termination_version=self.termination_version)
        return super().reset(seed)

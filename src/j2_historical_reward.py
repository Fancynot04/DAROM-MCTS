"""Personal reward from experiment 2183b2 on the frozen J2 executor."""

from copy import deepcopy

from src.envs.j2_learning import J2LearningEnv
from src.envs.route_preparation import RoutePreparation
from src.rewards.masac import MASACRewardConfig, MASACRewardProtocol, MASACRewards


HISTORICAL_REWARD_VERSION = "j2_reward_2183b2_v1"
HISTORICAL_TERMINATION_VERSION = "j2_task_2183b2_stalled_terminal_v1"
# Permit only reviewed training/checkpoint entry-point changes on older contracts.
HISTORICAL_ENTRY_HASHES = {
    "src/j2_training.py": "9ca27e130c52d86f3b755206547c4dd785c8b8e2ce24fb82daaa33694c501102",
    "src/j2_checkpoint.py": "2c2e387a363929785266bd0c8f49ffac25b0f0308f778658628ca0720fe05a76",
}

REWARD_CONFIG = MASACRewardConfig(
    task=True, merge=True, following=True, rear_following=True, lane_change=True,
    efficiency=True, comfort=True, team=False, route_preparation=True,
    route_guidance=False, exit_retention=False, ttc_threshold=3.,
    following_lookahead=120., lane_change_weight=.5,
)
REWARD_PROTOCOL = MASACRewardProtocol(
    merge_on_success=False, merge_reward=5., terminal_penalty_scale=1.,
    collision_penalty=None, efficiency_weight=.01, efficiency_reference_speed_mps=20.,
    comfort_weight=.0025, route_guidance_weight=5.,
)
ROUTE_PREPARATION = dict(mode="linear_progress_v1", reward_scale=.02,
                         distance_scale_m=1000., reference_step_m=1.)
HISTORICAL_REWARD_PARAMETERS = dict(
    baseline_experiment="2183b2",
    baseline_source="ccc34a7ebc4774fa3eef8bdbd290602d815a17f4",
    baseline_checkpoint_sha256="fbcd6ff42182a9d6e683c3ce7d1c06d32ead7348f13d8597c36cfbce974dee16",
    route_preparation=ROUTE_PREPARATION,
    stalled=dict(window_s=10., min_progress_m=20., block_grace_s=3., penalty=-400.,
                 leader_range_m=50., junction_approach_m=20., route_aware=True),
)


class J2HistoricalRewardEnv(J2LearningEnv):
    reward_version = HISTORICAL_REWARD_VERSION
    termination_version = HISTORICAL_TERMINATION_VERSION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_tracker = MASACRewards(REWARD_CONFIG, REWARD_PROTOCOL)
        self.route_preparation = RoutePreparation(ROUTE_PREPARATION)
        self.stalled_terminate = True
        self.stalled_shadow = True
        self.stalled_block_grace_s = HISTORICAL_REWARD_PARAMETERS["stalled"]["block_grace_s"]
        self.stalled_match_route_links = True
        self.reward_parameters = deepcopy(HISTORICAL_REWARD_PARAMETERS)

    def reset(self, seed=None):
        self.j2_world.runtime.update(reward_version=self.reward_version,
                                     reward_parameters=deepcopy(self.reward_parameters),
                                     termination_version=self.termination_version)
        return super().reset(seed)

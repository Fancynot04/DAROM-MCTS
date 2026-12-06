"""Opt-in J2 reward with squared efficiency and near-exit preparation."""

from copy import deepcopy
from dataclasses import replace
from math import isfinite, tanh

from src.envs.route_preparation import RoutePreparation
from src.j2_historical_reward import (
    HISTORICAL_REWARD_PARAMETERS, J2HistoricalRewardEnv, REWARD_CONFIG, REWARD_PROTOCOL,
)
from src.rewards.masac import MASACRewards


NONLINEAR_REWARD_VERSION = "j2_reward_nonlinear_v1"
# Exact entry-point and shared-module revisions reviewed for older reward checkpoints.
NONLINEAR_COMPATIBLE_HASHES = {
    "src/j2_training.py": "eb60eb7c996b1929842d41593731d68dfbeba99d1cf70ec21c9d17c242f71a30",
    "src/j2_checkpoint.py": "2bc4303eca98169b87c842a1a4d5137a7040f3b5996237cf926fc88754550e3d",
    "src/envs/route_preparation.py": "9caa298e912cdbaa1391cfe1cc9cd421a2aa147435d6133557812979945f1863",
    "src/rewards/masac.py": "a0ab0c990727c5b434b7cd425aa1fcc01ff85cbea8a2a53aff9ab2acc102ce95",
}
NONLINEAR_CONFIG = replace(REWARD_CONFIG, comfort=False)
NONLINEAR_PROTOCOL = replace(REWARD_PROTOCOL, efficiency_weight=.015,
                             efficiency_reference_speed_mps=30., comfort_weight=0.)
NONLINEAR_REWARD_PARAMETERS = {
    **HISTORICAL_REWARD_PARAMETERS,
    "efficiency_shape": "clipped_square",
    "route_preparation": dict(mode="tanh_progress_v1", reward_scale=.02,
                              distance_scale_m=400., tanh_gain=2.,
                              readiness_changes=4, reference_step_m=1.,
                              distance_source="live_sumo_D3_entry"),
}


def unit_interval(value):
    return min(1., max(0., value))


def nonlinear_efficiency(speed):
    return NONLINEAR_PROTOCOL.efficiency_weight * unit_interval(
        speed / NONLINEAR_PROTOCOL.efficiency_reference_speed_mps
    ) ** 2


class NonlinearRewards(MASACRewards):
    def efficiency_reward(self, speed):
        return nonlinear_efficiency(speed)


class NonlinearRoutePreparation(RoutePreparation):
    def __init__(self):
        super().__init__(HISTORICAL_REWARD_PARAMETERS["route_preparation"])
        self.settings = NONLINEAR_REWARD_PARAMETERS["route_preparation"]
        self.mode = self.settings["mode"]

    def before_linear(self, conn, ego_id):
        sample = super().before_linear(conn, ego_id)
        if sample is None:
            return None
        distance = self._measurement(
            lambda: conn.vehicle.getDrivingDistance(ego_id, "D3", 0., 0), nonnegative=True,
        )
        return replace(sample, distance_m=distance)

    def linear_factors(self, sample):
        readiness = (unit_interval(1. - sample.demand / self.settings["readiness_changes"])
                     if sample.demand is not None else 0.)
        if sample.distance_m is None or not isfinite(sample.distance_m) or sample.distance_m < 0.:
            return readiness, 0.
        normalized = unit_interval(1. - sample.distance_m / self.settings["distance_scale_m"])
        gain = self.settings["tanh_gain"]
        return readiness, tanh(gain * normalized) / tanh(gain)


class J2NonlinearRewardEnv(J2HistoricalRewardEnv):
    reward_version = NONLINEAR_REWARD_VERSION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_tracker = NonlinearRewards(NONLINEAR_CONFIG, NONLINEAR_PROTOCOL)
        self.route_preparation = NonlinearRoutePreparation()
        self.reward_parameters = deepcopy(NONLINEAR_REWARD_PARAMETERS)

"""Versioned A/B observation layout for the fixed J2 O3 to D3 task."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from traci.exceptions import TraCIException


J2_ASYNC_OBS_V1 = "j2_async_obs_v1"
TRAFFIC_DIM = 93
HISTORY_END = 133
CONTROL_START = 134
CONTROL_DIM = 5
ACTOR_DIM = CONTROL_START + CONTROL_DIM
CRITIC_DIM = TRAFFIC_DIM + CONTROL_DIM
TRAFFIC_SCALE = (1000.0, 5.0, 30.0) + (50.0, 20.0, 30.0) * 30


def observation_schema():
    """JSON and checkpoint metadata identifying the layout, even for equal sizes."""
    traffic = [
        ["d3_entry_route_distance_m", 0, 1],
        ["primary_lane_index", 1, 2],
        ["ego_speed_mps", 2, 3],
    ]
    controls = ["lateral_position_div_1_6", "lateral_speed_div_1_0",
                "physical_lane_change", "nominally_live_request_direction", "lateral_cycle_div_5"]
    return {
        "version": J2_ASYNC_OBS_V1,
        "actor": traffic + [["delayed_neighbors", 3, TRAFFIC_DIM],
                            ["decision_intent_history", TRAFFIC_DIM, HISTORY_END],
                            ["observation_age_steps", HISTORY_END, CONTROL_START]]
        + [[name, index, index + 1] for index, name in enumerate(controls, CONTROL_START)],
        "critic": traffic + [["live_neighbors", 3, TRAFFIC_DIM]]
        + [[name, index, index + 1] for index, name in enumerate(controls, TRAFFIC_DIM)],
    }


def validate_observation_schema(schema):
    if schema != observation_schema():
        raise ValueError(f"Checkpoint requires observation version and layout {J2_ASYNC_OBS_V1}")


def remaining_d3_entry_distance(vehicle, ego_id, road):
    """SUMO route distance to position zero of D3, including internal links."""
    if road == "D3":
        return 0.0
    try:
        distance = vehicle.getDrivingDistance(ego_id, "D3", 0.0, 0)
    except TraCIException as exc:
        raise RuntimeError(f"{ego_id}: SUMO D3 entry distance query failed on {road}") from exc
    if not isfinite(distance) or distance < 0:
        raise RuntimeError(f"{ego_id}: invalid SUMO D3 entry distance {distance} on {road}")
    return distance


def lateral_features(state):
    physical = state.physical_request
    request = state.request
    physical_direction = physical.direction if physical else 0
    nominally_live = state.request_phase in ("live", "unknown")
    return np.asarray([
        state.lateral_position / 1.6,
        state.lateral_speed / 1.0,
        2 if state.physical_phase == "unknown" else physical_direction,
        request.direction if nominally_live else 0,
        state.cycle_phase / 5,
    ], dtype=np.float32)


@dataclass(frozen=True)
class J2ObservationSnapshot:
    """Paired inputs for the next action, from one simulation instant."""

    active_step: int
    simulation_time: float
    observation_age: int
    actor: np.ndarray
    critic: np.ndarray

    @classmethod
    def capture(cls, state, time, age, policy, traffic, ego):
        controls = lateral_features(state)
        actor = np.concatenate((policy, controls))
        critic = np.concatenate((traffic.reshape(-1), controls))
        actor[:3] = critic[:3] = ego
        actor.setflags(write=False)
        critic.setflags(write=False)
        return cls(state.active_step, time, age, actor, critic)

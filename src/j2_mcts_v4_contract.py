"""Opt-in J2 O3 → D3 observation and task outcomes for V4-A."""

from math import fsum, hypot, isfinite

from src.envs.control import MAX_ACCEL
from src.envs.j2_driving_samples import EGO, sample
from src.envs.route_lane_plan import UNREACHABLE_LANE_CHANGES
from src.envs.stalled import WINDOW_STEPS
from src.geometry import driving_axes, world_velocity
from src.j2_mcts import ACTION_ORDER, HARD_FIRST, TERMINAL_FAILURES, RouteCost
from src.j2_mcts_v4_tree import Outcome


NEIGHBORS = 30
REQUEST_PHASE = {"none": 0., "live": .33, "expired": .67, "unknown": 1.}
PHYSICAL_PHASE = {"idle": 0., "waiting": .33, "moving": .67, "unknown": 1.}


def scaled(value, scale):
    if not isfinite(value):
        raise ValueError("Invalid neighbor measurement")
    return min(1., max(-1., value / scale))


def live_features(env, frame, route, legal):
    """Keep the first 198 positions of j2_mcts_live_v1, including the legal mask."""
    ego = frame["ego"]
    if ego is None:
        raise RuntimeError("Cannot capture MCTS experience without Ego")
    signed = ego["min_lane_changes_signed"]
    station = route.station.position(ego)
    if station is None:
        raise RuntimeError("Cannot map the live Ego position onto the J2 route")
    ctl = env.control_state(EGO)
    request = ctl.request
    physical = ctl.physical_request
    target = physical or (request if ctl.request_phase in ("live", "unknown") else None)
    values = [
        ego["lane_position_m"] / 1000., ego["speed_mps"] / 30., ego["lane"] / 5.,
        ego["route_index"] / 4., float(ego["road"].startswith(":")),
        max(0., route.goal - station) / 1000.,
        (UNREACHABLE_LANE_CHANGES if signed is None else signed) / 5.,
        ctl.lateral_position / 1.6, ctl.lateral_speed,
        REQUEST_PHASE[ctl.request_phase], float(request.direction if request else 0),
        min(1., ctl.remaining_nominal_time or 0.), PHYSICAL_PHASE[ctl.physical_phase],
        (target.target_lane + 1) / 6. if target else 0., float(ctl.recovery_ready),
    ]

    assigned = set()
    for side in ("current", "left", "right"):
        lane = frame["lanes"][side]
        for role in ("front", "rear"):
            entries = lane[role]
            if entries is None:
                values.extend((0., 0., -1.))
                continue
            nearby = [item for item in entries if item["net_gap_m"] is not None and item["net_gap_m"] <= 100.]
            if not nearby:
                status = -1. if any(item["net_gap_m"] is None for item in entries) else 0.
                values.extend((0., 0., status))
                continue
            nearest = min(nearby, key=lambda item: (item["net_gap_m"], item["vehicle_id"]))
            assigned.add(nearest["vehicle_id"])
            values.extend((scaled(nearest["net_gap_m"], 100.), scaled(nearest["relative_speed_mps"], 30.), 1.))

    vehicle = env.world.conn.vehicle
    x, y = ego["xy_m"]
    forward, left = driving_axes(vehicle.getAngle(EGO))
    nearby = []
    for other in vehicle.getIDList():
        if other == EGO or other in assigned or other in frame["teleports"]:
            continue
        px, py = vehicle.getPosition(other)
        dx, dy = px - x, py - y
        distance = hypot(dx, dy)
        if distance > 50.:
            continue
        longitudinal = dx * forward[0] + dy * forward[1]
        lateral = dx * left[0] + dy * left[1]
        velocity = world_velocity(vehicle.getSpeed(other), vehicle.getAngle(other))
        relative_speed = float(velocity @ forward) - ego["speed_mps"]
        lane = vehicle.getLaneIndex(other) / 5. if vehicle.getRoadID(other) == ego["road"] else -1.
        nearby.append((distance, lateral, longitudinal, other, relative_speed, lane))
    selected = sorted(nearby)[:NEIGHBORS]
    for _, lateral, longitudinal, _, relative_speed, lane in sorted(selected, key=lambda item: item[1:4]):
        values.extend((scaled(longitudinal, 50.), scaled(lateral, 20.), scaled(relative_speed, 30.), lane, 1.))
    values.extend([0.] * (5 * (NEIGHBORS - len(selected))))
    values.extend(legal)

    # Read the detector's credited window without sampling again or committing pending progress.
    detector = env.stall_detectors[EGO]
    remaining = env.max_active_steps - env.active_steps[EGO]
    values.extend((
        ego["acceleration_mps2"] / MAX_ACCEL,
        max(0., route.split - station) / 1000.,
        remaining / env.max_active_steps,
        len(detector.clear_progress) / WINDOW_STEPS,
        max(0., fsum(detector.clear_progress)) / 100.,
        float(detector.block_started is not None),
    ))
    return tuple(map(float, values))


class J2Contract:
    version = "j2_mcts_v4_live_204_v1"
    obs_dim = 204

    @staticmethod
    def observe(env, legal):
        if len(legal) != len(ACTION_ORDER):
            raise ValueError("Expected the J2 joint action mask")
        return live_features(env, sample(env), RouteCost(env), legal)

    @staticmethod
    def outcome(env, terminal):
        # Respect J2's microstep priority, including a removal of the Ego on arrival.
        if terminal is None:
            if not env.has_pre_action_missed_exit():
                return None
            reason = "Missed Exit"
        else:
            reason = terminal["reason"]
        if reason == "Arrived":
            return Outcome(reason, True, False)
        if reason in TERMINAL_FAILURES:
            return Outcome(reason, False, reason in HARD_FIRST)
        raise RuntimeError(f"Unclassified J2 termination {reason!r}; no training label")


contract = J2Contract()

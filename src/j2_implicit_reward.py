"""Opt-in J2 implicit reward on the frozen Antwerp route."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from math import isfinite

from traci.constants import INVALID_DOUBLE_VALUE

from src.envs.j2_common import EGO_ROUTE
from src.j2_historical_reward import HISTORICAL_REWARD_PARAMETERS, J2HistoricalRewardEnv
from src.j2_nonlinear_reward import NONLINEAR_CONFIG, NONLINEAR_PROTOCOL, NonlinearRewards, unit_interval


IMPLICIT_REWARD_VERSION = "j2_reward_implicit_v2"
IMPLICIT_CONFIG = replace(NONLINEAR_CONFIG, rear_following=False, lane_change=False)
IMPLICIT_REWARD_PARAMETERS = dict(
    efficiency_shape="clipped_square", route_activation_m=960., route_saturation_m=480.,
    remaining_change_cost=.01, distance_reference="E77_end", front_ttc_weight=.1,
    stalled=deepcopy(HISTORICAL_REWARD_PARAMETERS["stalled"]),
)


def route_weight(distance):
    return unit_interval((960. - distance) / 480.) ** 2


class SplitDistance:
    """Longitudinal road coordinate up to the split, including via-lane chains."""

    def __init__(self, network, plan):
        if plan.route != EGO_ROUTE:
            raise ValueError(f"Unexpected J2 reward route {plan.route}")
        lengths = {lane["id"]: float(lane["length"])
                   for lanes in network.lanes.values() for lane in lanes.values()}
        self.start = {}
        downstream = 0.
        for index in reversed(range(plan.route.index("E77") + 1)):
            edge = plan.route[index]
            connector_lengths = set()
            for lane in network.lanes[edge].values():
                for chain in plan.passage_links[index, lane["id"]].values():
                    remaining = 0.
                    for via in reversed(chain):
                        remaining += lengths[via]
                        self.start[index, via] = downstream + remaining if edge != "E77" else 0.
                    connector_lengths.add(remaining)
            # All branch lengths agree on this frozen road network. Reject
            # ambiguous geometry instead of choosing an arbitrary future lane.
            road_lengths = {lengths[lane["id"]] for lane in network.lanes[edge].values()}
            if len(road_lengths) != 1 or len(connector_lengths) != 1:
                raise ValueError(f"Ambiguous J2 split distance on {edge}")
            downstream += road_lengths.pop() + (connector_lengths.pop() if edge != "E77" else 0.)
            for lane in network.lanes[edge].values():
                self.start[index, lane["id"]] = downstream
        for lane in network.lanes["D3"].values():
            self.start[plan.route.index("D3"), lane["id"]] = 0.

    def remaining(self, index, lane, along):
        if not isfinite(along) or along < 0:
            raise ValueError("Invalid physical lane position")
        return max(0., self.start[index, lane] - along)


def neighbor_sample(vehicle, ego_id, speed, lookahead, *, rear=False):
    result = (vehicle.getFollower if rear else vehicle.getLeader)(ego_id, lookahead)
    if (result is None and not rear) or result == ("", -1):
        return dict(status="no_vehicle", vehicle_id=None, gap_m=None, ttc_s=None)
    if not isinstance(result, (tuple, list)) or len(result) != 2 or not result[0]:
        raise ValueError(f"Invalid {'rear' if rear else 'front'} neighbor measurement")
    other, distance = result
    other_speed = vehicle.getSpeed(other)
    minimum = vehicle.getMinGap(other if rear else ego_id)
    if (distance is None or not isfinite(distance) or distance == INVALID_DOUBLE_VALUE
            or any(x is None or not isfinite(x) or x < 0 for x in (minimum, other_speed, speed))):
        raise ValueError(f"Invalid neighbor kinematics for {other}")
    gap = distance + minimum
    closing = other_speed - speed if rear else speed - other_speed
    return dict(status="closing" if closing > 0 else "not_closing", vehicle_id=other,
                gap_m=gap, ttc_s=max(0., gap) / closing if closing > 0 else None)


class ImplicitRewards(NonlinearRewards):
    def reset(self, ego_ids):
        super().reset(ego_ids)
        self.measurements = {}
        self.minimum = {}
        self.first_merge = self.exit_ready = self.e77_entry = None
        self.crossings = Counter()
        self.rear_stops = 0
        self.peak_change_risk = 0.

    def bind(self, network, plan):
        self.plan = plan
        self.geometry = SplitDistance(network, plan)

    def location(self, conn, ego_id):
        vehicle = conn.vehicle
        index = vehicle.getRouteIndex(ego_id)
        lane = vehicle.getLaneID(ego_id)
        along = vehicle.getLanePosition(ego_id)
        position = self.plan.position(vehicle, ego_id)
        return dict(road=vehicle.getRoadID(ego_id), lane=lane, lane_position_m=along,
                    time_s=conn.simulation.getTime(),
                    distance_to_exit_split=self.geometry.remaining(index, lane, along),
                    remaining_lane_changes=abs(self.plan.signed_changes[position]))

    def before_step(self, conn, ego_id, control, *, execution=None):
        vehicle = conn.vehicle
        speed = vehicle.getSpeed(ego_id)
        if speed is None or not isfinite(speed) or speed < 0:
            raise ValueError("Invalid Ego speed")
        location = self.location(conn, ego_id)
        weight = route_weight(location["distance_to_exit_split"])
        front = neighbor_sample(vehicle, ego_id, speed, self.config.following_lookahead)
        rear = neighbor_sample(vehicle, ego_id, speed, self.config.following_lookahead, rear=True)
        for side, neighbor in (("front", front), ("rear", rear)):
            for field in ("gap_m", "ttc_s"):
                value = neighbor[field]
                key = f"min_{side}_{field}"
                if value is not None:
                    self.minimum[key] = min(self.minimum.get(key, value), value)
        ttc = front["ttc_s"]
        risk = unit_interval(1. - ttc / self.config.ttc_threshold) if ttc is not None else 0.
        values = self.empty()
        values.update(efficiency=self.efficiency_reward(speed), following=-.1 * risk,
                      route_preparation=-.01 * weight * location["remaining_lane_changes"])
        self.measurements[ego_id] = dict(**location, route_weight=weight, front=front, rear=rear)
        self.following_risks[ego_id] = dict(ttc_risk=risk, following_reward=values["following"])
        request = execution.reward_change
        risk = (self.lane_change_risk(conn, ego_id, request, vehicle.getLaneIndex(ego_id), speed)
                if request is not None else 0.)
        self.samples[ego_id] = values, None, risk, request

    def _score_execution(self, conn, ego_id, execution, events, before, risk, on_road):
        # Retain the source/target safety measurements of the old executor
        # without charging its cumulative risk penalty.
        for event in events:
            if event.event not in ("started", "completed", "interrupted", "unknown"):
                continue
            if event.event != "started":
                self._score_execution_event(conn, ego_id, event.event_id, event.request, before, risk, on_road)
            self._log_execution_event(event)
        if execution.motion_event_id is not None and execution.reward_change is not None:
            self._score_execution_event(conn, ego_id, execution.motion_event_id, execution.reward_change,
                                        before, risk, on_road)
            self.peak_change_risk = max(self.peak_change_risk, self.execution_risks[execution.motion_event_id])
        return 0.

    def _log_execution_event(self, event):
        super()._log_execution_event(event)
        record = self.lane_change_events[-1]
        self.peak_change_risk = max(self.peak_change_risk, record["max_risk"])
        record["cumulative_penalty"] = 0.

    def after_step(self, conn, ego_id, on_road, needs_merge, **kwargs):
        values = super().after_step(conn, ego_id, on_road, needs_merge, **kwargs)
        before = self.measurements[ego_id]
        rear = before["rear"]["vehicle_id"]
        if rear and rear in conn.simulation.getEmergencyStoppingVehiclesIDList():
            self.rear_stops += 1
        # The shared post-step adjudicator handles a physically unreachable lane.
        if on_road and self.plan.position(conn.vehicle, ego_id) in self.plan.signed_changes:
            after = self.location(conn, ego_id)
            road = after["road"]
            if values["merge"]:
                self.first_merge = after
            if road == before["road"] and not road.startswith(":") and after["lane"] != before["lane"]:
                self.crossings[road] += 1
            if road == "E77" and self.e77_entry is None:
                self.e77_entry = after
            if after["remaining_lane_changes"]:
                self.exit_ready = None
            elif road in ("E76", "E77") and self.exit_ready is None and self.lane_change_settled(conn, ego_id):
                self.exit_ready = after
        return values


def components(values):
    return dict(r_eff=values["efficiency"], r_route=values["route_preparation"],
                r_ttc_front=values["following"], r_merge=values["merge"],
                r_terminal=values["task"], reward_total=sum(values.values()))


class J2ImplicitRewardEnv(J2HistoricalRewardEnv):
    reward_version = IMPLICIT_REWARD_VERSION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.route_preparation = None
        self.reward_tracker = ImplicitRewards(IMPLICIT_CONFIG, NONLINEAR_PROTOCOL)
        self.reward_parameters = deepcopy(IMPLICIT_REWARD_PARAMETERS)

    def reset(self, seed=None):
        result = super().reset(seed)
        self.reward_tracker.bind(self.lane_network, self.route_lane_plans["ego"])
        return result

    def step(self, actions):
        result = super().step(actions)
        info = result[-1]["ego"]
        info["reward_components"] = components(info["reward_components"])
        info["implicit_reward_state"] = self.reward_tracker.measurements.pop("ego", None)
        return result

    def reward_summary(self):
        result = super().reward_summary()
        tracker = self.reward_tracker
        result["reward_components"] = {ego: components(values) for ego, values in tracker.totals.items()}
        result["implicit_driving_metrics"] = dict(
            first_merge=tracker.first_merge, exit_preparation=tracker.exit_ready,
            e77_entry=tracker.e77_entry,
            same_road_lane_crossings={edge: tracker.crossings[edge] for edge in EGO_ROUTE},
            rear_emergency_stop_ticks=tracker.rear_stops, max_lane_change_risk=tracker.peak_change_risk,
            **{f"min_{side}_{field}": tracker.minimum.get(f"min_{side}_{field}")
               for side in ("front", "rear") for field in ("gap_m", "ttc_s")},
        )
        return result


# Reviewed entry-point revisions for exact resume of pre-v2 reward configurations.
PREVIOUS_ENTRY_HASHES = {
    "src/j2_training.py": "089447473efc61f270c812ea56bf816ec9b3539fc11e17845016d46c5b4fd5e0",
    "src/j2_checkpoint.py": "10f1d596762d395059d421ebeedd0175d3ff90b3887043901678f8a415724b43",
}
ENTRY_HASHES = {
    "src/j2_training.py": "f4879d3424ba2eac532b603f578dbc48ce801375758f38c2fcba8342009d5297",
    "src/j2_checkpoint.py": "a91fd930201bc76295b0eaab8e8d85a6c1c273903340322200208ecc73300002",
}

"""Bounded brake-and-keep evidence for the J2 MCTS root."""

from dataclasses import dataclass
from math import isfinite

from src.envs.j2_driving_samples import EGO
from src.envs.lane_change import laterally_settled


FEASIBLE = "verified_feasible"
INFEASIBLE = "verified_infeasible"
INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True)
class BackupConfig:
    max_probes: int = 6
    priority_probes: int = 2
    max_macros: int = 16
    ego_delay_s: float = .1
    follower_delay_s: float = .5
    lookahead_m: float = 240.
    clearance_m: float = 2.
    path_clearance_m: float = .5
    resolved_closing_mps: float = .3

    def __post_init__(self):
        positive = (self.ego_delay_s, self.follower_delay_s, self.lookahead_m, self.clearance_m,
                    self.path_clearance_m, self.resolved_closing_mps)
        if (not all(isfinite(value) and value > 0 for value in positive)
                or not 0 <= self.priority_probes < self.max_probes or self.max_macros < 1
                or self.path_clearance_m > self.clearance_m):
            raise ValueError("Invalid backup safety budget or margin")


@dataclass(frozen=True)
class BrakingMotion:
    speed: float
    acceleration: float
    braking: float
    delay: float = 0.

    @property
    def stop_time(self):
        return self.delay + (self.speed + self.acceleration * self.delay) / self.braking

    def at(self, time):
        delay_time = min(time, self.delay)
        delay_distance = self.speed * delay_time + .5 * self.acceleration * delay_time ** 2
        speed = self.speed + self.acceleration * delay_time
        brake_time = min(time - delay_time, speed / self.braking)
        return (delay_distance + speed * brake_time - .5 * self.braking * brake_time ** 2,
                max(0., speed - self.braking * brake_time))


def maximum_closure(follower, leader):
    """Peak relative displacement, including a peak before either vehicle stops."""
    times = sorted({0., follower.delay, leader.delay, follower.stop_time, leader.stop_time})
    peak = 0.
    for start, end in zip(times, times[1:]):
        fp, fv = follower.at(start)
        lp, lv = leader.at(start)
        f_end, f_speed = follower.at(end)
        l_end, l_speed = leader.at(end)
        peak = max(peak, f_end - l_end)
        initial, final = fv - lv, f_speed - l_speed
        if initial > 0. > final:
            duration_until_peak = (end - start) * initial / (initial - final)
            peak = max(peak, fp - lp + .5 * initial * duration_until_peak)
    return peak


class BackupTrace:
    def __init__(self, env, config, dt):
        self.config = config
        self.dt = dt
        self.previous_speed = env.world.conn.vehicle.getSpeed(EGO)
        self.front = self.rear = None
        self.min_gap = self.min_ttc = None
        self.path_issue = None
        self.braking = False
        self.decelerations = []
        self.delay = None
        self.backup_steps = 0

    def observe(self, env, terminal):
        """Read only the isolated worker after a real simulated microstep."""
        if self.braking:
            self.backup_steps += 1
        if terminal is not None:
            return
        conn = env.world.conn
        vehicle = conn.vehicle
        speed = vehicle.getSpeed(EGO)
        if not isfinite(speed) or speed < 0.:
            self.path_issue = "invalid_ego_speed"
            return
        if self.braking:
            measured = (self.previous_speed - speed) / self.dt
            if measured > 1e-4:
                if self.delay is None:
                    self.delay = (self.backup_steps - 1) * self.dt
                if speed > .1:  # A command can be clipped by the zero-speed floor.
                    self.decelerations.append(measured)
        self.previous_speed = speed
        self.front = vehicle.getLeader(EGO, self.config.lookahead_m)
        self.rear = vehicle.getFollower(EGO, self.config.lookahead_m)
        for pair, rear in ((self.front, False), (self.rear, True)):
            self.observe_pair(vehicle, pair, rear, speed)

        ctl = env.control_state(EGO)
        if ctl.physical_phase != "idle" or ctl.request_phase in ("live", "unknown"):
            self.observe_adjacent(env, speed)

    def observe_pair(self, vehicle, pair, rear, speed):
        if not pair or not pair[0]:
            return
        other, raw_gap = pair
        gap = raw_gap + vehicle.getMinGap(other if rear else EGO)
        other_speed = vehicle.getSpeed(other)
        if not isfinite(gap) or not isfinite(other_speed) or other_speed < 0.:
            self.path_issue = "invalid_neighbor_measurement"
            return
        self.min_gap = gap if self.min_gap is None else min(self.min_gap, gap)
        closing = other_speed - speed if rear else speed - other_speed
        if closing > 0.:
            ttc = max(0., gap) / closing
            self.min_ttc = ttc if self.min_ttc is None else min(self.min_ttc, ttc)
        if gap < self.config.path_clearance_m:
            self.path_issue = "predicted_bumper_clearance"

    def observe_adjacent(self, env, speed):
        conn = env.world.conn
        vehicle = conn.vehicle
        lane = vehicle.getLaneIndex(EGO)
        center = vehicle.getLateralLanePosition(EGO)
        width = conn.lane.getWidth(vehicle.getLaneID(EGO))
        half_vehicle = vehicle.getWidth(EGO) / 2.
        lanes = env.lane_network.lanes.get(vehicle.getRoadID(EGO), {})
        for direction, leaders, followers in ((1, vehicle.getLeftLeaders, vehicle.getLeftFollowers),
                                               (-1, vehicle.getRightLeaders, vehicle.getRightFollowers)):
            target = lanes.get(lane + direction)
            if target is None:
                continue
            other_width = conn.lane.getWidth(target["id"])
            for entries, rear in ((leaders(EGO), False), (followers(EGO), True)):
                for pair in entries:
                    other = pair[0]
                    if not other or vehicle.getLaneID(other) != target["id"]:
                        continue
                    other_center = (direction * (width + other_width) / 2.
                                    + vehicle.getLateralLanePosition(other))
                    if abs(other_center - center) <= half_vehicle + vehicle.getWidth(other) / 2.:
                        self.observe_pair(vehicle, pair, rear, speed)

    def reserve(self, env):
        """Require physical settling and residual stopping room after the tested path."""
        vehicle = env.world.conn.vehicle
        ctl = env.control_state(EGO)
        lane = vehicle.getLaneID(EGO)
        speed = self.previous_speed
        settled = (ctl.lateral_position is not None and ctl.lateral_speed is not None and
                   laterally_settled(ctl.lateral_position, ctl.lateral_speed,
                                     env.world.conn.lane.getWidth(lane), vehicle.getWidth(EGO)))
        target_reached = (ctl.request is not None and ctl.request.road == ctl.road
                          and ctl.request.target_lane == vehicle.getLaneIndex(EGO))
        if (not settled or ctl.physical_phase != "idle" or ctl.request_phase == "unknown"
                or (ctl.request_phase == "live" and not target_reached)):
            return {}, "lateral_motion_or_request_unsettled"

        if not self.decelerations and speed > 1e-4:
            return {}, "ego_braking_not_measured"
        delay = max(self.config.ego_delay_s, self.delay or 0.)
        # At a measured stop the arbitrary positive divisor is unused (zero travel).
        speed = 0. if speed <= 1e-4 else speed
        ego = BrakingMotion(speed, 0., min(self.decelerations, default=1.), delay)
        ego_fast_brake = BrakingMotion(speed, 0., max(self.decelerations, default=1.))
        stopping_distance = ego.at(ego.stop_time)[0]
        buffer = self.config.clearance_m
        margins = {"front": self.config.lookahead_m - stopping_distance - buffer}
        if self.front and self.front[0]:
            other, gap = self.front
            front_speed = vehicle.getSpeed(other)
            decel = max(vehicle.getDecel(other), -vehicle.getAcceleration(other))
            if not isfinite(decel) or decel <= 0.:
                return {}, "front_braking_unavailable"
            front = BrakingMotion(front_speed, 0., decel)
            gap += vehicle.getMinGap(EGO) - buffer
            margins["front"] = gap - maximum_closure(ego, front)
            # A still-closing leader can expose a queue beyond it. Require enough
            # room to stop behind its current position until the closing is resolved.
            if speed - front_speed > self.config.resolved_closing_mps:
                margins["closing_front"] = gap - stopping_distance
        if self.rear and self.rear[0]:
            other, gap = self.rear
            decel = vehicle.getDecel(other)
            acceleration = max(0., vehicle.getAcceleration(other))
            if not isfinite(decel) or not isfinite(acceleration) or decel <= 0.:
                return {}, "rear_braking_unavailable"
            rear = BrakingMotion(vehicle.getSpeed(other), acceleration, decel, self.config.follower_delay_s)
            margins["rear"] = gap + vehicle.getMinGap(other) - buffer - maximum_closure(rear, ego_fast_brake)

        junction = self.junction_reserve(env, stopping_distance)
        if junction is not None:
            margins["junction"] = junction
        return margins, "residual_stopping_margin" if min(margins.values()) < 0. else None

    def junction_reserve(self, env, stopping_distance):
        conn = env.world.conn
        veh = conn.vehicle
        road, lane = veh.getRoadID(EGO), veh.getLaneID(EGO)
        remaining = 0. if road.startswith(":") else conn.lane.getLength(lane) - veh.getLanePosition(EGO)
        # Check the current connection only if the stop envelope reaches it.
        if remaining > stopping_distance + self.config.clearance_m:
            return None
        plan = env.route_lane_plans[EGO]
        blocker, internal_lanes = plan.junction_passage(veh, EGO, veh.getRouteIndex(EGO), road, lane)
        margin = remaining - stopping_distance - self.config.clearance_m
        if blocker:
            return margin
        conflicts = []
        for foe, ego_dist, foe_dist, ego_exit, foe_exit, ego_lane, _, _, _ in veh.getJunctionFoes(
                EGO, min(self.config.lookahead_m, max(30., stopping_distance + self.config.clearance_m))):
            if ego_lane not in internal_lanes or ego_exit <= 0. or foe_exit <= 0.:
                continue
            # Ignore an approaching foe that can stop and is already stationary.
            if foe_dist <= 0. or veh.getSpeed(foe) > .1:
                conflicts.append(ego_dist - stopping_distance - self.config.clearance_m)
        return min(conflicts, default=None)

    def evidence(self, status, reason, *, first_steps, backup_action, terminal=None, margins=None):
        return dict(status=status, reason=reason, first_steps=first_steps, backup_action=backup_action,
                    backup_steps=self.backup_steps, terminal=terminal, margins_m=margins or {},
                    min_observed_gap_m=self.min_gap, min_observed_ttc_s=self.min_ttc,
                    measured_braking_mps2=min(self.decelerations, default=None),
                    measured_max_braking_mps2=max(self.decelerations, default=None),
                    measured_delay_s=self.delay, path_issue=self.path_issue)

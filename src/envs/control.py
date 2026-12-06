
"""DAROM Ego 动作解析与 SUMO 控制。"""

from dataclasses import dataclass

import numpy as np

from .lane_change import ExitLaneChangeTracker
from .lane_change_execution import LaneChangeExecution, LaneSample, validate_lateral_interval
from .lane_change_gate import LaneChangeGate


MAX_ACCEL = 5.0
MIN_ACCEL = -5.0
MAX_SPEED = 120.0 / 3.6
DEFAULT_SPEED_MODE = 32

LANE_CHANGE_EDGES = frozenset(
    ("E75", "E76", "E77", "E78", "E82")
)

EXIT_EDGES = frozenset(("E76", "E77"))
EXIT_LANE_CHANGE_DURATION = 4.0
UNIFORM_REQUEST_DURATIONS = (0.0, 0.1, 0.5, 1.0, 2.0, 4.0)
DEFAULT_UNIFORM_REQUEST_DURATION = 0.1


@dataclass(frozen=True)
class LaneChangeRequest:
    mode: str = "legacy"
    duration_s: float | None = None

    def __post_init__(self):
        if self.mode == "legacy" and self.duration_s is None:
            return
        if self.mode == "uniform" and self.duration_s in UNIFORM_REQUEST_DURATIONS:
            return
        raise ValueError("Expected legacy without a duration, or uniform with a supported duration")

    def for_edge(self, road):
        if self.mode == "uniform":
            return self.duration_s
        return EXIT_LANE_CHANGE_DURATION if road in EXIT_EDGES else 0.0

    def settings(self):
        return {
            "mode": self.mode,
            "duration_s": self.duration_s,
            "duration_by_edge_s": {edge: self.for_edge(edge) for edge in sorted(LANE_CHANGE_EDGES)},
        }

    @classmethod
    def from_checkpoint(cls, config):
        return cls(
            config.get("lane_change_request_mode", "legacy"),
            config.get("lane_change_request_duration"),
        )


def resolve_lane_change_request(args, saved=LaneChangeRequest()):
    mode = getattr(args, "lane_change_request_mode", None)
    duration = getattr(args, "lane_change_request_duration", None)
    if mode is None and duration is None:
        return saved
    mode = mode or "uniform"
    if mode == "uniform" and duration is None:
        duration = DEFAULT_UNIFORM_REQUEST_DURATION
    return LaneChangeRequest(mode, duration)


def add_lane_change_request_arguments(parser):
    parser.add_argument("--lane-change-request-mode", choices=("legacy", "uniform"),
                        help="Request protocol (default: checkpoint protocol, or legacy for a fresh run)")
    parser.add_argument("--lane-change-request-duration", type=float, choices=UNIFORM_REQUEST_DURATIONS,
                        help="Uniform TraCI request validity in seconds (implies uniform; uniform default: 0.1)")


@dataclass
class ControlResult:
    """记录请求动作及实际提交给 SUMO 的指令。"""

    requested_accel: float
    executed_accel: float
    lane_direction: int
    target_lane: int | None
    speed_limited: bool
    lane_duration: float = 0.0
    lane_change_gate: dict | None = None
    lateral_decision_due: bool = True
    lateral_disposition: str | None = None
    redirect_intent: bool = False
    request_id: str | None = None
    overwritten_request_id: str | None = None
    candidate_lane: int | None = None


def parse_action(action):
    """将 SAC 的二维动作解析为加速度与换道方向。"""

    values = np.asarray(action, dtype=float)

    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Action must contain two finite values")

    accel = float(np.clip(values[0], MIN_ACCEL, MAX_ACCEL))
    lateral = float(np.clip(values[1], -5.0, 5.0))

    lower = -5.0 + 10.0 / 3.0
    upper = -5.0 + 20.0 / 3.0

    if lateral < lower:
        direction = -1
    elif lateral < upper:
        direction = 0
    else:
        direction = 1

    return accel, direction


def limit_acceleration(command, speed, dt):
    """限制正向加速度，防止突破道路限速。"""

    if command <= 0:
        return command

    return min(
        command,
        max(0.0, (MAX_SPEED - speed) / dt),
    )


class EgoController:
    """控制一辆 Ego，不负责推进 SUMO 时钟。"""

    def __init__(self, conn, ego_id: str, speed_mode=DEFAULT_SPEED_MODE, lane_change_gate=None, *,
                 lane_change_request=LaneChangeRequest(), lateral_decision_interval_steps=None,
                 lateral_recovery_targets=None):
        self.lane_change_request = lane_change_request
        self.conn = conn
        self.ego_id = ego_id
        self.speed_mode = int(speed_mode)
        validate_lateral_interval(lateral_decision_interval_steps)
        self.lateral_interval = lateral_decision_interval_steps
        self.execution = (LaneChangeExecution(ego_id, recover_stalled_lateral=lateral_recovery_targets is not None)
                          if self.lateral_interval is not None else None)
        self.exit_change = ExitLaneChangeTracker() if self.execution is None else None
        self.lane_change_gate = lane_change_gate
        self.lateral_recovery_targets = lateral_recovery_targets
        self.lateral_recovery_gate = LaneChangeGate() if lateral_recovery_targets is not None else None

    def check_lateral_recovery(self, direction, target, speed):
        """Use the same legal-target and gap checks for search and execution."""
        if target not in self.lateral_recovery_targets():
            return dict(target_lane=target, blocked_by=["route_lane"], front=None, rear=None)
        gate = self.lane_change_gate or self.lateral_recovery_gate
        return gate.check(self.conn.vehicle, self.ego_id, direction, speed, target)

    def configure(self):
        """Ego 插入 SUMO 后执行一次。"""

        vehicle = self.conn.vehicle

        vehicle.setLaneChangeMode(self.ego_id, 0)
        vehicle.setSpeedMode(self.ego_id, self.speed_mode)
        if self.execution is not None:
            self.execution.initialize(LaneSample.read(self.conn, self.ego_id))

    def apply_action(self, action, *, active_lane_change=None, active_step=None) -> ControlResult:
        """向 SUMO 提交动作，但不推进 simulationStep。"""

        vehicle = self.conn.vehicle

        if self.ego_id not in vehicle.getIDList():
            raise RuntimeError(f"Ego not active: {self.ego_id}")

        accel, direction = parse_action(action)

        road = vehicle.getRoadID(self.ego_id)
        lane = vehicle.getLaneIndex(self.ego_id)
        speed = vehicle.getSpeed(self.ego_id)
        dt = float(self.conn.simulation.getDeltaT())

        if not np.isfinite(speed) or dt <= 0:
            raise ValueError("Invalid speed or simulation step")

        if speed > MAX_SPEED + 1e-3:
            raise RuntimeError(
                f"Ego overspeed: {speed:.4f} m/s"
            )

        target_lane = None
        duration = 0.0
        gate_decision = None
        request_id = overwritten = None
        redirect = False
        disposition = None
        candidate = lane + direction
        if self.execution is not None:
            active_lane_change = None
            if type(active_step) is not int or active_step < 0:
                raise ValueError("active_step is required for asynchronous control")
            now = float(self.conn.simulation.getTime())
            due = active_step % self.lateral_interval == 0
            if not due:
                disposition = "off_cycle"
            elif direction == 0:
                disposition = "zero_intent"
            else:
                disposition, redirect = self.execution.intent(road, direction, candidate, now)
                if road not in LANE_CHANGE_EDGES:
                    disposition = "road_mapping_unknown" if road.startswith(":") else "road_disallowed"
        else:
            due = True
            extending = active_lane_change == (lane, direction)
            if direction == 0 or road not in LANE_CHANGE_EDGES or extending:
                disposition = "legacy_no_request"

        if disposition is None:
            if not 0 <= candidate < self.conn.edge.getLaneNumber(road):
                disposition = "invalid_target"
            else:
                if self.execution is not None and self.execution.recovery_ready:
                    gate_decision = self.check_lateral_recovery(direction, candidate, speed)
                elif self.lane_change_gate is not None and active_lane_change != (candidate, direction):
                    gate_decision = self.lane_change_gate.check(vehicle, self.ego_id, direction, speed, candidate)
                if gate_decision and gate_decision["blocked_by"]:
                    disposition = "gate_blocked"
                else:
                    duration = self.lane_change_request.for_edge(road)
                    vehicle.changeLane(self.ego_id, candidate, duration)
                    target_lane = candidate
                    disposition = "submitted"
                    if self.execution is not None:
                        request_id, overwritten = self.execution.submit(road, lane, candidate, direction, now, duration)
                    elif road == "E77":
                        if candidate == 0:
                            self.exit_change.request(self.conn)
                        else:
                            self.exit_change.reset()

        # 2. 处理纵向加速度
        executed_accel = limit_acceleration(
            accel, speed, dt
        )

        vehicle.setAcceleration(
            self.ego_id,
            executed_accel,
            1,
        )

        return ControlResult(
            requested_accel=accel,
            executed_accel=executed_accel,
            lane_direction=direction,
            target_lane=target_lane,
            speed_limited=executed_accel < accel,
            lane_duration=duration,
            lane_change_gate=gate_decision, lateral_decision_due=due, lateral_disposition=disposition,
            redirect_intent=redirect, request_id=request_id, overwritten_request_id=overwritten,
            candidate_lane=candidate if due and direction else None,
        )

    def observe_after_step(self, terminal_reason=None):
        """Read the physical state after one SUMO tick."""
        if self.execution is None:
            self.exit_change.observe(self.conn, self.ego_id)
        elif terminal_reason is not None or self.ego_id not in self.conn.vehicle.getIDList():
            self.finish(terminal_reason or "vehicle_removed")
        else:
            self.execution.observe(LaneSample.read(self.conn, self.ego_id))

    def finish(self, reason):
        if self.execution is None:
            self.exit_change.reset()
        else:
            self.execution.finish(float(self.conn.simulation.getTime()), reason)

    def control_state(self, active_step):
        return self.execution.snapshot(active_step, self.lateral_interval) if self.execution is not None else None

    @property
    def active_change_to_zero(self):
        """Provide evidence of recent movement toward E77_0."""
        if self.execution is None:
            return self.exit_change.active_to_zero(self.conn, self.ego_id)
        state = self.execution.snapshot(0, self.lateral_interval)
        request = state.physical_request
        now = float(self.conn.simulation.getTime())
        return bool(state.physical_phase == "moving" and request and request.road == "E77"
                    and request.target_lane == 0 and self.conn.vehicle.getLaneIndex(self.ego_id) != 0
                    and now - request.last_motion_time < 2.0)

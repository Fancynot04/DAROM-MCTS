"""Keep an Ego's TraCI timeline and observed physical maneuver independent."""

from dataclasses import dataclass, replace
from uuid import uuid4

from .lane_change import laterally_settled


DEADLINE_EPSILON = 1e-6
MOTION_EPSILON = 1e-6
SETTLE_STEPS = 3
RECOVERY_REASONS = frozenset(("unsettled_without_motion", "road_mapping_unknown"))
STATIONARY_OFFSET_TOLERANCE_M = 0.005


def validate_lateral_interval(interval):
    if interval is not None and (type(interval) is not int or interval not in (1, 5)):
        raise ValueError("lateral_decision_interval_steps must be None, 1 or 5")


@dataclass(frozen=True)
class LaneSample:
    time: float
    road: str
    lane: int
    lateral_position: float
    lateral_speed: float
    settled: bool

    @classmethod
    def read(cls, conn, ego_id):
        vehicle = conn.vehicle
        position = float(vehicle.getLateralLanePosition(ego_id))
        speed = float(vehicle.getLateralSpeed(ego_id))
        width = conn.lane.getWidth(vehicle.getLaneID(ego_id))
        return cls(float(conn.simulation.getTime()), vehicle.getRoadID(ego_id),
                   vehicle.getLaneIndex(ego_id), position, speed,
                   laterally_settled(position, speed, width, vehicle.getWidth(ego_id)))


@dataclass(frozen=True)
class LaneRequestState:
    request_id: str
    request_road: str
    source_lane: int
    target_lane: int
    direction: int
    issue_time: float
    nominal_deadline: float
    last_motion_time: float | None = None
    overwritten_by: str | None = None
    mapping_valid: bool = True

    def nominally_live(self, now):
        return now <= self.nominal_deadline + DEADLINE_EPSILON

    @property
    def road(self):
        return self.request_road

    @property
    def last_motion(self):
        return self.last_motion_time


@dataclass(frozen=True)
class LaneExecutionEvent:
    ego_id: str
    time: float
    event: str
    reason: str | None
    request: LaneRequestState
    event_id: str | None = None
    related_request_id: str | None = None

    def as_dict(self):
        request = self.request
        return dict(ego_id=self.ego_id, time=self.time, event=self.event, reason=self.reason,
                    request_id=request.request_id, event_id=self.event_id,
                    related_request_id=self.related_request_id, road=request.road,
                    source_lane=request.source_lane, target_lane=request.target_lane,
                    direction=request.direction, overwritten_by=request.overwritten_by,
                    mapping_valid=request.mapping_valid, issue_time=request.issue_time,
                    nominal_deadline=request.nominal_deadline,
                    last_motion_time=request.last_motion_time)


@dataclass(frozen=True)
class LateralControlState:
    active_step: int
    interval_steps: int
    cycle_phase: int
    lateral_decision_due: bool
    road: str | None
    lateral_position: float | None
    lateral_speed: float | None
    request: LaneRequestState | None
    request_phase: str
    remaining_nominal_time: float | None
    physical_phase: str
    physical_request: LaneRequestState | None
    recent_request_id: str | None
    recent_event_id: str | None
    uncertainty_reason: str | None
    recovery_ready: bool = False


@dataclass
class _Maneuver:
    event_id: str
    request: LaneRequestState
    stable_steps: int = 0
    stable_lane: int | None = None


class LaneChangeExecution:
    """Track observable evidence without inferring SUMO's private timeline."""

    def __init__(self, ego_id, *, recover_stalled_lateral=False):
        self.ego_id = ego_id
        self._episode_id = uuid4().hex
        self._request_count = 0
        self._event_count = 0
        self._request = None
        self._motion = None
        self._sample = None
        self._events = []
        self._last_request_id = None
        self._last_event_id = None
        self._unknown = None
        self._recovery_steps = 0
        self._stationary_steps = 0
        self._recover_stalled_lateral = recover_stalled_lateral
        self._terminal = False

    @property
    def recovery_ready(self):
        """The stale request no longer prevents a new, independently checked intent."""
        return (self._unknown in RECOVERY_REASONS
                and self._stationary_steps >= SETTLE_STEPS)

    @property
    def event_count(self):
        return len(self._events)

    def events_since(self, cursor):
        return tuple(self._events[cursor:])

    @property
    def motion_event_id(self):
        return self._motion.event_id if self._motion else None

    @property
    def reward_change(self):
        """Same-road physical owner, or a request that can still start."""
        if self._unknown or self._sample is None:
            return None
        if self._motion:
            return self._motion.request
        if (self._request and self._request.nominally_live(self._sample.time)
                and (self._sample.lane != self._request.target_lane or not self._sample.settled)):
            return self._request
        return None

    def initialize(self, sample):
        self._sample = sample

    def intent(self, road, direction, candidate, now):
        """Classify a new intent using the latest request and the physical event."""
        motion = self._motion.request if self._motion else None
        request = self._request
        mapped_request = request is not None and request.mapping_valid and request.road == road
        mapped_motion = motion is not None and motion.mapping_valid and motion.road == road
        conflict = mapped_request and mapped_motion and request.direction != motion.direction
        # Expiry alone is no evidence that a submitted redirection stopped
        # affecting the motion. Resolve a new explicit intent against R1.
        reference = request if conflict else motion or self.reward_change
        redirect = reference is not None and direction != reference.direction
        if self.recovery_ready:
            return None, mapped_motion and redirect
        if self._unknown:
            return self._unknown, redirect
        if mapped_motion and direction == motion.direction and not conflict:
            return "duplicate_in_motion", redirect
        if (mapped_request and request.nominally_live(now)
                and (candidate, direction) == (request.target_lane, request.direction)):
            return "duplicate_live_request", redirect
        return None, redirect

    def _emit(self, time, event, reason, request, event_id=None, related=None):
        self._events.append(LaneExecutionEvent(self.ego_id, time, event, reason, request, event_id, related))

    def _update_request(self, request, **fields):
        updated = replace(request, **fields)
        if self._request and self._request.request_id == request.request_id:
            self._request = updated
        if self._motion and self._motion.request.request_id == request.request_id:
            self._motion.request = updated
        return updated

    def submit(self, road, lane, target, direction, time, duration):
        if self.recovery_ready:
            self._end_motion(time, "unknown", self._unknown)
            self._unknown = None
            self._stationary_steps = self._recovery_steps = 0
        self._request_count += 1
        request_id = f"{self._episode_id}:r{self._request_count}"
        previous = self._request
        overwritten = None
        if previous and previous.nominally_live(time):
            previous = self._update_request(previous, overwritten_by=request_id)
            self._emit(time, "overwritten", "new_traci_timeline", previous,
                       related=request_id)
            overwritten = previous.request_id
        self._request = LaneRequestState(request_id, road, lane, target, direction, time, time + duration)
        self._last_request_id = request_id
        self._emit(time, "submitted", None, self._request, related=overwritten)
        return request_id, overwritten

    def _end_motion(self, time, event, reason):
        motion = self._motion
        if motion:
            self._emit(time, event, reason, motion.request, motion.event_id)
            self._motion = None

    def _mark_unknown(self, sample, reason):
        if self._unknown is None and self._motion:
            motion = self._motion
            self._emit(sample.time, "uncertain", reason, motion.request, motion.event_id)
        self._unknown = reason
        self._stationary_steps = self._recovery_steps = 0

    def _observe_motion(self, sample):
        motion = self._motion
        request = motion.request
        toward = sample.lateral_speed * request.direction
        if toward > MOTION_EPSILON:
            self._update_request(request, last_motion_time=sample.time)
        if toward < -0.05:
            related = self._request
            self._emit(sample.time, "direction_changed", "observed_opposite_speed",
                       motion.request, motion.event_id,
                       related.request_id if related and
                       related.request_id != request.request_id else None)
            self._end_motion(sample.time, "interrupted", "reversed")
            return
        if sample.settled:
            motion.stable_steps = 1 if motion.stable_lane != sample.lane else motion.stable_steps + 1
            motion.stable_lane = sample.lane
            if motion.stable_steps >= SETTLE_STEPS:
                if sample.lane == request.target_lane:
                    self._end_motion(sample.time, "completed", "settled_in_target")
                else:
                    reason = "returned_to_source" if sample.lane == request.source_lane else "settled_in_other_lane"
                    self._end_motion(sample.time, "interrupted", reason)
        else:
            motion.stable_steps = 0
            if sample.time - motion.request.last_motion_time >= 2.0 and abs(sample.lateral_speed) <= 0.05:
                self._mark_unknown(sample, "unsettled_without_motion")

    def _observe_unknown(self, previous, sample):
        if self._recover_stalled_lateral and self._unknown in RECOVERY_REASONS:
            request = self._request
            motion_request = self._motion.request if self._motion else None
            stationary = (
                not sample.road.startswith(":")
                and (sample.road, sample.lane) == (previous.road, previous.lane)
                and not sample.settled and not previous.settled
                and max(abs(sample.lateral_speed), abs(previous.lateral_speed)) <= .05
                and abs(sample.lateral_position - previous.lateral_position) <= STATIONARY_OFFSET_TOLERANCE_M
                and not (request and request.nominally_live(sample.time))
                and not (motion_request and motion_request.nominally_live(sample.time))
            )
            self._stationary_steps = self._stationary_steps + 1 if stationary else 0
        self._recovery_steps = (self._recovery_steps + 1
                                if sample.settled and not sample.road.startswith(":") else 0)
        if self._recovery_steps >= SETTLE_STEPS:
            self._end_motion(sample.time, "unknown", self._unknown)
            if not (self._request and not self._request.mapping_valid
                    and self._request.nominally_live(sample.time)):
                self._unknown = None

    def observe(self, sample):
        previous = self._sample
        self._sample = sample
        if previous is None:
            return
        request = self._request
        if sample.road != previous.road:
            if request and request.mapping_valid:
                request = self._update_request(request, mapping_valid=False)
                self._emit(sample.time, "mapping_unknown", "road_changed", request)
            if self._motion and self._motion.request.mapping_valid:
                self._update_request(self._motion.request, mapping_valid=False)
            if self._motion or (request and request.nominally_live(previous.time)):
                self._mark_unknown(sample, "road_mapping_unknown")

        if self._unknown:
            self._observe_unknown(previous, sample)
        else:
            if self._motion:
                self._observe_motion(sample)
            if self._motion is None and self._unknown is None:
                self._observe_start(previous, sample)

        request = self._request
        if request and request.nominally_live(previous.time) and not request.nominally_live(sample.time):
            reason = "without_observed_motion" if request.last_motion_time is None else "nominal_deadline"
            self._emit(sample.time, "expired", reason, request, self.motion_event_id
                       if self._motion and self._motion.request.request_id == request.request_id else None)

    def _observe_start(self, previous, sample):
        request = self._request
        direction = sample.lateral_speed
        if (request and request.mapping_valid and sample.road == request.road
                and request.nominally_live(previous.time)
                and ((direction * request.direction > MOTION_EPSILON and not sample.settled)
                     or (sample.lane == request.target_lane and previous.lane == request.source_lane
                         and previous.road == sample.road and abs(direction) <= MOTION_EPSILON))):
            self._event_count += 1
            event_id = f"{self._episode_id}:m{self._event_count}"
            request = self._update_request(request, last_motion_time=sample.time)
            self._motion = _Maneuver(event_id, request, int(sample.settled),
                                     sample.lane if sample.settled else None)
            self._last_event_id = event_id
            self._emit(sample.time, "started", None, request, event_id)
        elif not sample.settled and abs(direction) > MOTION_EPSILON:
            self._mark_unknown(sample, "unattributed_lateral_motion")

    def finish(self, now, reason):
        self._end_motion(now, "interrupted", reason)
        if self._request:
            self._emit(now, "cleared", reason, self._request)
        self._request = self._sample = self._unknown = None
        self._terminal = True

    def snapshot(self, step, interval):
        phase = step % interval
        sample, request, motion = self._sample, self._request, self._motion
        live = request is not None and request.nominally_live(sample.time)
        request_phase = ("none" if request is None else "expired" if not live
                         else "live" if request.mapping_valid else "unknown")
        physical = ("unknown" if self._unknown else "moving" if motion else
                    "waiting" if live and request.last_motion_time is None else "idle")
        return LateralControlState(
            step, interval, phase, phase == 0 and sample is not None and not self._terminal,
            sample.road if sample else None, sample.lateral_position if sample else None,
            sample.lateral_speed if sample else None, request, request_phase,
            max(0.0, request.nominal_deadline - sample.time) if request else None,
            physical, motion.request if motion else None, self._last_request_id, self._last_event_id, self._unknown,
            self.recovery_ready,
        )

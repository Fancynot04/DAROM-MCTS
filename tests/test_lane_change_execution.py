"""The opt-in executor can track motion without a reward tracker."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.envs.control import EgoController
from src.envs.lane_change_execution import validate_lateral_interval
from src.j2_historical_reward import REWARD_CONFIG, REWARD_PROTOCOL
from src.j2_mcts import legal_actions
from src.rewards.masac import MASACRewards


class Rig:
    def __init__(self, road="E76", lane=1, interval=5, gate=None, recovery_targets=None):
        self.conn = Mock()
        self.vehicle = self.conn.vehicle
        self.vehicle.getIDList.return_value = ["ego"]
        self.vehicle.getSpeed.return_value = 10.
        self.vehicle.getWidth.return_value = 1.8
        self.vehicle.getMinGap.return_value = 2.5
        for name in ("getLeftLeaders", "getLeftFollowers", "getRightLeaders", "getRightFollowers"):
            getattr(self.vehicle, name).return_value = ()
        self.conn.lane.getWidth.return_value = 3.2
        self.conn.edge.getLaneNumber.return_value = 4
        self.conn.simulation.getDeltaT.return_value = .1
        self.next_step = 0
        self.set_sample(0, road, lane, 0., 0.)
        self.control = EgoController(self.conn, "ego", lane_change_gate=gate,
                                     lateral_decision_interval_steps=interval, lateral_recovery_targets=recovery_targets)
        self.control.configure()

    def set_sample(self, time, road, lane, position, speed):
        self.conn.simulation.getTime.return_value = time
        self.vehicle.getRoadID.return_value = road
        self.vehicle.getLaneIndex.return_value = lane
        self.vehicle.getLaneID.return_value = f"{road}_{lane}"
        self.vehicle.getLateralLanePosition.return_value = position
        self.vehicle.getLateralSpeed.return_value = speed

    def apply(self, direction, acceleration=0.):
        return self.control.apply_action([acceleration, 5 * direction], active_step=self.next_step)

    def advance(self, road, lane, position=0., speed=0.):
        self.next_step += 1
        self.set_sample(self.next_step / 10, road, lane, position, speed)
        self.control.observe_after_step()

    def state(self):
        return self.control.control_state(self.next_step)

    def events(self, event):
        return [x for x in self.control.execution.events_since(0) if x.event == event]


@pytest.mark.parametrize("interval,expected", [(1, list(range(11))), (5, [0, 5, 10])])
def test_schedule_masks_only_lateral_and_keeps_step_acceleration(interval, expected):
    rig = Rig(interval=interval)
    due = []
    for i in range(11):
        result = rig.apply(1, acceleration=i / 5)
        if result.lateral_decision_due:
            due.append(i)
        else:
            assert result.lateral_disposition == "off_cycle" and result.request_id is None
        rig.advance("E76", 1)
    assert due == expected
    assert [x.args for x in rig.vehicle.setAcceleration.call_args_list] == [
        ("ego", i / 5, 1) for i in range(11)
    ]
    rig.vehicle.changeLane.assert_called_once_with("ego", 2, 4.)
    assert rig.state().physical_phase == "waiting"


@pytest.mark.parametrize("interval", [False, 0, 2, 5.0, "5"])
def test_reject_unsupported_intervals(interval):
    with pytest.raises(ValueError, match="None, 1 or 5"):
        validate_lateral_interval(interval)


def test_expiry_and_motion_remain_independent_across_the_lane_boundary():
    rig = Rig(road="E75", interval=1)
    result = rig.apply(1)
    assert rig.state().physical_phase == "waiting"
    assert not rig.events("started")
    rig.advance("E75", 1, position=.03, speed=.3)
    state = rig.state()
    assert state.request_phase == "expired"
    assert state.physical_phase == "moving"
    assert state.physical_request.request_id == result.request_id
    assert state.remaining_nominal_time == 0
    assert rig.events("started")[0].request.request_id == result.request_id
    assert rig.events("expired")[0].event_id == state.recent_event_id
    assert rig.apply(1).lateral_disposition == "duplicate_in_motion"
    rig.advance("E75", 2, position=-1.4, speed=1.)
    assert rig.apply(1).lateral_disposition == "duplicate_in_motion"
    for _ in range(2):
        rig.advance("E75", 2, position=-.6, speed=.0)
        assert rig.state().physical_phase == "moving"
    rig.advance("E75", 2, position=-.6, speed=.0)
    assert rig.state().physical_phase == "idle"
    assert rig.events("completed")[0].request.request_id == result.request_id
    assert rig.apply(1).target_lane == 3
    assert rig.vehicle.changeLane.call_count == 2


def test_expiry_without_start_allows_retry_and_zero_leaves_request_unchanged():
    rig = Rig(road="E75", interval=1)
    first = rig.apply(1).request_id
    rig.advance("E75", 1)
    assert rig.events("expired")[0].reason == "without_observed_motion"
    assert rig.state().physical_phase == "idle"
    assert rig.apply(0).lateral_disposition == "zero_intent"
    assert rig.state().request.request_id == first
    rig.advance("E75", 1)
    second = rig.apply(1)
    assert second.request_id != first and second.overwritten_request_id is None


def test_physical_completion_can_leave_a_live_timeline():
    rig = Rig(interval=1)
    first = rig.apply(1).request_id
    rig.advance("E76", 1, position=.04, speed=.4)
    for _ in range(3):
        rig.advance("E76", 2, position=-.6)
    state = rig.state()
    assert state.physical_phase == "idle" and state.request_phase == "live"
    assert state.remaining_nominal_time == pytest.approx(3.6)
    assert state.request.request_id == first
    with pytest.raises(FrozenInstanceError):
        state.request.target_lane = 0
    new = rig.apply(1)
    assert new.target_lane == 3 and new.overwritten_request_id == first
    assert rig.events("overwritten")[0].request.overwritten_by == new.request_id


@pytest.mark.parametrize("recovery_targets", [None, lambda: (0, 2)])
def test_retarget_does_not_change_old_physics_until_a_reversal_is_observed(recovery_targets):
    rig = Rig(interval=1, recovery_targets=recovery_targets)
    first = rig.apply(1).request_id
    rig.advance("E76", 1, position=.02, speed=.2)
    old_event = rig.state().recent_event_id
    assert rig.apply(0).lateral_disposition == "zero_intent"
    rig.advance("E76", 1, position=.06, speed=.4)
    redirect = rig.apply(-1)
    assert redirect.redirect_intent and redirect.overwritten_request_id == first
    assert redirect.target_lane == 0
    rig.advance("E76", 1, position=.11, speed=.5)
    assert rig.state().physical_request.request_id == first
    assert rig.state().physical_request.overwritten_by == redirect.request_id
    assert not rig.events("direction_changed") and not rig.events("interrupted")
    rig.advance("E76", 1, position=.09, speed=-.2)
    reversal = rig.events("direction_changed")[0]
    assert (reversal.event_id, reversal.related_request_id) == (old_event, redirect.request_id)
    assert rig.events("interrupted")[0].reason == "reversed"
    assert rig.state().physical_request.request_id == redirect.request_id


def test_historical_risk_charges_only_the_peak_increment_of_each_physical_event(monkeypatch):
    rig = Rig(interval=5)
    rig.vehicle.getLeader.return_value = None
    rig.vehicle.getFollower.return_value = ("", -1.)
    rig.vehicle.getAcceleration.return_value = 0.
    rewards = MASACRewards(REWARD_CONFIG, REWARD_PROTOCOL)
    peaks = {1: .4, -1: .3}
    monkeypatch.setattr(rewards, "lane_change_risk", lambda *args: peaks[args[2].direction])
    execution = rig.control.execution

    def tick(direction, offset, lateral_speed):
        cursor = execution.event_count
        intent = rig.apply(direction)
        rewards.before_step(rig.conn, "ego", None, execution=execution)
        rig.advance("E76", 1, offset, lateral_speed)
        value = rewards.after_step(rig.conn, "ego", True, False, execution=execution,
                                   execution_events=execution.events_since(cursor))
        return intent, value["lane_change"]

    first, penalty = tick(1, 0., 0.)
    assert first.request_id and penalty == 0.
    _, penalty = tick(1, .03, .3)
    assert penalty == pytest.approx(-.2)
    for i in range(2, 5):
        off_cycle, penalty = tick(1, .03 * i, .3)
        assert off_cycle.lateral_disposition == "off_cycle" and penalty == 0.
    peaks[1] = .6
    duplicate, penalty = tick(1, .15, .3)
    assert duplicate.lateral_disposition == "duplicate_in_motion"
    assert penalty == pytest.approx(-.1)
    for i in range(6, 10):
        assert tick(0, .03 * i, .3)[1] == 0.
    redirect, penalty = tick(-1, .30, .3)
    assert redirect.redirect_intent and penalty == 0.
    assert execution.reward_change.request_id == first.request_id
    _, penalty = tick(0, .28, -.2)
    assert penalty == pytest.approx(-.15)
    assert execution.reward_change.request_id == redirect.request_id
    assert tick(0, .26, -.2)[1] == 0.

    cursor = execution.event_count
    execution.finish(1.3, "Collision")
    rewards.finish_execution(execution.events_since(cursor))
    interrupted = [event for event in rewards.lane_change_events if event["event"] == "interrupted"]
    assert len({event["event_id"] for event in interrupted}) == 2
    assert [event["cumulative_penalty"] for event in interrupted] == pytest.approx([-.3, -.15])


def test_retarget_uses_existing_gate_and_preserves_old_request_when_blocked():
    gate = Mock()
    gate.check.side_effect = [{"blocked_by": []}, {"blocked_by": ["rear"]}]
    rig = Rig(interval=1, gate=gate)
    first = rig.apply(1).request_id
    rig.advance("E76", 1, position=.02, speed=.2)
    rejected = rig.apply(-1)
    assert rejected.redirect_intent and rejected.lateral_disposition == "gate_blocked"
    assert rig.state().request.request_id == first
    assert not rig.events("overwritten")


def test_start_at_inclusive_deadline_and_terminate_with_record():
    rig = Rig(interval=1)
    first = rig.apply(1).request_id
    for _ in range(40):
        rig.advance("E76", 1)
    assert rig.state().request_phase == "live"
    rig.advance("E76", 1, position=.01, speed=.1)
    assert rig.state().physical_request.request_id == first
    rig.control.observe_after_step("Collision")
    rig.control.finish("Collision")
    state = rig.state()
    assert state.request is state.physical_request is state.lateral_speed is None
    assert not state.lateral_decision_due
    assert state.recent_request_id == first
    assert len(rig.events("cleared")) == 1
    assert rig.events("interrupted")[0].reason == "Collision"
    reset = Rig(interval=1)
    assert reset.state().active_step == 0 and reset.state().recent_request_id is None
    assert reset.apply(1).request_id != first


def test_junction_preserves_unknown_motion_then_recovers_after_stable_samples():
    rig = Rig(road="E75", interval=1)
    first = rig.apply(1).request_id
    rig.advance("E75", 1, position=.02, speed=.2)
    old_event = rig.state().recent_event_id
    for road in (":J104_0", "E76"):
        rig.advance(road, 2, position=.2, speed=.5)
        state = rig.state()
        assert state.physical_phase == "unknown"
        assert state.recent_event_id == old_event
        assert not state.physical_request.mapping_valid
        assert rig.apply(-1).lateral_disposition == "road_mapping_unknown"
    assert not rig.events("completed")
    for _ in range(3):
        rig.advance("E76", 2)
    assert rig.events("unknown")[0].request.request_id == first
    assert rig.state().physical_phase == "idle"
    assert rig.apply(-1).target_lane == 1


def test_expired_unsettled_motion_can_be_retried_only_with_room_in_adjacent_lane():
    rig = Rig(lane=0, interval=1, recovery_targets=lambda: (1,))
    first = rig.apply(1)
    rig.advance("E76", 0, .05, .5)
    for _ in range(39):
        rig.advance("E76", 0, 1.499)
    assert rig.state().physical_phase == "unknown"
    assert not rig.state().recovery_ready
    for _ in range(2):
        rig.advance("E76", 0, 1.499)
    assert rig.apply(1).lateral_disposition == "unsettled_without_motion"
    rig.advance("E76", 0, 1.499)
    assert rig.state().recovery_ready
    assert rig.state().physical_phase == "unknown"
    assert not rig.events("completed")
    assert rig.apply(0).lateral_disposition == "zero_intent"

    env = SimpleNamespace(
        control_state=lambda _: rig.state(), _route_lane_position=lambda _: (2, 0),
        route_lane_plans={"ego": SimpleNamespace(lateral_neighbors={(2, 0): ((2, 1),)})},
        world=SimpleNamespace(conn=rig.conn), controllers={"ego": rig.control},
    )
    rig.vehicle.getLeftFollowers.return_value = (("rear", 1.),)
    rig.vehicle.getSpeed.side_effect = lambda who: 14. if who == "rear" else 10.
    assert len(legal_actions(env)) == 5
    blocked = rig.apply(1)
    assert blocked.lane_change_gate["blocked_by"] == ["rear"]
    assert rig.state().request.request_id == first.request_id
    assert not rig.events("unknown")

    rig.vehicle.getLeftFollowers.return_value = ()
    assert len(legal_actions(env)) == 10
    second = rig.apply(1)
    assert second.target_lane == 1 and second.overwritten_request_id is None
    assert rig.events("unknown")[0].request.request_id == first.request_id
    assert not rig.events("completed")
    assert not rig.state().recovery_ready
    rig.advance("E76", 0, 1.55, .5)
    for _ in range(3):
        rig.advance("E76", 1, -.5)
    assert [event.request.request_id for event in rig.events("completed")] == [second.request_id]
    rig.vehicle.moveTo.assert_not_called()
    rig.vehicle.moveToXY.assert_not_called()
    rig.vehicle.setLaneChangeMode.assert_called_once_with("ego", 0)


def test_unsettled_recovery_waits_out_old_request_and_checks_new_road_topology():
    rig = Rig(road="E75", interval=1, recovery_targets=lambda: (1,))
    # Use a four-second timeline to cover a still-live request crossing a connector.
    rig.control.execution.submit("E75", 1, 2, 1, 0., 4.)
    rig.advance("E75", 1, .05, .5)
    rig.advance(":J104_0", 0, 1.2)
    assert rig.apply(1).lateral_disposition == "road_mapping_unknown"
    for _ in range(38):
        rig.advance("E76", 0, 1.2)
    assert rig.state().request_phase == "unknown"
    assert not rig.state().recovery_ready
    for _ in range(2):
        rig.advance("E76", 0, 1.2)
    assert not rig.state().recovery_ready
    rig.advance("E76", 0, 1.2, .10)
    assert not rig.state().recovery_ready
    for _ in range(4):
        rig.advance("E76", 0, 1.2)
    assert rig.state().recovery_ready
    assert rig.state().request_phase == "expired"
    rig.advance("E76", 1, -1.2)
    assert not rig.state().recovery_ready
    for _ in range(3):
        rig.advance("E76", 1, -1.2)
    assert rig.state().recovery_ready
    assert rig.apply(1).lane_change_gate["blocked_by"] == ["route_lane"]
    assert not rig.events("completed")
    rig.vehicle.changeLane.assert_not_called()


@pytest.mark.parametrize("lane,position", [(1, .12), (2, -1.35)])
@pytest.mark.parametrize("direction", [-1, 1])
def test_conflicting_request_r1_continuation(lane, position, direction):
    rig = Rig(interval=5)
    first = rig.apply(1)
    for _ in range(5):
        rig.advance("E76", 1, position=.04, speed=.4)
    right = rig.apply(-1)
    assert right.target_lane == 0 and right.overwritten_request_id == first.request_id
    for _ in range(5):
        rig.advance("E76", lane, position=position, speed=.4)
    state = rig.state()
    third = rig.apply(direction)
    assert third.candidate_lane == lane + direction
    if (lane, direction) == (1, -1):
        assert third.lateral_disposition == "duplicate_live_request"
        assert rig.state().request == state.request
        assert rig.vehicle.changeLane.call_count == 2
    else:
        assert third.target_lane == lane + direction
        assert third.overwritten_request_id == right.request_id
        assert rig.state().request.nominal_deadline == 5.0
    assert rig.state().physical_request == state.physical_request
    assert not rig.events("direction_changed")


@pytest.mark.parametrize("lane,position", [(1, .12), (2, -1.35)])
@pytest.mark.parametrize("direction", [-1, 1])
def test_expired_redirection_does_not_restore_original_intent(lane, position, direction):
    rig = Rig(interval=5)
    first = rig.apply(1)
    for _ in range(5):
        rig.advance("E76", 1, position=.04, speed=.4)
    right = rig.apply(-1)
    for _ in range(45):
        rig.advance("E76", lane, position=position, speed=.4)
    assert rig.state().request_phase == "expired"
    assert rig.state().request.request_id == right.request_id
    assert rig.state().physical_request.request_id == first.request_id
    change = rig.apply(direction)
    assert change.target_lane == lane + direction
    assert change.overwritten_request_id is None
    assert rig.state().request.nominal_deadline == 9.0
    assert rig.state().physical_request.request_id == first.request_id


def test_rejected_reassertion_preserves_latest_timeline():
    gate = Mock()
    gate.check.side_effect = [{"blocked_by": []}, {"blocked_by": []}, {"blocked_by": ["rear"]}]
    rig = Rig(interval=1, gate=gate)
    rig.apply(1)
    rig.advance("E76", 1, position=.04, speed=.4)
    right = rig.apply(-1)
    rig.advance("E76", 1, position=.08, speed=.4)
    state = rig.state()
    result = rig.apply(1)
    assert result.lateral_disposition == "gate_blocked"
    assert result.candidate_lane == 2 and result.request_id is None
    assert rig.state().request == state.request
    assert rig.state().request.request_id == right.request_id

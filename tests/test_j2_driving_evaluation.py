from types import SimpleNamespace

import pytest

from src.envs.j2_driving_evaluation import DrivingEvaluation, DrivingRecorder, Overtake, event_statistics
from src.envs.j2_driving_samples import conflict


def frame(step, lane=1, position=20, other_position=30, road="E77", **kwargs):
    ego = dict(road=road, lane=lane, lane_id=f"{road}_{lane}", route_index=3, settled=True,
               lane_position_m=position, length_m=4.2, speed_mps=10 + step, odometer_m=step * 2,
               acceleration_mps2=-2, min_lane_changes_required=lane, lateral_speed_mps=0)
    other = dict(ego, lane=1, lane_id=f"{road}_1", lane_position_m=other_position,
                 acceleration_mps2=-5)
    return dict(time=round(step * .1, 1), ego=ego, vehicles={"lead": other},
                control=dict(physical_phase="idle", uncertainty_reason=None),
                lanes={}, event_ids=[], collisions=[], emergency_stops=[], teleports=[],
                sample_status="available", **kwargs)


def physical(kind, event_id="e1", reason=None):
    return dict(event=kind, event_id=event_id, reason=reason)


@pytest.mark.parametrize(("clearance", "returns", "status"), [
    (1, False, "Passed without Return"),
    (1, True, "Passed and Returned"),
    (-1, True, "Interrupted"),
])
def test_pass_requires_full_body_clearance_and_return_is_optional(clearance, returns, status):
    pre = frame(0)
    maneuver = Overtake("o1", "r1", pre, "lead")
    moved = frame(1, lane=2, position=30 + 4.2 + clearance)
    maneuver.observe(moved, pre, [physical("completed")], SimpleNamespace(route=("E77",)))
    assert maneuver.row["passed"] == (clearance > 0)
    if returns:
        maneuver.observe(frame(2), moved, [physical("completed", "e2")], None)
    else:
        maneuver.stop(.2, "Timeout")
    assert maneuver.row["status"] == status
    if clearance > 0:
        assert maneuver.row["clearance_at_pass_m"] == pytest.approx(clearance)


def test_main_lane_crossing_then_reversal_can_return_before_stable_departure():
    pre = frame(0)
    crossed = frame(1, lane=2)
    crossed["event_ids"] = ["e1"]
    maneuver = Overtake("o1", "r1", pre, "lead")
    maneuver.row["event_ids"] = ["e1", "e2"]
    maneuver.observe(crossed, pre, [], SimpleNamespace(route=("E77",)))
    assert not maneuver.departed
    maneuver.observe(frame(2), crossed, [physical("completed", "e2")], None)
    assert maneuver.row["returned"]
    assert maneuver.row["end_reason"] == "returned_before_pass"


def test_leader_disappearing_before_clearance_is_unknown():
    pre = frame(0)
    maneuver = Overtake("o1", "r1", pre, "lead")
    other_road = frame(1, lane=2, position=900)
    other_road["vehicles"]["lead"]["road"] = "D2"
    maneuver.observe(other_road, pre, [physical("completed")], SimpleNamespace(route=("E77", "D3")))
    assert maneuver.row["status"] == "Unknown"
    assert not maneuver.row["passed"]


def test_natural_lane_remapping_is_neither_passing_nor_return():
    pre = frame(0, lane=0)
    next_road = frame(1, lane=1, road="D3")
    next_road["ego"]["route_index"] = 4
    plan = SimpleNamespace(route=("E77", "D3"), forward_passage=lambda *_: (),
                           passage_links={(3, "E77_0"): {("D3_1", ""): ()}})
    maneuver = Overtake("o1", "r1", pre, "lead")
    maneuver.observe(next_road, pre, [], plan)
    assert maneuver.origin == (4, "D3_1")
    assert (maneuver.row["passed"], maneuver.row["returned"]) == (False, False)


def test_confirmed_pass_can_return_to_uniquely_mapped_lane_with_completed_event():
    pre = frame(0)
    passed = frame(1, lane=2, position=40)
    maneuver = Overtake("o1", "r1", pre, "lead")
    maneuver.observe(passed, pre, [physical("completed")], None)
    next_road = frame(2, lane=3, road="D3")
    next_road["ego"]["route_index"] = 4
    plan = SimpleNamespace(route=("E77", "D3"), forward_passage=lambda *_: ("via",),
                           passage_links={(3, "E77_1"): {("D3_2", "via"): ("via",)}})
    maneuver.observe(next_road, passed, [], plan)
    assert maneuver.origin == (4, "D3_2")
    assert not maneuver.row["returned"]
    returned = frame(3, lane=2, road="D3")
    returned["ego"]["route_index"] = 4
    maneuver.observe(returned, next_road, [physical("completed", "e2")], plan)
    assert maneuver.row["status"] == "Passed and Returned"


def test_many_to_many_attribution_keeps_temporal_context_separate():
    recorder = DrivingRecorder.__new__(DrivingRecorder)
    recorder.events, recorder.requests = {}, {}
    recorder.maneuver, recorder.maneuvers, recorder.frames = None, [], []
    pre = frame(0)
    pre["event_id"] = None
    recorder.frames.append(pre)

    def update(kind, request, event=None, related=None):
        recorder._link(dict(event=kind, time=.1, road="E77", source_lane=1, target_lane=2,
                            reason="reversed" if kind == "interrupted" else None,
                            request_id=request, event_id=event, related_request_id=related), pre)

    update("submitted", "episode:r1")
    update("started", "episode:r1", "e1")
    pre["event_id"] = "e1"
    update("submitted", "episode:r2", related="episode:r1")
    update("direction_changed", "episode:r1", "e1", related="episode:r2")
    update("interrupted", "episode:r1", "e1")
    update("started", "episode:r2", "e2")
    update("completed", "episode:r2", "e2")
    assert recorder.requests["episode:r2"]["event_ids"] == ["e1", "e2"]
    assert len(recorder.events) == 2
    assert recorder.events["e1"]["request_links"] == [
        dict(request_id="episode:r1", relation="physical_owner"),
        dict(request_id="episode:r2", relation="submitted_during_motion"),
        dict(request_id="episode:r2", relation="observed_reversal_context"),
    ]


def test_windows_clip_at_new_motion_and_preserve_terminal_risk(tmp_path):
    frames = [frame(index) for index in range(7)]
    frames[4] = frame(4, lane=0)
    frames[5] = frame(5, lane=0)
    frames[6]["event_ids"] = ["e2"]
    event = dict(event_id="e1", first_frame=2, last_frame=4, start_time=.2, end_time=.4,
                 event_status="completed", source_lane=dict(road="E77", lane=1),
                 target_lane=dict(road="E77", lane=0), unknown_reason=None)
    result = event_statistics(frames, event, DrivingEvaluation(tmp_path, .2, .2), .1)
    assert result["speed_before"] == 10.5
    assert result["speed_during"] == 13
    assert result["speed_after"] == 15
    assert result["windows"]["after"]["truncated_by"] == "other_physical_event"
    assert result["observed_distance_m"] == 4
    assert result["route_change"]["same_edge_completed_delta"] == -1

    # The prior comparable frame has a close-in rear approach, while SUMO
    # removed the Ego on the collision tick. Both facts remain recorded.
    frames[3]["lanes"]["current"] = dict(exists=True, index=1, front=[], rear=[
        dict(vehicle_id="lead", net_gap_m=.2, **conflict(.2, 4)),
    ])
    frames[4]["ego"] = None
    frames[4]["collisions"].append("ego")
    event["event_status"] = "unfinished"
    result = event_statistics(frames[:5], event, DrivingEvaluation(tmp_path, .2, .2), .1)
    assert result["min_gap"] == .2
    assert result["min_ttc"] == pytest.approx(.05)
    assert result["safety"]["during"]["max_deceleration_mps2"]["source_rear"] == 5
    assert result["safety"]["ego_event_times"]["collisions"] == [.4]
    assert result["speed_after"] is result["observed_distance_m"] is None
    assert not result["evaluation_valid"]


@pytest.mark.parametrize(("gap", "closing", "status", "ttc", "drac"), [
    (None, 1, "unavailable", None, None),
    (3, -1, "not_closing", None, 0),
    (-.5, 1, "valid", 0, None),
    (4, 2, "valid", 2, .5),
])
def test_ttc_and_drac_keep_validity_separate(gap, closing, status, ttc, drac):
    assert conflict(gap, closing) == dict(ttc_status=status, ttc_s=ttc, drac_mps2=drac)

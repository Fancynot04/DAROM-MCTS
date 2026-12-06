import gzip
import json
from types import SimpleNamespace

import pytest

from src.j2_counterfactual import eligibility, event_links, normalize_ids, read_prefix, reference_acceleration
from src.j2_counterfactual_metrics import RouteStation, compare_window


def branch(speed, count, reason=None):
    trace = [dict(time=i * .1, ego=dict(speed_mps=speed, road="E76", lane=0, acceleration_mps2=0.,
                                        min_lane_changes_required=0, on_d3=False),
                  lanes={}, vehicles={}, collisions=[], emergency_stops=[], teleports=[],
                  route_station_m=speed * i * .1, odometer_m=speed * i * .1, time_loss_s=i * .05)
             for i in range(count + 1)]
    terminal = None
    if reason:
        terminal = dict(simulation_time=count * .1, effective_time=count * .1, reason=reason)
        trace[-1]["ego"] = None
        trace[-1]["route_station_m"] = None
        trace[-1]["time_loss_s"] = None
        trace[-1]["odometer_m"] = None
        flag = {"Collision": "collisions", "Emergency Braking": "emergency_stops"}.get(reason)
        if flag:
            trace[-1][flag] = ["ego"]
    return dict(trace=trace, advanced=count, terminal=terminal)


@pytest.mark.parametrize(("lc_speed", "expected"), [(11., 5.), (9., -5.), (10., 0.), (10.000002, .00001)])
def test_signed_and_near_zero_gain_at_equal_horizons(lc_speed, expected):
    output = compare_window(branch(lc_speed, 60), branch(10., 60), 5, .1, {}, True)
    assert output["evaluation_valid"]
    assert output["counterfactual_gain"] == pytest.approx(expected)
    assert output["mean_speed_gain"] == pytest.approx(expected / 5)
    assert output["route_progress_gain"] == pytest.approx(expected)


@pytest.mark.parametrize("reason", ["Collision", "Emergency Braking", "Missed Exit", "Timeout", "Arrived"])
def test_terminal_preserves_task_and_safety_with_common_interval_only(reason):
    result = compare_window(branch(9., 42, reason), branch(10., 60), 5, .1, {}, True)
    assert not result["evaluation_valid"]
    assert result["invalid_reason"] == {"lc": reason}
    assert result["counterfactual_gain"] is result["lc_distance"] is result["route_progress_gain"] is None
    assert result["common_gain_m"] == pytest.approx(-4.2)
    assert result["common_time_s"] == pytest.approx(4.2)
    assert result["lc_outcome"]["terminal"]["reason"] == reason
    assert result["lc_outcome"]["entered_d3"] == (reason == "Arrived")
    if reason == "Collision":
        assert result["lc_outcome"]["event_times"]["collisions"] == [4.2]


def test_integrate_left_endpoints_and_keep_route_endpoint_unknown():
    lc, keep = branch(5., 50, "Arrived"), branch(5., 52)
    lc["trace"][0]["ego"]["speed_mps"] = 15.
    lc["trace"][1]["ego"]["speed_mps"] = 9.
    window = compare_window(lc, keep, 5, .1, {}, True)
    assert window["evaluation_valid"]
    assert window["counterfactual_gain"] == pytest.approx(1.4)
    assert window["route_progress_gain"] is None
    assert window["lc_outcome"]["route_progress_unknown_reason"] == "station_endpoint_unavailable"
    mismatched = compare_window(lc, keep, 5, .1, {}, False)
    assert not mismatched["evaluation_valid"]
    assert mismatched["common_gain_m"] is None


def test_shared_route_station_resumes_at_d3_and_rejects_different_internal_spans():
    network = SimpleNamespace(lanes={
        "E77": {0: {"id": "E77_0", "length": "100"}, 1: {"id": "E77_1", "length": "100"}},
        ":J": {0: {"id": ":J_0", "length": "3"}, 1: {"id": ":J_1", "length": "5"}},
        "D3": {0: {"id": "D3_0", "length": "22"}},
    })
    plan = SimpleNamespace(route=("E77", "D3"), passage_links={(0, "E77_0"): {
        ("D3_0", ":J_0"): (":J_0",)}})
    station = RouteStation(network, plan)
    for lane in (0, 1):
        assert station.position(dict(route_index=0, lane_id=f"E77_{lane}", lane_position_m=59)) == 59
    assert station.position(dict(route_index=0, lane_id=":J_0", lane_position_m=2)) == 102
    d3 = dict(route_index=1, lane_id="D3_0", lane_position_m=15)
    assert station.position(d3) == 118
    plan.passage_links[(0, "E77_1")] = {("D3_0", ":J_1"): (":J_1",)}
    assert RouteStation(network, plan).position(d3) is None


def test_hold_same_road_with_expired_request_only():
    env = SimpleNamespace(has_pre_action_missed_exit=lambda: False)
    frame = SimpleNamespace(lateral_mask=True)
    ego = dict(road="E77", lane=1, settled=True)
    control = dict(physical_phase="idle", request_phase="expired")
    sample = dict(ego=ego, control=control, lanes={"right": dict(mapping_status="mapped", legal_lateral_neighbor=True)})
    assert eligibility(env, frame, sample, -1, {"road": "E77"}) == []
    control["request_phase"] = "live"
    assert "physical_movement_or_live_request_or_unknown" in eligibility(env, frame, sample, -1, {})
    control.update(physical_phase="unknown", request_phase="expired")
    assert "physical_movement_or_live_request_or_unknown" in eligibility(env, frame, sample, -1, {})
    assert "unverified_candidate_lane" in eligibility(env, frame, sample, 1, {})


def test_read_actual_action_prefix_and_check_index(tmp_path):
    path = tmp_path / "steps.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(json.dumps(dict(active_step=0, action=dict(raw=[1, 5]))) + "\n")
        stream.write(json.dumps(dict(active_step=3, action=dict(raw=[2, 0]))) + "\n")
    assert read_prefix(path, 1) == [(1., 5.)]
    with pytest.raises(ValueError, match="Non-contiguous"):
        read_prefix(path, 2)


def test_unfinished_request_propagates_but_has_no_reliable_event():
    events = [dict(event_id="e", event_status="unfinished",
                   request_links=[dict(request_id="r", relation="physical_owner")],
                   unknown_reason="missing_or_teleported_ego_sample")]
    requests = [dict(request_id="r", maneuver_id="m")]
    assert event_links({"request_id": None}, events, requests, [])["observed_events"] == []
    links = event_links({"request_id": "r"}, events, requests, [dict(maneuver_id="m", status="Unknown")])
    assert links["event_id"] is None and links["maneuver_id"] == "m"
    assert links["observed_events"][0]["event_id"] == "e"


def test_reference_policy_uses_each_branch_leader_state():
    def env(leader):
        vehicle = SimpleNamespace(getSpeed=lambda key: 18. if key == "ego" else 11.,
                                  getAllowedSpeed=lambda _: 30., getMinGap=lambda _: 2.5,
                                  getLeader=lambda *_: leader)
        return SimpleNamespace(world=SimpleNamespace(conn=SimpleNamespace(vehicle=vehicle)))

    assert reference_acceleration(env(None)) > 0
    assert reference_acceleration(env(("slow", 8.))) < 0
    assert normalize_ids(["x:r1", "x:m2", "x-other"], "x") == ["r1", "m2", "x-other"]

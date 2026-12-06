from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from traci.constants import INVALID_DOUBLE_VALUE

from src.envs.exit_rules import route_missed_before_step
from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
from src.envs.route_lane_plan import RouteLaneNetwork
from src.j2_implicit_reward import (
    IMPLICIT_CONFIG, NONLINEAR_PROTOCOL, ImplicitRewards, SplitDistance, route_weight,
)
from src.j2_checkpoint import PRE_CRITIC_MODE_HASHES
from src.j2_critic_compat import CRITIC_MODE_ENTRY_HASHES
from src.j2_first_legal import PRE_LEGAL_HASHES
from src.j2_checkpoint import source_hashes


@pytest.fixture(scope="module")
def topology():
    net = RouteLaneNetwork(FROZEN_NET)
    return net, net.plan(EGO_ROUTE, "passenger")


@pytest.fixture
def sample(topology):
    tracker = ImplicitRewards(IMPLICIT_CONFIG, NONLINEAR_PROTOCOL)
    tracker.bind(*topology)
    vehicle = Mock()
    vehicle.getRouteIndex.return_value = 2
    vehicle.getRoadID.return_value = "E76"
    vehicle.getLaneIndex.return_value = 2
    vehicle.getLaneID.return_value = "E76_2"
    vehicle.getLanePosition.return_value = 463.08
    vehicle.getSpeed.return_value = 20.
    vehicle.getMinGap.return_value = 2.5
    vehicle.getFollower.return_value = ("", -1)
    vehicle.getLeader.return_value = ("", -1)
    conn = SimpleNamespace(vehicle=vehicle, simulation=Mock())
    execution = SimpleNamespace(reward_change=None, motion_event_id=None)
    def step():
        tracker.before_step(conn, "ego", None, execution=execution)
        return tracker.after_step(conn, "ego", False, True, execution=execution)
    return vehicle, tracker, step


@pytest.mark.parametrize("speed,expected", [(0, 0), (10, .00166667), (20, .00666667),
                                          (25, .01041667), (30, .015), (33.33, .015)])
def test_efficiency_and_stopped_route(sample, speed, expected):
    vehicle, _, step = sample
    vehicle.getSpeed.return_value = speed
    values = step()
    assert values["efficiency"] == pytest.approx(expected, abs=5e-9)
    assert values["route_preparation"] == pytest.approx(-.01125)


@pytest.mark.parametrize("distance,per_lane", [(1000, 0), (960, 0), (800, -1/900),
                                               (720, -.0025), (600, -.005625), (480, -.01), (200, -.01)])
def test_demand_and_marginal_gain(sample, distance, per_lane):
    vehicle, _, step = sample
    vehicle.getLanePosition.return_value = 1063.08 - distance
    for lane in (0, 1, 2, 4, 3, 2, 1):
        vehicle.getLaneIndex.return_value = lane
        vehicle.getLaneID.return_value = f"E76_{lane}"
        assert step()["route_preparation"] == pytest.approx(per_lane * lane)


def test_committed_connector_and_no_early_credit(sample):
    vehicle, tracker, step = sample
    vehicle.getLanePosition.return_value = 2.
    vehicle.getRoadID.return_value = ":J105_0"
    for via, required in ((0, 0), (1, 1), (5, 5)):
        vehicle.getLaneID.return_value = f":J105_0_{via}"
        assert step()["route_preparation"] == pytest.approx(-.01 * required)
        assert tracker.measurements["ego"]["distance_to_exit_split"] == pytest.approx(178.48)
    vehicle.getLaneID.return_value = ":J106_0_0"
    vehicle.getRouteIndex.return_value = 3
    assert step()["route_preparation"] == 0
    assert tracker.measurements["ego"]["distance_to_exit_split"] == 0
    vehicle.getRouteIndex.return_value = 4
    vehicle.getRoadID.return_value = "D3"
    vehicle.getLaneIndex.return_value = 0
    vehicle.getLaneID.return_value = "D3_0"
    assert step()["route_preparation"] == 0


@pytest.mark.parametrize("ttc,expected", [(0, -.1), (1, -1/15), (1.5, -.05), (2, -1/30), (3, 0)])
def test_front_ttc_with_net_gap(sample, ttc, expected):
    vehicle, _, step = sample
    vehicle.getSpeed.side_effect = lambda ego: 20 if ego == "ego" else 18
    vehicle.getLeader.return_value = ("leader", 2 * ttc - 2.5)
    assert step()["following"] == pytest.approx(expected)
    vehicle.getSpeed.side_effect = None
    assert step()["following"] == 0


@pytest.mark.parametrize("empty", [None, ("", -1)])
def test_verified_no_leader(sample, empty):
    vehicle, tracker, step = sample
    vehicle.getLeader.return_value = empty
    assert step()["following"] == 0
    assert tracker.measurements["ego"]["front"]["status"] == "no_vehicle"


@pytest.mark.parametrize("invalid", [("", 0), (), ("leader", float("nan")), ("leader", INVALID_DOUBLE_VALUE)])
def test_missing_front_never_written_as_safe(sample, invalid):
    vehicle, _, step = sample
    vehicle.getLeader.return_value = invalid
    with pytest.raises(ValueError):
        step()
    vehicle.getLeader.side_effect = RuntimeError("TraCI unavailable")
    with pytest.raises(RuntimeError):
        step()


def test_xml_and_irrecoverable_route(topology):
    net, plan = topology
    distance = SplitDistance(net, plan)
    for i, expected in enumerate((1724.83, 1417.97, 1063.08, 172.35)):
        for lane in net.lanes[EGO_ROUTE[i]].values():
            assert distance.remaining(i, lane["id"], 0.) == pytest.approx(expected)
    for i, expected in enumerate(([0, 0, 1, 2, 3, 4], [0, 1, 2, 3, 4], list(range(6))), 1):
        assert [abs(plan.signed_changes[i, j]) for j in range(len(expected))] == expected
    assert route_missed_before_step(None, "ego", plan, None)
    assert not route_missed_before_step(None, "ego", plan, (3, 0))
    assert {(s, t) for s, t, _ in net.connections["E77", "D3"]} == {(0, 0)}


@pytest.mark.parametrize("speed,expected", [(29, 809), (28, 749), (25, 635), (20, 522), (15, None)])
def test_crossovers(sample, speed, expected):
    vehicle, tracker, _ = sample
    loss = tracker.efficiency_reward(30) - tracker.efficiency_reward(speed)
    if expected is None:
        assert .01 * route_weight(0) < loss
    else:
        assert .01 * route_weight(expected - .5) > loss > .01 * route_weight(expected + .5)


def test_terminal_values_and_reviewed_entry_points(sample):
    _, tracker, _ = sample
    for event, expected in {"Arrived": 50, "Collision": -500, "Stalled": -400,
                            "Timeout": -400, "Missed Exit": -400, "Emergency Braking": -400}.items():
        assert tracker.terminal(event) == expected
    hashes = source_hashes()
    assert all(hashes[key] == value for key, value in CRITIC_MODE_ENTRY_HASHES.items())


def test_outstanding_request_keeps_physical_lane_cost(sample, monkeypatch):
    vehicle, tracker, step = sample
    step()
    expected = tracker.measurements["ego"]
    conn = SimpleNamespace(vehicle=vehicle, simulation=Mock())
    request = SimpleNamespace(target_lane=1)
    execution = SimpleNamespace(reward_change=request, motion_event_id=None)
    monkeypatch.setattr(tracker, "lane_change_risk", lambda *args: .9)
    tracker.before_step(conn, "ego", None, execution=execution)
    assert tracker.measurements["ego"]["remaining_lane_changes"] == expected["remaining_lane_changes"] == 2
    values = tracker.after_step(conn, "ego", False, True, execution=execution)
    assert values["route_preparation"] == pytest.approx(-.01125)
    assert values["lane_change"] == 0


def test_repeated_physical_merges_pay_once(sample):
    vehicle, tracker, _ = sample
    vehicle.getRoadID.return_value = "E75"
    vehicle.getRouteIndex.return_value = 1
    vehicle.getWidth.return_value = 1.8
    vehicle.getLateralLanePosition.return_value = 0.
    vehicle.getLanePosition.return_value = 30.
    conn = SimpleNamespace(vehicle=vehicle, simulation=Mock(), lane=Mock())
    conn.lane.getWidth.return_value = 3.2
    execution = SimpleNamespace(reward_change=None, motion_event_id=None)
    rewards = []
    for lane in (0, 1, 0, 1, 2):
        vehicle.getLaneID.return_value = f"E75_{lane}"
        vehicle.getLaneIndex.return_value = lane
        tracker.before_step(conn, "ego", None, execution=execution)
        values = tracker.after_step(conn, "ego", True, True, execution=execution)
        rewards.append(values["merge"])
    assert rewards == [0, 5, 0, 0, 0]
    assert tracker.settle_merge("ego", "Arrived") == 0


def test_previous_checkpoint_resume_remains_strict():
    from src.j2_checkpoint import episode_traffic, model_contract, validate_resume
    from src.j2_implicit_reward import PREVIOUS_ENTRY_HASHES
    from src.j2_nonlinear_reward import NONLINEAR_REWARD_VERSION

    contract = dict(**model_contract("A"), reward_version=NONLINEAR_REWARD_VERSION,
                    sac=dict(gamma=.99, learning_starts=10, replay_capacity=2),
                    traffic=dict(strategy="train_seed_plus_episode_index_v1", seed=44),
                    termination_version="existing", train_seed=44, source_hashes=source_hashes())
    saved = {**contract, "source_hashes": {**contract["source_hashes"], **PRE_CRITIC_MODE_HASHES, **PRE_LEGAL_HASHES, **PREVIOUS_ENTRY_HASHES}}
    state = dict(**saved, contract=saved, version=2, kind="resume", episode_boundary=True,
                 progress=dict(steps=1, episodes=1, warmup_steps=1, replay_size=1,
                               next_resume_step=2, next_eval_checkpoint_step=2),
                 next_traffic=episode_traffic(contract, 1), replay=dict(size=1, position=1))
    validate_resume(state, contract)
    saved["source_hashes"]["src/envs/j2_common.py"] = "different"
    with pytest.raises(ValueError, match="source_hashes"):
        validate_resume(state, contract)

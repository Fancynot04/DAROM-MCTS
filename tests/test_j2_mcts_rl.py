from dataclasses import replace
import json
from random import Random
from types import SimpleNamespace

import pytest
import torch

from src.j2_mcts import ACTION_ORDER, FALLBACK, FORMAL_SEEDS, Node, SearchConfig, safety_root, supports_fork
from src.j2_mcts_dqn import (
    DoubleDQN, MacroObjective, ReplayBuffer, Transition, double_dqn_targets, make_network, publish,
    ranking_examples, read_episode, warm_start,
)
from src.j2_mcts_rl import (
    EXPERIENCE_VERSION, OBS_DIM, OBS_VERSION, ExportedQ, Guidance, MacroReward, RootObservation, action_mask, observe,
)
from src.j2_mcts_safety import FEASIBLE, INSUFFICIENT


def test_root_selection_masks_illegal_actions_and_protects_route_and_continuation():
    legal = tuple(action for action in ACTION_ORDER if action[1] != -5.)
    obs = RootObservation((0.,) * OBS_DIM, action_mask(ACTION_ORDER, legal), 1, True)
    policy = Guidance("pruned", 3, lambda _: range(15), 0., Random(1))
    plan = policy.plan(obs, legal, ACTION_ORDER)
    assert plan.recommendation == (2., 5.)
    assert set(plan.protected) == {FALLBACK, (-2., 0.), (0., 0.), (-4., 5.), (0., 5.)}
    assert set(plan.proposed) < set(legal)
    assert set(plan.protected) <= set(plan.proposed)
    assert plan.search_actions("shadow", legal) == legal
    assert set(plan.search_actions("guided", legal)) == set(legal)
    assert plan.search_actions("guided", legal)[0] == plan.recommendation
    assert plan.search_actions("pruned", legal) == plan.proposed

    exploration = replace(policy, explore_probability=1.)
    exploratory = exploration.plan(obs, legal, ACTION_ORDER)
    assert exploratory.exploratory and exploratory.search_actions("pruned", legal) == legal
    assert not exploration.plan(obs, legal, ACTION_ORDER).proposed == legal
    assert set(replace(policy, top_k=None).plan(obs, legal, ACTION_ORDER).proposed) == set(legal)
    assert not replace(policy, network=None).plan(obs, legal, ACTION_ORDER).scores


def test_reopening_checks_last_omitted_action_before_original_risk_fallback():
    cfg = SearchConfig.driving_variant("v3-b")
    root = Node()
    legal = ACTION_ORDER
    candidates = legal[:3]
    calls = []
    reopened = []

    def probe(action, backup):
        calls.append(action)
        return dict(status=FEASIBLE if action == legal[-1] else INSUFFICIENT, backup_action=backup,
                    terminal=None, first_steps=5, backup_steps=10, min_observed_ttc_s=2.0, min_observed_gap_m=8.)

    action, fallback, rows, count = safety_root(root, legal, cfg, probe, candidates=candidates, reopening=reopened)
    assert calls == list(legal) and count == len(legal)
    assert reopened == list(legal[3:])
    assert action == legal[-1] and fallback is None and rows[action]["status"] == FEASIBLE
    assert rows[FALLBACK]["status"] == INSUFFICIENT

    reopened.clear()
    action, _, rows, count = safety_root(root, legal, cfg, lambda a, b: {**probe(a, b), "status": FEASIBLE},
                                          candidates=candidates, reopening=reopened)
    assert action == FALLBACK and count == 1 and not reopened
    assert not rows[legal[-1]]["probes"]


def test_fork_budget_only_changes_the_number_of_iterations_when_opted_in():
    cfg = SearchConfig.driving_variant("v3-b")
    assert supports_fork(cfg)
    for count in (5, 10, 20, 200):
        variant = replace(cfg, iterations=count)
        assert supports_fork(variant, development=True)
        assert supports_fork(variant) == (count == 20)
    assert not supports_fork(replace(cfg, horizon_macros=11), development=True)


def test_double_dqn_uses_online_choice_target_value_and_next_legality():
    def online(inputs):
        return torch.tensor([[1., 9., 6.]]).expand(len(inputs), 3)

    def target(inputs):
        return torch.tensor([[30., 900., 12.]]).expand(len(inputs), 3)

    result = double_dqn_targets(online, target, torch.tensor([1., -4.]), torch.zeros(2, 2),
                                torch.tensor([[True, False, True], [False, False, False]]),
                                torch.tensor([True, False]), .5)
    assert result.tolist() == pytest.approx([7., -4.])


def test_sync_replay_and_fork_safe_export(tmp_path):
    torch.manual_seed(17)
    online = make_network()
    assert OBS_DIM == 198 and sum(p.numel() for p in online.parameters()) == 120591
    policy = DoubleDQN(online, .001, .99, 2)
    replay = ReplayBuffer(2)
    obs = tuple(torch.linspace(-1., 1., OBS_DIM).tolist())
    for index in (0, 3, 6):
        replay.append(Transition(obs, index, -1., None, (False,) * 15))
    batch = replay.sample(2, Random(1))
    assert {item.action for item in batch} == {3, 6}
    assert policy.update(batch) > 0
    assert any(not torch.equal(t, q) for t, q in zip(policy.target.parameters(), online.parameters()))
    policy.update(batch)
    assert all(torch.equal(t, q) for t, q in zip(policy.target.parameters(), online.parameters()))
    path = tmp_path / "q.json"
    publish(online, path, {"stage": "test"})
    exported = ExportedQ.load(path, ACTION_ORDER)
    expected = online(torch.tensor(obs)).detach()
    assert exported(obs) == pytest.approx(expected.tolist(), abs=1e-6)
    next_net = make_network()
    warm_start(next_net, path)
    assert torch.equal(next_net(torch.tensor(obs)).detach(), expected)


def test_live_observation_uses_route_and_neighbor_roles_without_repeating_anchor(monkeypatch):
    def frame(_):
        lead = dict(vehicle_id="front", net_gap_m=20., relative_speed_mps=-3.)
        return dict(ego=dict(min_lane_changes_signed=-2, lane_position_m=90., speed_mps=18., road="E76",
                             lane=2, route_index=2, xy_m=(0., 0.)),
                    lanes=dict(current=dict(front=[lead], rear=[]), left=dict(front=[], rear=[]),
                               right=dict(front=None, rear=None)))

    monkeypatch.setattr("src.j2_mcts_rl.sample", frame)
    vehicle = SimpleNamespace(getAngle=lambda _: 0., getIDList=lambda: ("ego", "front", "other"),
                              getPosition=lambda name: (0., 10.) if name == "other" else pytest.fail("duplicate anchor"),
                              getSpeed=lambda _: 16., getLaneIndex=lambda _: 1, getRoadID=lambda _: "E76")
    ctl = SimpleNamespace(request=None, physical_request=None, lateral_position=0., lateral_speed=0.,
                          request_phase="none", physical_phase="idle", remaining_nominal_time=None, recovery_ready=False)
    env = SimpleNamespace(control_state=lambda _: ctl, world=SimpleNamespace(conn=SimpleNamespace(vehicle=vehicle)))
    route = SimpleNamespace(station=SimpleNamespace(position=lambda _: 300.), goal=800.)
    legal = (FALLBACK, (0., -5.))
    observation = observe(env, legal, ACTION_ORDER, route)
    assert observation.values[5:7] == (.5, -.4)
    assert observation.values[15:18] == (.2, -.1, 1.)
    assert observation.values[30:33] == (0., 0., -1.)
    assert observation.values[33:38] == pytest.approx((.2, 0., -2 / 30, .2, 1.))
    assert sum(observation.values[37:183:5]) == 1
    assert observation.values[-15:] == observation.legal


def test_rank_targets_and_realized_reward_are_distinct():
    legal = [True] * 2 + [False] * 13
    observation = [0.] * (OBS_DIM - 15) + legal
    row = dict(legal_mask=legal, visits=[9, 12] + [0] * 13, mcts_q=[.2, .8] + [None] * 13,
               iterations=21, observation=observation, next_observation=None, next_legal_mask=[False] * 15,
               recommendation=1, executed_action=0, terminal_reason="Collision",
               reward=dict(sum=20., elapsed_s=.4, front_risk_s=.1))
    assert ranking_examples([row], 21) == [(observation, [(1, 0)])]
    assert not ranking_examples([row], 22)
    term = dict.fromkeys(("Arrived", "Collision", "Emergency Braking", "Missed Exit", "Stalled", "Timeout"), 0.)
    term["Collision"] = -5.
    obj = MacroObjective(dict(time_cost_per_second=1., front_risk_cost_per_second=2., terminal_rewards=term))
    transition = obj.transition(row)
    assert transition.action == 0 and transition.next_observation is None
    assert transition.reward == pytest.approx(-5.6)


def test_experience_loader_rejects_formal_seeds(tmp_path):
    seed = FORMAL_SEEDS[0]
    folder = tmp_path / str(seed)
    folder.mkdir()
    path = folder / "experience.jsonl"
    path.write_text("")
    (folder / "summary.json").write_text(json.dumps({"runtime": {"seed": seed}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"seeds": [seed]}))
    with pytest.raises(ValueError, match="Incompatible collection metadata"):
        list(read_episode(path, None))


def test_reward_includes_preaction_terminal_without_an_extra_macro():
    previous = MacroReward()
    previous.elapsed_s = .5
    previous.total = .1
    terminal = MacroReward()
    terminal.observe(SimpleNamespace(reward=-40., info={"reward_components": {"r_terminal": -40.}},
                                     advanced=False), .1)
    previous.merge(terminal)
    assert previous.record() == dict(sum=-39.9, components={"r_terminal": -40.}, elapsed_s=.5, front_risk_s=0.)

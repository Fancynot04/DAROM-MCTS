from math import exp

import pytest
import torch

from src.j2_mcts_v4_tree import MAX_DEPTH, Node, Outcome, Search, SearchConfig, Value


def tree(c=1, size=3, searches=128, steps=1200):
    config = SearchConfig(8, searches, steps, c, 1.2, 1., 4, 2.)
    return Search(node(size), config)


def node(size=1, fingerprint="root"):
    return Node.expand(fingerprint, [i < size for i in range(15)],
                       [1 / size if i < size else 0 for i in range(15)])


def test_return_keeps_failure_undiscounted():
    assert Value(1., 0.).earlier(80).success == pytest.approx(.726149)
    for c in (0, 1):
        assert Value(0., 1.).earlier(80).score(c) == -c
        assert Value(.5, .2).earlier(.3).score(c) == pytest.approx(.5 * exp(-.3/250) - c * .2)


def test_first_failure_filter_and_no_fallback():
    s = tree(size=2)
    a, b = s.reserve(0), s.reserve(1)
    assert a.actions != b.actions
    assert s.decision()["pi"] is None
    s.complete(1, [2], outcome=Outcome("failure", False, True))
    s.complete(0, [4], outcome=Outcome("failure", False, True))
    assert s.decision()["action"] is s.decision()["pi"] is None
    assert s.completed == 2 and s.spent == 6 and not s.reserved
    assert s.decision()["coverage"] == 1.


def test_deeper_failure_with_unvisited_sibling_keeps_ancestor():
    s = tree(size=1)
    s.reserve(1)
    child = node(2)
    s.complete(1, [5], child=child, value=Value(.8, .1))
    assert s.reserve(2).actions == (0, 0)
    s.complete(2, [5, 2], outcome=Outcome("collision", False, True))
    assert s.decision()["action"] == 0
    assert child.edges[0].terminal.hard
    assert s.root.edges[0].w == pytest.approx(.8 * exp(-.5/250) - .1 - 1)
    assert s.spent == 12


def test_depth_limit_and_subtree_reuse():
    s = tree(size=1)
    for k in range(15):
        ticket = s.reserve(k)
        assert len(ticket.actions) == min(k + 1, MAX_DEPTH)
        s.complete(k, [5] * len(ticket.path), child=node(1, str(len(ticket.path))), value=Value(1, 0))
    assert s.depths[12] == 4
    child = s.root.edges[0].child
    assert child.matches("1", [True] + [False] * 14)
    assert not child.matches("changed", [True] + [False] * 14)
    assert not child.matches("1", [True] * 15)
    assert child.edges[0].n == 14


def test_reserve_release_budget_and_timeout():
    s = tree(size=15, steps=15)
    for k in range(3):
        assert s.reserve(k)
    assert s.reserve(3) is None
    s.complete(2, [0], outcome=Outcome("early", False, True))
    assert s.reserve(4)
    s.cancel_all()
    assert s.reserved == 0 and not s.pending and s.completed == 1
    assert all(e.pending == 0 for e in s.root.edges.values())
    s = tree(searches=1)
    assert s.reserve(1) and not s.reserve(2)
    s.complete(1, [3], outcome=Outcome("arrived", True, False))
    assert not s.reserve(3)
    assert s.root.edges[0].q == pytest.approx(exp(-.3/250))


def test_no_duplicate_outstanding_leaf_and_tie_break():
    s = tree(size=2)
    tickets = [s.reserve(i) for i in range(2)]
    assert not s.reserve(2)
    for i in (1, 0):
        s.complete(i, [5], child=node(), value=Value(.5, 0))
    assert s.decision()["action"] == 0
    assert s.decision()["pi"][:2] == [.5, .5]
    tickets[1].path[0].w += .01
    assert s.decision()["action"] == 1


def test_invalid_prior():
    with pytest.raises(ValueError):
        Node.expand("root", [True] + [False]*14, [.5, .5] + [0.]*13)


def test_training_noise_is_reproducible_and_only_uses_legal_moves():
    from numpy.random import default_rng
    from src.j2_mcts_v4 import training_noise
    from src.j2_mcts_v4_tree import RootNoise

    legal = [i in (1, 7, 13) for i in range(15)]
    root = Node.expand("root", legal, [float(i == 7) for i in range(15)])
    job = dict(stage="collect", training_seed=42, round=2, seed=44001, root_noise={})
    noise = training_noise(job)
    mixed = noise(root)
    draw = default_rng([42, 2, 44001]).dirichlet([.3] * 3)
    assert list(mixed) == [1, 7, 13]
    assert list(mixed.values()) == pytest.approx([.15 * draw[0], .85 + .15 * draw[1], .15 * draw[2]])
    assert sum(mixed.values()) == pytest.approx(1.)
    assert training_noise(job)(root) == mixed
    assert noise(root) != mixed
    for change in [dict(round=3), dict(seed=44002), dict(training_seed=43)]:
        assert training_noise(dict(job, **change))(root) != mixed
    for stage in ("expert", "evaluate"):
        assert training_noise(dict(job, stage=stage)) is None
    for invalid in [dict(alpha=0.), dict(alpha=float("inf")), dict(epsilon=1.1), dict(epsilon=-.1)]:
        with pytest.raises(ValueError):
            RootNoise(**invalid)


def test_reused_root_noise_changes_selection_but_not_network_priors_or_descendants(monkeypatch):
    from types import SimpleNamespace
    from src import j2_mcts_v4_runtime as runtime

    root = node(2)
    root.edges[1].child = node(2)
    root.edges[1].n = 1
    root.edges[1].w = .1
    state = runtime.State("root", (), (True, True) + (False,)*13)
    branches = SimpleNamespace(started=0, reaped=0, peak_inflight=0)
    draws = []

    def noise(current):
        draws.append(current)
        return {0: 0., 1: 1.}

    def run(search, *_):
        # Root follows the perturbed prior. The equal-prior child still takes action 0.
        assert search.reserve(0).actions == (1, 0)
        search.cancel_all()
        return search.decision()

    monkeypatch.setattr(runtime, "run_search", run)
    row, child = runtime.plan(state, root, tree().config, branches, root_noise=noise)
    assert draws == [root] and row["reused"] and child is root.edges[1].child
    assert row["root_stats"][1]["search_prior"] == 1.
    assert row["root_stats"][1]["prior"] == root.edges[1].prior == .5
    assert root.edges[1].n == 1 and root.edges[1].w == .1
    assert Search(root, tree().config).reserve(1).actions == (0,)


def test_partial_labeled_expert_and_joint_round(tmp_path):
    import json
    from types import SimpleNamespace
    from src.experiment_tracking import sha256
    from src.j2_mcts_v4_train import examples, fit, FitConfig
    from src.j2_mcts_v4_runtime import inference

    contract = SimpleNamespace(version="fixture", obs_dim=2)
    folder = tmp_path / "expert"
    folder.mkdir()
    summary = dict(version=contract.version, stage="expert", duration_s=80., c=None, parent_hash=None,
                   outcome=dict(reason="success", arrived=True, hard=False))
    record = dict(obs=[1., 0.], legal=[True]*2 + [False]*13, elapsed_s=0., applied=True, action=1,
                  verified=True, pi=None)
    rows = [record, dict(record, elapsed_s=.5, verified=False)]
    info = folder / "summary.json"
    info.write_text(json.dumps(summary))
    decisions = folder / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(r)+"\n" for r in rows))
    data = list(examples(folder, contract, "expert", None, None))
    assert data[0][2][1] == 1 and not any(data[1][2])
    assert data[0][-1] == pytest.approx((exp(-80/250), 0))
    config = FitConfig("SGD", .001, 1, 2, (1., 1., 1.), 42)
    initial = fit([folder], tmp_path / "warm", contract, config)
    with inference(initial, tree().config, contract) as conn:
        conn.send((4, record["obs"], record["legal"]))
        assert conn.poll(10)
        (key, policy, values), = conn.recv()
        assert key == 4 and sum(policy) == pytest.approx(1.) and sum(policy[2:]) == 0
        assert all(0 < x < 1 for x in values)
    info.write_text(json.dumps(dict(summary, outcome=None)))
    assert not list(examples(folder, contract, "expert", None, None))
    summary.update(stage="collect", c=1, parent_hash=sha256(initial))
    info.write_text(json.dumps(summary))
    decisions.write_text(json.dumps(dict(record, pi=policy))+"\n")
    updated = fit([folder], tmp_path / "joint", contract, config, parent=initial, c=1)
    assert sha256(initial) != sha256(updated)
    with pytest.raises(ValueError, match="Mixed model"):
        list(examples(folder, contract, "collect", sha256(initial), 0))


def test_value_only_gradient_with_mask():
    from src.agents.j2_mcts_v4 import PolicyValue

    model = PolicyValue(3)
    masks = torch.eye(2, 15, dtype=torch.bool)
    terms = model.losses(torch.zeros(2, 3), masks, torch.zeros(2, 15), torch.zeros(2, 2))
    sum(terms).backward()
    assert terms[0] == 0 and not model.policy.weight.grad.any()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_async_tree_with_out_of_order_results_and_real_batches(tmp_path):
    import os
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.j2_mcts_v4_runtime import State, inference, plan

    class FakeBranches:
        def __init__(self, conn):
            self.model = conn
            self.jobs = {}
            self.started = self.reaped = self.peak_inflight = 0

        def dispatch(self, key, actions):
            r, w = os.pipe()
            os.close(w)
            self.jobs[r] = key, actions
            self.started += 1
            self.peak_inflight = max(self.peak_inflight, len(self.jobs))

        def receive(self, fd):
            # Return the newest pending path first to exercise ticket matching.
            fd = next(reversed(self.jobs))
            key, actions = self.jobs.pop(fd)
            os.close(fd)
            return key, ([5]*len(actions), None, State(str(actions), (1., 0.), (True,)*15))

        def cancel(self):
            for fd in self.jobs:
                os.close(fd)
            self.jobs.clear()

    contract = SimpleNamespace(version="fake", obs_dim=2)
    path = tmp_path / "initial.pt"
    torch.save(dict(model=PolicyValue(2).state_dict(), version="fake", obs_dim=2), path)
    config = tree(steps=120, searches=32).config
    with inference(path, config, contract) as conn:
        branches = FakeBranches(conn)
        row, child = plan(State("root", (1., 0.), (True,)*15), None, config, branches)
    assert row["completed"] == row["forks"] == sum(row["visits"])
    assert 0 < row["microsteps"] <= 120 and row["peak_inflight"] <= config.workers
    assert not branches.jobs and child is not None


def test_no_valid_action_aborts_without_command_or_outcome(monkeypatch, tmp_path):
    import io
    from contextlib import nullcontext
    from types import SimpleNamespace
    import src.j2_mcts_v4 as entry
    from src.j2_mcts_v4_runtime import State

    env = SimpleNamespace(j2_world=SimpleNamespace(runtime={}),
                          controllers={"ego": SimpleNamespace(execution=SimpleNamespace(_episode_id="id"))})
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (1.,), (True,)*15))
    monkeypatch.setattr(entry, "plan", lambda *a: (dict(action=None, pi=None), None))
    monkeypatch.setattr(entry, "advance_macro", lambda *a, **kw: pytest.fail("unexpected command"))
    contract = SimpleNamespace(outcome=lambda *args: None)
    result = entry.drive(SimpleNamespace(env=env), tmp_path, contract, dict(stage="evaluate", checkpoint="test"),
                         tree().config, io.StringIO(), io.StringIO())
    assert result["disposition"] == "no_valid_action" and result["outcome"] is None
    assert result["latency"]["submissions"] == 0


def test_interrupt_releases_every_reservation():
    from types import SimpleNamespace
    from src.j2_mcts_fork import ForkDeadline
    from src.j2_mcts_v4_runtime import run_search

    search = tree()
    closed = []
    branches = SimpleNamespace(model=None, jobs={}, cancel=lambda: closed.append(True))
    with pytest.raises(ForkDeadline):
        run_search(search, branches, deadline=0.)
    assert closed and not search.pending and not search.reserved
    assert not any(edge.pending for edge in search.root.edges.values())


def test_contract_controls_observation_dimension_and_outcome(monkeypatch):
    from types import SimpleNamespace
    import src.j2_mcts_v4_runtime as runtime

    contract = SimpleNamespace(obs_dim=2, observe=lambda env, legal: (env, sum(legal)),
                               outcome=lambda env, terminal: None)
    monkeypatch.setattr(runtime, "root_state", lambda env: "same")
    monkeypatch.setattr(runtime, "legal_actions", lambda env: runtime.ACTION_ORDER[:3])
    state = runtime.capture(9, contract)
    assert state.obs == (9., 3.)
    with pytest.raises(RuntimeError, match="Unclassified"):
        runtime.adjudicate(9, {"reason": "unknown"}, contract)
    contract.outcome = lambda env, terminal: Outcome("custom", True, False)
    assert runtime.adjudicate(9, None, contract).arrived
    contract.obs_dim = 3
    with pytest.raises(ValueError):
        runtime.capture(9, contract)


@pytest.mark.parametrize("c", [1, 0])
def test_evaluation_repeats_paired_traffic_without_noise(tmp_path, monkeypatch, c):
    import json
    from types import SimpleNamespace
    import src.j2_mcts_v4 as entry

    monkeypatch.setattr(entry, "contract_for", lambda name: SimpleNamespace(version="stub", obs_dim=2))
    calls = []

    def launch(folder):
        job = json.loads(folder.with_suffix(".json").read_text())
        limit = job["search"]["searches"]
        assert folder.parent.name == f"search-{limit}" and entry.training_noise(job) is None
        assert job["search"] == dict(spec["search"], searches=limit)
        calls.append((limit, job["seed"], job["parent_hash"]))
        folder.mkdir()
        summary = dict(seed=job["seed"], outcome={"arrived": True}, disposition="Arrived",
                       metrics={"collision_frames": 0})
        (folder / "summary.json").write_text(json.dumps(summary))
        records = [dict(applied=False)]
        if job["seed"] == 10:
            records.extend([dict(applied=True, submitted_wall_s=.5, completed=limit, microsteps=limit * 5),
                            dict(applied=True, submitted_wall_s=.501, completed=limit // 2, microsteps=1200)])
        else:
            records.append(dict(applied=True, submitted_wall_s=.3, completed=limit, microsteps=limit * 5))
        (folder / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    monkeypatch.setattr(entry, "launch", launch)
    fixture = tmp_path / "traffic.json"
    fixture.write_text(json.dumps({"tier": "Medium", "files": {"10": {}, "20": {}}}))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"frozen")
    spec = dict(stage="evaluate", contract="fixture", seeds=[10, 20], traffic_index=str(fixture),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint),
                search=entry.asdict(tree(c=c).config))
    entry.run(spec, tmp_path / "run")
    limits = [128, 64, 32]
    assert calls == [(limit, seed, entry.sha256(checkpoint)) for limit in limits for seed in (10, 20)]
    assert spec["search"]["searches"] == 128
    assert json.loads((tmp_path / "run/manifest.json").read_text())["spec"]["evaluation_searches"] == limits
    for limit in limits:
        report = json.loads((tmp_path / f"run/search-{limit}/results.json").read_text())
        assert report["search"]["searches"] == limit and report["search"]["c"] == c
        assert report["mean_completed_searches"] == (limit * 2.5) / 3
        assert report["mean_microsteps"] == (limit * 10 + 1200) / 3
        assert report["reached_search_limit_fraction"] == 2 / 3
        assert report["latency"] == dict(submissions=3, p95_s=.501, p99_s=.501, max_s=.501,
                                         within_500ms_fraction=2/3, over_500ms=1, over_500ms_fraction=1/3)
    with pytest.raises(ValueError, match="only supported"):
        entry.run(dict(spec, root_noise=dict(epsilon=.15, alpha=.3)), tmp_path / "bad")
    with pytest.raises(ValueError, match="128"):
        entry.run(dict(spec, search=dict(spec["search"], searches=64)), tmp_path / "sweep")


def test_latency_distinguishes_tail_from_deadline_misses():
    from src.j2_mcts_v4 import latency

    assert latency([])["within_500ms_fraction"] is None
    stats = latency([.7] + [.501] * 4 + [.5] * 95)
    assert stats["p95_s"] == .5 and stats["p99_s"] == .501 and stats["max_s"] == .7
    assert stats["over_500ms"] == 5 and stats["within_500ms_fraction"] == .95


@pytest.mark.parametrize("c", [0, 1])
def test_iteration_saves_effective_noise_and_uses_separate_rounds(tmp_path, monkeypatch, c):
    import json
    from src import j2_mcts_v4 as entry

    index = tmp_path / "traffic.json"
    index.write_text(json.dumps({"tier": "Medium", "files": {"44001": {}}}))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"initial")
    spec = dict(stage="iterate", contract="src.j2_mcts_v4_contract", seeds=[44001], traffic_index=str(index),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint), rounds=2,
                search=entry.asdict(tree(c=c).config),
                fit=dict(optimizer="Adam", lr=.001, epochs=1, batch_size=2, weights=[1., 1., 1.], seed=42))
    draws = []

    def collect(job, folder, seeds, *_):
        assert job["stage"] == "collect" and job["training_seed"] == 42
        assert job["round"] == len(draws) + 1 and job["search"]["c"] == c
        draws.append(entry.training_noise(dict(job, seed=seeds[0]))(node(3)))
        return []

    monkeypatch.setattr(entry, "collect", collect)
    monkeypatch.setattr(entry, "fit", lambda *args, **kwargs: checkpoint)
    entry.run(spec, tmp_path / "run")
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["spec"]["root_noise"] == dict(alpha=.3, epsilon=.15)
    assert len(draws) == 2 and draws[0] != draws[1]


def test_j2_live_observation_and_mask_are_read_only(monkeypatch):
    from types import SimpleNamespace as NS
    from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
    from src.envs.observation import RouteGoal
    from src.envs.route_lane_plan import RouteLaneNetwork
    from src.envs.stalled import StalledDetector
    from src.j2_mcts_v4 import contract_for
    from src import j2_mcts_v4_contract as plugin, j2_mcts_v4_runtime as runtime

    network = RouteLaneNetwork(FROZEN_NET)
    plan = network.plan(EGO_ROUTE, "passenger")
    detector = StalledDetector(3.)
    detector.clear_progress.extend([.5] * 80)
    detector.pending_progress.append(7.)
    detector.block_started = 0.
    ctl = NS(request=None, physical_request=None, request_phase="none", physical_phase="idle",
             lateral_position=0., lateral_speed=0., remaining_nominal_time=None, recovery_ready=False,
             road="E77", lateral_decision_due=True)
    vehicle = NS(getAngle=lambda _: 0., getIDList=lambda: ("ego", "front", "other", "teleport"),
                 getPosition=lambda key: {"other": (-2., 10.)}[key], getLaneIndex=lambda _: 1,
                 getRoadID=lambda _: "E77", getSpeed=lambda _: 16.)
    env = NS(control_state=lambda _: ctl, world=NS(conn=NS(vehicle=vehicle)), active_steps={"ego": 500},
             max_active_steps=2500, stall_detectors={"ego": detector}, _route_lane_position=lambda _: (3, 0),
             route_lane_plans={"ego": plan}, route_goals={"ego": RouteGoal("D3", 50.)}, lane_network=network)
    ego = dict(min_lane_changes_signed=0, lane_position_m=100., speed_mps=10., lane=0, road="E77",
               lane_id="E77_0", route_index=3, xy_m=(0., 0.), acceleration_mps2=-2.)
    front = dict(vehicle_id="front", net_gap_m=20., relative_speed_mps=-3.)
    lanes = dict(current=dict(front=[front], rear=[]), left=dict(front=[], rear=[]),
                 right=dict(front=None, rear=None))
    monkeypatch.setattr(plugin, "sample", lambda _: dict(ego=ego, lanes=lanes, teleports=["teleport"]))
    monkeypatch.setattr(runtime, "root_state", lambda _: "same")
    contract = contract_for("src.j2_mcts_v4_contract")
    state = runtime.capture(env, contract)
    assert state == runtime.capture(env, contract)
    assert len(state.obs) == contract.obs_dim == 204
    assert state.obs[15:21] == pytest.approx((.2, -.1, 1., 0., 0., 0.))
    assert state.obs[27:33] == (0., 0., -1.) * 2
    assert state.obs[33:38] == pytest.approx((.2, .1, .2, .2, 1.))
    assert not any(state.obs[38:183])
    assert state.obs[183:198] == state.legal == (True, False, True) * 5
    split_distance = float(network.lanes["E77"][0]["length"]) - 100.
    assert state.obs[198:] == pytest.approx((-.4, split_distance / 1000, .8, .8, .4, 1.))
    assert detector.pending_progress == [7.] and len(detector.clear_progress) == 80


@pytest.mark.parametrize("reason,arrived,hard", [
    ("Arrived", True, False), ("Collision", False, True), ("Emergency Braking", False, True),
    ("Missed Exit", False, True), ("Timeout", False, False), ("Stalled", False, False),
])
def test_j2_task_outcomes_take_precedence_over_boundary_check(reason, arrived, hard):
    from src.j2_mcts_v4_contract import contract
    from src.j2_mcts_v4_runtime import adjudicate

    end = adjudicate(None, {"reason": reason}, contract)
    assert end == Outcome(reason, arrived, hard)
    assert end.value == (Value(1, 0) if arrived else Value(0, 1))


def test_branch_exit_is_terminal_on_the_causing_edge(monkeypatch):
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4_runtime as runtime
    from src.j2_mcts_v4_contract import contract

    env = NS(missed=False, has_pre_action_missed_exit=lambda: env.missed)

    def advance(*args):
        assert not env.missed
        env.missed = True
        return 5, None

    monkeypatch.setattr(runtime, "legal_actions", lambda _: runtime.ACTION_ORDER)
    monkeypatch.setattr(runtime, "advance_macro", advance)
    monkeypatch.setattr(runtime, "capture", lambda *_: pytest.fail("terminal leaf must not be evaluated"))
    steps, end, leaf = runtime.simulate(NS(env=env), (0, 1), contract)
    assert steps == [5] and end == Outcome("Missed Exit", False, True) and leaf is None
    s = tree(size=1)
    s.reserve(0)
    s.complete(0, steps, outcome=end)
    assert s.decision()["action"] is None
    with pytest.raises(RuntimeError, match="Unclassified"):
        runtime.adjudicate(env, {"reason": "UnknownRemoval"}, contract)


def test_already_missed_exit_precedes_first_search(monkeypatch, tmp_path):
    from io import StringIO
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_contract import contract

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))},
             has_pre_action_missed_exit=lambda: True)
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: pytest.fail("cannot search a terminal root"))
    stream = StringIO()
    result = entry.drive(NS(env=env), tmp_path, contract, dict(stage="collect"), tree().config, stream, None)
    assert result["outcome"] == dict(reason="Missed Exit", arrived=False, hard=True)
    assert result["duration_s"] == 0 and stream.getvalue() == ""


@pytest.mark.parametrize("stage", ["collect", "expert"])
def test_exit_at_macro_boundary_preserves_labels_without_extra_action(monkeypatch, tmp_path, stage):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_contract import contract
    from src.j2_mcts_v4_runtime import State
    from src.j2_mcts_v4_train import examples

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))},
             active_steps={"ego": 0}, world=NS(conn=NS(simulation=NS(getTime=lambda: 100.5))))
    env.has_pre_action_missed_exit = lambda: env.active_steps["ego"] == 5
    job = dict(stage=stage, expert=str(tmp_path), seed=44, checkpoint="test",
               root_noise={}, training_seed=42, round=1)
    marker = dict(step=5, applied=True, fallback="terminal_before_decision",
                  terminal=dict(before_action=True, effective_time=100.5, reason="Missed Exit"))

    def teacher(*args):
        yield dict(step=0, selected=entry.ACTION_ORDER[0], terminal=None,
                   backup_safety=dict(selected_status=entry.FEASIBLE))
        yield marker

    def advance(*args, **kwargs):
        assert env.active_steps["ego"] == 0
        env._action_submitted("ego")
        env.active_steps["ego"] += 5
        return 5, None

    monkeypatch.setattr(entry, "teacher_actions", teacher)
    monkeypatch.setattr(entry, "advance_macro", advance)
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "Branches", lambda *a: None)
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (0.,)*204, (True,)*15))
    monkeypatch.setattr(entry, "plan", lambda *a: (dict(action=0, pi=[1.] + [0.]*14), None))
    with (tmp_path / "decisions.jsonl").open("w") as stream:
        result = entry.drive(NS(env=env), tmp_path, contract, job, tree().config, stream, None)
    assert result["disposition"] == "Missed Exit" and result["duration_s"] == .5
    assert result["latency"]["submissions"] == 1
    assert json.loads((tmp_path / "decisions.jsonl").read_text())["boundary_outcome"]["hard"]
    result.update(stage=stage, version=contract.version, parent_hash=None, c=None)
    (tmp_path / "summary.json").write_text(json.dumps(result))
    sample, = examples(tmp_path, contract, stage, None, None)
    assert sample[-1] == (0., 1.)
    with pytest.raises(ValueError, match="pre-action exit"):
        entry.verify_teacher_end(iter([dict(marker, step=6)]), env, Outcome("Missed Exit", False, True), None)


@pytest.mark.parametrize("c", [0, 1])
def test_parallel_proof_continues_to_root_only_after_last_completion(c):
    s = tree(c=c, size=1)
    s.reserve(0)
    s.complete(0, [5], child=node(2), value=Value(0, 1))
    assert s.reserve(1).actions == (0, 0)
    assert s.reserve(2).actions == (0, 1)
    s.complete(2, [5, 1], outcome=Outcome("Collision", False, True))
    assert not s.root.dead_end and s.pending and not s.reserve(3)
    s.complete(1, [5, 3], outcome=Outcome("Missed Exit", False, True))
    row = s.decision()
    assert row["dead_end"] and row["dead_end_early_stop"]
    assert row["dead_end_nodes"] == row["dead_end_max_propagation_depth"] == 2
    assert row["action"] is row["pi"] is None
    assert not s.reserve(4) and not s.reserved and not s.pending
    assert s.root.edges[0].w == -3 * c


def test_dead_subtree_removed_from_policy_and_future_search():
    s = tree()
    a, b, d = s.root.edges.values()
    a.n, b.n, d.n = 79, 32, 16
    a.child = node()
    a.w = 79.
    assert s.reserve(1).actions == (0, 0)
    s.complete(1, [5, 2], outcome=Outcome("Emergency Braking", False, True))
    row = s.decision()
    assert row["dead_end_removed_visits"] == row["root_stats"][0]["n"] == 80
    assert row["dead_end_root_actions"] == 1 and not row["dead_end"]
    assert row["action"] == 1 and row["pi"][:3] == pytest.approx([0, 2/3, 1/3])
    for search in (s, Search(s.root, s.config)):
        assert {search.reserve(i).actions for i in (2, 3)} == {(1,), (2,)}
        search.cancel_all()


@pytest.mark.parametrize("reason", ["Timeout", "Stalled", "Arrived"])
def test_nonhard_terminal_and_budget_do_not_prove_failure(reason):
    s = tree(size=1, searches=1)
    s.reserve(0)
    s.complete(0, [5], outcome=Outcome(reason, reason == "Arrived", False))
    assert not s.root.dead_end and s.decision()["action"] == 0
    s = tree(size=2, searches=1)
    s.reserve(0)
    s.complete(0, [5], outcome=Outcome("Collision", False, True))
    assert not s.root.dead_end and s.decision()["pi"] is None


@pytest.mark.parametrize("prefix", [0, 1])
def test_dead_end_value_only_final_state(tmp_path, monkeypatch, prefix):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_runtime import State
    from src.j2_mcts_v4_train import examples

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))})
    contract = NS(outcome=lambda *args: None, version="test", obs_dim=1)
    s = tree(size=1)
    s.reserve(0)
    s.complete(0, [1], outcome=Outcome("Collision", False, True))
    rows = iter([dict(action=0, pi=[1.] + [0.]*14)] * prefix + [s.decision()])
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (1.,), (True,) + (False,)*14))
    monkeypatch.setattr(entry, "plan", lambda *a: (next(rows), None))

    def advance(*args, **kwargs):
        env._action_submitted("ego")
        return 5, None

    monkeypatch.setattr(entry, "advance_macro", advance)
    job = dict(stage="collect", checkpoint="test", seed=1, training_seed=1, round=1, root_noise={})
    with (tmp_path / "decisions.jsonl").open("w") as stream:
        result = entry.drive(NS(env=env), tmp_path, contract, job, s.config, stream, None)
    assert result["disposition"] == "DeadEnd" and result["latency"]["submissions"] == prefix
    result.update(stage="collect", version="test", parent_hash="p", c=1)
    (tmp_path / "summary.json").write_text(json.dumps(result))
    samples = list(examples(tmp_path, contract, "collect", "p", 1))
    assert [sum(x[2]) for x in samples] == [1.] * prefix + [0.]
    assert all(x[3] == (0., 1.) for x in samples)
